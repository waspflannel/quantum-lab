use std::error::Error;

use cudarc::driver::{CudaGraph, CudaSlice, DevicePtr, DriverError, PinnedHostSlice};

use super::kv::{GpuCache, PAGE_TOKENS};
use super::on_gpu;
use super::placement::kv_bytes_per_token;
use super::weights::Head;
use super::{Layer, Model, MAX_VERIFY};
use crate::gpu::attention::Rows;
use crate::gpu::{self, sampling, MMQ_MIN_TOKENS};

const ALLOCATION_SLACK: usize = 64 << 20;

struct Lane {
    caches: Vec<GpuCache>,
    pos: usize,
}

struct StepGraph {
    active: Vec<usize>,
    graph: CudaGraph,
    _lane_tables: CudaSlice<u64>,
}

pub struct Batch {
    lanes: Vec<Lane>,
    positions: CudaSlice<i32>,
    host_positions: PinnedHostSlice<i32>,
    graphs: Vec<StepGraph>,
}

impl Model<'_> {
    fn lane_bytes(&self, tokens: usize) -> usize {
        tokens.next_multiple_of(PAGE_TOKENS) * kv_bytes_per_token(&self.config, self.memory)
    }

    fn max_lanes(&self, tokens: usize) -> Result<usize, DriverError> {
        let (free, _) = self.gpu.stream.context().mem_get_info()?;
        Ok(free.saturating_sub(ALLOCATION_SLACK) / self.lane_bytes(tokens))
    }

    pub fn new_batch(&mut self, lanes: usize, tokens: usize) -> Result<Batch, Box<dyn Error>> {
        if !self.all_on_gpu() {
            return Err("batched decoding needs every layer on the GPU".into());
        }
        if lanes > MAX_VERIFY {
            return Err(format!("at most {MAX_VERIFY} lanes").into());
        }
        let fits = self.max_lanes(tokens)?;
        if lanes > fits {
            return Err(format!(
                "{lanes} lanes of {tokens} tokens need {} MiB of KV; {fits} fit",
                (lanes * self.lane_bytes(tokens)) >> 20
            )
            .into());
        }
        if lanes >= MMQ_MIN_TOKENS {
            self.gpu.load_mmq()?;
        }
        let stream = self.gpu.stream.clone();
        let width = self.config.num_key_value_heads * self.config.head_dim;
        let mut built = Vec::with_capacity(lanes);
        for _ in 0..lanes {
            let mut caches = Vec::with_capacity(self.layers.len());
            for _ in &self.layers {
                let mut cache = GpuCache::new_gpu(&stream, width, self.memory)?;
                cache.grow_gpu(&stream, tokens)?;
                caches.push(cache);
            }
            built.push(Lane { caches, pos: 0 });
        }
        Ok(Batch {
            lanes: built,
            positions: stream.alloc_zeros(lanes)?,
            host_positions: unsafe { stream.context().alloc_pinned(lanes) }?,
            graphs: Vec::new(),
        })
    }

    pub fn batch_prefill(
        &mut self,
        batch: &mut Batch,
        lane: usize,
        ids: &[u32],
    ) -> Result<(), DriverError> {
        let stream = self.gpu.stream.clone();
        batch.lanes[lane].pos = 0;
        let mut consumed = 0;
        while consumed < ids.len() {
            let count = super::PREFILL_CHUNK
                .min(self.host_ids.len())
                .min(ids.len() - consumed);
            let chunk = &ids[consumed..consumed + count];
            let start = batch.lanes[lane].pos;
            stream.memcpy_htod(&[start as i32], &mut batch.positions.slice_mut(..1))?;
            stream.memcpy_htod(chunk, &mut self.token_ids.slice_mut(..count))?;
            self.embed_on_gpu(count)?;
            for index in 0..self.layers.len() {
                let Layer::Gpu { weights, .. } = &self.layers[index] else {
                    unreachable!("new_batch checked every layer is on the GPU")
                };
                let rows = Rows {
                    cache: &batch.lanes[lane].caches[index],
                    position: batch.positions.slice(..1),
                    tokens: count,
                    lane_tables: None,
                    whole_pass: false,
                    exact: false,
                };
                on_gpu::run_layer(&self.gpu, &self.config, weights, &rows, &mut self.gpu_work)?;
            }
            self.row_logits(count - 1)?;
            batch.lanes[lane].pos += count;
            consumed += count;
        }
        self.sampled_ready = false;
        Ok(())
    }

    pub fn batch_decode(
        &mut self,
        batch: &mut Batch,
        ids: &[(usize, u32)],
    ) -> Result<(), DriverError> {
        let active: Vec<usize> = ids.iter().map(|&(lane, _)| lane).collect();
        self.inputs_copied.synchronize()?;
        let host_ids = self.host_ids.as_mut_slice()?;
        let host_positions = batch.host_positions.as_mut_slice()?;
        for (row, &(lane, id)) in ids.iter().enumerate() {
            host_ids[row] = id;
            host_positions[row] = batch.lanes[lane].pos as i32;
        }
        unsafe {
            self.gpu
                .copy_to_device(self.pinned.ids, &self.token_ids, ids.len())?;
            let positions = batch.host_positions.as_ptr()?;
            self.gpu
                .copy_to_device(positions, &batch.positions, ids.len())?;
        }
        self.inputs_copied.record(&self.gpu.stream)?;
        let graph = match batch.graphs.iter().position(|step| step.active == active) {
            Some(index) => index,
            None => {
                let lane_tables = self.lane_tables(batch, &active)?;
                let graph = self.capture_batch(batch, &active, &lane_tables)?;
                batch.graphs.push(StepGraph {
                    active: active.clone(),
                    graph,
                    _lane_tables: lane_tables,
                });
                batch.graphs.len() - 1
            }
        };
        batch.graphs[graph].graph.launch()?;
        for &lane in &active {
            batch.lanes[lane].pos += 1;
        }
        Ok(())
    }

    pub fn batch_predictions(&mut self, rows: usize) -> Result<Vec<u32>, DriverError> {
        Ok(self.sampled_ids(0..rows)?.to_vec())
    }

    pub fn batch_logits(&self, row: usize) -> Result<Vec<f32>, DriverError> {
        let vocab = self.config.vocab_size;
        let logits = self
            .verification_logits
            .slice(row * vocab..(row + 1) * vocab);
        self.gpu.stream.clone_dtoh(&logits)
    }

    fn lane_tables(&self, batch: &Batch, active: &[usize]) -> Result<CudaSlice<u64>, DriverError> {
        let stream = &self.gpu.stream;
        let mut addresses = Vec::with_capacity(self.layers.len() * active.len() * 2);
        for layer in 0..self.layers.len() {
            for &lane in active {
                for table in &batch.lanes[lane].caches[layer].table {
                    addresses.push(table.device_ptr(stream).0);
                }
            }
        }
        stream.clone_htod(&addresses)
    }

    fn capture_batch(
        &mut self,
        batch: &mut Batch,
        active: &[usize],
        lane_tables: &CudaSlice<u64>,
    ) -> Result<CudaGraph, DriverError> {
        let stream = self.gpu.stream.clone();
        let graph = gpu::capture(&stream, || self.batch_step(batch, active, lane_tables))?;
        if super::verbose() {
            eprintln!("batch: captured the step of {} lanes", active.len());
        }
        Ok(graph)
    }

    fn batch_step(
        &mut self,
        batch: &mut Batch,
        active: &[usize],
        lane_tables: &CudaSlice<u64>,
    ) -> Result<(), DriverError> {
        let tokens = active.len();
        self.embed_on_gpu(tokens)?;
        for index in 0..self.layers.len() {
            let Layer::Gpu { weights, .. } = &self.layers[index] else {
                unreachable!("new_batch checked every layer is on the GPU")
            };
            let tables = 2 * tokens;
            let rows = Rows {
                cache: &batch.lanes[active[0]].caches[index],
                position: batch.positions.slice(..tokens),
                tokens,
                lane_tables: Some(lane_tables.slice(index * tables..(index + 1) * tables)),
                whole_pass: false,
                exact: true,
            };
            on_gpu::run_layer(&self.gpu, &self.config, weights, &rows, &mut self.gpu_work)?;
        }
        let Head::Gpu { norm, matrix } = &self.head else {
            unreachable!("new_batch checked the head is on the GPU")
        };
        let logits = &mut self.verification_logits;
        on_gpu::verification_logits(
            &self.gpu,
            &self.config,
            norm,
            matrix,
            &mut self.gpu_work,
            tokens,
            logits,
        )?;
        sampling::argmax(
            &self.gpu,
            logits,
            self.config.vocab_size,
            &mut self.sampled,
            tokens,
        )
    }
}
