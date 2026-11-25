use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaGraph, CudaSlice, CudaStream, CudaView, DriverError};

use super::draft_head::{
    pruned_output, pruned_output_bytes, TargetTables, FEATURE_LAYERS, HEAD_CHUNK,
};
use super::kv::{GpuCache, MemoryOptions};
use super::on_gpu;
use super::placement::{gpu_activation_bytes, Footprint};
use super::quantize::{quantize_q8, upload_quantized};
use super::weights::GpuLayerWeights;
use super::{GpuActivations, MAX_VERIFY, PREFILL_CHUNK};
use crate::gpu::attention::{self, Rows};
use crate::gpu::{eagle, norm, upload_matrix, Gpu, GpuMatrix, Output};
use crate::weightloader::dspark::{DSparkHead, DSparkLayer};
use crate::weightloader::gguf::GgmlType;
use crate::weightloader::qwen3::{Config, Qwen3};
use crate::weightloader::safetensors::Tensor;

const BLOCK: usize = 7;
const _: () = assert!(BLOCK <= MAX_VERIFY);
const MASK_TOKEN: u32 = 151669;

const POSITION_INPUT: usize = BLOCK;
const INPUTS_LEN: usize = BLOCK + 1;
const RESULTS_LEN: usize = 2 * BLOCK;

struct Layer {
    weights: GpuLayerWeights,
    k: GpuMatrix,
    cache: GpuCache,
}

pub struct DSpark {
    gpu: Gpu,
    config: Config,
    fc: GpuMatrix,
    hidden_norm: CudaSlice<f32>,
    layers: Vec<Layer>,
    norm: CudaSlice<f32>,
    markov_w1: CudaSlice<u8>,
    markov_rank: usize,
    markov_w2: GpuMatrix,
    confidence: CudaSlice<f32>,
    confidence_bias: f32,
    lm_head: Option<Arc<GpuMatrix>>,
    row_tokens: Option<CudaSlice<u32>>,
    work: GpuActivations,
    normed: CudaSlice<f32>,
    block_logits: CudaSlice<f32>,
    partial_values: CudaSlice<f32>,
    partial_indices: CudaSlice<i32>,
    rows: CudaSlice<i32>,
    inputs: CudaSlice<u32>,
    results: CudaSlice<u32>,
    embedding: u64,
    block_graph: Option<CudaGraph>,
}

impl DSpark {
    pub fn new(
        path: &Path,
        qwen3: &Qwen3,
        memory: MemoryOptions,
        vocab: Option<&[u32]>,
    ) -> Result<Self, Box<dyn Error>> {
        let head = DSparkHead::load(path)?;
        let mut config = qwen3.config;
        config.intermediate_size = head.layers[0].gate.shape[0];
        let mut gpu = Gpu::new(
            HEAD_CHUNK * FEATURE_LAYERS.len() * config.hidden_size,
            attention::parts_len(&config, HEAD_CHUNK, memory),
        )?;
        gpu.load_eagle()?;
        let stream = gpu.stream.clone();
        let q4k =
            |tensors: &[&Tensor]| upload_quantized(&stream, &head.file, tensors, GgmlType::Q4K);
        let floats = |tensor: &Tensor| stream.clone_htod(&head.file.floats(tensor));
        let layers = upload_layers(&stream, &head, &config, memory)?;
        let markov_rank = head.markov_w1.shape[1];
        let markov_w2 = head.file.floats(&head.markov_w2);
        let (lm_head, row_tokens, markov_w2) = match vocab {
            Some(tokens) => (
                Some(Arc::new(pruned_output(&stream, qwen3, tokens)?)),
                Some(stream.clone_htod(tokens)?),
                markov_rows(&markov_w2, markov_rank, tokens),
            ),
            None => (None, None, markov_w2),
        };
        let scored_rows = vocab.map_or(config.vocab_size, <[u32]>::len);
        let markov_w2 = quantize_q8(&markov_w2, markov_rank);
        let markov_w1 = quantize_q8(&head.file.floats(&head.markov_w1), markov_rank);
        Ok(Self {
            fc: q4k(&[&head.fc])?,
            hidden_norm: floats(&head.hidden_norm)?,
            norm: floats(&head.norm)?,
            layers,
            markov_w1: stream.clone_htod(&markov_w1)?,
            markov_rank,
            markov_w2: upload_matrix(&stream, GgmlType::Q8, markov_rank, &markov_w2)?,
            confidence: floats(&head.confidence)?,
            confidence_bias: head.file.floats(&head.confidence_bias)[0],
            lm_head,
            row_tokens,
            work: GpuActivations::new(&stream, &config, HEAD_CHUNK)?,
            normed: stream.alloc_zeros(BLOCK * config.hidden_size)?,
            block_logits: stream.alloc_zeros(BLOCK * scored_rows)?,
            partial_values: stream.alloc_zeros(scored_rows.div_ceil(32))?,
            partial_indices: stream.alloc_zeros(scored_rows.div_ceil(32))?,
            rows: stream.alloc_zeros(HEAD_CHUNK)?,
            inputs: stream.alloc_zeros(INPUTS_LEN)?,
            results: stream.alloc_zeros(RESULTS_LEN)?,
            embedding: 0,
            block_graph: None,
            config,
            gpu,
        })
    }

    pub fn footprint(
        path: &Path,
        qwen3: &Qwen3,
        memory: MemoryOptions,
        vocab: Option<&[u32]>,
    ) -> Result<Footprint, Box<dyn Error>> {
        let head = DSparkHead::load(path)?;
        let layers: usize = head.layers.iter().map(layer_bytes).sum();
        let rank = head.markov_w1.shape[1];
        let vocab_rows = head.markov_w1.shape[0];
        let scored_rows = vocab.map_or(vocab_rows, <[u32]>::len);
        let markov = (vocab_rows + scored_rows) * GgmlType::Q8.byte_len(rank);
        let pruned = vocab.map_or(0, |tokens| pruned_output_bytes(qwen3, tokens));
        let mut config = qwen3.config;
        config.intermediate_size = head.layers[0].gate.shape[0];
        let quantized = HEAD_CHUNK * FEATURE_LAYERS.len() * config.hidden_size;
        let parts = attention::parts_len(&config, HEAD_CHUNK, memory);
        let workspace = gpu_activation_bytes(&config, HEAD_CHUNK)
            + Gpu::scratch_bytes(quantized, parts)
            + BLOCK * (config.hidden_size + scored_rows) * size_of::<f32>()
            + scored_rows.div_ceil(32) * (size_of::<f32>() + size_of::<i32>());
        let features = PREFILL_CHUNK * FEATURE_LAYERS.len() * config.hidden_size * size_of::<f32>();
        let width = config.num_key_value_heads * config.head_dim;
        let norms = head.layers.len() * (4 * config.hidden_size + 2 * config.head_dim);
        Ok(Footprint {
            fixed: layers
                + q4k_bytes(&head.fc)
                + markov
                + pruned
                + workspace
                + features
                + (norms + 2 * config.hidden_size + config.hidden_size + rank) * size_of::<f32>(),
            per_token: head.layers.len()
                * (memory.key.byte_len(width) + memory.value.byte_len(width)),
        })
    }

    pub fn attach(&mut self, tables: TargetTables) {
        self.embedding = tables.embedding;
        self.lm_head.get_or_insert(tables.lm_head);
    }

    pub(super) fn stream(&self) -> &Arc<CudaStream> {
        &self.gpu.stream
    }

    pub(super) fn add_context(
        &mut self,
        features: &CudaSlice<f32>,
        rows: &[i32],
        position: usize,
    ) -> Result<(), DriverError> {
        for (index, chunk) in rows.chunks(HEAD_CHUNK).enumerate() {
            self.context_pass(features, chunk, position + index * HEAD_CHUNK)?;
        }
        Ok(())
    }

    pub(super) fn draft_block(
        &mut self,
        pending: u32,
        position: usize,
    ) -> Result<Vec<(u32, f32)>, DriverError> {
        let stream = self.gpu.stream.clone();
        stream.memcpy_htod(&block_inputs(pending, position), &mut self.inputs)?;
        if self.block_graph.is_none() {
            self.capture_block()?;
        }
        self.block_graph
            .as_ref()
            .expect("captured above")
            .launch()?;
        let results = stream.clone_dtoh(&self.results)?;
        let (tokens, confidences) = results.split_at(BLOCK);
        Ok((0..BLOCK)
            .map(|slot| {
                let token = tokens[slot];
                let confidence = f32::from_bits(confidences[slot]);
                let accepted = 1.0 / (1.0 + (-confidence).exp());
                (token, accepted)
            })
            .collect())
    }

    fn context_pass(
        &mut self,
        features: &CudaSlice<f32>,
        rows: &[i32],
        position: usize,
    ) -> Result<(), DriverError> {
        let count = rows.len();
        let stream = self.gpu.stream.clone();
        stream.memcpy_htod(rows, &mut self.rows.slice_mut(..count))?;
        stream.memcpy_htod(&[position as i32], &mut self.gpu.position)?;
        let (gpu, config, work) = (&self.gpu, &self.config, &mut self.work);
        let width = FEATURE_LAYERS.len() * config.hidden_size;
        eagle::gather_features(gpu, features, &self.rows, width, count)?;
        on_gpu::project(gpu, &self.fc, count, false, &mut work.x, Output::Write)?;
        let eps = config.rms_norm_eps;
        norm::rmsnorm(gpu, &work.x.as_view(), &self.hidden_norm, eps, count, None)?;
        for layer in &self.layers {
            on_gpu::project(gpu, &layer.k, count, false, &mut work.k, Output::Write)?;
            let v = &layer.weights.attn_v;
            on_gpu::project(gpu, v, count, false, &mut work.v, Output::Write)?;
            let rows = Rows {
                cache: &layer.cache,
                position: gpu.position.as_view(),
                tokens: count,
                lane_tables: None,
                whole_pass: false,
                exact: false,
            };
            let norms = (&layer.weights.attn_q_norm, &layer.weights.attn_k_norm);
            norm::rope_store(gpu, config, norms, &rows, &work.q, &work.k, &work.v)?;
        }
        Ok(())
    }

    fn capture_block(&mut self) -> Result<(), DriverError> {
        let stream = self.gpu.stream.clone();
        self.block_graph = Some(crate::gpu::capture(&stream, || self.block_pass())?);
        Ok(())
    }

    fn block_pass(&mut self) -> Result<(), DriverError> {
        self.run_block_layers()?;
        self.project_block_logits()?;
        self.run_markov_chain()
    }

    fn run_block_layers(&mut self) -> Result<(), DriverError> {
        let (gpu, config, work) = (&self.gpu, &self.config, &mut self.work);
        let tokens = self.inputs.slice(..BLOCK);
        norm::embed(
            gpu,
            self.embedding,
            &tokens,
            config.hidden_size,
            BLOCK,
            &mut work.x,
        )?;
        for layer in &self.layers {
            let rows = Rows {
                cache: &layer.cache,
                position: as_i32(&self.inputs, POSITION_INPUT),
                tokens: BLOCK,
                lane_tables: None,
                whole_pass: true,
                exact: false,
            };
            on_gpu::run_layer(gpu, config, &layer.weights, &rows, work)?;
        }
        norm::rmsnorm(
            gpu,
            &work.x.as_view(),
            &self.norm,
            config.rms_norm_eps,
            BLOCK,
            Some(&mut self.normed),
        )
    }

    fn project_block_logits(&mut self) -> Result<(), DriverError> {
        let lm_head = self.lm_head.as_ref().expect("head attached to target");
        let logits = &mut self.block_logits;
        on_gpu::project(&self.gpu, lm_head, BLOCK, false, logits, Output::Write)
    }

    fn run_markov_chain(&mut self) -> Result<(), DriverError> {
        let gpu = &self.gpu;
        let previous = self.inputs.slice(..1);
        let rows = self.lm_head.as_ref().expect("head attached to target").rows;
        let tokens = self.results.slice(..BLOCK);
        let mut confidences = as_f32(&self.results, BLOCK, BLOCK);
        eagle::markov_step(
            gpu,
            &self.markov_w1,
            self.markov_rank,
            &previous,
            &self.normed,
            &self.confidence,
            self.confidence_bias,
            0,
            &mut confidences,
        )?;
        for step in 0..BLOCK {
            let logits = self.block_logits.slice(step * rows..(step + 1) * rows);
            eagle::markov_bias_argmax(
                gpu,
                &self.markov_w2,
                &logits,
                &mut self.partial_values,
                &mut self.partial_indices,
            )?;
            let next_slot = (step + 1 < BLOCK).then_some(step + 1);
            eagle::markov_finish_step(
                gpu,
                &self.partial_values,
                &self.partial_indices,
                self.row_tokens.as_ref(),
                &tokens,
                step,
                next_slot,
                &self.markov_w1,
                self.markov_rank,
                &self.normed,
                &self.confidence,
                self.confidence_bias,
                &confidences,
            )?;
        }
        Ok(())
    }
}

fn upload_layers(
    stream: &Arc<CudaStream>,
    head: &DSparkHead,
    config: &Config,
    memory: MemoryOptions,
) -> Result<Vec<Layer>, DriverError> {
    let q4k = |tensors: &[&Tensor]| upload_quantized(stream, &head.file, tensors, GgmlType::Q4K);
    let floats = |tensor: &Tensor| stream.clone_htod(&head.file.floats(tensor));
    let width = config.num_key_value_heads * config.head_dim;
    let mut layers = Vec::with_capacity(head.layers.len());
    for layer in &head.layers {
        let mut cache = GpuCache::new_gpu(stream, width, memory)?;
        cache.grow_gpu(stream, memory.context)?;
        layers.push(Layer {
            weights: GpuLayerWeights {
                attn_norm: floats(&layer.input_norm)?,
                attn_qk: q4k(&[&layer.q, &layer.k])?,
                attn_v: q4k(&[&layer.v])?,
                attn_output: q4k(&[&layer.o])?,
                attn_q_norm: floats(&layer.q_norm)?,
                attn_k_norm: floats(&layer.k_norm)?,
                ffn_norm: floats(&layer.post_attention_norm)?,
                ffn_gate_up: q4k(&[&layer.gate, &layer.up])?,
                ffn_down: q4k(&[&layer.down])?,
            },
            k: q4k(&[&layer.k])?,
            cache,
        });
    }
    Ok(layers)
}

fn markov_rows(markov_w2: &[f32], rank: usize, tokens: &[u32]) -> Vec<f32> {
    let mut rows = Vec::with_capacity(tokens.len() * rank);
    for &token in tokens {
        rows.extend_from_slice(&markov_w2[token as usize * rank..][..rank]);
    }
    rows
}

fn layer_bytes(layer: &DSparkLayer) -> usize {
    [&layer.q, &layer.k, &layer.k, &layer.v, &layer.o]
        .into_iter()
        .chain([&layer.gate, &layer.up, &layer.down])
        .map(q4k_bytes)
        .sum()
}

fn q4k_bytes(tensor: &Tensor) -> usize {
    tensor.shape[0] * GgmlType::Q4K.byte_len(tensor.shape[1])
}

fn block_inputs(pending: u32, position: usize) -> [u32; INPUTS_LEN] {
    let mut inputs = [MASK_TOKEN; INPUTS_LEN];
    inputs[0] = pending;
    inputs[POSITION_INPUT] = position as u32;
    inputs
}

fn as_i32(buffer: &CudaSlice<u32>, index: usize) -> CudaView<'_, i32> {
    unsafe { buffer.slice(index..index + 1).transmute(1) }.expect("an i32 fills a u32")
}

fn as_f32(buffer: &CudaSlice<u32>, start: usize, len: usize) -> CudaView<'_, f32> {
    unsafe { buffer.slice(start..start + len).transmute(len) }.expect("an f32 fills a u32")
}
