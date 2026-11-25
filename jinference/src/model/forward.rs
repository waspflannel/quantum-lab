use std::ops::Range;

use cudarc::driver::DriverError;

use super::weights::Head;
use super::{on_cpu, on_gpu, Layer, Model, Pass};
use crate::cpu;
use crate::gpu::attention::Rows;
use crate::gpu::{eagle, norm, sampling};

impl Model<'_> {
    pub fn reserve_cache(&mut self, tokens: usize) -> Result<(), DriverError> {
        for layer in &mut self.layers {
            if let Layer::Gpu { cache, .. } = layer {
                cache.grow_gpu(&self.gpu.stream, tokens)?;
            }
        }
        Ok(())
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), DriverError> {
        self.pos = 0;
        let reused = if self.memory.prompt_cache {
            self.restore_prompt(ids)?
        } else {
            0
        };
        self.extend(&ids[reused..])?;
        if self.memory.prompt_cache {
            self.save_prompt(ids)?;
        }
        Ok(())
    }

    pub fn decode(&mut self, id: u32) -> Result<(), DriverError> {
        self.extend(&[id])
    }

    pub fn cached(&self) -> usize {
        self.pos
    }

    pub fn feed(&mut self, history: &[u32]) -> Result<(), DriverError> {
        if self.pos == 0 {
            self.prefill(history)
        } else {
            self.extend(&history[self.pos..])
        }
    }

    fn extend(&mut self, ids: &[u32]) -> Result<(), DriverError> {
        self.forward_chunks(ids, |_, _, _| Ok(()))
    }

    pub(super) fn forward_chunks(
        &mut self,
        ids: &[u32],
        mut after_chunk: impl FnMut(&mut Self, usize, usize) -> Result<(), DriverError>,
    ) -> Result<(), DriverError> {
        let mut consumed = 0;
        while consumed < ids.len() {
            let mut count = self.host_ids.len().min(ids.len() - consumed);
            if self.memory.recent_pages != 0 {
                count = count.min(super::kv::PAGE_TOKENS - self.pos % super::kv::PAGE_TOKENS);
            }
            self.run_pass(&ids[consumed..consumed + count], false)?;
            after_chunk(self, consumed, count)?;
            consumed += count;
        }
        Ok(())
    }

    pub(super) fn run_pass(&mut self, ids: &[u32], exact: bool) -> Result<(), DriverError> {
        self.sampled_ready = false;
        let pass = Pass {
            start_pos: self.pos,
            tokens: ids.len(),
            exact,
        };
        self.inputs_copied.synchronize()?;
        self.host_position.as_mut_slice()?[0] = self.pos as i32;
        if self.embedding.is_some() {
            self.host_ids.as_mut_slice()?[..ids.len()].copy_from_slice(ids);
        } else {
            self.embed(ids);
        }
        let first_gpu = self
            .layers
            .iter()
            .position(|layer| matches!(layer, Layer::Gpu { .. }))
            .unwrap_or(self.layers.len());
        for index in 0..first_gpu {
            self.run_layer(index, pass)?;
        }
        if let Head::Gpu { .. } = self.head {
            if self.embedding.is_none() {
                self.upload_hidden(pass.tokens)?;
            }
            self.run_gpu(first_gpu, pass)?;
        } else if !pass.exact {
            self.row_logits(pass.tokens - 1)?;
        }
        self.pos += pass.tokens;
        Ok(())
    }

    fn embed(&mut self, ids: &[u32]) {
        let table = &self.token_embd;
        let x = &mut self.host_work.x[..ids.len() * table.cols];
        cpu::embed(table.ty, table.cols, table.data, ids, x);
    }

    fn upload_hidden(&mut self, tokens: usize) -> Result<(), DriverError> {
        let len = tokens * self.config.hidden_size;
        let input = &mut self.staging[usize::from(tokens > 1)];
        let staging = input.as_mut_slice()?;
        staging[..len].copy_from_slice(&self.host_work.x[..len]);
        staging[len..].fill(0.0);
        self.gpu.stream.memcpy_htod(input, &mut self.gpu_work.x)
    }

    pub(super) fn run_layer(&mut self, index: usize, pass: Pass) -> Result<(), DriverError> {
        match &mut self.layers[index] {
            Layer::Gpu { weights, cache } => {
                let rows = Rows {
                    cache,
                    position: self.gpu.position.as_view(),
                    tokens: pass.tokens,
                    lane_tables: None,
                    whole_pass: false,
                    exact: pass.exact,
                };
                on_gpu::run_layer(&self.gpu, &self.config, weights, &rows, &mut self.gpu_work)
            }
            Layer::Cpu { weights, cache } => {
                on_cpu::run_layer(
                    &self.config,
                    weights,
                    cache,
                    &mut self.host_work,
                    &mut self.host_up,
                    pass,
                );
                Ok(())
            }
        }
    }

    pub(super) fn row_logits(&mut self, row: usize) -> Result<(), DriverError> {
        match &self.head {
            Head::Gpu { norm, matrix } => on_gpu::last_token_logits(
                &self.gpu,
                &self.config,
                norm,
                matrix,
                &mut self.gpu_work,
                row + 1,
            ),
            Head::Cpu { norm, matrix } => {
                on_cpu::last_token_logits(&self.config, norm, matrix, &mut self.host_work, row + 1);
                Ok(())
            }
        }
    }

    pub(super) fn argmax(&mut self) -> Result<u32, DriverError> {
        match self.head {
            Head::Gpu { .. } => {
                if !self.sampled_ready {
                    sampling::argmax(
                        &self.gpu,
                        &self.gpu_work.logits,
                        self.config.vocab_size,
                        &mut self.sampled,
                        1,
                    )?;
                }
                Ok(self.sampled_ids(0..1)?[0])
            }
            Head::Cpu { .. } => Ok(cpu::argmax(&self.host_work.logits)),
        }
    }

    pub(super) fn sampled_ids(&mut self, range: Range<usize>) -> Result<&[u32], DriverError> {
        let count = range.len();
        let values = self.sampled.slice(range);
        unsafe { self.gpu.copy_to_host(&values, self.pinned.sampled, count) }?;
        self.gpu.stream.synchronize()?;
        Ok(&self.host_sampled.as_slice()?[..count])
    }

    pub(super) fn copy_inputs(&mut self, tokens: usize) -> Result<(), DriverError> {
        unsafe {
            self.gpu
                .copy_to_device(self.pinned.position, &self.gpu.position, 1)
        }?;
        if self.embedding.is_some() {
            unsafe {
                self.gpu
                    .copy_to_device(self.pinned.ids, &self.token_ids, tokens)
            }?;
        }
        self.inputs_copied.record(&self.gpu.stream)
    }

    pub(super) fn run_gpu_layer(&mut self, index: usize, pass: Pass) -> Result<(), DriverError> {
        if let Some(capture) = &mut self.capture {
            if let Some(slot) = capture.layers.iter().position(|&layer| layer == index) {
                eagle::capture_hidden(
                    &self.gpu,
                    &self.gpu_work.x,
                    self.config.hidden_size,
                    slot,
                    pass.tokens,
                    &mut capture.features,
                )?;
            }
        }
        self.run_layer(index, pass)
    }

    pub(super) fn embed_on_gpu(&mut self, tokens: usize) -> Result<(), DriverError> {
        if let Some(embedding) = &self.embedding {
            norm::embed(
                &self.gpu,
                embedding.device,
                &self.token_ids,
                self.config.hidden_size,
                tokens,
                &mut self.gpu_work.x,
            )?;
        }
        Ok(())
    }

    pub fn logits(&self) -> Result<Vec<f32>, DriverError> {
        match self.head {
            Head::Gpu { .. } => self.gpu.stream.clone_dtoh(&self.gpu_work.logits),
            Head::Cpu { .. } => Ok(self.host_work.logits.clone()),
        }
    }
}
