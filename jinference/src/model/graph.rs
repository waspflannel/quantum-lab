use std::error::Error;

use cudarc::driver::DriverError;

use super::weights::Head;
use super::{on_gpu, Layer, Model, Pass};
use crate::gpu::{self, sampling, MMQ_MIN_TOKENS};

#[derive(Clone, Copy, PartialEq)]
pub(super) struct GraphKey {
    tokens: usize,
    verification: bool,
}

impl Model<'_> {
    pub fn load_verification(&mut self, widest: usize) -> Result<(), Box<dyn Error>> {
        if widest >= MMQ_MIN_TOKENS {
            self.gpu.load_mmq()?;
        }
        Ok(())
    }

    pub fn prepare_graphs(&mut self, widths: &[usize]) -> Result<(), DriverError> {
        for &tokens in widths {
            self.pos = 0;
            let ids = vec![0; tokens];
            let result = if tokens > 1 {
                self.run_chain_pass(&ids)
            } else {
                self.run_pass(&ids, false)
            };
            result?;
        }
        self.pos = 0;
        self.gpu.stream.synchronize()
    }

    pub(super) fn run_chain_pass(&mut self, ids: &[u32]) -> Result<(), DriverError> {
        self.run_pass(ids, true)
    }

    pub(super) fn run_gpu(&mut self, first: usize, pass: Pass) -> Result<(), DriverError> {
        for layer in &mut self.layers[first..] {
            if let Layer::Gpu { cache, .. } = layer {
                cache.grow_gpu(&self.gpu.stream, pass.start_pos + pass.tokens)?;
            }
        }
        self.copy_inputs(pass.tokens)?;
        let graphed = pass.tokens == 1 || pass.exact;
        if !graphed {
            self.embed_on_gpu(pass.tokens)?;
            for index in first..self.layers.len() {
                self.run_gpu_layer(index, pass)?;
            }
            return self.row_logits(pass.tokens - 1);
        }
        let key = GraphKey {
            tokens: pass.tokens,
            verification: pass.exact,
        };
        self.launch_graph(key, first, pass)
    }

    fn launch_graph(&mut self, key: GraphKey, first: usize, pass: Pass) -> Result<(), DriverError> {
        let graph_index = if let Some(index) = self
            .decode_graphs
            .iter()
            .position(|(previous, _)| *previous == key)
        {
            index
        } else {
            let stream = self.gpu.stream.clone();
            let graph = gpu::capture(&stream, || self.capture_step(first, pass))?;
            self.decode_graphs.push((key, graph));
            self.decode_graphs.len() - 1
        };
        self.sampled_ready = true;
        self.decode_graphs[graph_index].1.launch()
    }

    fn capture_step(&mut self, first: usize, pass: Pass) -> Result<(), DriverError> {
        self.embed_on_gpu(pass.tokens)?;
        for index in first..self.layers.len() {
            self.run_gpu_layer(index, pass)?;
        }
        if pass.exact {
            if let Head::Gpu { norm, matrix } = &self.head {
                on_gpu::verification_logits(
                    &self.gpu,
                    &self.config,
                    norm,
                    matrix,
                    &mut self.gpu_work,
                    pass.tokens,
                    &mut self.verification_logits,
                )?;
                sampling::argmax(
                    &self.gpu,
                    &self.verification_logits,
                    self.config.vocab_size,
                    &mut self.sampled,
                    pass.tokens,
                )?;
            }
        } else {
            self.row_logits(pass.tokens - 1)?;
            sampling::argmax(
                &self.gpu,
                &self.gpu_work.logits,
                self.config.vocab_size,
                &mut self.sampled,
                1,
            )?;
        }
        Ok(())
    }
}
