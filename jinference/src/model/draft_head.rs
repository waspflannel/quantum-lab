use std::error::Error;
use std::sync::Arc;

use cudarc::driver::{CudaStream, DriverError};

use super::weights::{head_tensor, Head};
use super::{FeatureCapture, Model};
use crate::gpu::eagle::FEATURE_SLOTS;
use crate::gpu::{upload_matrix, GpuMatrix};
use crate::weightloader::qwen3::Qwen3;

pub(super) const HEAD_CHUNK: usize = 256;

pub(super) const FEATURE_LAYERS: [usize; FEATURE_SLOTS] = [2, 11, 20, 29, 38];

const VOCAB_RANKING: &str = include_str!("draft_vocab.txt");

pub struct TargetTables {
    pub(super) embedding: u64,
    pub(super) lm_head: Arc<GpuMatrix>,
}

impl Model<'_> {
    pub fn share_with_head(&mut self) -> Result<TargetTables, Box<dyn Error>> {
        let Some(embedding) = self.embedding.as_ref().filter(|_| self.all_on_gpu()) else {
            return Err("a draft head needs every target layer on the GPU".into());
        };
        let embedding = embedding.device;
        let Head::Gpu { matrix, .. } = &self.head else {
            unreachable!("all target weights on GPU");
        };
        let lm_head = matrix.clone();
        self.gpu.load_eagle()?;
        let rows = self.host_ids.len();
        self.capture = Some(FeatureCapture {
            layers: FEATURE_LAYERS,
            features: self
                .gpu
                .stream
                .alloc_zeros(rows * FEATURE_LAYERS.len() * self.config.hidden_size)?,
        });
        self.decode_graphs.clear();
        Ok(TargetTables { embedding, lm_head })
    }
}

pub fn pruned_vocab(
    kept: usize,
    added_start: usize,
    vocab: usize,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let ranked = VOCAB_RANKING
        .lines()
        .take(kept)
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    if ranked.len() < kept {
        let listed = ranked.len();
        return Err(
            format!("--draft-vocab for a draft head can keep at most {listed} tokens").into(),
        );
    }
    Ok(ranked
        .into_iter()
        .chain(added_start as u32..vocab as u32)
        .collect())
}

pub(super) fn pruned_output(
    stream: &Arc<CudaStream>,
    qwen3: &Qwen3,
    tokens: &[u32],
) -> Result<GpuMatrix, DriverError> {
    let output = head_tensor(qwen3);
    let row_bytes = output.ty.byte_len(output.dims[0]);
    let bytes = qwen3.bytes(output);
    let mut rows = Vec::with_capacity(tokens.len() * row_bytes);
    for &token in tokens {
        rows.extend_from_slice(&bytes[token as usize * row_bytes..][..row_bytes]);
    }
    upload_matrix(stream, output.ty, output.dims[0], &rows)
}

pub(super) fn pruned_output_bytes(qwen3: &Qwen3, tokens: &[u32]) -> usize {
    let output = head_tensor(qwen3);
    tokens.len() * (output.ty.byte_len(output.dims[0]) + size_of::<u32>())
}
