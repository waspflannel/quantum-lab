use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DriverError};

use super::kv::{GpuCache, KvCache};
use super::{Layer, MemoryOptions};
use crate::gpu::{upload_matrix, GpuMatrix};
use crate::weightloader::gguf::{Matrix, TensorInfo};
use crate::weightloader::qwen3::{Layer as LayerTensors, Qwen3};

pub(super) type HostMatrix<'a> = Matrix<&'a [u8]>;

pub(super) struct LayerWeights<'a> {
    pub attn_norm: Vec<f32>,
    pub attn_q: HostMatrix<'a>,
    pub attn_k: HostMatrix<'a>,
    pub attn_v: HostMatrix<'a>,
    pub attn_output: HostMatrix<'a>,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: HostMatrix<'a>,
    pub ffn_up: HostMatrix<'a>,
    pub ffn_down: HostMatrix<'a>,
}

pub(super) struct GpuLayerWeights {
    pub attn_norm: CudaSlice<f32>,
    pub attn_qk: GpuMatrix,
    pub attn_v: GpuMatrix,
    pub attn_output: GpuMatrix,
    pub attn_q_norm: CudaSlice<f32>,
    pub attn_k_norm: CudaSlice<f32>,
    pub ffn_norm: CudaSlice<f32>,
    pub ffn_gate_up: GpuMatrix,
    pub ffn_down: GpuMatrix,
}

pub(super) enum Head<'a> {
    Gpu {
        norm: CudaSlice<f32>,
        matrix: Arc<GpuMatrix>,
    },
    Cpu {
        norm: Vec<f32>,
        matrix: HostMatrix<'a>,
    },
}

pub(super) fn gpu_layer<'a>(
    stream: &Arc<CudaStream>,
    qwen3: &Qwen3,
    tensors: &LayerTensors,
    memory: MemoryOptions,
) -> Result<Layer<'a>, DriverError> {
    Ok(Layer::Gpu {
        weights: GpuLayerWeights {
            attn_norm: upload_norm(stream, qwen3, &tensors.attn_norm)?,
            attn_qk: upload_parent(stream, qwen3, &tensors.attn_q, &tensors.attn_k)?,
            attn_v: upload_tensor(stream, qwen3, &tensors.attn_v)?,
            attn_output: upload_tensor(stream, qwen3, &tensors.attn_output)?,
            attn_q_norm: upload_norm(stream, qwen3, &tensors.attn_q_norm)?,
            attn_k_norm: upload_norm(stream, qwen3, &tensors.attn_k_norm)?,
            ffn_norm: upload_norm(stream, qwen3, &tensors.ffn_norm)?,
            ffn_gate_up: upload_parent(stream, qwen3, &tensors.ffn_gate, &tensors.ffn_up)?,
            ffn_down: upload_tensor(stream, qwen3, &tensors.ffn_down)?,
        },
        cache: GpuCache::new_gpu(
            stream,
            qwen3.config.num_key_value_heads * qwen3.config.head_dim,
            memory,
        )?,
    })
}

pub(super) fn cpu_layer<'a>(
    qwen3: &'a Qwen3,
    tensors: &LayerTensors,
    memory: MemoryOptions,
) -> Layer<'a> {
    let norm = |tensor| read_f32(qwen3.bytes(tensor));
    let matrix = |tensor| host_matrix(qwen3, tensor);
    Layer::Cpu {
        weights: LayerWeights {
            attn_norm: norm(&tensors.attn_norm),
            attn_q: matrix(&tensors.attn_q),
            attn_k: matrix(&tensors.attn_k),
            attn_v: matrix(&tensors.attn_v),
            attn_output: matrix(&tensors.attn_output),
            attn_q_norm: norm(&tensors.attn_q_norm),
            attn_k_norm: norm(&tensors.attn_k_norm),
            ffn_norm: norm(&tensors.ffn_norm),
            ffn_gate: matrix(&tensors.ffn_gate),
            ffn_up: matrix(&tensors.ffn_up),
            ffn_down: matrix(&tensors.ffn_down),
        },
        cache: KvCache::new(
            qwen3.config.num_key_value_heads * qwen3.config.head_dim,
            memory,
        ),
    }
}

pub(super) fn head_tensor(qwen3: &Qwen3) -> &TensorInfo {
    qwen3.output.as_ref().unwrap_or(&qwen3.token_embd)
}

pub(super) fn gpu_head<'a>(
    stream: &Arc<CudaStream>,
    qwen3: &Qwen3,
) -> Result<Head<'a>, DriverError> {
    Ok(Head::Gpu {
        norm: upload_norm(stream, qwen3, &qwen3.output_norm)?,
        matrix: Arc::new(upload_tensor(stream, qwen3, head_tensor(qwen3))?),
    })
}

pub(super) fn cpu_head(qwen3: &Qwen3) -> Head<'_> {
    Head::Cpu {
        norm: read_f32(qwen3.bytes(&qwen3.output_norm)),
        matrix: host_matrix(qwen3, head_tensor(qwen3)),
    }
}

fn upload_tensor(
    stream: &Arc<CudaStream>,
    qwen3: &Qwen3,
    tensor: &TensorInfo,
) -> Result<GpuMatrix, DriverError> {
    upload_matrix(stream, tensor.ty, tensor.dims[0], qwen3.bytes(tensor))
}

fn upload_parent(
    stream: &Arc<CudaStream>,
    qwen3: &Qwen3,
    first: &TensorInfo,
    second: &TensorInfo,
) -> Result<GpuMatrix, DriverError> {
    let first_bytes = qwen3.bytes(first);
    let second_bytes = qwen3.bytes(second);
    let mut data = stream.alloc_zeros(first_bytes.len() + second_bytes.len())?;
    stream.memcpy_htod(first_bytes, &mut data.slice_mut(..first_bytes.len()))?;
    stream.memcpy_htod(second_bytes, &mut data.slice_mut(first_bytes.len()..))?;
    Ok(Matrix {
        ty: first.ty,
        rows: first.dims[1] + second.dims[1],
        cols: first.dims[0],
        data,
    })
}

fn upload_norm(
    stream: &Arc<CudaStream>,
    qwen3: &Qwen3,
    tensor: &TensorInfo,
) -> Result<CudaSlice<f32>, DriverError> {
    stream.clone_htod(&read_f32(qwen3.bytes(tensor)))
}

pub(super) fn host_matrix<'a>(qwen3: &'a Qwen3, tensor: &TensorInfo) -> HostMatrix<'a> {
    Matrix {
        ty: tensor.ty,
        rows: tensor.dims[1],
        cols: tensor.dims[0],
        data: qwen3.bytes(tensor),
    }
}

fn read_f32(bytes: &[u8]) -> Vec<f32> {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|&word| f32::from_le_bytes(word)).collect()
}
