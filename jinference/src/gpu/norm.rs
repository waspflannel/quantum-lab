use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaView, DevicePtr, DriverError};

use super::attention::Rows;
use super::{Gpu, HEAD_DIM};
use crate::weightloader::qwen3::Config;

pub(super) struct Kernels {
    embed: CudaFunction,
    rmsnorm: CudaFunction,
    rmsnorm_5120: CudaFunction,
    qk_norm_rope_store: CudaFunction,
    quantize_q8: CudaFunction,
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            embed: module.load_function("embed")?,
            rmsnorm: module.load_function("rmsnorm")?,
            rmsnorm_5120: module.load_function("rmsnorm_5120")?,
            qk_norm_rope_store: module.load_function("qk_norm_rope_store")?,
            quantize_q8: module.load_function("quantize_q8")?,
        })
    }
}

pub fn embed(
    gpu: &Gpu,
    table: u64,
    ids: &impl DevicePtr<u32>,
    cols: usize,
    tokens: usize,
    x: &mut CudaSlice<f32>,
) -> Result<(), DriverError> {
    unsafe {
        gpu.launch(&gpu.norm.embed)
            .address(table)
            .buffer(ids)
            .int(cols as i32)
            .buffer(&*x)
            .run((tokens as u32, 1, 1), 256)?;
    }
    Ok(())
}

pub fn rmsnorm(
    gpu: &Gpu,
    x: &CudaView<f32>,
    weight: &CudaSlice<f32>,
    eps: f32,
    tokens: usize,
    out: Option<&mut CudaSlice<f32>>,
) -> Result<(), DriverError> {
    let width = weight.len();
    let kernel = if width == 5120 {
        &gpu.norm.rmsnorm_5120
    } else {
        &gpu.norm.rmsnorm
    };
    unsafe {
        gpu.launch(kernel)
            .buffer(x)
            .buffer(weight)
            .float(eps)
            .int(width as i32)
            .optional(out.as_deref())
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .run((tokens as u32, 1, 1), 1024)?;
    }
    Ok(())
}

pub fn rope_store(
    gpu: &Gpu,
    config: &Config,
    norms: (&CudaSlice<f32>, &CudaSlice<f32>),
    rows: &Rows,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
) -> Result<(), DriverError> {
    let q_heads = config.num_attention_heads as i32;
    let kv_heads = config.num_key_value_heads as i32;
    let (q_norm, k_norm) = norms;
    let cache = rows.cache;
    unsafe {
        gpu.launch(&gpu.norm.qk_norm_rope_store)
            .buffer(q)
            .buffer(k)
            .buffer(v)
            .buffer(q_norm)
            .buffer(k_norm)
            .int(q_heads)
            .int(kv_heads)
            .float(config.rms_norm_eps)
            .float(config.rope_theta)
            .buffer(&rows.position)
            .buffer(&cache.table[0])
            .buffer(&cache.table[1])
            .int(cache.options.key as i32)
            .int(cache.options.value as i32)
            .int(cache.options.recent_pages as i32)
            .optional(rows.lane_tables.as_ref())
            .run(
                (rows.tokens as u32, (q_heads + kv_heads) as u32, 1),
                HEAD_DIM / 2,
            )?;
    }
    Ok(())
}

pub fn quantize(gpu: &Gpu, x: &CudaSlice<f32>, len: usize) -> Result<(), DriverError> {
    unsafe {
        gpu.launch(&gpu.norm.quantize_q8)
            .buffer(x)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .run(((len / 256) as u32, 1, 1), 256)?;
    }
    Ok(())
}
