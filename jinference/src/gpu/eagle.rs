use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DevicePtr, DriverError};

use super::{Gpu, GpuMatrix};

pub(crate) const FEATURE_SLOTS: usize = 5;

pub(super) struct Kernels {
    capture_hidden: CudaFunction,
    gather_features: CudaFunction,
    markov_step: CudaFunction,
    markov_bias_argmax: CudaFunction,
    markov_finish_step: CudaFunction,
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            capture_hidden: module.load_function("capture_hidden")?,
            gather_features: module.load_function("gather_features")?,
            markov_step: module.load_function("markov_step")?,
            markov_bias_argmax: module.load_function("markov_bias_argmax")?,
            markov_finish_step: module.load_function("markov_finish_step")?,
        })
    }
}

pub fn capture_hidden(
    gpu: &Gpu,
    x: &CudaSlice<f32>,
    hidden: usize,
    slot: usize,
    tokens: usize,
    features: &mut CudaSlice<f32>,
) -> Result<(), DriverError> {
    unsafe {
        gpu.launch(&gpu.eagle().capture_hidden)
            .buffer(x)
            .int(hidden as i32)
            .int(slot as i32)
            .buffer(&*features)
            .run((tokens as u32, 1, 1), 256)
    }
}

pub fn gather_features(
    gpu: &Gpu,
    features: &CudaSlice<f32>,
    rows: &CudaSlice<i32>,
    width: usize,
    tokens: usize,
) -> Result<(), DriverError> {
    unsafe {
        gpu.launch(&gpu.eagle().gather_features)
            .buffer(features)
            .buffer(rows)
            .int(width as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .run((tokens as u32, (width / 256) as u32, 1), 256)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn markov_step(
    gpu: &Gpu,
    markov_w1: &CudaSlice<u8>,
    rank: usize,
    previous: &impl DevicePtr<u32>,
    hidden: &CudaSlice<f32>,
    confidence: &CudaSlice<f32>,
    bias: f32,
    slot: usize,
    confidences: &mut impl DevicePtr<f32>,
) -> Result<(), DriverError> {
    assert!(
        rank.is_multiple_of(32) && rank <= 1024,
        "markov_step expects a warp-aligned rank <= 1024"
    );
    unsafe {
        gpu.launch(&gpu.eagle().markov_step)
            .buffer(markov_w1)
            .int(rank as i32)
            .buffer(previous)
            .buffer(hidden)
            .int((confidence.len() - rank) as i32)
            .buffer(confidence)
            .float(bias)
            .int(slot as i32)
            .buffer(&*confidences)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .run((1, 1, 1), rank as u32)
    }
}

pub fn markov_bias_argmax(
    gpu: &Gpu,
    w2: &GpuMatrix,
    logits: &impl DevicePtr<f32>,
    partial_values: &mut CudaSlice<f32>,
    partial_indices: &mut CudaSlice<i32>,
) -> Result<(), DriverError> {
    assert_eq!(
        w2.cols, 256,
        "markov_bias_argmax expects 256-wide Q8_0 rows"
    );
    unsafe {
        gpu.launch(&gpu.eagle().markov_bias_argmax)
            .buffer(&w2.data)
            .int(w2.rows as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .buffer(logits)
            .buffer(&*partial_values)
            .buffer(&*partial_indices)
            .run((w2.rows.div_ceil(32) as u32, 1, 1), 256)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn markov_finish_step(
    gpu: &Gpu,
    partial_values: &CudaSlice<f32>,
    partial_indices: &CudaSlice<i32>,
    row_tokens: Option<&CudaSlice<u32>>,
    tokens: &impl DevicePtr<u32>,
    slot: usize,
    next_slot: Option<usize>,
    markov_w1: &CudaSlice<u8>,
    rank: usize,
    hidden: &CudaSlice<f32>,
    confidence: &CudaSlice<f32>,
    bias: f32,
    confidences: &impl DevicePtr<f32>,
) -> Result<(), DriverError> {
    assert!(
        rank.is_multiple_of(32) && rank <= 1024,
        "markov_finish_step expects a warp-aligned rank <= 1024"
    );
    unsafe {
        gpu.launch(&gpu.eagle().markov_finish_step)
            .buffer(partial_values)
            .buffer(partial_indices)
            .int(partial_values.len() as i32)
            .optional(row_tokens)
            .buffer(tokens)
            .int(slot as i32)
            .int(next_slot.map_or(-1, |s| s as i32))
            .buffer(markov_w1)
            .int(rank as i32)
            .buffer(hidden)
            .int((confidence.len() - rank) as i32)
            .buffer(confidence)
            .float(bias)
            .buffer(confidences)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .run((1, 1, 1), rank as u32)
    }
}
