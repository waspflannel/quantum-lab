use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DriverError};

use super::{Gpu, GpuMatrix, Output};
use crate::weightloader::gguf::GgmlType;

pub(super) struct Kernels {
    gemm_q4: CudaFunction,
    gemm_q4_qkv: CudaFunction,
    gemm_q6: CudaFunction,
    gemm_q4_swiglu: CudaFunction,
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            gemm_q4: module.load_function("gemm_q4")?,
            gemm_q4_qkv: module.load_function("gemm_q4_qkv")?,
            gemm_q6: module.load_function("gemm_q6")?,
            gemm_q4_swiglu: module.load_function("gemm_q4_swiglu")?,
        })
    }
}

pub fn qkv(
    gpu: &Gpu,
    qk: &GpuMatrix,
    q_rows: usize,
    v: &GpuMatrix,
    tokens: usize,
    out: [&mut CudaSlice<f32>; 3],
) -> Result<(), DriverError> {
    let [q, k, v_out] = out;
    let v_is_q4 = v.ty == GgmlType::Q4K;
    let fused_rows = q_rows + v.rows + if v_is_q4 { v.rows } else { 0 };
    unsafe {
        gpu.launch(&gpu.prefill.gemm_q4_qkv)
            .buffer(&qk.data)
            .buffer(&v.data)
            .int(q_rows as i32)
            .int(v.rows as i32)
            .int(v.cols as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .int(tokens as i32)
            .buffer(&*q)
            .buffer(&*k)
            .buffer(&*v_out)
            .run(
                ((tokens as u32).div_ceil(64), (fused_rows / 128) as u32, 1),
                256,
            )?;
    }
    if !v_is_q4 {
        gemm(gpu, v, 0..v.rows, tokens, v_out, Output::Write)?;
    }
    Ok(())
}

pub fn gemm(
    gpu: &Gpu,
    weight: &GpuMatrix,
    rows: Range<usize>,
    tokens: usize,
    y: &mut CudaSlice<f32>,
    output: Output,
) -> Result<(), DriverError> {
    let input = (&gpu.quantized, &gpu.quantized_scales);
    gemm_input(gpu, weight, rows, input, tokens, y, output)
}

pub fn swiglu_mlp(
    gpu: &Gpu,
    gate_up: &GpuMatrix,
    down: &GpuMatrix,
    tokens: usize,
    x: &mut CudaSlice<f32>,
) -> Result<(), DriverError> {
    let rows = gate_up.rows / 2;
    let down_input = (&gpu.ffn_quantized, &gpu.ffn_quantized_scales);
    unsafe {
        gpu.launch(&gpu.prefill.gemm_q4_swiglu)
            .buffer(&gate_up.data)
            .int(rows as i32)
            .int(gate_up.cols as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .int(tokens as i32)
            .buffer(down_input.0)
            .buffer(down_input.1)
            .run(((tokens as u32).div_ceil(64), (rows / 64) as u32, 1), 256)?;
    }
    let output = Output::AddResidual;
    gemm_input(gpu, down, 0..down.rows, down_input, tokens, x, output)
}

fn gemm_input(
    gpu: &Gpu,
    weight: &GpuMatrix,
    rows: Range<usize>,
    input: (&CudaSlice<i8>, &CudaSlice<f32>),
    tokens: usize,
    y: &mut CudaSlice<f32>,
    output: Output,
) -> Result<(), DriverError> {
    assert!(
        weight.ty != GgmlType::Q6K || (rows.start == 0 && rows.end == weight.rows),
        "planar Q6_K matrices cannot be sliced to a row sub-range"
    );
    let row_bytes = weight.ty.byte_len(weight.cols);
    let data = weight
        .data
        .slice(rows.start * row_bytes..rows.end * row_bytes);
    let kernel = match weight.ty {
        GgmlType::Q6K => &gpu.prefill.gemm_q6,
        _ => &gpu.prefill.gemm_q4,
    };
    unsafe {
        gpu.launch(kernel)
            .buffer(&data)
            .int(rows.len() as i32)
            .int(weight.cols as i32)
            .buffer(input.0)
            .buffer(input.1)
            .int(tokens as i32)
            .buffer(&*y)
            .int(output as i32)
            .run(
                (
                    (tokens as u32).div_ceil(64),
                    (rows.len() as u32).div_ceil(128),
                    1,
                ),
                256,
            )?;
    }
    Ok(())
}
