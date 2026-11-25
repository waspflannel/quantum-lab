use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DevicePtr, DriverError};

use super::{Gpu, GpuMatrix, Output};
use crate::weightloader::gguf::GgmlType;

const TILE_ROWS: [(usize, usize); 7] = [(1, 1), (1, 1), (2, 1), (4, 2), (4, 2), (4, 2), (2, 1)];

const OUTPUT_TILE_ROWS: [usize; 7] = [2, 2, 4, 4, 4, 4, 2];

const DOWN_TILE_ROWS: [usize; 4] = [2, 3, 3, 3];

const TILE_TOKENS: [usize; 7] = [1, 2, 4, 5, 6, 8, 16];

pub(super) fn tile_defines() -> Vec<String> {
    let mut defines = Vec::new();
    for (tokens, (rows, gate_rows)) in TILE_TOKENS.iter().zip(TILE_ROWS) {
        defines.push(format!("-DMATVEC_ROWS_{tokens}={rows}"));
        defines.push(format!("-DGATE_ROWS_{tokens}={gate_rows}"));
    }
    for (index, rows) in OUTPUT_TILE_ROWS.iter().enumerate() {
        defines.push(format!("-DOUTPUT_ROWS_{}={rows}", index + 2));
    }
    for (index, rows) in DOWN_TILE_ROWS.iter().enumerate() {
        defines.push(format!("-DDOWN_ROWS_{}={rows}", index + 4));
    }
    defines
}

pub(super) struct Kernels {
    matvec: [CudaFunction; 7],
    qkv: [CudaFunction; 7],
    gate_up: [CudaFunction; 7],
    qkv_5120: CudaFunction,
    gate_up_5120: [CudaFunction; 5],
    output_5120: [CudaFunction; 7],
    down: [CudaFunction; 4],
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            matvec: token_kernels(module, "matvec")?,
            qkv: token_kernels(module, "qkv")?,
            gate_up: token_kernels(module, "gate_up")?,
            qkv_5120: module.load_function("qkv_5120_4")?,
            gate_up_5120: [
                module.load_function("gate_up_5120_4")?,
                module.load_function("gate_up_5120_5")?,
                module.load_function("gate_up_5120_6")?,
                module.load_function("gate_up_5120_7")?,
                module.load_function("gate_up_5120_8")?,
            ],
            output_5120: [
                module.load_function("output_5120_2")?,
                module.load_function("output_5120_3")?,
                module.load_function("output_5120_4")?,
                module.load_function("output_5120_5")?,
                module.load_function("output_5120_6")?,
                module.load_function("output_5120_7")?,
                module.load_function("output_5120_8")?,
            ],
            down: [
                module.load_function("down_4")?,
                module.load_function("down_5")?,
                module.load_function("down_6")?,
                module.load_function("down_7")?,
            ],
        })
    }
}

fn token_kernels(module: &Arc<CudaModule>, name: &str) -> Result<[CudaFunction; 7], DriverError> {
    Ok([
        module.load_function(&format!("{name}_1"))?,
        module.load_function(&format!("{name}_2"))?,
        module.load_function(&format!("{name}_4"))?,
        module.load_function(&format!("{name}_5"))?,
        module.load_function(&format!("{name}_6"))?,
        module.load_function(&format!("{name}_8"))?,
        module.load_function(&format!("{name}_16"))?,
    ])
}

fn threads(cols: usize) -> u32 {
    (cols / 256 * 8).next_multiple_of(32).clamp(32, 256) as u32
}

fn token_index(tokens: usize) -> usize {
    match tokens {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5 => 3,
        6 => 4,
        7..=8 => 5,
        _ => 6,
    }
}

fn exact_5120_index(tokens: usize) -> usize {
    tokens.max(4) - 4
}

fn token_kernel(kernels: &[CudaFunction; 7], tokens: usize, rows: usize) -> (&CudaFunction, u32) {
    let index = token_index(tokens);
    (&kernels[index], rows.div_ceil(TILE_ROWS[index].0) as u32)
}

fn matvec_kernel<'a>(
    kernels: &'a Kernels,
    weight: &GpuMatrix,
    tokens: usize,
    output: Output,
) -> (&'a CudaFunction, u32) {
    if weight.ty == GgmlType::Q4K
        && weight.rows == 5120
        && weight.cols == 5120
        && matches!(output, Output::AddResidual)
        && (2..=8).contains(&tokens)
    {
        let index = tokens - 2;
        let blocks = weight.rows / OUTPUT_TILE_ROWS[index];
        return (&kernels.output_5120[index], blocks as u32);
    }
    if weight.rows == 5120 && weight.cols == 17408 && (3..=7).contains(&tokens) {
        let index = exact_5120_index(tokens);
        let blocks = weight.rows.div_ceil(DOWN_TILE_ROWS[index]);
        return (&kernels.down[index], blocks as u32);
    }
    token_kernel(&kernels.matvec, tokens, weight.rows)
}

pub fn matvec(
    gpu: &Gpu,
    weight: &GpuMatrix,
    tokens: usize,
    y: &mut impl DevicePtr<f32>,
    output: Output,
) -> Result<(), DriverError> {
    let (kernel, blocks) = matvec_kernel(&gpu.matvec, weight, tokens, output);
    unsafe {
        gpu.launch(kernel)
            .buffer(&weight.data)
            .int(weight.ty as i32)
            .int(weight.rows as i32)
            .int(weight.cols as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .int(tokens as i32)
            .buffer(&*y)
            .int(output as i32)
            .run((blocks, 1, 1), threads(weight.cols))?;
    }
    Ok(())
}

pub fn qkv(
    gpu: &Gpu,
    qk: &GpuMatrix,
    q_rows: usize,
    v: &GpuMatrix,
    tokens: usize,
    out: [&CudaSlice<f32>; 3],
) -> Result<(), DriverError> {
    let kernels = &gpu.matvec;
    let (mut kernel, blocks) = token_kernel(&kernels.qkv, tokens, q_rows + 2 * v.rows);
    if v.cols == 5120 && (3..=4).contains(&tokens) {
        kernel = &kernels.qkv_5120;
    }
    unsafe {
        gpu.launch(kernel)
            .buffer(&qk.data)
            .buffer(&v.data)
            .int(v.ty as i32)
            .int(q_rows as i32)
            .int(v.rows as i32)
            .int(v.cols as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .int(tokens as i32)
            .buffer(out[0])
            .buffer(out[1])
            .buffer(out[2])
            .run((blocks, 1, 1), threads(v.cols))?;
    }
    Ok(())
}

pub fn gate_up(
    gpu: &Gpu,
    gate_up: &GpuMatrix,
    tokens: usize,
    y: &mut CudaSlice<f32>,
) -> Result<(), DriverError> {
    let rows = gate_up.rows / 2;
    let kernels = &gpu.matvec;
    let index = token_index(tokens);
    let mut kernel = &kernels.gate_up[index];
    if gate_up.ty == GgmlType::Q4K && gate_up.cols == 5120 && (3..=8).contains(&tokens) {
        kernel = &kernels.gate_up_5120[exact_5120_index(tokens)];
    }
    let blocks = rows.div_ceil(TILE_ROWS[index].1) as u32;
    unsafe {
        gpu.launch(kernel)
            .buffer(&gate_up.data)
            .int(rows as i32)
            .int(gate_up.cols as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .int(tokens as i32)
            .buffer(&*y)
            .run((blocks, 1, 1), threads(gate_up.cols))?;
    }
    Ok(())
}
