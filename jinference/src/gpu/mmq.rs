use std::sync::Arc;

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, DriverError};

use super::{Gpu, GpuMatrix, Output};

const MOST_WARPS: usize = 20;
const WIDE_GROUPS: usize = 8;
const WIDE_GROUPS_MIN_TOKENS: usize = 10;

struct Shape {
    grid: (u32, u32, u32),
    threads: u32,
    shared: u32,
    groups: i32,
}

pub(super) struct Kernels {
    matvec: CudaFunction,
    qkv: CudaFunction,
    gate_up: CudaFunction,
    sms: usize,
}

impl Kernels {
    pub(super) fn load(
        module: &Arc<CudaModule>,
        context: &CudaContext,
    ) -> Result<Self, DriverError> {
        let sms =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        Ok(Self {
            matvec: module.load_function("mmq_matvec")?,
            qkv: module.load_function("mmq_qkv")?,
            gate_up: module.load_function("mmq_gate_up")?,
            sms: sms as usize,
        })
    }

    fn row_groups(&self, rows: usize, cols: usize, tokens: usize) -> usize {
        if cols > rows {
            1
        } else if rows.div_ceil(16 * WIDE_GROUPS) <= self.sms {
            if tokens >= WIDE_GROUPS_MIN_TOKENS {
                WIDE_GROUPS
            } else {
                1
            }
        } else {
            2
        }
    }

    fn shape(&self, rows: usize, cols: usize, tokens: usize, matrices: usize) -> Shape {
        let groups = self.row_groups(rows, cols, tokens);
        let row_tiles = groups * matrices;
        let k_warps = (MOST_WARPS / row_tiles).min(cols / 512).max(1);
        let warps = k_warps * row_tiles;
        Shape {
            grid: (
                tokens.div_ceil(16) as u32,
                rows.div_ceil(16 * groups) as u32,
                1,
            ),
            threads: (warps * 32) as u32,
            shared: (warps * 256 * 4) as u32,
            groups: groups as i32,
        }
    }
}

pub fn matvec(
    gpu: &Gpu,
    weight: &GpuMatrix,
    tokens: usize,
    y: &mut CudaSlice<f32>,
    output: Output,
) -> Result<(), DriverError> {
    let kernels = gpu.mmq();
    let shape = kernels.shape(weight.rows, weight.cols, tokens, 1);
    unsafe {
        gpu.launch(&kernels.matvec)
            .buffer(&weight.data)
            .int(weight.ty as i32)
            .int(weight.rows as i32)
            .int(weight.cols as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .int(tokens as i32)
            .buffer(&*y)
            .int(output as i32)
            .int(shape.groups)
            .shared(shape.shared)
            .run(shape.grid, shape.threads)?;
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
    let kernels = gpu.mmq();
    let shape = kernels.shape(q_rows + 2 * v.rows, v.cols, tokens, 1);
    unsafe {
        gpu.launch(&kernels.qkv)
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
            .int(shape.groups)
            .shared(shape.shared)
            .run(shape.grid, shape.threads)?;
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
    let kernels = gpu.mmq();
    let shape = kernels.shape(rows, gate_up.cols, tokens, 2);
    unsafe {
        gpu.launch(&kernels.gate_up)
            .buffer(&gate_up.data)
            .int(rows as i32)
            .int(gate_up.cols as i32)
            .buffer(&gpu.quantized)
            .buffer(&gpu.quantized_scales)
            .int(tokens as i32)
            .buffer(&*y)
            .int(shape.groups)
            .shared(shape.shared)
            .run(shape.grid, shape.threads)?;
    }
    Ok(())
}
