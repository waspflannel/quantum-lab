use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DriverError};

use super::Gpu;

pub(super) struct Kernels {
    argmax: CudaFunction,
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            argmax: module.load_function("argmax")?,
        })
    }
}

pub fn argmax(
    gpu: &Gpu,
    logits: &CudaSlice<f32>,
    vocab: usize,
    sampled: &mut CudaSlice<u32>,
    tokens: usize,
) -> Result<(), DriverError> {
    unsafe {
        gpu.launch(&gpu.sampling.argmax)
            .buffer(logits)
            .int(vocab as i32)
            .buffer(&*sampled)
            .run((tokens as u32, 1, 1), 1024)?;
    }
    Ok(())
}
