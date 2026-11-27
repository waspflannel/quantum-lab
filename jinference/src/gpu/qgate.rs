use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError};

use super::qstate::{write_grid, WRITE_THREADS};
use super::Launch;

pub(super) struct Kernels {
    rx: CudaFunction,
    ry: CudaFunction,
    rz_parity: CudaFunction,
    cz: CudaFunction,
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            rx: module.load_function("rx")?,
            ry: module.load_function("ry")?,
            rz_parity: module.load_function("rz_parity")?,
            cz: module.load_function("cz")?,
        })
    }

    pub(super) fn rx(
        &self,
        stream: &CudaStream,
        amplitudes: &mut CudaSlice<f32>,
        mask: u64,
        theta: f32,
    ) -> Result<(), DriverError> {
        let pairs = dimension(amplitudes) / 2;
        rotate(stream, &self.rx, amplitudes, pairs, mask, theta)
    }

    pub(super) fn ry(
        &self,
        stream: &CudaStream,
        amplitudes: &mut CudaSlice<f32>,
        mask: u64,
        theta: f32,
    ) -> Result<(), DriverError> {
        let pairs = dimension(amplitudes) / 2;
        rotate(stream, &self.ry, amplitudes, pairs, mask, theta)
    }

    pub(super) fn rz_parity(
        &self,
        stream: &CudaStream,
        amplitudes: &mut CudaSlice<f32>,
        mask: u64,
        theta: f32,
    ) -> Result<(), DriverError> {
        let dimension = dimension(amplitudes);
        rotate(stream, &self.rz_parity, amplitudes, dimension, mask, theta)
    }

    pub(super) fn cz(
        &self,
        stream: &CudaStream,
        amplitudes: &mut CudaSlice<f32>,
        first: u64,
        second: u64,
    ) -> Result<(), DriverError> {
        let both_set = dimension(amplitudes) / 4;
        unsafe {
            Launch::new(stream, &self.cz)
                .buffer(&*amplitudes)
                .long(both_set)
                .long(first.min(second))
                .long(first.max(second))
                .run(write_grid(both_set), WRITE_THREADS)
        }
    }
}

fn dimension(amplitudes: &CudaSlice<f32>) -> u64 {
    amplitudes.len() as u64 / 2
}

fn rotate(
    stream: &CudaStream,
    kernel: &CudaFunction,
    amplitudes: &mut CudaSlice<f32>,
    threads: u64,
    mask: u64,
    theta: f32,
) -> Result<(), DriverError> {
    let (sine, cosine) = (theta as f64 / 2.0).sin_cos();
    unsafe {
        Launch::new(stream, kernel)
            .buffer(&*amplitudes)
            .long(threads)
            .long(mask)
            .float(cosine as f32)
            .float(sine as f32)
            .run(write_grid(threads), WRITE_THREADS)
    }
}
