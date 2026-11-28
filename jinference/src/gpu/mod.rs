pub mod attention;
pub mod eagle;
mod kernel_cache;
pub mod matvec;
pub mod mmq;
pub mod norm;
pub mod prefill;
pub mod qcircuit;
pub mod qdecode;
mod qgate;
pub mod qstate;
pub mod sampling;

use std::error::Error;
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{
    self, sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, DriverError,
};
use cudarc::nvrtc;

use crate::weightloader::gguf::{GgmlType, Matrix};
use kernel_cache::{kernel_module, Family};

const HEAD_DIM: u32 = 128;

pub(crate) const MMQ_MIN_TOKENS: usize = 9;

pub(crate) fn takes_decode_route(tokens: usize, exact: bool) -> bool {
    tokens < MMQ_MIN_TOKENS || exact
}

pub type GpuMatrix = Matrix<CudaSlice<u8>>;

#[derive(Clone, Copy)]
#[repr(i32)]
pub enum Output {
    Write,
    AddResidual,
    SwiGlu,
}

pub struct Gpu {
    pub stream: Arc<CudaStream>,
    pub position: CudaSlice<i32>,
    quantized: CudaSlice<i8>,
    quantized_scales: CudaSlice<f32>,
    ffn_quantized: CudaSlice<i8>,
    ffn_quantized_scales: CudaSlice<f32>,
    attention_parts: CudaSlice<f32>,
    norm: norm::Kernels,
    matvec: matvec::Kernels,
    prefill: prefill::Kernels,
    attention: attention::Kernels,
    sampling: sampling::Kernels,
    mmq: Option<mmq::Kernels>,
    eagle: Option<eagle::Kernels>,
}

impl Gpu {
    pub fn new(quantized_len: usize, attention_parts_len: usize) -> Result<Self, Box<dyn Error>> {
        let stream = device_stream()?;
        let module = kernel_module(stream.context(), Family::Forward)?;
        Ok(Self {
            position: stream.alloc_zeros(1)?,
            quantized: stream.alloc_zeros(quantized_len)?,
            quantized_scales: stream.alloc_zeros(quantized_len / 32 * 2)?,
            ffn_quantized: stream.alloc_zeros(quantized_len)?,
            ffn_quantized_scales: stream.alloc_zeros(quantized_len / 32 * 2)?,
            attention_parts: stream.alloc_zeros(attention_parts_len)?,
            stream,
            norm: norm::Kernels::load(&module)?,
            matvec: matvec::Kernels::load(&module)?,
            prefill: prefill::Kernels::load(&module)?,
            attention: attention::Kernels::load(&module)?,
            sampling: sampling::Kernels::load(&module)?,
            mmq: None,
            eagle: None,
        })
    }

    pub fn scratch_bytes(quantized_len: usize, attention_parts_len: usize) -> usize {
        2 * (quantized_len + quantized_len / 32 * 2 * size_of::<f32>())
            + attention_parts_len * size_of::<f32>()
            + size_of::<i32>()
    }

    pub fn load_mmq(&mut self) -> Result<(), Box<dyn Error>> {
        let module = kernel_module(self.stream.context(), Family::Mmq)?;
        self.mmq = Some(mmq::Kernels::load(&module, self.stream.context())?);
        Ok(())
    }

    pub fn load_eagle(&mut self) -> Result<(), Box<dyn Error>> {
        let module = kernel_module(self.stream.context(), Family::Eagle)?;
        self.eagle = Some(eagle::Kernels::load(&module)?);
        Ok(())
    }

    fn mmq(&self) -> &mmq::Kernels {
        self.mmq
            .as_ref()
            .expect("load_mmq runs before any exact pass of 9 or more tokens")
    }

    fn eagle(&self) -> &eagle::Kernels {
        self.eagle
            .as_ref()
            .expect("load_eagle runs before a DSpark head or its capture runs")
    }

    fn launch<'a>(&'a self, function: &'a CudaFunction) -> Launch<'a> {
        Launch::new(&self.stream, function)
    }
}

fn device_stream() -> Result<Arc<CudaStream>, Box<dyn Error>> {
    require_libraries()?;
    let context = CudaContext::new(0)?;
    unsafe { context.disable_event_tracking() };
    crate::timings::watch(&context);
    Ok(context.new_stream()?)
}

const MAX_LAUNCH_ARGS: usize = 20;

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

pub(crate) fn capture(
    stream: &Arc<CudaStream>,
    record: impl FnOnce() -> Result<(), DriverError>,
) -> Result<CudaGraph, DriverError> {
    stream.synchronize()?;
    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let recorded = record();
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    recorded?;
    let graph = graph?.expect("a captured pass queues kernels");
    graph.upload()?;
    Ok(graph)
}

struct Launch<'a> {
    stream: &'a CudaStream,
    function: &'a CudaFunction,
    slots: [u64; MAX_LAUNCH_ARGS],
    len: usize,
    shared_bytes: u32,
}

impl<'a> Launch<'a> {
    fn new(stream: &'a CudaStream, function: &'a CudaFunction) -> Self {
        Self {
            stream,
            function,
            slots: [0; MAX_LAUNCH_ARGS],
            len: 0,
            shared_bytes: 0,
        }
    }

    fn push(&mut self, value: u64) -> &mut Self {
        self.slots[self.len] = value;
        self.len += 1;
        self
    }

    fn address(&mut self, address: u64) -> &mut Self {
        self.push(address)
    }

    fn buffer<T>(&mut self, buffer: &impl DevicePtr<T>) -> &mut Self {
        let (pointer, _) = buffer.device_ptr(self.stream);
        self.push(pointer)
    }

    fn optional<T>(&mut self, buffer: Option<&impl DevicePtr<T>>) -> &mut Self {
        match buffer {
            Some(buffer) => self.buffer(buffer),
            None => self.address(0),
        }
    }

    fn int(&mut self, value: i32) -> &mut Self {
        self.push(value as u32 as u64)
    }

    fn float(&mut self, value: f32) -> &mut Self {
        self.push(value.to_bits() as u64)
    }

    fn long(&mut self, value: u64) -> &mut Self {
        self.push(value)
    }

    fn double(&mut self, value: f64) -> &mut Self {
        self.push(value.to_bits())
    }

    fn shared(&mut self, bytes: u32) -> &mut Self {
        self.shared_bytes = bytes;
        self
    }

    unsafe fn run(&mut self, grid: (u32, u32, u32), block: u32) -> Result<(), DriverError> {
        self.stream.context().bind_to_thread()?;
        let mut params = [std::ptr::null_mut::<c_void>(); MAX_LAUNCH_ARGS];
        for (param, slot) in params.iter_mut().zip(&mut self.slots[..self.len]) {
            *param = slot as *mut u64 as *mut c_void;
        }
        let mut attribute = sys::CUlaunchAttribute {
            id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value: sys::CUlaunchAttributeValue {
                programmaticStreamSerializationAllowed: 1,
            },
        };
        let config = sys::CUlaunchConfig {
            gridDimX: grid.0,
            gridDimY: grid.1,
            gridDimZ: grid.2,
            blockDimX: block,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: self.shared_bytes,
            hStream: self.stream.cu_stream(),
            attrs: &mut attribute,
            numAttrs: 1,
        };
        unsafe {
            sys::cuLaunchKernelEx(
                &config,
                self.function.cu_function(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
            .result()
        }
    }
}

impl Gpu {
    pub unsafe fn copy_to_device<T>(
        &self,
        host: *const T,
        device: &impl DevicePtr<T>,
        len: usize,
    ) -> Result<(), DriverError> {
        self.stream.context().bind_to_thread()?;
        let (pointer, _) = device.device_ptr(&self.stream);
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                pointer,
                host.cast(),
                len * size_of::<T>(),
                self.stream.cu_stream(),
            )
            .result()
        }
    }

    pub unsafe fn copy_to_host<T>(
        &self,
        device: &impl DevicePtr<T>,
        host: *mut T,
        len: usize,
    ) -> Result<(), DriverError> {
        self.stream.context().bind_to_thread()?;
        let (pointer, _) = device.device_ptr(&self.stream);
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                host.cast(),
                pointer,
                len * size_of::<T>(),
                self.stream.cu_stream(),
            )
            .result()
        }
    }
}

pub struct MappedHost {
    base: *mut c_void,
    pub device: u64,
}

impl MappedHost {
    pub fn new(stream: &CudaStream, bytes: &[u8]) -> Result<Self, DriverError> {
        stream.context().bind_to_thread()?;
        const PAGE: usize = 4096;
        let start = bytes.as_ptr() as usize;
        let base = start / PAGE * PAGE;
        let end = (start + bytes.len()).next_multiple_of(PAGE);
        let mut device = 0;
        unsafe {
            sys::cuMemHostRegister_v2(
                base as *mut c_void,
                end - base,
                sys::CU_MEMHOSTREGISTER_DEVICEMAP | sys::CU_MEMHOSTREGISTER_READ_ONLY,
            )
            .result()?;
            if let Err(error) =
                sys::cuMemHostGetDevicePointer_v2(&mut device, base as *mut c_void, 0).result()
            {
                let _ = sys::cuMemHostUnregister(base as *mut c_void);
                return Err(error);
            }
        }
        Ok(Self {
            base: base as *mut c_void,
            device: device + (start - base) as u64,
        })
    }
}

impl Drop for MappedHost {
    fn drop(&mut self) {
        unsafe {
            let _ = sys::cuMemHostUnregister(self.base);
        }
    }
}

pub fn require_libraries() -> Result<(), &'static str> {
    if !unsafe { driver::sys::is_culib_present() } {
        return Err("NVIDIA driver not found (nvcuda.dll)");
    }
    if !unsafe { nvrtc::sys::is_culib_present() } {
        return Err("NVRTC not found: put nvrtc64_*.dll from CUDA 12.8 or later 12.x on PATH");
    }
    Ok(())
}

pub fn upload_matrix(
    stream: &Arc<CudaStream>,
    ty: GgmlType,
    cols: usize,
    bytes: &[u8],
) -> Result<GpuMatrix, DriverError> {
    let data = match ty {
        GgmlType::Q6K => stream.clone_htod(&q6k_planes(bytes))?,
        _ => stream.clone_htod(bytes)?,
    };
    Ok(Matrix {
        ty,
        rows: bytes.len() / ty.byte_len(cols),
        cols,
        data,
    })
}

fn q6k_planes(bytes: &[u8]) -> Vec<u8> {
    let (blocks, _) = bytes.as_chunks::<210>();
    let mut planes = vec![0u8; bytes.len()];
    let (ql, rest) = planes.split_at_mut(blocks.len() * 128);
    let (qh, rest) = rest.split_at_mut(blocks.len() * 64);
    let (scales, d) = rest.split_at_mut(blocks.len() * 16);
    for (index, block) in blocks.iter().enumerate() {
        ql[index * 128..][..128].copy_from_slice(&block[..128]);
        qh[index * 64..][..64].copy_from_slice(&block[128..192]);
        scales[index * 16..][..16].copy_from_slice(&block[192..208]);
        d[index * 2..][..2].copy_from_slice(&block[208..]);
    }
    planes
}
