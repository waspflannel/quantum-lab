use std::error::Error;
use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError};

use super::kernel_cache::{kernel_module, Family};
use super::{device_stream, qgate, Launch};

pub(super) const MAX_QUBITS: u32 = 30;
const REDUCE_BLOCKS: usize = 1024;
const REDUCE_THREADS: u32 = 1024;
pub(super) const WRITE_THREADS: u32 = 256;

struct Kernels {
    branch_weights: CudaFunction,
    finish_weights: CudaFunction,
    scale_branch: CudaFunction,
    reset_token: CudaFunction,
}

impl Kernels {
    fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            branch_weights: module.load_function("branch_weights")?,
            finish_weights: module.load_function("finish_weights")?,
            scale_branch: module.load_function("scale_branch")?,
            reset_token: module.load_function("reset_token")?,
        })
    }
}

pub struct QuantumState {
    stream: Arc<CudaStream>,
    amplitudes: CudaSlice<f32>,
    block_weights: CudaSlice<f64>,
    memory_qubits: u32,
    token_qubits: u32,
    kernels: Kernels,
    gates: qgate::Kernels,
}

impl QuantumState {
    pub fn zero(memory_qubits: u32, token_qubits: u32) -> Result<Self, Box<dyn Error>> {
        let mut state = Self::allocate(memory_qubits, token_qubits)?;
        state.load_memory_slab(&[[1.0, 0.0]])?;
        Ok(state)
    }

    pub fn from_amplitudes(
        memory_qubits: u32,
        token_qubits: u32,
        values: &[[f32; 2]],
    ) -> Result<Self, Box<dyn Error>> {
        let mut state = Self::allocate(memory_qubits, token_qubits)?;
        if values.len() != state.dimension() {
            let dimension = state.dimension();
            return Err(format!(
                "{} amplitudes given for a state of {dimension}",
                values.len()
            )
            .into());
        }
        state
            .stream
            .memcpy_htod(values.as_flattened(), &mut state.amplitudes)?;
        Ok(state)
    }

    pub fn read_amplitudes(&self, range: Range<usize>) -> Result<Vec<[f32; 2]>, Box<dyn Error>> {
        let dimension = self.dimension();
        if range.start > range.end || range.end > dimension {
            return Err(format!("amplitudes {range:?} are outside a state of {dimension}").into());
        }
        let mut values = vec![[0.0f32; 2]; range.len()];
        self.copy_amplitudes(range.start, &mut values)?;
        Ok(values)
    }

    pub fn norm_squared(&mut self) -> Result<f64, Box<dyn Error>> {
        let [whole, _] = self.branch_weights(0)?;
        Ok(whole)
    }

    pub fn renormalize(&mut self) -> Result<(), Box<dyn Error>> {
        let norm_squared = self.norm_squared()?;
        self.scale_branch(0, 0, norm_squared)
    }

    pub fn probability_one(&mut self, qubit: u32) -> Result<f64, Box<dyn Error>> {
        let [zero, one] = self.qubit_weights(qubit)?;
        Ok(one / (zero + one))
    }

    pub fn project(&mut self, qubit: u32, value: bool) -> Result<(), Box<dyn Error>> {
        let weights = self.qubit_weights(qubit)?;
        self.keep_branch(qubit, value, weights[usize::from(value)])
    }

    pub fn reset_measured_token(&mut self, token_id: u32) -> Result<(), Box<dyn Error>> {
        if token_id >> self.token_qubits != 0 {
            let token_qubits = self.token_qubits;
            return Err(format!("token {token_id} is outside {token_qubits} token qubits").into());
        }
        if token_id == 0 {
            return Ok(());
        }
        let memory_dimension = 1u64 << self.memory_qubits;
        unsafe {
            self.launch(&self.kernels.reset_token)
                .buffer(&self.amplitudes)
                .long(memory_dimension)
                .long(token_id as u64)
                .run(write_grid(memory_dimension), WRITE_THREADS)?;
        }
        Ok(())
    }

    pub fn rx(&mut self, qubit: u32, theta: f32) -> Result<(), Box<dyn Error>> {
        let mask = self.qubit_mask(qubit)?;
        let theta = finite_angle(theta)?;
        self.gates
            .rx(&self.stream, &mut self.amplitudes, mask, theta)?;
        Ok(())
    }

    pub fn ry(&mut self, qubit: u32, theta: f32) -> Result<(), Box<dyn Error>> {
        let mask = self.qubit_mask(qubit)?;
        let theta = finite_angle(theta)?;
        self.gates
            .ry(&self.stream, &mut self.amplitudes, mask, theta)?;
        Ok(())
    }

    pub fn rz(&mut self, qubit: u32, theta: f32) -> Result<(), Box<dyn Error>> {
        let mask = self.qubit_mask(qubit)?;
        let theta = finite_angle(theta)?;
        self.gates
            .rz_parity(&self.stream, &mut self.amplitudes, mask, theta)?;
        Ok(())
    }

    pub fn cz(&mut self, first: u32, second: u32) -> Result<(), Box<dyn Error>> {
        let (first, second) = self.pair_masks(first, second)?;
        self.gates
            .cz(&self.stream, &mut self.amplitudes, first, second)?;
        Ok(())
    }

    pub fn rzz(&mut self, first: u32, second: u32, theta: f32) -> Result<(), Box<dyn Error>> {
        let (first, second) = self.pair_masks(first, second)?;
        let theta = finite_angle(theta)?;
        self.gates
            .rz_parity(&self.stream, &mut self.amplitudes, first | second, theta)?;
        Ok(())
    }

    pub(crate) fn register_widths(&self) -> (u32, u32) {
        (self.memory_qubits, self.token_qubits)
    }

    pub(crate) fn qubit_weights(&mut self, qubit: u32) -> Result<[f64; 2], Box<dyn Error>> {
        let mask = self.qubit_mask(qubit)?;
        self.branch_weights(mask)
    }

    pub(crate) fn keep_branch(
        &mut self,
        qubit: u32,
        value: bool,
        weight: f64,
    ) -> Result<(), Box<dyn Error>> {
        let mask = self.qubit_mask(qubit)?;
        let kept = if value { mask } else { 0 };
        self.scale_branch(mask, kept, weight)
    }

    pub(crate) fn save_memory_slab(&self, slab: &mut Vec<[f32; 2]>) -> Result<(), Box<dyn Error>> {
        slab.resize(1 << self.memory_qubits, [0.0; 2]);
        self.copy_amplitudes(0, slab)
    }

    pub(crate) fn load_memory_slab(&mut self, slab: &[[f32; 2]]) -> Result<(), Box<dyn Error>> {
        self.stream.memset_zeros(&mut self.amplitudes)?;
        let memory = &mut self.amplitudes.slice_mut(..2 * slab.len());
        self.stream.memcpy_htod(slab.as_flattened(), memory)?;
        Ok(())
    }

    fn allocate(memory_qubits: u32, token_qubits: u32) -> Result<Self, Box<dyn Error>> {
        let qubits = memory_qubits + token_qubits;
        if qubits > MAX_QUBITS {
            return Err(format!(
                "a state of {qubits} qubits is too large: one vector holds at most {MAX_QUBITS} qubits (8 GiB)"
            )
            .into());
        }
        let stream = device_stream()?;
        let module = kernel_module(stream.context(), Family::QState)?;
        Ok(Self {
            amplitudes: unsafe { stream.alloc(2usize << qubits)? },
            block_weights: stream.alloc_zeros(2 * REDUCE_BLOCKS)?,
            stream,
            memory_qubits,
            token_qubits,
            kernels: Kernels::load(&module)?,
            gates: qgate::Kernels::load(&module)?,
        })
    }

    fn copy_amplitudes(&self, start: usize, values: &mut [[f32; 2]]) -> Result<(), Box<dyn Error>> {
        if values.is_empty() {
            return Ok(());
        }
        let device = self.amplitudes.slice(2 * start..2 * (start + values.len()));
        self.stream
            .memcpy_dtoh(&device, values.as_flattened_mut())?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn dimension(&self) -> usize {
        1 << (self.memory_qubits + self.token_qubits)
    }

    fn qubit_mask(&self, qubit: u32) -> Result<u64, Box<dyn Error>> {
        let qubits = self.memory_qubits + self.token_qubits;
        if qubit >= qubits {
            return Err(format!("qubit {qubit} is outside a state of {qubits} qubits").into());
        }
        Ok(1 << qubit)
    }

    fn pair_masks(&self, first: u32, second: u32) -> Result<(u64, u64), Box<dyn Error>> {
        if first == second {
            return Err(
                format!("a two-qubit gate needs two different qubits, not {first} twice").into(),
            );
        }
        Ok((self.qubit_mask(first)?, self.qubit_mask(second)?))
    }

    fn branch_weights(&mut self, mask: u64) -> Result<[f64; 2], Box<dyn Error>> {
        let dimension = self.dimension();
        let blocks = dimension
            .div_ceil(REDUCE_THREADS as usize)
            .min(REDUCE_BLOCKS);
        unsafe {
            self.launch(&self.kernels.branch_weights)
                .buffer(&self.amplitudes)
                .long(dimension as u64)
                .long(mask)
                .buffer(&self.block_weights)
                .run((blocks as u32, 1, 1), REDUCE_THREADS)?;
            self.launch(&self.kernels.finish_weights)
                .buffer(&self.block_weights)
                .int(blocks as i32)
                .run((1, 1, 1), REDUCE_THREADS)?;
        }
        let mut weights = [0.0f64; 2];
        self.stream
            .memcpy_dtoh(&self.block_weights.slice(..2), &mut weights)?;
        self.stream.synchronize()?;
        Ok(weights)
    }

    fn scale_branch(&mut self, mask: u64, kept: u64, weight: f64) -> Result<(), Box<dyn Error>> {
        if !(weight > 0.0 && weight.is_finite()) {
            return Err(format!("cannot normalize a branch of weight {weight:e}").into());
        }
        let dimension = self.dimension() as u64;
        unsafe {
            self.launch(&self.kernels.scale_branch)
                .buffer(&self.amplitudes)
                .long(dimension)
                .long(mask)
                .long(kept)
                .double(1.0 / weight.sqrt())
                .run(write_grid(dimension), WRITE_THREADS)?;
        }
        Ok(())
    }

    fn launch<'a>(&'a self, function: &'a CudaFunction) -> Launch<'a> {
        Launch::new(&self.stream, function)
    }
}

fn finite_angle(theta: f32) -> Result<f32, Box<dyn Error>> {
    if !theta.is_finite() {
        return Err(format!("angle {theta} is not finite").into());
    }
    Ok(theta)
}

pub(super) fn write_grid(elements: u64) -> (u32, u32, u32) {
    (elements.div_ceil(WRITE_THREADS as u64) as u32, 1, 1)
}
