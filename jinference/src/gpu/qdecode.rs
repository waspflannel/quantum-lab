use std::error::Error;

use super::qcircuit::Circuit;
use super::qstate::QuantumState;
use crate::model::SplitMix64;

pub struct BornSampler {
    rng: SplitMix64,
}

impl BornSampler {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
        }
    }

    fn draw_bit(&mut self, [zero, one]: [f64; 2]) -> bool {
        let uniform = self.rng.next_f64();
        one > 0.0 && (zero == 0.0 || uniform < one / (zero + one))
    }
}

#[derive(serde::Serialize)]
pub struct TokenScore {
    pub id: u32,
    pub probability: f64,
    pub log_probability: f64,
}

#[derive(serde::Serialize)]
pub struct DecodeOutput {
    pub prompt: Vec<TokenScore>,
    pub generated: Vec<TokenScore>,
    pub prompt_log_probability: f64,
    pub generated_log_probability: f64,
}

pub enum DecodeOutcome {
    Complete(DecodeOutput),
    ImpossiblePrompt {
        accepted: DecodeOutput,
        index: usize,
        id: u32,
    },
}

pub fn decode(
    circuit: &Circuit,
    state: &mut QuantumState,
    prompt: &[u32],
    generate: usize,
    sampler: &mut BornSampler,
) -> Result<DecodeOutcome, Box<dyn Error>> {
    circuit.check_widths(state)?;
    check_prompt(state, prompt)?;
    let mut accepted = Vec::with_capacity(prompt.len());
    let mut checkpoint = Vec::new();
    for (index, &id) in prompt.iter().enumerate() {
        match force_token(circuit, state, id, &mut checkpoint)? {
            Some(score) => accepted.push(score),
            None => {
                state.load_memory_slab(&checkpoint)?;
                let accepted = DecodeOutput::new(accepted, Vec::new());
                return Ok(DecodeOutcome::ImpossiblePrompt {
                    accepted,
                    index,
                    id,
                });
            }
        }
    }
    let mut generated = Vec::with_capacity(generate);
    for _ in 0..generate {
        circuit.apply(state)?;
        let score = measure_token(state, |_, weights| sampler.draw_bit(weights))?;
        generated.push(score.ok_or("the state has no weight left to sample")?);
    }
    Ok(DecodeOutcome::Complete(DecodeOutput::new(
        accepted, generated,
    )))
}

impl DecodeOutput {
    fn new(prompt: Vec<TokenScore>, generated: Vec<TokenScore>) -> Self {
        Self {
            prompt_log_probability: prompt.iter().map(|score| score.log_probability).sum(),
            generated_log_probability: generated.iter().map(|score| score.log_probability).sum(),
            prompt,
            generated,
        }
    }
}

impl TokenScore {
    fn new(id: u32, log_probability: f64) -> Self {
        Self {
            id,
            probability: log_probability.exp(),
            log_probability,
        }
    }
}

fn check_prompt(state: &QuantumState, prompt: &[u32]) -> Result<(), Box<dyn Error>> {
    let (_, token_qubits) = state.register_widths();
    match prompt.iter().position(|&id| id >> token_qubits != 0) {
        Some(index) => Err(format!(
            "prompt token {index} is {}, outside {token_qubits} token qubits",
            prompt[index]
        )
        .into()),
        None => Ok(()),
    }
}

fn force_token(
    circuit: &Circuit,
    state: &mut QuantumState,
    id: u32,
    checkpoint: &mut Vec<[f32; 2]>,
) -> Result<Option<TokenScore>, Box<dyn Error>> {
    let (_, token_qubits) = state.register_widths();
    if token_qubits > 0 {
        state.save_memory_slab(checkpoint)?;
    }
    circuit.apply(state)?;
    measure_token(state, |bit, _| id >> bit & 1 == 1)
}

fn measure_token(
    state: &mut QuantumState,
    mut choose: impl FnMut(u32, [f64; 2]) -> bool,
) -> Result<Option<TokenScore>, Box<dyn Error>> {
    let (memory_qubits, token_qubits) = state.register_widths();
    if token_qubits == 0 {
        state.renormalize()?;
        return Ok(Some(TokenScore::new(0, 0.0)));
    }
    let mut id = 0;
    let mut log_probability = 0.0;
    for bit in 0..token_qubits {
        let qubit = memory_qubits + bit;
        let weights = state.qubit_weights(qubit)?;
        let value = choose(bit, weights);
        let selected = weights[usize::from(value)];
        if selected == 0.0 {
            return Ok(None);
        }
        state.keep_branch(qubit, value, selected)?;
        log_probability += (selected / (weights[0] + weights[1])).ln();
        id |= u32::from(value) << bit;
    }
    state.reset_measured_token(id)?;
    Ok(Some(TokenScore::new(id, log_probability)))
}
