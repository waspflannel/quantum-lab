use std::error::Error;
use std::iter::StepBy;
use std::ops::Range;
use std::path::Path;

use serde::Deserialize;

use super::qstate::{QuantumState, MAX_QUBITS};

const MAGIC: &[u8] = b"QSEQ";
const PREFIX_BYTES: usize = 8;
const VERSION: u32 = 1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    layout: Layout,
    n_m: u32,
    n_v: u32,
    depth: u32,
}

#[derive(Deserialize)]
enum Layout {
    #[serde(rename = "brickwall_xyz_rzz")]
    BrickwallXyzRzz,
}

pub struct Circuit {
    memory_qubits: u32,
    token_qubits: u32,
    depth: u32,
    angles: Vec<f32>,
}

impl Circuit {
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let parsed = std::fs::read(path)
            .map_err(Box::<dyn Error>::from)
            .and_then(|bytes| Self::parse(&bytes));
        parsed.map_err(|error| format!("{}: {error}", path.display()).into())
    }

    pub fn register_widths(&self) -> (u32, u32) {
        (self.memory_qubits, self.token_qubits)
    }

    pub fn apply(&self, state: &mut QuantumState) -> Result<(), Box<dyn Error>> {
        self.check_widths(state)?;
        for layer in 0..self.layers() {
            let (rotations, pairs) = self.layer_angles(layer);
            for (qubit, &[x, y, z]) in (0..).zip(rotations) {
                state.rx(qubit, x)?;
                state.ry(qubit, y)?;
                state.rz(qubit, z)?;
            }
            for (first, &theta) in self.pair_starts(layer).zip(pairs) {
                state.rzz(first, first + 1, theta)?;
            }
        }
        Ok(())
    }

    pub fn apply_inverse(&self, state: &mut QuantumState) -> Result<(), Box<dyn Error>> {
        self.check_widths(state)?;
        for layer in (0..self.layers()).rev() {
            let (rotations, pairs) = self.layer_angles(layer);
            for (first, &theta) in self.pair_starts(layer).zip(pairs).rev() {
                state.rzz(first, first + 1, -theta)?;
            }
            for (qubit, &[x, y, z]) in (0..self.qubits()).zip(rotations).rev() {
                state.rz(qubit, -z)?;
                state.ry(qubit, -y)?;
                state.rx(qubit, -x)?;
            }
        }
        Ok(())
    }

    fn parse(bytes: &[u8]) -> Result<Self, Box<dyn Error>> {
        let length = header_length(bytes)?;
        let (header, payload) = bytes[PREFIX_BYTES..].split_at(length);
        let Header {
            version,
            layout: Layout::BrickwallXyzRzz,
            n_m: memory_qubits,
            n_v: token_qubits,
            depth,
        } = serde_json::from_slice(header)?;
        if version != VERSION {
            return Err(format!("version {version} is not supported, only {VERSION}").into());
        }
        let qubits = u64::from(memory_qubits) + u64::from(token_qubits);
        if qubits > u64::from(MAX_QUBITS) {
            return Err(
                format!("{qubits} qubits is more than the {MAX_QUBITS} a state holds").into(),
            );
        }
        let angles = read_angles(payload, angle_count(qubits, u64::from(depth)))?;
        Ok(Self {
            memory_qubits,
            token_qubits,
            depth,
            angles,
        })
    }

    pub(crate) fn check_widths(&self, state: &QuantumState) -> Result<(), Box<dyn Error>> {
        let (memory_qubits, token_qubits) = state.register_widths();
        if (memory_qubits, token_qubits) != (self.memory_qubits, self.token_qubits) {
            return Err(format!(
                "the circuit is for {} memory and {} token qubits, the state has {memory_qubits} and {token_qubits}",
                self.memory_qubits, self.token_qubits
            )
            .into());
        }
        Ok(())
    }

    fn qubits(&self) -> u32 {
        self.memory_qubits + self.token_qubits
    }

    fn layers(&self) -> u32 {
        if self.angles.is_empty() {
            0
        } else {
            self.depth
        }
    }

    fn layer_angles(&self, layer: u32) -> (&[[f32; 3]], &[f32]) {
        let qubits = u64::from(self.qubits());
        let start = angle_count(qubits, u64::from(layer)) as usize;
        let end = angle_count(qubits, u64::from(layer) + 1) as usize;
        let (rotations, pairs) = self.angles[start..end].split_at(3 * self.qubits() as usize);
        (rotations.as_chunks().0, pairs)
    }

    fn pair_starts(&self, layer: u32) -> StepBy<Range<u32>> {
        (layer % 2..self.qubits().saturating_sub(1)).step_by(2)
    }
}

fn header_length(bytes: &[u8]) -> Result<usize, Box<dyn Error>> {
    let rest = bytes
        .strip_prefix(MAGIC)
        .ok_or("the file does not start with QSEQ")?;
    let (length, rest) = rest
        .split_first_chunk::<4>()
        .ok_or("the header length is cut off")?;
    let length = u32::from_le_bytes(*length) as usize;
    if length > rest.len() {
        let present = rest.len();
        return Err(format!("the header is {length} bytes, but only {present} follow").into());
    }
    Ok(length)
}

fn angle_count(qubits: u64, layers: u64) -> u64 {
    let even_pairs = qubits / 2;
    let odd_pairs = qubits.saturating_sub(1) / 2;
    3 * qubits * layers + layers.div_ceil(2) * even_pairs + layers / 2 * odd_pairs
}

fn read_angles(payload: &[u8], count: u64) -> Result<Vec<f32>, Box<dyn Error>> {
    if payload.len() as u64 != 4 * count {
        let actual = payload.len();
        return Err(format!(
            "the layout needs {count} angles ({} bytes), the payload has {actual} bytes",
            4 * count
        )
        .into());
    }
    let (words, _) = payload.as_chunks::<4>();
    let angles: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
    if let Some(index) = angles.iter().position(|angle| !angle.is_finite()) {
        let angle = angles[index];
        return Err(format!("angle {index} is {angle}, not finite").into());
    }
    Ok(angles)
}
