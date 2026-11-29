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

#[derive(Clone, Copy, Deserialize)]
enum Layout {
    #[serde(rename = "brickwall_xyz_rzz")]
    BrickwallXyzRzz,
    #[serde(rename = "bipartite_xyz_rzz_ry")]
    BipartiteXyzRzzRy,
}

pub struct Circuit {
    layout: Layout,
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
            let (rotations, tail) = self.layer_angles(layer);
            for (qubit, &[x, y, z]) in (0..).zip(rotations) {
                state.rx(qubit, x)?;
                state.ry(qubit, y)?;
                state.rz(qubit, z)?;
            }
            for (first, &theta) in self.pair_starts(layer).zip(tail) {
                state.rzz(first, first + 1, theta)?;
            }
            if let Layout::BipartiteXyzRzzRy = self.layout {
                let (cross, readout) = self.mixer_angles(layer, tail);
                for (index, &theta) in cross.iter().enumerate() {
                    let (m, q) = self.cross_pair(index);
                    state.rzz(m, q, theta)?;
                }
                for (q, &theta) in (self.memory_qubits..).zip(readout) {
                    state.ry(q, theta)?;
                }
            }
        }
        Ok(())
    }

    pub fn apply_inverse(&self, state: &mut QuantumState) -> Result<(), Box<dyn Error>> {
        self.check_widths(state)?;
        for layer in (0..self.layers()).rev() {
            let (rotations, tail) = self.layer_angles(layer);
            if let Layout::BipartiteXyzRzzRy = self.layout {
                let (cross, readout) = self.mixer_angles(layer, tail);
                for (q, &theta) in (self.memory_qubits..self.qubits()).zip(readout).rev() {
                    state.ry(q, -theta)?;
                }
                for (index, &theta) in cross.iter().enumerate().rev() {
                    let (m, q) = self.cross_pair(index);
                    state.rzz(m, q, -theta)?;
                }
            }
            for (first, &theta) in self.pair_starts(layer).zip(tail).rev() {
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
            layout,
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
        let angles = read_angles(payload, layout.count(memory_qubits, token_qubits, depth))?;
        Ok(Self {
            layout,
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
        let offset = |depth| {
            self.layout
                .count(self.memory_qubits, self.token_qubits, depth) as usize
        };
        let start = offset(layer);
        let end = offset(layer + 1);
        let (rotations, pairs) = self.angles[start..end].split_at(3 * self.qubits() as usize);
        (rotations.as_chunks().0, pairs)
    }

    fn mixer_angles<'a>(&self, layer: u32, tail: &'a [f32]) -> (&'a [f32], &'a [f32]) {
        tail[self.pair_starts(layer).len()..]
            .split_at((self.memory_qubits * self.token_qubits) as usize)
    }

    fn cross_pair(&self, index: usize) -> (u32, u32) {
        let index = index as u32;
        (
            index / self.token_qubits,
            self.memory_qubits + index % self.token_qubits,
        )
    }

    fn pair_starts(&self, layer: u32) -> StepBy<Range<u32>> {
        let base = match self.layout {
            Layout::BrickwallXyzRzz => 0,
            Layout::BipartiteXyzRzzRy => self.memory_qubits,
        };
        (base + layer % 2..self.qubits().saturating_sub(1)).step_by(2)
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

impl Layout {
    fn count(self, memory: u32, tokens: u32, depth: u32) -> u64 {
        let (m, v, layers) = (u64::from(memory), u64::from(tokens), u64::from(depth));
        let (width, extra) = match self {
            Self::BrickwallXyzRzz => (m + v, 0),
            Self::BipartiteXyzRzzRy => (v, m * v + v),
        };
        (3 * (m + v) + extra) * layers
            + layers.div_ceil(2) * (width / 2)
            + (layers / 2) * (width.saturating_sub(1) / 2)
    }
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
