use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

#[derive(Clone, Copy, Deserialize)]
enum Dtype {
    BF16,
}

#[derive(Deserialize)]
pub struct Tensor {
    dtype: Dtype,
    pub shape: Vec<usize>,
    data_offsets: (usize, usize),
}

#[derive(Deserialize)]
struct Header {
    #[serde(rename = "__metadata__")]
    _metadata: Option<HashMap<String, String>>,
    #[serde(flatten)]
    tensors: HashMap<String, Tensor>,
}

pub struct Safetensors {
    tensors: HashMap<String, Tensor>,
    map: Mmap,
    data_start: usize,
}

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self, Box<dyn Error>> {
        let file = File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        let header_len = u64::from_le_bytes(map[..8].try_into()?) as usize;
        let header: Header = serde_json::from_slice(&map[8..8 + header_len])?;
        Ok(Self {
            tensors: header.tensors,
            map,
            data_start: 8 + header_len,
        })
    }

    pub fn take(&mut self, name: &str) -> Result<Tensor, String> {
        self.tensors
            .remove(name)
            .ok_or_else(|| format!("{name} is not in the checkpoint"))
    }

    pub fn floats(&self, tensor: &Tensor) -> Vec<f32> {
        let (start, end) = tensor.data_offsets;
        let bytes = &self.map[self.data_start + start..self.data_start + end];
        let (halves, _) = bytes.as_chunks::<2>();
        halves
            .iter()
            .map(|&bits| match tensor.dtype {
                Dtype::BF16 => f32::from_bits((u16::from_le_bytes(bits) as u32) << 16),
            })
            .collect()
    }
}
