use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::str;

use memmap2::Mmap;

const DEFAULT_ALIGNMENT: usize = 32;
pub(crate) const SUPER_BLOCK: usize = 256;

#[derive(Clone, Copy, PartialEq)]
pub enum GgmlType {
    F32 = 0,
    Q8 = 8,
    Q4K = 12,
    Q6K = 14,
}

impl GgmlType {
    fn from_id(id: u32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::F32),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            _ => Err(format!("unsupported ggml type {id}")),
        }
    }

    pub(crate) fn byte_len(self, elements: usize) -> usize {
        match self {
            Self::F32 => elements * 4,
            Self::Q8 => elements / 32 * 34,
            Self::Q4K => elements / SUPER_BLOCK * 144,
            Self::Q6K => elements / SUPER_BLOCK * 210,
        }
    }
}

pub struct Matrix<D> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: D,
}

pub struct TensorInfo {
    pub ty: GgmlType,
    pub dims: Vec<usize>,
    pub bytes: Range<usize>,
}

pub struct Gguf {
    map: Mmap,
    metadata: HashMap<String, f64>,
    tensors: HashMap<String, TensorInfo>,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self, Box<dyn Error>> {
        let file = File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        let mut reader = Reader { file: &map, pos: 0 };
        reader.take(8);
        let tensor_count = reader.u64();
        let metadata_count = reader.u64();
        let metadata = reader.metadata(metadata_count)?;
        let alignment = metadata
            .get("general.alignment")
            .map_or(DEFAULT_ALIGNMENT, |&value| value as usize);
        let tensors = reader.tensor_table(tensor_count, alignment)?;
        Ok(Self {
            map,
            metadata,
            tensors,
        })
    }

    pub fn number(&self, key: &str) -> Result<f64, String> {
        self.metadata
            .get(key)
            .copied()
            .ok_or_else(|| format!("missing metadata {key}"))
    }

    pub fn take(&mut self, name: &str) -> Result<TensorInfo, String> {
        self.tensors
            .remove(name)
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn bytes(&self, tensor: &TensorInfo) -> &[u8] {
        &self.map[tensor.bytes.clone()]
    }
}

struct Reader<'a> {
    file: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn metadata(&mut self, count: u64) -> Result<HashMap<String, f64>, Box<dyn Error>> {
        let mut metadata = HashMap::new();
        for _ in 0..count {
            let key = self.string()?;
            let value_type = self.u32();
            if let Some(number) = self.value(value_type)? {
                metadata.insert(key.to_string(), number);
            }
        }
        Ok(metadata)
    }

    fn tensor_table(
        &mut self,
        count: u64,
        alignment: usize,
    ) -> Result<HashMap<String, TensorInfo>, Box<dyn Error>> {
        let mut entries = Vec::new();
        for _ in 0..count {
            let name = self.string()?;
            let dim_count = self.u32();
            let dims: Vec<usize> = (0..dim_count).map(|_| self.u64() as usize).collect();
            let ty = GgmlType::from_id(self.u32())?;
            let offset = self.u64() as usize;
            entries.push((name, dims, ty, offset));
        }
        let data_start = self.pos.next_multiple_of(alignment);
        let mut tensors = HashMap::with_capacity(entries.len());
        for (name, dims, ty, offset) in entries {
            let start = data_start + offset;
            let len = ty.byte_len(dims.iter().product());
            let bytes = start..start + len;
            tensors.insert(name.to_string(), TensorInfo { ty, dims, bytes });
        }
        Ok(tensors)
    }

    fn value(&mut self, value_type: u32) -> Result<Option<f64>, Box<dyn Error>> {
        let number = match value_type {
            0 => f64::from(self.take(1)[0]),
            1 => f64::from(self.take(1)[0] as i8),
            2 => f64::from(u16::from_le_bytes(self.array())),
            3 => f64::from(i16::from_le_bytes(self.array())),
            4 => f64::from(self.u32()),
            5 => f64::from(i32::from_le_bytes(self.array())),
            6 => f64::from(f32::from_le_bytes(self.array())),
            10 => self.u64() as f64,
            11 => i64::from_le_bytes(self.array()) as f64,
            12 => f64::from_le_bytes(self.array()),
            7 => {
                self.take(1);
                return Ok(None);
            }
            8 => {
                self.string()?;
                return Ok(None);
            }
            9 => {
                self.skip_array()?;
                return Ok(None);
            }
            _ => return Err(format!("unknown gguf value type {value_type}").into()),
        };
        Ok(Some(number))
    }

    fn skip_array(&mut self) -> Result<(), Box<dyn Error>> {
        let element_type = self.u32();
        let len = self.u64();
        for _ in 0..len {
            self.value(element_type)?;
        }
        Ok(())
    }

    fn string(&mut self) -> Result<&'a str, str::Utf8Error> {
        let len = self.u64() as usize;
        str::from_utf8(self.take(len))
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.array())
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.array())
    }

    fn array<const N: usize>(&mut self) -> [u8; N] {
        self.take(N).try_into().expect("take returns N bytes")
    }

    fn take(&mut self, len: usize) -> &'a [u8] {
        let bytes = &self.file[self.pos..self.pos + len];
        self.pos += len;
        bytes
    }
}
