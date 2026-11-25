use std::arch::x86_64::*;
use std::str::FromStr;

#[derive(Clone, Copy)]
#[repr(i32)]
pub enum CacheType {
    F32 = 0,
    F16 = 1,
    Q8 = 2,
}

impl FromStr for CacheType {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "q8_0" => Ok(Self::Q8),
            _ => Err("KV type must be f32, f16 or q8_0"),
        }
    }
}

impl CacheType {
    pub(crate) fn byte_len(self, elements: usize) -> usize {
        match self {
            Self::F32 => elements * 4,
            Self::F16 => elements * 2,
            Self::Q8 => elements / 32 * 34,
        }
    }

    pub(super) fn write(self, values: &[f32], bytes: &mut [u8]) {
        match self {
            Self::F32 => {
                for (&value, out) in values.iter().zip(bytes.as_chunks_mut::<4>().0) {
                    out.copy_from_slice(&value.to_le_bytes());
                }
            }
            Self::F16 => {
                for (&value, out) in values.iter().zip(bytes.as_chunks_mut::<2>().0) {
                    out.copy_from_slice(&to_half(value).to_le_bytes());
                }
            }
            Self::Q8 => {
                for (values, out) in values
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(bytes.as_chunks_mut::<34>().0)
                {
                    let max = values
                        .iter()
                        .fold(0.0_f32, |max, value| max.max(value.abs()));
                    let scale = max / 127.0;
                    out[..2].copy_from_slice(&to_half(scale).to_le_bytes());
                    let inverse = if scale == 0.0 { 0.0 } else { scale.recip() };
                    for (&value, out) in values.iter().zip(&mut out[2..]) {
                        *out = (value * inverse).round() as i8 as u8;
                    }
                }
            }
        }
    }

    pub(super) fn read_head(self, bytes: &[u8], out: &mut [f32; 128]) {
        for (i, value) in out.iter_mut().enumerate() {
            *value = self.read(bytes, i);
        }
    }

    fn read(self, bytes: &[u8], i: usize) -> f32 {
        match self {
            Self::F32 => f32::from_le_bytes(bytes[i * 4..][..4].try_into().expect("four bytes")),
            Self::F16 => from_half(&bytes[i * 2..]),
            Self::Q8 => {
                let block = &bytes[i / 32 * 34..];
                from_half(block) * (block[2 + i % 32] as i8 as f32)
            }
        }
    }
}

pub(crate) fn to_half(value: f32) -> u16 {
    unsafe { _mm_cvtsi128_si32(_mm_cvtps_ph::<0>(_mm_set_ss(value))) as u16 }
}
pub(crate) fn from_half(bytes: &[u8]) -> f32 {
    unsafe {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
            u16::from_le_bytes([bytes[0], bytes[1]]),
        ))))
    }
}
