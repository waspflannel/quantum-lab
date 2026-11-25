use std::sync::Arc;

use cudarc::driver::{CudaStream, DriverError};
use rayon::prelude::*;

use super::kv::{from_half, to_half};
use crate::gpu::{upload_matrix, GpuMatrix};
use crate::weightloader::gguf::GgmlType;
use crate::weightloader::safetensors::{Safetensors, Tensor};

pub(super) fn upload_quantized(
    stream: &Arc<CudaStream>,
    file: &Safetensors,
    tensors: &[&Tensor],
    ty: GgmlType,
) -> Result<GpuMatrix, DriverError> {
    let cols = tensors[0].shape[1];
    let mut values = Vec::new();
    for tensor in tensors {
        values.extend(file.floats(tensor));
    }
    let bytes = match ty {
        GgmlType::Q8 => quantize_q8(&values, cols),
        GgmlType::Q4K => quantize_q4k(&values, cols),
        _ => unreachable!("draft heads load as Q8_0 or Q4_K"),
    };
    upload_matrix(stream, ty, cols, &bytes)
}

pub(super) fn quantize_q8(values: &[f32], cols: usize) -> Vec<u8> {
    let row_bytes = GgmlType::Q8.byte_len(cols);
    let mut rows = vec![0u8; values.len() / cols * row_bytes];
    rows.par_chunks_mut(row_bytes)
        .zip(values.par_chunks(cols))
        .for_each(|(row, values)| {
            let (codes, scales) = row.split_at_mut(cols);
            for ((codes, scale), group) in codes
                .chunks_mut(32)
                .zip(scales.chunks_mut(2))
                .zip(values.chunks(32))
            {
                let largest = group
                    .iter()
                    .fold(0.0_f32, |max, value| max.max(value.abs()));
                let step = largest / 127.0;
                let inverse = if step == 0.0 { 0.0 } else { step.recip() };
                for (code, &value) in codes.iter_mut().zip(group) {
                    *code = (value * inverse).round() as i8 as u8;
                }
                scale.copy_from_slice(&to_half(step).to_le_bytes());
            }
        });
    rows
}

pub(super) fn quantize_q4k(values: &[f32], cols: usize) -> Vec<u8> {
    let row_bytes = GgmlType::Q4K.byte_len(cols);
    let mut rows = vec![0u8; values.len() / cols * row_bytes];
    rows.par_chunks_mut(row_bytes)
        .zip(values.par_chunks(cols))
        .for_each(|(row, values)| {
            for (block, values) in row.chunks_mut(144).zip(values.chunks(256)) {
                quantize_q4k_block(values, block);
            }
        });
    rows
}

fn quantize_q4k_block(values: &[f32], block: &mut [u8]) {
    let mut scales = [0.0_f32; 8];
    let mut minimums = [0.0_f32; 8];
    for (index, group) in values.chunks(32).enumerate() {
        let lowest = group.iter().fold(0.0_f32, |low, &value| low.min(value));
        let highest = group.iter().fold(lowest, |high, &value| high.max(value));
        scales[index] = (highest - lowest) / 15.0;
        minimums[index] = -lowest;
    }
    let largest = |values: &[f32; 8]| values.iter().fold(0.0_f32, |max, &value| max.max(value));
    let d_bits = to_half(largest(&scales) / 63.0);
    let dmin_bits = to_half(largest(&minimums) / 63.0);
    let d = from_half(&d_bits.to_le_bytes());
    let dmin = from_half(&dmin_bits.to_le_bytes());
    let level = |value: f32, step: f32| {
        if step == 0.0 {
            0
        } else {
            (value / step).round().clamp(0.0, 63.0) as u8
        }
    };
    let scale_levels = scales.map(|scale| level(scale, d));
    let minimum_levels = minimums.map(|minimum| level(minimum, dmin));
    let (header, codes) = block.split_at_mut(16);
    header[..2].copy_from_slice(&d_bits.to_le_bytes());
    header[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    let packed = &mut header[4..];
    for index in 0..8 {
        let (scale, minimum) = (scale_levels[index], minimum_levels[index]);
        if index < 4 {
            packed[index] = scale;
            packed[index + 4] = minimum;
        } else {
            packed[index + 4] = (scale & 0xF) | ((minimum & 0xF) << 4);
            packed[index - 4] |= (scale >> 4) << 6;
            packed[index] |= (minimum >> 4) << 6;
        }
    }
    for (index, group) in values.chunks(32).enumerate() {
        let step = d * f32::from(scale_levels[index]);
        let offset = dmin * f32::from(minimum_levels[index]);
        let pair = &mut codes[index / 2 * 32..][..32];
        for (byte, &value) in pair.iter_mut().zip(group) {
            let code = if step == 0.0 {
                0
            } else {
                ((value + offset) / step).round().clamp(0.0, 15.0) as u8
            };
            *byte |= if index % 2 == 0 { code } else { code << 4 };
        }
    }
}
