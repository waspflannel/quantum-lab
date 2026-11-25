mod simd;

use std::arch::x86_64::__m256;

use rayon::prelude::*;

use crate::model::kv::{KvCache, PAGE_TOKENS, ROPE_THETA};
use crate::weightloader::gguf::GgmlType;
use simd::{dot, for_each_eight, horizontal_sum, load_eight, multiply_add, store_eight, zero};

const HEAD_DIM: usize = 128;
const ROWS_PER_TASK: usize = 16;
const TOKENS_PER_PASS: usize = 8;

pub fn embed(ty: GgmlType, cols: usize, table: &[u8], ids: &[u32], out: &mut [f32]) {
    let row_len = ty.byte_len(cols);
    for (&id, out) in ids.iter().zip(out.chunks_exact_mut(cols)) {
        let row = &table[id as usize * row_len..][..row_len];
        for_each_eight(ty, row, |column, weights| {
            store_eight(&mut out[column..], weights)
        });
    }
}

pub fn matvec(
    ty: GgmlType,
    cols: usize,
    weights: &[u8],
    x: &[f32],
    tokens: usize,
    y: &mut [f32],
    accumulate: bool,
) {
    let row_len = ty.byte_len(cols);
    let x = &round_through_q8(x);
    let bands: Vec<Vec<f32>> = weights
        .par_chunks(row_len * ROWS_PER_TASK)
        .map(|band| band_sums(ty, row_len, band, x, cols, tokens))
        .collect();
    write_bands(&bands, tokens, y, accumulate);
}

fn round_through_q8(x: &[f32]) -> Vec<f32> {
    let mut rounded = Vec::with_capacity(x.len());
    for group in x.as_chunks::<32>().0 {
        let scale = group.iter().fold(0.0f32, |largest, v| largest.max(v.abs())) / 127.0;
        for &value in group {
            rounded.push(if scale == 0.0 {
                0.0
            } else {
                (value / scale).round_ties_even() * scale
            });
        }
    }
    rounded
}

fn band_sums(
    ty: GgmlType,
    row_len: usize,
    band: &[u8],
    x: &[f32],
    cols: usize,
    tokens: usize,
) -> Vec<f32> {
    let band_rows = band.len() / row_len;
    let mut sums = vec![0.0; tokens * band_rows];
    for (r, row) in band.chunks_exact(row_len).enumerate() {
        for first in (0..tokens).step_by(TOKENS_PER_PASS) {
            let count = TOKENS_PER_PASS.min(tokens - first);
            let inputs = &x[first * cols..(first + count) * cols];
            let mut partial: [__m256; TOKENS_PER_PASS] = [zero(); TOKENS_PER_PASS];
            for_each_eight(ty, row, |column, weights| {
                for (t, sum) in partial[..count].iter_mut().enumerate() {
                    *sum = multiply_add(weights, load_eight(&inputs[t * cols + column..]), *sum);
                }
            });
            for (t, &sum) in partial[..count].iter().enumerate() {
                sums[(first + t) * band_rows + r] = horizontal_sum(sum);
            }
        }
    }
    sums
}

fn write_bands(bands: &[Vec<f32>], tokens: usize, y: &mut [f32], accumulate: bool) {
    let rows = y.len() / tokens;
    for (band, sums) in bands.iter().enumerate() {
        let band_rows = sums.len() / tokens;
        for (t, token_sums) in sums.chunks_exact(band_rows).enumerate() {
            let out = &mut y[t * rows + band * ROWS_PER_TASK..][..band_rows];
            if accumulate {
                for (out, &sum) in out.iter_mut().zip(token_sums) {
                    *out += sum;
                }
            } else {
                out.copy_from_slice(token_sums);
            }
        }
    }
}

pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let width = weight.len();
    for (row, out) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let inverse_rms = inverse_rms(row, eps);
        for ((out, &value), &scale) in out.iter_mut().zip(row).zip(weight) {
            *out = value * inverse_rms * scale;
        }
    }
}

fn inverse_rms(row: &[f32], eps: f32) -> f32 {
    let squares: f32 = row.iter().map(|value| value * value).sum();
    (squares / row.len() as f32 + eps).sqrt().recip()
}

pub fn norm_rope_heads(
    rows: &mut [f32],
    width: usize,
    norm: &[f32],
    eps: f32,
    theta: f32,
    start_pos: usize,
) {
    rows.par_chunks_mut(width).enumerate().for_each(|(t, row)| {
        let angles = rope_angles(start_pos + t, theta);
        for head in row.as_chunks_mut::<HEAD_DIM>().0 {
            norm_rope_head(head, norm, eps, &angles);
        }
    });
}

fn rope_angles(pos: usize, theta: f32) -> [(f32, f32); HEAD_DIM / 2] {
    std::array::from_fn(|i| (pos as f32 * theta.powf(-2.0 * i as f32 / HEAD_DIM as f32)).sin_cos())
}

fn norm_rope_head(head: &mut [f32], norm: &[f32], eps: f32, angles: &[(f32, f32)]) {
    let inverse_rms = inverse_rms(head, eps);
    let (first_half, second_half) = head.split_at_mut(HEAD_DIM / 2);
    for (i, (first, second)) in first_half.iter_mut().zip(second_half).enumerate() {
        let a = *first * inverse_rms * norm[i];
        let b = *second * inverse_rms * norm[i + HEAD_DIM / 2];
        let (sin, cos) = angles[i];
        *first = a * cos - b * sin;
        *second = a * sin + b * cos;
    }
}

pub(crate) fn attention(
    q: &[f32],
    cache: &KvCache<Vec<u8>>,
    q_heads: usize,
    kv_heads: usize,
    start_pos: usize,
    out: &mut [f32],
) {
    let group = q_heads / kv_heads;
    out.par_chunks_exact_mut(HEAD_DIM)
        .zip(q.par_chunks_exact(HEAD_DIM))
        .enumerate()
        .for_each(|(index, (out, query))| {
            let pos = start_pos + index / q_heads;
            let positions = visible_positions(cache, pos);
            let mut query =
                <[f32; HEAD_DIM]>::try_from(query).expect("query heads are HEAD_DIM wide");
            rotate_cached_head(&mut query, positions.len() as isize - 1 - pos as isize);
            let kv_offset = index % q_heads / group * HEAD_DIM;
            let mut scores = score_keys(cache, &positions, kv_offset, &query);
            let total = softmax_weights(&mut scores);
            mix_values(cache, &positions, kv_offset, &scores, total, out);
        });
}

fn visible_positions(cache: &KvCache<Vec<u8>>, pos: usize) -> Vec<usize> {
    let recent_start = cache.options.recent_start(pos);
    let sink_tokens = recent_start.min(PAGE_TOKENS);
    (0..sink_tokens).chain(recent_start..=pos).collect()
}

fn score_keys(
    cache: &KvCache<Vec<u8>>,
    positions: &[usize],
    kv_offset: usize,
    query: &[f32; HEAD_DIM],
) -> Vec<f32> {
    let scale = (HEAD_DIM as f32).sqrt().recip();
    let mut scores = Vec::with_capacity(positions.len());
    let mut key = [0.0; HEAD_DIM];
    for (compact, &pos) in positions.iter().enumerate() {
        cache.read_head(pos, kv_offset, true, &mut key);
        rotate_cached_head(&mut key, compact as isize - pos as isize);
        scores.push(dot(query, &key) * scale);
    }
    scores
}

fn mix_values(
    cache: &KvCache<Vec<u8>>,
    positions: &[usize],
    kv_offset: usize,
    weights: &[f32],
    total: f32,
    out: &mut [f32],
) {
    let mut values = [0.0; HEAD_DIM];
    out.fill(0.0);
    for (&pos, &weight) in positions.iter().zip(weights) {
        cache.read_head(pos, kv_offset, false, &mut values);
        for (out, &value) in out.iter_mut().zip(&values) {
            *out += weight * value;
        }
    }
    for out in out.iter_mut() {
        *out /= total;
    }
}

fn rotate_cached_head(head: &mut [f32; HEAD_DIM], delta: isize) {
    if delta == 0 {
        return;
    }
    let angles = rope_angles(delta.unsigned_abs(), ROPE_THETA);
    for (i, &(sin, cos)) in angles.iter().enumerate() {
        let sin = if delta < 0 { -sin } else { sin };
        let first = head[i];
        let second = head[i + HEAD_DIM / 2];
        head[i] = first * cos - second * sin;
        head[i + HEAD_DIM / 2] = first * sin + second * cos;
    }
}

fn softmax_weights(scores: &mut [f32]) -> f32 {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        total += *score;
    }
    total
}

pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    gate.par_iter_mut().zip(up).for_each(|(gate, &up)| {
        *gate = *gate / (1.0 + (-*gate).exp()) * up;
    });
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (id, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = id;
        }
    }
    best as u32
}
