use std::arch::x86_64::*;

#[cfg(not(all(
    target_feature = "avx2",
    target_feature = "fma",
    target_feature = "f16c"
)))]
compile_error!("build with .cargo/config.toml's AVX2, FMA and F16C target features (a RUSTFLAGS override drops them)");

use crate::weightloader::gguf::{GgmlType, SUPER_BLOCK};

#[inline(always)]
pub fn for_each_eight(ty: GgmlType, row: &[u8], mut use_eight: impl FnMut(usize, __m256)) {
    let block_len = ty.byte_len(SUPER_BLOCK);
    for (index, block) in row.chunks_exact(block_len).enumerate() {
        let first = index * SUPER_BLOCK;
        match ty {
            GgmlType::Q4K => q4k_block(block, first, &mut use_eight),
            GgmlType::Q6K => q6k_block(block, first, &mut use_eight),
            GgmlType::F32 | GgmlType::Q8 => {
                unreachable!(
                    "Qwen3 Q4_K_M matrices are Q4_K or Q6_K; only DSpark's Markov head is Q8_0"
                )
            }
        }
    }
}

#[inline(always)]
fn q4k_block(block: &[u8], first: usize, use_eight: &mut impl FnMut(usize, __m256)) {
    let d = half_to_f32(block[0], block[1]);
    let dmin = half_to_f32(block[2], block[3]);
    let scales = &block[4..16];
    let (codes, _) = block[16..].as_chunks::<32>();
    unsafe {
        let nibble = _mm256_set1_epi8(0x0F);
        for (chunk, bytes) in codes.iter().enumerate() {
            let bytes = load_bytes(bytes);
            let low = _mm256_and_si256(bytes, nibble);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), nibble);
            for (half, nibbles) in [low, high].into_iter().enumerate() {
                let group = chunk * 2 + half;
                let (scale, min) = q4k_scale_min(group, scales);
                let step = _mm256_set1_ps(d * f32::from(scale));
                let offset = _mm256_set1_ps(dmin * f32::from(min));
                for (part, ints) in widen_bytes(nibbles).into_iter().enumerate() {
                    let weights = _mm256_fmsub_ps(_mm256_cvtepi32_ps(ints), step, offset);
                    use_eight(first + group * 32 + part * 8, weights);
                }
            }
        }
    }
}

#[inline(always)]
fn q4k_scale_min(group: usize, packed: &[u8]) -> (u8, u8) {
    if group < 4 {
        (packed[group] & 63, packed[group + 4] & 63)
    } else {
        let scale = (packed[group + 4] & 0xF) | ((packed[group - 4] >> 6) << 4);
        let min = (packed[group + 4] >> 4) | ((packed[group] >> 6) << 4);
        (scale, min)
    }
}

#[inline(always)]
fn q6k_block(block: &[u8], first: usize, use_eight: &mut impl FnMut(usize, __m256)) {
    let d = half_to_f32(block[208], block[209]);
    let (low_bytes, _) = block[..128].as_chunks::<32>();
    let (high_bytes, _) = block[128..192].as_chunks::<32>();
    let scales = &block[192..208];
    unsafe {
        let nibble = _mm256_set1_epi8(0x0F);
        let two_bits = _mm256_set1_epi8(3);
        let bias = _mm256_set1_epi8(32);
        for half in 0..2 {
            let low = [
                load_bytes(&low_bytes[half * 2]),
                load_bytes(&low_bytes[half * 2 + 1]),
            ];
            let high = load_bytes(&high_bytes[half]);
            for quarter in 0..4 {
                let nibbles =
                    _mm256_and_si256(shift_right(low[quarter % 2], quarter / 2 * 4), nibble);
                let top = _mm256_and_si256(shift_right(high, quarter * 2), two_bits);
                let codes = _mm256_or_si256(nibbles, _mm256_slli_epi16::<4>(top));
                let centered = _mm256_sub_epi8(codes, bias);
                for (part, ints) in widen_bytes(centered).into_iter().enumerate() {
                    let scale = scales[half * 8 + quarter * 2 + part / 2] as i8;
                    let step = _mm256_set1_ps(d * f32::from(scale));
                    let weights = _mm256_mul_ps(_mm256_cvtepi32_ps(ints), step);
                    use_eight(first + half * 128 + quarter * 32 + part * 8, weights);
                }
            }
        }
    }
}

#[inline(always)]
fn shift_right(bytes: __m256i, bits: usize) -> __m256i {
    unsafe { _mm256_srl_epi16(bytes, _mm_cvtsi32_si128(bits as i32)) }
}

#[inline(always)]
fn widen_bytes(bytes: __m256i) -> [__m256i; 4] {
    unsafe {
        let low = _mm256_castsi256_si128(bytes);
        let high = _mm256_extracti128_si256::<1>(bytes);
        [
            _mm256_cvtepi8_epi32(low),
            _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(low)),
            _mm256_cvtepi8_epi32(high),
            _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(high)),
        ]
    }
}

#[inline(always)]
fn half_to_f32(low: u8, high: u8) -> f32 {
    let bits = u16::from_le_bytes([low, high]);
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits)))) }
}

#[inline(always)]
fn load_bytes(bytes: &[u8; 32]) -> __m256i {
    unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
}

#[inline(always)]
pub fn load_eight(values: &[f32]) -> __m256 {
    let eight = &values[..8];
    unsafe { _mm256_loadu_ps(eight.as_ptr()) }
}

#[inline(always)]
pub fn store_eight(out: &mut [f32], values: __m256) {
    let eight = &mut out[..8];
    unsafe { _mm256_storeu_ps(eight.as_mut_ptr(), values) }
}

#[inline(always)]
pub fn zero() -> __m256 {
    unsafe { _mm256_setzero_ps() }
}

#[inline(always)]
pub fn multiply_add(a: __m256, b: __m256, sum: __m256) -> __m256 {
    unsafe { _mm256_fmadd_ps(a, b, sum) }
}

#[inline(always)]
pub fn horizontal_sum(values: __m256) -> f32 {
    unsafe {
        let halves = _mm_add_ps(
            _mm256_castps256_ps128(values),
            _mm256_extractf128_ps::<1>(values),
        );
        let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
        _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehdup_ps(pairs)))
    }
}

#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = zero();
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        sum = multiply_add(load_eight(a), load_eight(b), sum);
    }
    horizontal_sum(sum)
}
