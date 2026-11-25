use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaView, DriverError};

use super::{takes_decode_route, Gpu, HEAD_DIM};
use crate::model::kv::{GpuCache, MemoryOptions, PAGE_TOKENS};
use crate::model::MAX_VERIFY;
use crate::weightloader::qwen3::Config;

pub(super) const ATTENTION_WARPS: usize = 8;
const ONE_TOKEN_WARPS: usize = 2;

pub(super) struct Kernels {
    attention: CudaFunction,
    merge_attention: CudaFunction,
    attention_window: CudaFunction,
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            attention: module.load_function("attention")?,
            merge_attention: module.load_function("merge_attention")?,
            attention_window: module.load_function("attention_window")?,
        })
    }
}

pub struct Rows<'a> {
    pub cache: &'a GpuCache,
    pub position: CudaView<'a, i32>,
    pub tokens: usize,
    pub lane_tables: Option<CudaView<'a, u64>>,
    pub whole_pass: bool,
    pub exact: bool,
}

fn split(memory: MemoryOptions) -> (usize, usize) {
    let context = memory.page_limit() * PAGE_TOKENS;
    let keys = context.div_ceil(32).next_multiple_of(32).max(64);
    (keys, context.div_ceil(keys))
}

pub fn parts_len(config: &Config, max_tokens: usize, memory: MemoryOptions) -> usize {
    let (_, splits) = split(memory);
    config.num_attention_heads * max_tokens.min(MAX_VERIFY) * splits * (config.head_dim + 2)
}

pub fn attention(
    gpu: &Gpu,
    config: &Config,
    rows: &Rows,
    q: &CudaSlice<f32>,
) -> Result<(), DriverError> {
    let q_heads = config.num_attention_heads as i32;
    let kv_heads = config.num_key_value_heads as i32;
    let tokens = rows.tokens;
    let cache = rows.cache;
    let (q8, q8_scales) = (&gpu.quantized, &gpu.quantized_scales);
    if cache.options.recent_pages != 0 {
        unsafe {
            gpu.launch(&gpu.attention.attention_window)
                .buffer(q)
                .buffer(&cache.table[0])
                .buffer(&cache.table[1])
                .int(cache.options.key as i32)
                .int(cache.options.value as i32)
                .int(cache.options.recent_pages as i32)
                .int(q_heads)
                .int(kv_heads)
                .buffer(&rows.position)
                .buffer(q8)
                .buffer(q8_scales)
                .optional(rows.lane_tables.as_ref())
                .run((q_heads as u32, tokens as u32, 1), HEAD_DIM)?;
        }
        return Ok(());
    }
    let (split_keys, max_splits) = split(cache.options);
    let group = config.num_attention_heads / config.num_key_value_heads;
    let lanes = rows.lane_tables.is_some();
    let packed = lanes || takes_decode_route(tokens, rows.exact);
    let (split_keys, splits, tile_blocks, warps) = if lanes {
        (
            split_keys as i32,
            max_splits.div_ceil(tokens),
            tokens,
            ONE_TOKEN_WARPS,
        )
    } else if packed {
        let warps = if tokens == 1 {
            ONE_TOKEN_WARPS
        } else {
            ATTENTION_WARPS
        };
        (
            split_keys as i32,
            max_splits,
            tokens.div_ceil(ATTENTION_WARPS),
            warps,
        )
    } else {
        (
            0,
            1,
            (group * tokens).div_ceil(16).div_ceil(ATTENTION_WARPS),
            ATTENTION_WARPS,
        )
    };
    unsafe {
        gpu.launch(&gpu.attention.attention)
            .buffer(q)
            .buffer(&cache.table[0])
            .buffer(&cache.table[1])
            .int(cache.options.key as i32)
            .int(cache.options.value as i32)
            .int(q_heads)
            .int(kv_heads)
            .buffer(&rows.position)
            .int(tokens as i32)
            .int(split_keys)
            .int(max_splits as i32)
            .buffer(&gpu.attention_parts)
            .buffer(q8)
            .buffer(q8_scales)
            .int(i32::from(rows.whole_pass))
            .optional(rows.lane_tables.as_ref())
            .run(
                (kv_heads as u32, splits as u32, tile_blocks as u32),
                32 * warps as u32,
            )?;
        if packed {
            gpu.launch(&gpu.attention.merge_attention)
                .buffer(&gpu.attention_parts)
                .buffer(&rows.position)
                .int(q_heads)
                .int(split_keys)
                .int(max_splits as i32)
                .buffer(q8)
                .buffer(q8_scales)
                .int(i32::from(rows.whole_pass))
                .int(i32::from(lanes))
                .run((q_heads as u32, tokens as u32, 1), HEAD_DIM)?;
        }
    }
    Ok(())
}
