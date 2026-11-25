use std::error::Error;

use cudarc::driver::CudaContext;

use super::kv::PAGE_TOKENS;
use super::weights::head_tensor;
use super::{quantized_len, MemoryOptions, MAX_VERIFY, PREFILL_CHUNK};
use crate::gpu::{attention, Gpu};
use crate::weightloader::qwen3::{Config, Qwen3};

const VRAM_HEADROOM: usize = 512 << 20;
const MIB: usize = 1 << 20;

#[derive(Clone, Copy, Default)]
pub struct Footprint {
    pub fixed: usize,
    pub per_token: usize,
}

pub fn fit_context(
    qwen3: &Qwen3,
    request: &PlacementRequest,
    max_tokens: usize,
    memory: MemoryOptions,
    extra: Footprint,
    sequences: usize,
) -> Result<usize, Box<dyn Error>> {
    crate::gpu::require_libraries()?;
    let (free_vram, _) = CudaContext::new(0)?.mem_get_info()?;
    let budget = vram_budget(request, free_vram);
    let own = footprint(qwen3, max_tokens, memory);
    let per_token = sequences * own.per_token + extra.per_token;
    let room = budget.saturating_sub(own.fixed + extra.fixed);
    let context = (room / per_token / PAGE_TOKENS * PAGE_TOKENS).min(qwen3.config.context_length);
    eprintln!(
        "context: {context} tokens fit ({} MiB free, {} KiB of KV per token)",
        free_vram / MIB,
        per_token >> 10
    );
    Ok(context)
}

pub(super) fn kv_bytes_per_token(config: &Config, memory: MemoryOptions) -> usize {
    let width = config.num_key_value_heads * config.head_dim;
    config.num_hidden_layers * (memory.key.byte_len(width) + memory.value.byte_len(width))
}

fn kv_cache_bytes(config: &Config, memory: MemoryOptions) -> usize {
    let elements = memory.page_limit() * PAGE_TOKENS * config.num_key_value_heads * config.head_dim;
    memory.key.byte_len(elements) + memory.value.byte_len(elements)
}

fn cpu_activation_bytes(config: &Config, tokens: usize) -> usize {
    let q_width = config.num_attention_heads * config.head_dim;
    let kv_width = config.num_key_value_heads * config.head_dim;
    let per_token = 2 * (config.hidden_size + q_width + kv_width) + config.intermediate_size;
    (tokens * per_token + config.vocab_size) * size_of::<f32>()
}

pub(super) fn gpu_activation_bytes(config: &Config, tokens: usize) -> usize {
    let q_width = config.num_attention_heads * config.head_dim;
    let kv_width = config.num_key_value_heads * config.head_dim;
    let per_token = config.hidden_size + q_width + 2 * kv_width + config.intermediate_size;
    (tokens * per_token + config.vocab_size) * size_of::<f32>()
}

fn footprint(qwen3: &Qwen3, max_tokens: usize, memory: MemoryOptions) -> Footprint {
    let no_cache = MemoryOptions {
        context: 0,
        ..memory
    };
    let (vram, _) = usage(
        qwen3,
        max_tokens.min(PREFILL_CHUNK),
        qwen3.layers.len() + 1,
        no_cache,
    );
    Footprint {
        fixed: vram.total(),
        per_token: kv_bytes_per_token(&qwen3.config, memory),
    }
}

#[derive(Clone, Copy, Default)]
pub struct PlacementRequest {
    pub gpu_layers: Option<usize>,
    pub vram_cap_mib: Option<usize>,
}

pub(super) struct Plan {
    pub first_gpu_layer: usize,
    pub head_on_gpu: bool,
}

#[derive(Default)]
struct Usage {
    weights: usize,
    kv: usize,
    workspace: usize,
}

impl Usage {
    fn total(&self) -> usize {
        self.weights + self.kv + self.workspace
    }
}

pub(super) fn plan(
    qwen3: &Qwen3,
    request: PlacementRequest,
    max_tokens: usize,
    free_vram: usize,
    memory: MemoryOptions,
) -> Plan {
    let units = qwen3.layers.len() + 1;
    let budget = vram_budget(&request, free_vram);
    let gpu_layers = match request.gpu_layers {
        Some(count) => count.min(units),
        None => most_that_fit(qwen3, max_tokens, budget, memory),
    };
    let (vram, ram) = usage(qwen3, max_tokens, gpu_layers, memory);
    if super::verbose() {
        report(qwen3, gpu_layers, &vram, &ram, budget, free_vram);
    }
    warn_if_offloaded(qwen3, gpu_layers);
    Plan {
        first_gpu_layer: units - gpu_layers,
        head_on_gpu: gpu_layers > 0,
    }
}

fn vram_budget(request: &PlacementRequest, free_vram: usize) -> usize {
    let available = free_vram.saturating_sub(VRAM_HEADROOM);
    match request.vram_cap_mib {
        Some(cap) => available.min(cap * MIB),
        None => available,
    }
}

fn most_that_fit(qwen3: &Qwen3, max_tokens: usize, budget: usize, memory: MemoryOptions) -> usize {
    let units = qwen3.layers.len() + 1;
    (0..=units)
        .rev()
        .find(|&count| usage(qwen3, max_tokens, count, memory).0.total() <= budget)
        .unwrap_or(0)
}

fn usage(
    qwen3: &Qwen3,
    max_tokens: usize,
    gpu_layers: usize,
    memory: MemoryOptions,
) -> (Usage, Usage) {
    let config = &qwen3.config;
    let first_gpu_layer = qwen3.layers.len() + 1 - gpu_layers;
    let gpu_workspace = gpu_activation_bytes(config, max_tokens);
    let cpu_workspace = cpu_activation_bytes(config, max_tokens);
    let quantized = quantized_len(config, max_tokens);
    let parts = attention::parts_len(config, max_tokens, memory);
    let gpu_scratch = Gpu::scratch_bytes(quantized, parts)
        + (max_tokens.min(MAX_VERIFY) * config.vocab_size + config.vocab_size.div_ceil(1024) * 3)
            * size_of::<f32>();
    let staging = ((max_tokens + 1) * config.hidden_size) * size_of::<f32>() + size_of::<i32>();
    let mut vram = Usage {
        workspace: gpu_workspace + gpu_scratch,
        ..Usage::default()
    };
    let matvec_outputs =
        (config.intermediate_size * max_tokens).max(config.vocab_size) * size_of::<f32>();
    let mut ram = Usage {
        workspace: cpu_workspace
            + matvec_outputs
            + staging
            + max_tokens * config.intermediate_size * size_of::<f32>(),
        weights: qwen3.token_embd.bytes.len(),
        ..Usage::default()
    };
    for (index, layer) in qwen3.layers.iter().enumerate() {
        let device = if index >= first_gpu_layer {
            &mut vram
        } else {
            &mut ram
        };
        device.weights += layer.byte_len();
        device.kv += kv_cache_bytes(config, memory);
        if index >= first_gpu_layer {
            device.kv += 2 * memory.page_limit() * size_of::<u64>();
        }
    }
    if memory.prompt_cache {
        ram.kv += qwen3.layers.len() * kv_cache_bytes(config, memory);
    }
    let head = if gpu_layers > 0 { &mut vram } else { &mut ram };
    head.weights += head_tensor(qwen3).bytes.len() + qwen3.output_norm.bytes.len();
    (vram, ram)
}

fn warn_if_offloaded(qwen3: &Qwen3, gpu_layers: usize) {
    let layers = qwen3.layers.len();
    let on_gpu = gpu_layers.saturating_sub(1);
    if on_gpu < layers {
        eprintln!(
            "warning: only {on_gpu} of {layers} layers fit on the GPU, so decode will be slow; use a smaller --ctx-size or -ctk/-ctv q8_0"
        );
    }
}

fn report(
    qwen3: &Qwen3,
    gpu_layers: usize,
    vram: &Usage,
    ram: &Usage,
    budget: usize,
    free_vram: usize,
) {
    let layers = qwen3.layers.len();
    let gpu_layer_count = gpu_layers.saturating_sub(1);
    let head = if gpu_layers > 0 { "GPU" } else { "CPU" };
    eprintln!(
        "placement: -ngl {gpu_layers}: last {gpu_layer_count} of {layers} layers on GPU, output on {head}"
    );
    eprintln!(
        "VRAM MiB: weights {} + KV {} + workspace {} = {} of {} budget (free {}, headroom {})",
        vram.weights / MIB,
        vram.kv / MIB,
        vram.workspace / MIB,
        vram.total() / MIB,
        budget / MIB,
        free_vram / MIB,
        VRAM_HEADROOM / MIB
    );
    eprintln!(
        "RAM MiB:  weights {} + KV {} + workspace {} = {}",
        ram.weights / MIB,
        ram.kv / MIB,
        ram.workspace / MIB,
        ram.total() / MIB
    );
}
