mod batch;
mod draft_head;
mod dspark;
mod forward;
mod graph;
pub(crate) mod kv;
mod on_cpu;
mod on_gpu;
mod placement;
mod quantize;
mod sampler;
mod speculative;
mod weights;
pub use batch::Batch;
pub use draft_head::{pruned_vocab, TargetTables};
pub use dspark::DSpark;
pub use speculative::{Speculation, SpeculativeOptions};

use std::convert::Infallible;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaGraph, CudaSlice, CudaStream, DriverError, PinnedHostSlice};

use crate::gpu::{Gpu, MappedHost};
use crate::weightloader::qwen3::{Config, Qwen3};

pub use kv::{CacheType, MemoryOptions, PAGE_TOKENS};
use kv::{GpuCache, KvCache, PromptCache};
use placement::Plan;
pub use placement::{fit_context, Footprint, PlacementRequest};
pub use sampler::Sampler;
pub(crate) use sampler::SplitMix64;
use weights::{GpuLayerWeights, Head, HostMatrix, LayerWeights};

static VERBOSE: AtomicBool = AtomicBool::new(false);

pub fn set_verbose(on: bool) {
    VERBOSE.store(on, Ordering::Relaxed);
}

fn verbose() -> bool {
    VERBOSE.load(Ordering::Relaxed)
}

pub const PREFILL_CHUNK: usize = 1024;

pub const MAX_VERIFY: usize = 33;

struct Activations<B> {
    x: B,
    normed: B,
    q: B,
    k: B,
    v: B,
    attn_out: B,
    gate: B,
    logits: B,
}

impl<B> Activations<B> {
    fn new<E>(
        config: &Config,
        tokens: usize,
        mut zeros: impl FnMut(usize) -> Result<B, E>,
    ) -> Result<Self, E> {
        let q_width = config.num_attention_heads * config.head_dim;
        let kv_width = config.num_key_value_heads * config.head_dim;
        Ok(Self {
            x: zeros(tokens * config.hidden_size)?,
            normed: zeros(tokens * config.hidden_size)?,
            q: zeros(tokens * q_width)?,
            k: zeros(tokens * kv_width)?,
            v: zeros(tokens * kv_width)?,
            attn_out: zeros(tokens * q_width)?,
            gate: zeros(tokens * config.intermediate_size)?,
            logits: zeros(config.vocab_size)?,
        })
    }
}

struct GpuActivations {
    x: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    logits: CudaSlice<f32>,
}

impl GpuActivations {
    fn new(stream: &Arc<CudaStream>, config: &Config, tokens: usize) -> Result<Self, DriverError> {
        let q_width = config.num_attention_heads * config.head_dim;
        let kv_width = config.num_key_value_heads * config.head_dim;
        Ok(Self {
            x: stream.alloc_zeros(tokens * config.hidden_size)?,
            q: stream.alloc_zeros(tokens * q_width)?,
            k: stream.alloc_zeros(tokens * kv_width)?,
            v: stream.alloc_zeros(tokens * kv_width)?,
            gate: stream.alloc_zeros(tokens * config.intermediate_size)?,
            logits: stream.alloc_zeros(config.vocab_size)?,
        })
    }
}

struct PinnedAddresses {
    position: *mut i32,
    ids: *mut u32,
    sampled: *mut u32,
}

struct FeatureCapture {
    layers: [usize; 5],
    features: CudaSlice<f32>,
}

#[allow(clippy::large_enum_variant)]
enum Layer<'a> {
    Gpu {
        weights: GpuLayerWeights,
        cache: GpuCache,
    },
    Cpu {
        weights: LayerWeights<'a>,
        cache: KvCache<Vec<u8>>,
    },
}

#[derive(Clone, Copy)]
struct Pass {
    start_pos: usize,
    tokens: usize,
    exact: bool,
}

fn quantized_len(config: &Config, max_tokens: usize) -> usize {
    let widest = config
        .hidden_size
        .max(config.num_attention_heads * config.head_dim)
        .max(config.intermediate_size);
    max_tokens * widest
}

pub struct Model<'a> {
    gpu: Gpu,
    decode_graphs: Vec<(graph::GraphKey, CudaGraph)>,
    verification_logits: CudaSlice<f32>,
    sampled_ready: bool,
    capture: Option<FeatureCapture>,
    staging: [PinnedHostSlice<f32>; 2],
    host_position: PinnedHostSlice<i32>,
    host_ids: PinnedHostSlice<u32>,
    inputs_copied: CudaEvent,
    token_ids: CudaSlice<u32>,
    host_sampled: PinnedHostSlice<u32>,
    pinned: PinnedAddresses,
    embedding: Option<MappedHost>,
    config: Config,
    token_embd: HostMatrix<'a>,
    layers: Vec<Layer<'a>>,
    head: Head<'a>,
    gpu_work: GpuActivations,
    host_work: Activations<Vec<f32>>,
    host_up: Vec<f32>,
    sampled: CudaSlice<u32>,
    pos: usize,
    memory: MemoryOptions,
    prompt_cache: PromptCache,
}

impl<'a> Model<'a> {
    pub fn new(
        qwen3: &'a Qwen3,
        request: PlacementRequest,
        max_tokens: usize,
        memory: MemoryOptions,
    ) -> Result<Self, Box<dyn Error>> {
        let max_tokens = max_tokens.min(PREFILL_CHUNK);
        let config = qwen3.config;
        let gpu = Gpu::new(
            quantized_len(&config, max_tokens),
            crate::gpu::attention::parts_len(&config, max_tokens, memory),
        )?;
        let (free_vram, _) = gpu.stream.context().mem_get_info()?;
        let plan = placement::plan(qwen3, request, max_tokens, free_vram, memory);
        let stream = &gpu.stream;
        let layers = place_layers(stream, qwen3, &plan, memory)?;
        let head = place_head(stream, qwen3, &plan)?;
        let embedding = register_embedding(stream, qwen3, &plan)?;
        let mut host_position = unsafe { stream.context().alloc_pinned(1) }?;
        let mut host_ids = unsafe { stream.context().alloc_pinned(max_tokens) }?;
        let mut host_sampled = unsafe { stream.context().alloc_pinned(MAX_VERIFY) }?;
        let pinned = PinnedAddresses {
            position: host_position.as_mut_ptr()?,
            ids: host_ids.as_mut_ptr()?,
            sampled: host_sampled.as_mut_ptr()?,
        };
        let staging = unsafe {
            stream
                .context()
                .alloc_pinned(max_tokens * config.hidden_size)
        }?;
        Ok(Self {
            host_position,
            host_ids,
            inputs_copied: stream.context().new_event(None)?,
            token_ids: stream.alloc_zeros(max_tokens)?,
            host_sampled,
            pinned,
            embedding,
            decode_graphs: Vec::new(),
            verification_logits: stream
                .alloc_zeros(max_tokens.min(MAX_VERIFY) * config.vocab_size)?,
            sampled_ready: false,
            capture: None,
            staging: [
                unsafe { stream.context().alloc_pinned(config.hidden_size) }?,
                staging,
            ],
            token_embd: weights::host_matrix(qwen3, &qwen3.token_embd),
            gpu_work: GpuActivations::new(stream, &config, max_tokens)?,
            host_work: Activations::new(&config, max_tokens, host_zeros)?,
            host_up: vec![0.0; max_tokens * config.intermediate_size],
            sampled: stream.alloc_zeros(MAX_VERIFY)?,
            pos: 0,
            memory,
            prompt_cache: PromptCache::default(),
            config,
            layers,
            head,
            gpu,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn is_streaming(&self) -> bool {
        self.memory.recent_pages != 0
    }

    fn all_on_gpu(&self) -> bool {
        self.layers
            .iter()
            .all(|layer| matches!(layer, Layer::Gpu { .. }))
            && matches!(self.head, Head::Gpu { .. })
    }
}

fn place_layers<'a>(
    stream: &Arc<CudaStream>,
    qwen3: &'a Qwen3,
    plan: &Plan,
    memory: MemoryOptions,
) -> Result<Vec<Layer<'a>>, DriverError> {
    let mut layers = Vec::with_capacity(qwen3.layers.len());
    for (index, layer) in qwen3.layers.iter().enumerate() {
        layers.push(if index >= plan.first_gpu_layer {
            weights::gpu_layer(stream, qwen3, layer, memory)?
        } else {
            weights::cpu_layer(qwen3, layer, memory)
        });
    }
    Ok(layers)
}

fn place_head<'a>(
    stream: &Arc<CudaStream>,
    qwen3: &'a Qwen3,
    plan: &Plan,
) -> Result<Head<'a>, DriverError> {
    if plan.head_on_gpu {
        weights::gpu_head(stream, qwen3)
    } else {
        Ok(weights::cpu_head(qwen3))
    }
}

fn register_embedding(
    stream: &Arc<CudaStream>,
    qwen3: &Qwen3,
    plan: &Plan,
) -> Result<Option<MappedHost>, DriverError> {
    if plan.first_gpu_layer != 0 {
        return Ok(None);
    }
    Ok(Some(MappedHost::new(
        stream,
        qwen3.bytes(&qwen3.token_embd),
    )?))
}

fn host_zeros(len: usize) -> Result<Vec<f32>, Infallible> {
    Ok(vec![0.0; len])
}
