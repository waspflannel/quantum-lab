mod format;
mod on_gpu;
mod prompt;

pub(crate) use on_gpu::GpuCache;
pub(super) use prompt::PromptCache;

pub use format::CacheType;

use crate::model::{Layer, Model};
pub(crate) use format::{from_half, to_half};

#[derive(Clone, Copy)]
pub struct MemoryOptions {
    pub key: CacheType,
    pub value: CacheType,
    pub recent_pages: usize,
    pub prompt_cache: bool,
    pub context: usize,
}

impl Default for MemoryOptions {
    fn default() -> Self {
        Self {
            key: CacheType::F16,
            value: CacheType::F16,
            recent_pages: 0,
            prompt_cache: false,
            context: 8192,
        }
    }
}

pub const PAGE_TOKENS: usize = 16;

pub(crate) const ROPE_THETA: f32 = 1_000_000.0;

pub(crate) struct KvCache<B, T = ()> {
    pub k: Vec<B>,
    pub v: Vec<B>,
    pub table: T,
    pub options: MemoryOptions,
    pub width: usize,
}

impl<B, T> KvCache<B, T> {
    pub fn page_bytes(&self, ty: CacheType) -> usize {
        ty.byte_len(PAGE_TOKENS * self.width)
    }
}

impl KvCache<Vec<u8>> {
    pub fn new(width: usize, options: MemoryOptions) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            table: (),
            options,
            width,
        }
    }

    pub fn grow(&mut self, end: usize) {
        while self.k.len() < end.div_ceil(PAGE_TOKENS).min(self.options.page_limit()) {
            self.k.push(vec![0; self.page_bytes(self.options.key)]);
            self.v.push(vec![0; self.page_bytes(self.options.value)]);
        }
    }

    pub fn write(&mut self, pos: usize, key: &[f32], value: &[f32]) {
        let page = self.options.page_slot(pos);
        let offset = pos % PAGE_TOKENS * self.width;
        let key_offset = self.options.key.byte_len(offset);
        let value_offset = self.options.value.byte_len(offset);
        self.options.key.write(key, &mut self.k[page][key_offset..]);
        self.options
            .value
            .write(value, &mut self.v[page][value_offset..]);
    }

    pub fn read_head(&self, pos: usize, head_offset: usize, key: bool, out: &mut [f32; 128]) {
        let (pages, ty) = if key {
            (&self.k, self.options.key)
        } else {
            (&self.v, self.options.value)
        };
        let offset = ty.byte_len(pos % PAGE_TOKENS * self.width + head_offset);
        ty.read_head(&pages[self.options.page_slot(pos)][offset..], out);
    }
}

impl MemoryOptions {
    pub(crate) fn page_limit(self) -> usize {
        if self.recent_pages == 0 {
            self.context.div_ceil(PAGE_TOKENS)
        } else {
            1 + self.recent_pages
        }
    }

    pub(crate) fn page_slot(self, pos: usize) -> usize {
        let page = pos / PAGE_TOKENS;
        if self.recent_pages == 0 || page == 0 {
            page
        } else {
            1 + (page - 1) % self.recent_pages
        }
    }

    pub(crate) fn recent_start(self, pos: usize) -> usize {
        if self.recent_pages == 0 || pos < PAGE_TOKENS {
            0
        } else {
            (pos / PAGE_TOKENS)
                .saturating_sub(self.recent_pages - 1)
                .max(1)
                * PAGE_TOKENS
        }
    }
}

impl Model<'_> {
    pub fn report_kv_memory(&self) {
        if !crate::model::verbose() {
            return;
        }
        let mut gpu_bytes = 0;
        let mut cpu_bytes = 0;
        for layer in &self.layers {
            match layer {
                Layer::Gpu { cache, .. } => {
                    gpu_bytes += cache
                        .k
                        .iter()
                        .chain(&cache.v)
                        .map(|page| page.len())
                        .sum::<usize>();
                    gpu_bytes += cache
                        .table
                        .iter()
                        .map(|table| table.len() * 8)
                        .sum::<usize>();
                }
                Layer::Cpu { cache, .. } => {
                    cpu_bytes += cache.k.iter().chain(&cache.v).map(Vec::len).sum::<usize>()
                }
            }
        }
        let snapshot_bytes = self.prompt_cache.bytes();
        eprintln!("live KV: GPU {gpu_bytes} bytes, CPU {cpu_bytes} bytes, prompt snapshot {snapshot_bytes} bytes");
    }
}
