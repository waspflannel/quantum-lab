use super::PAGE_TOKENS;
use crate::model::{Layer, Model};
use cudarc::driver::DriverError;

struct LayerSnapshot {
    keys: Vec<Vec<u8>>,
    values: Vec<Vec<u8>>,
}

#[derive(Default)]
pub(in crate::model) struct PromptCache {
    tokens: Vec<u32>,
    layers: Vec<LayerSnapshot>,
}

impl PromptCache {
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|layer| layer.keys.iter().chain(&layer.values))
            .map(Vec::len)
            .sum()
    }
}

impl Model<'_> {
    pub(in crate::model) fn restore_prompt(&mut self, ids: &[u32]) -> Result<usize, DriverError> {
        let snapshot = std::mem::take(&mut self.prompt_cache);
        let mut matched = ids
            .iter()
            .zip(&snapshot.tokens)
            .take_while(|(a, b)| a == b)
            .count()
            .min(ids.len() - 1);
        if self.memory.recent_pages > 0 && matched + 1 < snapshot.tokens.len() {
            matched = 0;
        }
        if matched > 0 {
            for (layer, saved) in self.layers.iter_mut().zip(&snapshot.layers) {
                match layer {
                    Layer::Cpu { cache, .. } => {
                        cache.grow(snapshot.tokens.len());
                        for (page, saved) in cache.k.iter_mut().zip(&saved.keys) {
                            page.copy_from_slice(saved);
                        }
                        for (page, saved) in cache.v.iter_mut().zip(&saved.values) {
                            page.copy_from_slice(saved);
                        }
                    }
                    Layer::Gpu { cache, .. } => {
                        cache.grow_gpu(&self.gpu.stream, snapshot.tokens.len())?;
                        for (page, saved) in cache.k.iter_mut().zip(&saved.keys) {
                            self.gpu.stream.memcpy_htod(saved, page)?;
                        }
                        for (page, saved) in cache.v.iter_mut().zip(&saved.values) {
                            self.gpu.stream.memcpy_htod(saved, page)?;
                        }
                    }
                }
            }
        }
        self.pos = matched;
        if crate::model::verbose() {
            eprintln!("prompt cache: reused {matched} of {} tokens", ids.len());
        }
        Ok(matched)
    }

    pub(in crate::model) fn save_prompt(&mut self, ids: &[u32]) -> Result<(), DriverError> {
        let count = ids
            .len()
            .div_ceil(PAGE_TOKENS)
            .min(self.memory.page_limit());
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (keys, values) = match layer {
                Layer::Cpu { cache, .. } => (cache.k[..count].to_vec(), cache.v[..count].to_vec()),
                Layer::Gpu { cache, .. } => {
                    let mut keys = Vec::with_capacity(count);
                    let mut values = Vec::with_capacity(count);
                    for page in &cache.k[..count] {
                        keys.push(self.gpu.stream.clone_dtoh(page)?);
                    }
                    for page in &cache.v[..count] {
                        values.push(self.gpu.stream.clone_dtoh(page)?);
                    }
                    (keys, values)
                }
            };
            layers.push(LayerSnapshot { keys, values });
        }
        self.prompt_cache = PromptCache {
            tokens: ids.to_vec(),
            layers,
        };
        Ok(())
    }
}
