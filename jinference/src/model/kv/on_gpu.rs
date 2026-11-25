use super::{KvCache, MemoryOptions, PAGE_TOKENS};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DriverError};
use std::sync::Arc;

pub(crate) type GpuCache = KvCache<CudaSlice<u8>, [CudaSlice<u64>; 2]>;

impl GpuCache {
    pub fn new_gpu(
        stream: &Arc<CudaStream>,
        width: usize,
        options: MemoryOptions,
    ) -> Result<Self, DriverError> {
        Ok(Self {
            k: Vec::new(),
            v: Vec::new(),
            table: [
                stream.alloc_zeros(options.page_limit())?,
                stream.alloc_zeros(options.page_limit())?,
            ],
            options,
            width,
        })
    }

    pub fn grow_gpu(&mut self, stream: &Arc<CudaStream>, end: usize) -> Result<(), DriverError> {
        let pages = end.div_ceil(PAGE_TOKENS).min(self.options.page_limit());
        if pages <= self.k.len() {
            return Ok(());
        }
        let first_new = self.k.len();
        while self.k.len() < pages {
            self.k
                .push(stream.alloc_zeros(self.page_bytes(self.options.key))?);
            self.v
                .push(stream.alloc_zeros(self.page_bytes(self.options.value))?);
        }
        for (pages, table) in [&self.k, &self.v].into_iter().zip(&mut self.table) {
            let addresses: Vec<u64> = pages[first_new..]
                .iter()
                .map(|page| page.device_ptr(stream).0)
                .collect();
            stream.memcpy_htod(&addresses, &mut table.slice_mut(first_new..pages.len()))?;
        }
        Ok(())
    }
}
