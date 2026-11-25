use rustc_hash::FxHashMap;
use smallvec::SmallVec;

#[derive(Default)]
pub struct PieceCache {
    map: FxHashMap<Box<[u8]>, SmallVec<[u32; 4]>>,
}

impl PieceCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, piece: &[u8]) -> Option<&[u32]> {
        self.map.get(piece).map(|ids| ids.as_slice())
    }

    pub fn store(&mut self, piece: &[u8], ids: &[u32]) {
        self.map.insert(Box::from(piece), SmallVec::from_slice(ids));
    }
}
