use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use rustc_hash::{FxBuildHasher, FxHashMap};

use super::bytemap;
use super::cache::PieceCache;

const HEAP_MIN_BYTES: usize = 64;

pub struct Bpe {
    merges: FxHashMap<u64, (u32, u32)>,
    byte_ids: [u32; 256],
    bytes_to_id: FxHashMap<Box<[u8]>, u32>,
}

struct Sym {
    id: u32,
    prev: i32,
    next: i32,
}

impl Bpe {
    pub fn new(vocab: &HashMap<String, u32>, merges: &[(String, String)]) -> Self {
        Self {
            merges: merge_table(vocab, merges),
            byte_ids: byte_ids(vocab),
            bytes_to_id: bytes_to_id(vocab),
        }
    }

    fn encode_piece_scan(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let start = out.len();
        out.extend(bytes.iter().map(|&byte| self.byte_ids[byte as usize]));
        while let Some(index) = self.best_pair(&out[start..]) {
            let left = start + index;
            out[left] = self.merged_id(out[left], out[left + 1]);
            out.remove(left + 1);
        }
    }

    fn encode_piece_heap(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut symbols = linked_symbols(bytes, &self.byte_ids);
        let mut heap = self.seed_pairs(&symbols);
        while let Some(Reverse((rank, left))) = heap.pop() {
            if !self.pair_is_fresh(&symbols, left, rank) {
                continue;
            }
            self.merge_fresh(&mut symbols, &mut heap, left);
        }
        append_linked(&symbols, out);
    }

    fn encode_piece_merges(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.len() < HEAP_MIN_BYTES {
            self.encode_piece_scan(piece.as_bytes(), out);
        } else {
            self.encode_piece_heap(piece.as_bytes(), out);
        }
    }

    fn whole_piece_id(&self, piece: &str) -> Option<u32> {
        self.bytes_to_id.get(piece.as_bytes()).copied()
    }

    pub fn encode_piece(&self, cache: &mut PieceCache, piece: &str, out: &mut Vec<u32>) {
        if let Some(id) = self.whole_piece_id(piece) {
            out.push(id);
            return;
        }
        if let Some(ids) = cache.get(piece.as_bytes()) {
            out.extend_from_slice(ids);
            return;
        }
        let start = out.len();
        self.encode_piece_merges(piece, out);
        cache.store(piece.as_bytes(), &out[start..]);
    }

    fn best_pair(&self, symbols: &[u32]) -> Option<usize> {
        if symbols.len() < 2 {
            return None;
        }
        let mut best: Option<(u32, usize)> = None;
        for index in 0..symbols.len() - 1 {
            let Some(&(rank, _)) = self
                .merges
                .get(&pair_key(symbols[index], symbols[index + 1]))
            else {
                continue;
            };
            if best.map(|(best_rank, _)| rank < best_rank).unwrap_or(true) {
                best = Some((rank, index));
            }
        }
        best.map(|(_, index)| index)
    }

    fn merged_id(&self, left: u32, right: u32) -> u32 {
        self.merges
            .get(&pair_key(left, right))
            .expect("pair is in the merge table")
            .1
    }

    fn seed_pairs(&self, symbols: &[Sym]) -> BinaryHeap<Reverse<(u32, i32)>> {
        let mut heap = BinaryHeap::with_capacity(symbols.len());
        for index in 0..symbols.len() - 1 {
            self.push_pair(&mut heap, symbols, index as i32);
        }
        heap
    }

    fn pair_is_fresh(&self, symbols: &[Sym], left: i32, rank: u32) -> bool {
        let Some(right) = neighbor(symbols, left) else {
            return false;
        };
        if symbols[right as usize].prev != left {
            return false;
        }
        let key = pair_key(symbols[left as usize].id, symbols[right as usize].id);
        self.merges
            .get(&key)
            .is_some_and(|&(live_rank, _)| live_rank == rank)
    }

    fn merge_fresh(
        &self,
        symbols: &mut [Sym],
        heap: &mut BinaryHeap<Reverse<(u32, i32)>>,
        left: i32,
    ) {
        let left_index = left as usize;
        let right = symbols[left_index].next;
        let right_index = right as usize;
        let new_id = self.merged_id(symbols[left_index].id, symbols[right_index].id);
        let next = symbols[right_index].next;
        let prev = symbols[left_index].prev;
        symbols[left_index].id = new_id;
        symbols[left_index].next = next;
        if next >= 0 {
            symbols[next as usize].prev = left;
        }
        symbols[right_index].prev = -1;
        symbols[right_index].next = -1;
        self.push_pair(heap, symbols, prev);
        self.push_pair(heap, symbols, left);
    }

    fn push_pair(&self, heap: &mut BinaryHeap<Reverse<(u32, i32)>>, symbols: &[Sym], left: i32) {
        let Some(right) = neighbor(symbols, left) else {
            return;
        };
        let key = pair_key(symbols[left as usize].id, symbols[right as usize].id);
        let Some(&(rank, _)) = self.merges.get(&key) else {
            return;
        };
        heap.push(Reverse((rank, left)));
    }
}

fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | u64::from(right)
}

fn merge_table(
    vocab: &HashMap<String, u32>,
    merges: &[(String, String)],
) -> FxHashMap<u64, (u32, u32)> {
    let mut table = FxHashMap::with_capacity_and_hasher(merges.len(), FxBuildHasher);
    let mut merged = String::new();
    for (rank, (left, right)) in merges.iter().enumerate() {
        let left_id = *vocab.get(left).expect("merge piece is in the vocab");
        let right_id = *vocab.get(right).expect("merge piece is in the vocab");
        merged.clear();
        merged.push_str(left);
        merged.push_str(right);
        let new_id = *vocab.get(&merged).expect("merge result is in the vocab");
        table.insert(pair_key(left_id, right_id), (rank as u32, new_id));
    }
    table
}

fn bytes_to_id(vocab: &HashMap<String, u32>) -> FxHashMap<Box<[u8]>, u32> {
    let mut map = FxHashMap::with_capacity_and_hasher(vocab.len(), FxBuildHasher);
    for (spelling, &id) in vocab {
        let bytes = bytemap::token_str_to_bytes(spelling);
        map.insert(bytes.into_boxed_slice(), id);
    }
    map
}

fn byte_ids(vocab: &HashMap<String, u32>) -> [u32; 256] {
    let mut ids = [0; 256];
    for byte in 0..=255u8 {
        let spelling = bytemap::byte_to_char(byte).to_string();
        ids[byte as usize] = *vocab.get(&spelling).expect("every byte has a vocab id");
    }
    ids
}

fn linked_symbols(bytes: &[u8], byte_ids: &[u32; 256]) -> Vec<Sym> {
    let last = bytes.len() as i32 - 1;
    bytes
        .iter()
        .enumerate()
        .map(|(index, &byte)| {
            let index = index as i32;
            Sym {
                id: byte_ids[byte as usize],
                prev: index - 1,
                next: if index == last { -1 } else { index + 1 },
            }
        })
        .collect()
}

fn neighbor(symbols: &[Sym], left: i32) -> Option<i32> {
    if left < 0 {
        return None;
    }
    let right = symbols[left as usize].next;
    if right < 0 {
        None
    } else {
        Some(right)
    }
}

fn append_linked(symbols: &[Sym], out: &mut Vec<u32>) {
    let mut index = 0i32;
    while index >= 0 {
        out.push(symbols[index as usize].id);
        index = symbols[index as usize].next;
    }
}
