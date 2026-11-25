use std::num::NonZeroUsize;
use std::thread;

use super::added::{AddedTokens, Segment};
use super::bpe::Bpe;
use super::cache::PieceCache;
use super::normalize;
use super::pretok;

pub fn encode(added: &AddedTokens, encoder: &Bpe, cache: &mut PieceCache, text: &str) -> Vec<u32> {
    let mut ids = Vec::with_capacity(text.len());
    for segment in added.split(text) {
        match segment {
            Segment::Added(id) => ids.push(id),
            Segment::Text(part) => encode_text(encoder, cache, &normalize::nfc(part), &mut ids),
        }
    }
    ids
}

fn encode_text(encoder: &Bpe, cache: &mut PieceCache, text: &str, ids: &mut Vec<u32>) {
    for piece in pretok::pieces(text) {
        encoder.encode_piece(cache, piece, ids);
    }
}

pub fn encode_batch(added: &AddedTokens, encoder: &Bpe, texts: &[&str]) -> Vec<Vec<u32>> {
    let workers = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let chunk_len = texts.len().div_ceil(workers).max(1);
    thread::scope(|scope| {
        let handles: Vec<_> = texts
            .chunks(chunk_len)
            .map(|chunk| scope.spawn(move || encode_chunk(added, encoder, chunk)))
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("encode worker panicked"))
            .collect()
    })
}

fn encode_chunk(added: &AddedTokens, encoder: &Bpe, texts: &[&str]) -> Vec<Vec<u32>> {
    let mut cache = PieceCache::new();
    texts
        .iter()
        .map(|text| encode(added, encoder, &mut cache, text))
        .collect()
}
