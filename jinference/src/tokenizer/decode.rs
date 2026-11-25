use std::collections::HashMap;

use super::added::AddedToken;
use super::bytemap;

pub struct Decoder {
    bytes: Vec<Vec<u8>>,
    special: Vec<bool>,
}

impl Decoder {
    pub fn new(vocab: &HashMap<String, u32>, added: &[AddedToken]) -> Self {
        let n = table_size(vocab, added);
        let mut decoder = Self {
            bytes: vec![Vec::new(); n],
            special: vec![false; n],
        };
        decoder.fill_vocab(vocab);
        decoder.fill_added(added);
        decoder
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let raw = self.join_token_bytes(ids, skip_special);
        bytes_to_text(&raw)
    }

    fn fill_vocab(&mut self, vocab: &HashMap<String, u32>) {
        for (text, &id) in vocab {
            self.bytes[id as usize] = bytemap::token_str_to_bytes(text);
        }
    }

    fn fill_added(&mut self, added: &[AddedToken]) {
        for token in added {
            self.bytes[token.id as usize] = token.content.as_bytes().to_vec();
            self.special[token.id as usize] = token.special;
        }
    }

    fn join_token_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(self.token_bytes(id, skip_special));
        }
        raw
    }

    fn token_bytes(&self, id: u32, skip_special: bool) -> &[u8] {
        let i = id as usize;
        let is_padding = i >= self.bytes.len();
        if is_padding || (skip_special && self.special[i]) {
            return b"";
        }
        &self.bytes[i]
    }
}

fn table_size(vocab: &HashMap<String, u32>, added: &[AddedToken]) -> usize {
    vocab
        .values()
        .copied()
        .chain(added.iter().map(|token| token.id))
        .max()
        .map_or(0, |id| id as usize + 1)
}

fn bytes_to_text(raw: &[u8]) -> String {
    String::from_utf8_lossy(raw).into_owned()
}
