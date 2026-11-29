use serde::Deserialize;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

#[derive(Deserialize)]
struct Sidecar {
    version: u32,
    kind: String,
    n_v: u32,
    tokens: Vec<String>,
}

pub struct QSeqTokenizer {
    ids: HashMap<char, u32>,
    characters: Vec<char>,
}

impl QSeqTokenizer {
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let table: Sidecar = serde_json::from_slice(&std::fs::read(path)?)?;
        if table.version != 1
            || table.kind != "qseq_char"
            || table.n_v != 5
            || table.tokens.len() != 32
            || table.tokens[31] != "<unk>"
        {
            return Err("invalid Q-Seq v1 tokenizer".into());
        }
        let mut ids = HashMap::new();
        let mut characters = Vec::new();
        for (id, token) in table.tokens[..31].iter().enumerate() {
            let mut chars = token.chars();
            let ch = chars.next().ok_or("empty character token")?;
            if chars.next().is_some() || ids.insert(ch, id as u32).is_some() {
                return Err("expected distinct character tokens".into());
            }
            characters.push(ch);
        }
        characters.push(char::REPLACEMENT_CHARACTER);
        Ok(Self { ids, characters })
    }

    pub fn token_qubits(&self) -> u32 {
        self.characters.len().ilog2()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut chars = text.chars().peekable();
        let mut ids = Vec::new();
        while let Some(ch) = chars.next() {
            let normalized = if ch == '\r' {
                chars.next_if_eq(&'\n');
                '\n'
            } else {
                ch.to_ascii_lowercase()
            };
            ids.push(*self.ids.get(&normalized).unwrap_or(&31));
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, Box<dyn Error>> {
        let mut text = String::new();
        for &id in ids {
            text.push(
                *self
                    .characters
                    .get(id as usize)
                    .ok_or("token ID outside vocabulary")?,
            );
        }
        Ok(text)
    }
}
