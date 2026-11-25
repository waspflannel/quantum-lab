use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use super::added::AddedToken;

#[derive(Deserialize)]
pub struct Tokenizer {
    pub model: Model,
    pub added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
pub struct Model {
    pub vocab: HashMap<String, u32>,
    pub merges: Vec<(String, String)>,
}

pub fn load(path: &Path) -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&text)?)
}
