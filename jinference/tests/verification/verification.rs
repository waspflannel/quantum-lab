use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use jinference::encode_batch;
use jinference::tokenizer::added::{AddedToken, AddedTokens};
use jinference::tokenizer::bpe::Bpe;
use jinference::tokenizer::decode::Decoder;
use jinference::tokenizer::loader::load;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

#[test]
fn corpus_matches_hugging_face_and_round_trips() {
    let failures = check().unwrap_or_else(|error| panic!("{error}"));
    assert!(
        failures.is_empty(),
        "{} mismatches\n\n{}",
        failures.len(),
        failures.join("\n\n")
    );
}

#[derive(Deserialize)]
struct Header {
    hf_tokenizers: String,
    add_special_tokens: bool,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    tokens: Vec<String>,
    pieces: Vec<String>,
}

fn check() -> Result<Vec<String>, Box<dyn Error>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/verification");
    let corpus = read_json_lines::<String>(&dir.join("corpus.jsonl"))?;
    let mut golden_lines = read_raw_lines(&dir.join("golden.jsonl"))?;
    if golden_lines.is_empty() {
        return Err("golden.jsonl is empty".into());
    }
    let header: Header = serde_json::from_str(&golden_lines.remove(0))?;
    if header.hf_tokenizers != "0.23.3" || header.add_special_tokens {
        return Err(format!(
            "golden header must be tokenizers 0.23.3 with add_special_tokens false, got {} add_special_tokens={}",
            header.hf_tokenizers, header.add_special_tokens
        )
        .into());
    }
    let cases = golden_lines
        .iter()
        .map(|line| serde_json::from_str(line))
        .collect::<Result<Vec<Case>, _>>()?;
    if corpus.len() != cases.len() {
        return Err(format!(
            "corpus has {} lines, golden has {}",
            corpus.len(),
            cases.len()
        )
        .into());
    }
    for (index, (text, case)) in corpus.iter().zip(&cases).enumerate() {
        if text != &case.text {
            return Err(format!(
                "case {index} differs between corpus and golden ({} vs {} chars)",
                text.chars().count(),
                case.text.chars().count()
            )
            .into());
        }
    }

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/tokenizer.json");
    let loaded = load(&path)?;
    let added = AddedTokens::new(&loaded.added_tokens);
    let encoder = Bpe::new(&loaded.model.vocab, &loaded.model.merges);
    let decoder = Decoder::new(&loaded.model.vocab, &loaded.added_tokens);
    let names = token_names(&loaded.model.vocab, &loaded.added_tokens);

    let texts: Vec<&str> = cases.iter().map(|case| case.text.as_str()).collect();
    let encoded = encode_batch(&added, &encoder, &texts);

    let mut failures = Vec::new();
    for (case, ids) in cases.iter().zip(&encoded) {
        if *ids != case.ids {
            failures.push(id_mismatch(case, ids, &names));
        }
        let decoded = decoder.decode(ids, false);
        let normalized: String = case.text.nfc().collect();
        if decoded != normalized {
            failures.push(format!(
                "round-trip mismatch\ntext: {}\ndecoded: {}\nnfc: {}",
                preview(&case.text),
                preview(&decoded),
                preview(&normalized)
            ));
        }
    }
    Ok(failures)
}

fn token_names(vocab: &HashMap<String, u32>, added: &[AddedToken]) -> HashMap<u32, String> {
    let mut names = HashMap::new();
    for (text, id) in vocab {
        names.insert(*id, text.clone());
    }
    for token in added {
        names.insert(token.id, token.content.clone());
    }
    names
}

fn id_mismatch(case: &Case, actual_ids: &[u32], names: &HashMap<u32, String>) -> String {
    let actual_tokens: Vec<String> = actual_ids
        .iter()
        .map(|id| names.get(id).cloned().unwrap_or_else(|| format!("<{id}>")))
        .collect();
    let index = first_difference(&case.ids, actual_ids);
    let piece = if index >= case.tokens.len() {
        "<end>".to_string()
    } else {
        diverging_piece(&case.tokens, &case.pieces, index)
            .unwrap_or_else(|| "<could not align>".to_string())
    };
    format!(
        "text: {}\nfirst diverging token #{index}\nexpected token: {}\nactual token: {}\nexpected id: {}\nactual id: {}\npiece: {}\nexpected tokens: {}\nactual tokens: {}",
        preview(&case.text),
        at(&case.tokens, index),
        at(&actual_tokens, index),
        at_id(&case.ids, index),
        at_id(actual_ids, index),
        preview(&piece),
        show_list(&case.tokens, index),
        show_list(&actual_tokens, index),
    )
}

fn first_difference(expected: &[u32], actual: &[u32]) -> usize {
    expected
        .iter()
        .zip(actual)
        .position(|(left, right)| left != right)
        .unwrap_or(expected.len().min(actual.len()))
}

fn diverging_piece(tokens: &[String], pieces: &[String], token_index: usize) -> Option<String> {
    let mut token_i = 0;
    for piece in pieces {
        let start = token_i;
        let mut built = String::new();
        while token_i < tokens.len() && built.len() < piece.len() {
            built.push_str(&tokens[token_i]);
            token_i += 1;
        }
        if built != *piece {
            return None;
        }
        if token_index >= start && token_index < token_i {
            return Some(piece.clone());
        }
    }
    None
}

fn at(tokens: &[String], index: usize) -> String {
    tokens
        .get(index)
        .cloned()
        .unwrap_or_else(|| "<end>".to_string())
}

fn at_id(ids: &[u32], index: usize) -> String {
    ids.get(index)
        .map(|id| id.to_string())
        .unwrap_or_else(|| "<end>".to_string())
}

fn show_list(items: &[String], index: usize) -> String {
    if items.len() <= 24 {
        format!("{items:?}")
    } else {
        let start = index.saturating_sub(3);
        let end = (index + 4).min(items.len());
        format!("{start}..{end}/{} {:?}", items.len(), &items[start..end])
    }
}

fn preview(text: &str) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(80).collect();
    if chars.next().is_some() {
        format!("{head}… ({} chars)", text.chars().count())
    } else {
        head
    }
}

fn read_json_lines<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>, Box<dyn Error>> {
    let lines = read_raw_lines(path)?;
    let mut values = Vec::with_capacity(lines.len());
    for line in lines {
        values.push(serde_json::from_str(&line)?);
    }
    Ok(values)
}

fn read_raw_lines(path: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    let file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    BufReader::new(file)
        .lines()
        .collect::<Result<Vec<_>, _>>()
        .map_err(Into::into)
}
