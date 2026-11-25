use std::error::Error;
use std::path::Path;

use jinference::encode;
use jinference::model::{MemoryOptions, Model, PlacementRequest};
use jinference::tokenizer::added::AddedTokens;
use jinference::tokenizer::bpe::Bpe;
use jinference::tokenizer::cache::PieceCache;
use jinference::tokenizer::loader::load;
use jinference::weightloader::qwen3::Qwen3;

const WINDOW: usize = 512;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 3 {
        return perplexity(&args[0], &args[1], &args[2]);
    }
    if args.len() != 2 {
        return Err("usage: numerics model.gguf corpus-ids.json | numerics model.gguf tokenizer.json text.txt".into());
    }
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let weights = Qwen3::load(Path::new(&args[0]))?;
    let mut model = Model::new(
        &weights,
        PlacementRequest::default(),
        ids.len(),
        MemoryOptions::default(),
    )?;
    let mut decode = Vec::new();
    model.prefill(&ids[..1])?;
    for &token in &ids[1..] {
        decode.push(nll(&model.logits()?, token));
        model.decode(token)?;
    }
    let mut total_decode = 0.0;
    let mut total_prefill = 0.0;
    let mut worst = 0.0f64;
    let mut terrible = 0;
    println!("position,decode_nll,prefill_nll,absolute_delta");
    for index in 1..ids.len() {
        model.prefill(&ids[..index])?;
        let prefill = nll(&model.logits()?, ids[index]);
        let delta = (prefill - decode[index - 1]).abs();
        total_decode += decode[index - 1];
        total_prefill += prefill;
        worst = worst.max(delta);
        terrible += usize::from(delta > 0.1);
        println!("{index},{:.8},{prefill:.8},{delta:.8}", decode[index - 1]);
    }
    let count = (ids.len() - 1) as f64;
    eprintln!("decode PPL {:.6}, prefill PPL {:.6}, mean delta NLL {:.8}, max absolute delta {:.8}, tokens with absolute delta > 0.1: {terrible}", (total_decode / count).exp(), (total_prefill / count).exp(), (total_prefill - total_decode) / count, worst);
    Ok(())
}

fn nll(logits: &[f32], token: u32) -> f64 {
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits
        .iter()
        .map(|&logit| (logit as f64 - largest).exp())
        .sum();
    largest + sum.ln() - logits[token as usize] as f64
}

fn perplexity(
    model_path: &str,
    tokenizer_path: &str,
    text_path: &str,
) -> Result<(), Box<dyn Error>> {
    let tokenizer = load(Path::new(tokenizer_path))?;
    let added = AddedTokens::new(&tokenizer.added_tokens);
    let encoder = Bpe::new(&tokenizer.model.vocab, &tokenizer.model.merges);
    let text = std::fs::read_to_string(text_path)?;
    let ids = encode(&added, &encoder, &mut PieceCache::new(), &text);
    let weights = Qwen3::load(Path::new(model_path))?;
    let memory = MemoryOptions {
        context: WINDOW,
        ..MemoryOptions::default()
    };
    let everything = PlacementRequest::default();
    let mut model = Model::new(&weights, everything, 1, memory)?;
    let mut total = 0.0;
    let mut scored = 0;
    for window in ids.as_chunks::<WINDOW>().0 {
        model.prefill(&window[..1])?;
        for (index, &token) in window.iter().enumerate().skip(1) {
            if index >= WINDOW / 2 {
                total += nll(&model.logits()?, token);
                scored += 1;
            }
            model.decode(token)?;
        }
        eprintln!(
            "{} windows: PPL {:.4}",
            scored / (WINDOW / 2),
            (total / scored as f64).exp()
        );
    }
    println!(
        "{} tokens, {scored} scored, PPL {:.6}",
        ids.len(),
        (total / scored as f64).exp()
    );
    Ok(())
}
