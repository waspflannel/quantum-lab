use std::error::Error;
use std::fs::File;
use std::path::Path;

use jinference::encode;
use jinference::model::{MemoryOptions, Model, PlacementRequest};
use jinference::qcircuit::Circuit;
use jinference::qdecode::{decode, BornSampler, DecodeOutcome, DecodeOutput, TokenScore};
use jinference::qstate::QuantumState;
use jinference::tokenizer::added::AddedTokens;
use jinference::tokenizer::bpe::Bpe;
use jinference::tokenizer::cache::PieceCache;
use jinference::tokenizer::loader::load;
use jinference::weightloader::qwen3::Qwen3;
use memmap2::Mmap;

const WINDOW: usize = 512;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|mode| mode == "qseq-text") {
        return qseq_text(&args[1..]);
    }
    if args.first().is_some_and(|mode| mode == "qstate") {
        return qstate(&args[1..]);
    }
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

fn qseq_text(args: &[String]) -> Result<(), Box<dyn Error>> {
    let [model, sidecar, seed, count, prompt] = args else {
        return Err("usage: numerics qseq-text MODEL TOKENIZER SEED COUNT PROMPT".into());
    };
    let tokenizer = jinference::qtokenizer::QSeqTokenizer::load(Path::new(sidecar))?;
    let circuit = Circuit::load(Path::new(model))?;
    let (memory, token) = circuit.register_widths();
    if token != tokenizer.token_qubits() {
        return Err("tokenizer width differs from circuit".into());
    }
    let ids = tokenizer.encode(prompt);
    let mut sampler = BornSampler::new(seed.parse()?);
    let mut state = QuantumState::zero(memory, token)?;
    let (outcome, scores) = match decode(&circuit, &mut state, &ids, count.parse()?, &mut sampler)?
    {
        DecodeOutcome::Complete(output) => (serde_json::json!({"kind":"complete"}), output),
        DecodeOutcome::ImpossiblePrompt {
            accepted,
            index,
            id,
        } => (
            serde_json::json!({"kind":"impossible_prompt","index":index,"id":id}),
            accepted,
        ),
    };
    let generated = scores
        .generated
        .iter()
        .map(|score| score.id)
        .collect::<Vec<_>>();
    let continuation = tokenizer.decode(&generated)?;
    println!(
        "{}",
        serde_json::json!({"prompt_ids":ids,"outcome":outcome,"scores":scores,"continuation":continuation})
    );
    Ok(())
}

fn qstate(args: &[String]) -> Result<(), Box<dyn Error>> {
    let [memory_qubits, token_qubits, source, operations @ ..] = args else {
        return Err("usage: numerics qstate memory_qubits token_qubits zero|amplitudes.bin [norm|renormalize|probability:Q|project:Q:0|project:Q:1|reset:TOKEN|read:START:END|rx:Q:ANGLE|ry:Q:ANGLE|rz:Q:ANGLE|cz:A:B|rzz:A:B:ANGLE|circuit:PATH|circuit-inverse:PATH|decode:SEED|same:COUNT:IDS:PATH]...".into());
    };
    let (memory_qubits, token_qubits) = (memory_qubits.parse()?, token_qubits.parse()?);
    let mut state = match source.as_str() {
        "zero" => QuantumState::zero(memory_qubits, token_qubits)?,
        path => QuantumState::from_amplitudes(memory_qubits, token_qubits, &amplitude_file(path)?)?,
    };
    let mut sampler = BornSampler::new(0);
    for operation in operations {
        let result = match operation.strip_prefix("decode:") {
            Some(fields) => run_decode(&mut state, &mut sampler, fields),
            None => run_operation(&mut state, operation),
        };
        match result {
            Ok(result) => println!("{operation} {result}"),
            Err(error) => println!("{operation} error {error}"),
        }
    }
    Ok(())
}

fn amplitude_file(path: &str) -> Result<Vec<[f32; 2]>, Box<dyn Error>> {
    let bytes = unsafe { Mmap::map(&File::open(path)?)? };
    let (floats, _) = bytes.as_chunks::<4>();
    let (pairs, _) = floats.as_chunks::<2>();
    let amplitude = |[re, im]: &[[u8; 4]; 2]| [f32::from_le_bytes(*re), f32::from_le_bytes(*im)];
    Ok(pairs.iter().map(amplitude).collect())
}

fn run_operation(state: &mut QuantumState, operation: &str) -> Result<String, Box<dyn Error>> {
    if let Some(path) = operation.strip_prefix("circuit:") {
        return Circuit::load(Path::new(path))?
            .apply(state)
            .map(|()| "ok".to_string());
    }
    if let Some(path) = operation.strip_prefix("circuit-inverse:") {
        return Circuit::load(Path::new(path))?
            .apply_inverse(state)
            .map(|()| "ok".to_string());
    }
    let fields: Vec<&str> = operation.split(':').collect();
    match fields[..] {
        ["norm"] => Ok(format!("{:e}", state.norm_squared()?)),
        ["renormalize"] => state.renormalize().map(|()| "ok".to_string()),
        ["probability", qubit] => Ok(format!("{:e}", state.probability_one(qubit.parse()?)?)),
        ["project", qubit, value] => state
            .project(qubit.parse()?, value == "1")
            .map(|()| "ok".to_string()),
        ["reset", token] => state
            .reset_measured_token(token.parse()?)
            .map(|()| "ok".to_string()),
        ["rx", qubit, angle] => state
            .rx(qubit.parse()?, angle.parse()?)
            .map(|()| "ok".to_string()),
        ["ry", qubit, angle] => state
            .ry(qubit.parse()?, angle.parse()?)
            .map(|()| "ok".to_string()),
        ["rz", qubit, angle] => state
            .rz(qubit.parse()?, angle.parse()?)
            .map(|()| "ok".to_string()),
        ["cz", first, second] => state
            .cz(first.parse()?, second.parse()?)
            .map(|()| "ok".to_string()),
        ["rzz", first, second, angle] => state
            .rzz(first.parse()?, second.parse()?, angle.parse()?)
            .map(|()| "ok".to_string()),
        ["read", start, end] => Ok(hex(&state.read_amplitudes(start.parse()?..end.parse()?)?)),
        _ => Err("unknown operation".into()),
    }
}

fn run_decode(
    state: &mut QuantumState,
    sampler: &mut BornSampler,
    fields: &str,
) -> Result<String, Box<dyn Error>> {
    let [seed, count, ids, path] = fields.splitn(4, ':').collect::<Vec<_>>()[..] else {
        return Err("decode needs SEED|same:COUNT:IDS:PATH".into());
    };
    if seed != "same" {
        *sampler = BornSampler::new(seed.parse()?);
    }
    let prompt = ids
        .split(',')
        .filter(|id| !id.is_empty())
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    let circuit = Circuit::load(Path::new(path))?;
    Ok(
        match decode(&circuit, state, &prompt, count.parse()?, sampler)? {
            DecodeOutcome::Complete(output) => format!("complete {}", transcript(&output)),
            DecodeOutcome::ImpossiblePrompt {
                accepted,
                index,
                id,
            } => format!("impossible index={index} id={id} {}", transcript(&accepted)),
        },
    )
}

fn transcript(output: &DecodeOutput) -> String {
    let scores = |tokens: &[TokenScore]| {
        tokens
            .iter()
            .map(|token| {
                format!(
                    "{}/{:e}/{:e}",
                    token.id, token.probability, token.log_probability
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    format!(
        "prompt={} generated={} prompt_log={:e} generated_log={:e}",
        scores(&output.prompt),
        scores(&output.generated),
        output.prompt_log_probability,
        output.generated_log_probability
    )
}

fn hex(amplitudes: &[[f32; 2]]) -> String {
    let little_endian = |component: &f32| format!("{:08x}", component.to_bits().swap_bytes());
    amplitudes
        .as_flattened()
        .iter()
        .map(little_endian)
        .collect()
}
