use std::collections::VecDeque;
use std::error::Error;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use jinference::model::{
    fit_context, pruned_vocab, DSpark, Footprint, MemoryOptions, Model, Sampler, Speculation,
    MAX_VERIFY,
};
use jinference::timings::{self, Stage};
use jinference::tokenizer::decode::Decoder;
use jinference::tokenizer::loader::Tokenizer;
use jinference::weightloader::qwen3::Qwen3;

use super::args::Args;

pub const IM_END: u32 = 151645;
pub const END_OF_TEXT: u32 = 151643;

#[derive(Clone, Copy)]
pub struct Limits {
    max_tokens: Option<usize>,
    pub context: usize,
    scratch: usize,
}

impl Limits {
    fn capped(&self, generated: usize) -> bool {
        self.max_tokens.is_some_and(|tokens| generated >= tokens)
    }

    fn full(&self, history: usize, streaming: bool) -> bool {
        !streaming && history - 1 + self.scratch > self.context
    }

    fn remaining(&self, generated: usize) -> usize {
        self.max_tokens
            .map_or(usize::MAX, |tokens| tokens - generated)
    }

    pub fn fits(&self, tokens: usize) -> bool {
        tokens + self.scratch <= self.context
    }
}

pub struct Session<'a> {
    speculation: Option<Speculation>,
    model: Model<'a>,
    pub limits: Limits,
    report: bool,
}

pub struct ReplySummary {
    pub generated: usize,
    pub decode_tokens_per_second: f64,
    pub acceptance: Option<f64>,
}

impl<'a> Session<'a> {
    pub fn new(
        args: &Args,
        tokenizer: &Tokenizer,
        qwen3: &'a Qwen3,
        max_prompt: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let active = args.speculates();
        let scratch = if active { MAX_VERIFY } else { 1 };
        let work_tokens = if active {
            max_prompt.max(MAX_VERIFY)
        } else {
            max_prompt
        };
        let run = RunShape {
            max_prompt,
            work_tokens,
            scratch,
        };
        let head_vocab = head_vocab(args, tokenizer, qwen3)?;
        let head_vocab = head_vocab.as_deref();
        let context = fit_context_for_run(args, qwen3, run, head_vocab)?;
        let limits = Limits {
            max_tokens: args.max_tokens,
            context,
            scratch,
        };
        if args.memory.recent_pages == 0 && !limits.fits(max_prompt) && !args.interactive {
            return Err(format!(
                "a {max_prompt}-token prompt does not fit a {context}-token context"
            )
            .into());
        }
        let memory = MemoryOptions {
            context,
            ..args.memory
        };
        let mut drafter = match &args.draft_model {
            Some(path) => Some(load_dspark(Path::new(path), qwen3, memory, head_vocab)?),
            None => None,
        };
        let model = load_target(args, qwen3, run, memory, drafter.as_mut())?;
        let speculation = active.then(|| Speculation::new(drafter, args.speculative.clone()));
        Ok(Self {
            model,
            speculation,
            limits,
            report: !args.interactive,
        })
    }

    pub fn reply(
        &mut self,
        sampler: &mut Sampler,
        decoder: &Decoder,
        history: &mut Vec<u32>,
        show: &mut dyn FnMut(&str) -> io::Result<bool>,
    ) -> Result<ReplySummary, Box<dyn Error>> {
        let prompt_tokens = history.len() - self.model.cached();
        let prompt_start = Instant::now();
        let next = self.prefill(sampler, history)?;
        let prompt_time = prompt_start.elapsed();
        if self.report {
            eprintln!("TTFT: {:.3} ms", prompt_time.as_secs_f64() * 1000.0);
        }

        self.model.report_kv_memory();
        let decode_start = Instant::now();
        let first = history.len();
        let line_open = self.decode(sampler, decoder, history, next, show)?;
        let decode_time = decode_start.elapsed();
        if self.report && line_open {
            println!();
        }
        let acceptance = self.finish_speculation(history.len());
        self.model.report_kv_memory();
        let generated = history.len() - first;
        let decode_steps = generated.saturating_sub(1);
        let decode_tokens_per_second = decode_steps as f64 / decode_time.as_secs_f64();
        timings::decode_finished(decode_time, decode_steps);
        if self.report {
            eprintln!(
                "prompt: {prompt_tokens} tokens, {:.1} tok/s",
                prompt_tokens as f64 / prompt_time.as_secs_f64()
            );
            eprintln!("decode: {decode_steps} tokens, {decode_tokens_per_second:.1} tok/s");
        }
        Ok(ReplySummary {
            generated,
            decode_tokens_per_second,
            acceptance,
        })
    }

    fn prefill(&mut self, sampler: &mut Sampler, history: &[u32]) -> Result<u32, Box<dyn Error>> {
        let model = &mut self.model;
        match &mut self.speculation {
            Some(speculation) => speculation.prefill(model, history)?,
            None => {
                let timer = timings::start();
                model.feed(history)?;
                timer.stop(Stage::PrefillTarget);
            }
        }
        let timer = timings::start();
        let next = sampler.sample(model)?;
        timer.stop(Stage::PrefillTarget);
        Ok(next)
    }

    fn decode(
        &mut self,
        sampler: &mut Sampler,
        decoder: &Decoder,
        history: &mut Vec<u32>,
        mut next: u32,
        show: &mut dyn FnMut(&str) -> io::Result<bool>,
    ) -> Result<bool, Box<dyn Error>> {
        let first = history.len();
        let mut stream = TextStream::default();
        let mut wanted = true;
        let mut line_open = false;
        let mut round_tokens = VecDeque::new();
        let streaming = self.model.is_streaming();
        while next != IM_END && next != END_OF_TEXT {
            history.push(next);
            let timer = timings::start();
            let text = stream.new_text(decoder, &history[first..]);
            if !text.is_empty() {
                wanted = show(&text)?;
                line_open = !text.ends_with('\n');
            }
            timer.stop(Stage::Print);
            if let Some(token) = round_tokens.pop_front() {
                next = token;
                continue;
            }
            let generated = history.len() - first;
            if !wanted || self.limits.capped(generated) {
                break;
            }
            if self.limits.full(history.len(), streaming) {
                eprintln!("context full at {} tokens", history.len());
                break;
            }
            next = self.emit_round(sampler, history, generated, &mut round_tokens)?;
        }
        Ok(line_open)
    }

    fn emit_round(
        &mut self,
        sampler: &mut Sampler,
        history: &[u32],
        generated: usize,
        round_tokens: &mut VecDeque<u32>,
    ) -> Result<u32, Box<dyn Error>> {
        let model = &mut self.model;
        match &mut self.speculation {
            Some(speculation) => {
                let remaining = self.limits.remaining(generated);
                round_tokens.extend(speculation.step(model, sampler, history, remaining)?);
                Ok(round_tokens
                    .pop_front()
                    .expect("a round emits at least one token"))
            }
            None => {
                let pending = *history.last().expect("history ends in the pending token");
                plain_step(model, sampler, pending)
            }
        }
    }

    fn finish_speculation(&mut self, history_len: usize) -> Option<f64> {
        let speculation = self.speculation.as_mut()?;
        if self.report {
            speculation.report();
        }
        let acceptance = speculation.acceptance();
        speculation.truncate(&mut self.model, history_len);
        acceptance
    }

    pub fn reset(&mut self) {
        self.model.reset();
    }
}

fn added_start(tokenizer: &Tokenizer) -> usize {
    tokenizer
        .added_tokens
        .iter()
        .map(|token| token.id)
        .min()
        .expect("Qwen3 has added tokens") as usize
}

#[derive(Clone, Copy)]
struct RunShape {
    max_prompt: usize,
    work_tokens: usize,
    scratch: usize,
}

fn head_vocab(
    args: &Args,
    tokenizer: &Tokenizer,
    qwen3: &Qwen3,
) -> Result<Option<Vec<u32>>, Box<dyn Error>> {
    match &args.draft_model {
        Some(_) if args.temperature == 0.0 && args.draft_vocab > 0 => Ok(Some(pruned_vocab(
            args.draft_vocab,
            added_start(tokenizer),
            qwen3.config.vocab_size,
        )?)),
        _ => Ok(None),
    }
}

fn fit_context_for_run(
    args: &Args,
    qwen3: &Qwen3,
    run: RunShape,
    head_vocab: Option<&[u32]>,
) -> Result<usize, Box<dyn Error>> {
    let timer = timings::start();
    let footprint = match &args.draft_model {
        Some(path) => DSpark::footprint(Path::new(path), qwen3, args.memory, head_vocab)?,
        None => Footprint::default(),
    };
    let context = match args.ctx_size {
        Some(tokens) => tokens,
        None => {
            let placement = args.placement();
            let fitted = fit_context(
                qwen3,
                &placement,
                run.work_tokens,
                args.memory,
                footprint,
                1,
            )?;
            let needed = run.max_prompt + args.max_tokens.unwrap_or(1024) + run.scratch;
            if fitted < needed {
                eprintln!("context: using {needed} tokens; placement may offload layers");
            }
            fitted.max(needed)
        }
    };
    timer.stop_startup("placement / context fit");
    Ok(context)
}

fn load_target<'a>(
    args: &Args,
    qwen3: &'a Qwen3,
    run: RunShape,
    memory: MemoryOptions,
    drafter: Option<&mut DSpark>,
) -> Result<Model<'a>, Box<dyn Error>> {
    let active = args.speculates();
    let reserved = match (args.max_tokens, args.interactive) {
        (Some(tokens), false) => (run.max_prompt + tokens + run.scratch).min(memory.context),
        _ => memory.context,
    };
    let widest = args.speculative.max_draft + 1;
    let widths: Vec<usize> = if active {
        (1..=widest).collect()
    } else {
        vec![1]
    };
    let timer = timings::start();
    let mut model = Model::new(qwen3, args.placement(), run.work_tokens, memory)?;
    timer.stop_startup("target weights upload + buffers");
    let timer = timings::start();
    model.reserve_cache(reserved)?;
    if let Some(head) = drafter {
        head.attach(model.share_with_head()?);
    }
    timer.stop_startup("KV cache reserve");
    if active {
        model.load_verification(widest)?;
    }
    let timer = timings::start();
    model.prepare_graphs(&widths)?;
    timer.stop_startup("CUDA graph capture + warmup run");
    Ok(model)
}

fn load_dspark(
    path: &Path,
    qwen3: &Qwen3,
    memory: MemoryOptions,
    head_vocab: Option<&[u32]>,
) -> Result<DSpark, Box<dyn Error>> {
    let timer = timings::start();
    let head = DSpark::new(path, qwen3, memory, head_vocab)?;
    timer.stop_startup("draft head load + upload");
    Ok(head)
}

fn plain_step(model: &mut Model, sampler: &mut Sampler, token: u32) -> Result<u32, Box<dyn Error>> {
    let timer = timings::start();
    model.decode(token)?;
    timer.stop(Stage::Verify);
    let timer = timings::start();
    let next = sampler.sample(model)?;
    timer.stop(Stage::Accept);
    timings::pass(1, 0);
    Ok(next)
}

#[derive(Default)]
struct TextStream {
    settled: usize,
    shown: usize,
}

impl TextStream {
    fn new_text(&mut self, decoder: &Decoder, generated: &[u32]) -> String {
        let text = decoder.decode(&generated[self.settled..], true);
        let complete = text.trim_end_matches('\u{FFFD}');
        let new = complete[self.shown..].to_string();
        if complete.len() == text.len() {
            self.settled = generated.len();
            self.shown = 0;
        } else {
            self.shown = complete.len();
        }
        new
    }
}

pub fn print_text(text: &str) -> io::Result<bool> {
    let mut stdout = io::stdout();
    stdout.write_all(text.as_bytes())?;
    stdout.flush()?;
    Ok(true)
}
