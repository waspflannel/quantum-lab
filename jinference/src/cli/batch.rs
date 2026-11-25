use std::error::Error;
use std::time::{Duration, Instant};

use jinference::model::{fit_context, Batch, Footprint, MemoryOptions, Model, Sampler, MAX_VERIFY};
use jinference::timings::{self, Stage};
use jinference::tokenizer::decode::Decoder;
use jinference::weightloader::qwen3::Qwen3;

use super::args::Args;
use super::prompt::PromptEncoder;
use super::session::{END_OF_TEXT, IM_END};

pub fn run(
    args: &Args,
    encoder: &PromptEncoder,
    decoder: &Decoder,
    qwen3: &Qwen3,
    path: &str,
) -> Result<(), Box<dyn Error>> {
    let placement = args.placement();
    let timer = timings::start();
    let prompts = encode_prompts(args, encoder, path)?;
    timer.stop(Stage::Tokenize);
    let lane_count = prompts.len();
    let max_prompt = prompts
        .iter()
        .map(Vec::len)
        .max()
        .ok_or("no prompts in the file")?;
    let work_tokens = max_prompt.max(MAX_VERIFY);
    let context = fit_lane_context(args, qwen3, max_prompt, work_tokens, lane_count)?;
    let memory = MemoryOptions {
        context,
        ..args.memory
    };
    let timer = timings::start();
    let mut model = Model::new(qwen3, placement, work_tokens, memory)?;
    timer.stop_startup("target weights upload + buffers");
    let lane_tokens = match args.max_tokens {
        Some(tokens) => context.min(max_prompt + tokens),
        None => context,
    };
    let timer = timings::start();
    let mut batch = model.new_batch(lane_count, lane_tokens)?;
    timer.stop_startup("KV cache reserve");
    timings::report_startup();
    let mut samplers = lane_samplers(args, lane_count);
    let prompt_start = Instant::now();
    let next = prefill_lanes(&mut model, &mut batch, &mut samplers, &prompts)?;
    let prompt_time = prompt_start.elapsed();
    let decode_start = Instant::now();
    let mut lanes = Lanes {
        next,
        generated: vec![Vec::new(); lane_count],
        finished: vec![None; lane_count],
    };
    loop {
        let step = lanes.next_step(args, &prompts, context, decode_start);
        if step.is_empty() {
            break;
        }
        timed_step(
            &mut model,
            &mut batch,
            &mut samplers,
            &step,
            &mut lanes.next,
        )?;
    }
    let decode_time = decode_start.elapsed();
    let total_steps = report_lanes(decoder, &prompts, &lanes, prompt_time, decode_time);
    timings::decode_finished(decode_time, total_steps);
    timings::report_reply();
    Ok(())
}

fn encode_prompts(
    args: &Args,
    encoder: &PromptEncoder,
    path: &str,
) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    let mut prompts = Vec::new();
    for prompt in read_prompts(path)? {
        prompts.push(encoder.encode_prompt(&prompt, args.raw)?);
    }
    Ok(prompts)
}

fn fit_lane_context(
    args: &Args,
    qwen3: &Qwen3,
    max_prompt: usize,
    work_tokens: usize,
    lanes: usize,
) -> Result<usize, Box<dyn Error>> {
    let context = match args.ctx_size {
        Some(tokens) => tokens,
        None => fit_context(
            qwen3,
            &args.placement(),
            work_tokens,
            args.memory,
            Footprint::default(),
            lanes,
        )?,
    };
    if max_prompt + 1 > context {
        return Err(
            format!("a {max_prompt}-token prompt does not fit a {context}-token lane").into(),
        );
    }
    Ok(context)
}

fn lane_samplers(args: &Args, lane_count: usize) -> Vec<Sampler> {
    (0..lane_count)
        .map(|lane| {
            let seed = args.seed + lane as u64;
            Sampler::new(args.temperature, args.top_k, args.top_p, args.min_p, seed)
        })
        .collect()
}

fn prefill_lanes(
    model: &mut Model,
    batch: &mut Batch,
    samplers: &mut [Sampler],
    prompts: &[Vec<u32>],
) -> Result<Vec<u32>, Box<dyn Error>> {
    let timer = timings::start();
    let mut next = Vec::with_capacity(prompts.len());
    for (lane, ids) in prompts.iter().enumerate() {
        model.batch_prefill(batch, lane, ids)?;
        next.push(samplers[lane].sample(model)?);
    }
    timer.stop(Stage::PrefillTarget);
    Ok(next)
}

struct Lanes {
    next: Vec<u32>,
    generated: Vec<Vec<u32>>,
    finished: Vec<Option<Duration>>,
}

impl Lanes {
    fn next_step(
        &mut self,
        args: &Args,
        prompts: &[Vec<u32>],
        context: usize,
        decode_start: Instant,
    ) -> Vec<(usize, u32)> {
        let mut step = Vec::new();
        for (lane, prompt) in prompts.iter().enumerate() {
            if self.finished[lane].is_some() {
                continue;
            }
            let token = self.next[lane];
            let stopped = token == IM_END || token == END_OF_TEXT;
            if !stopped {
                self.generated[lane].push(token);
            }
            let capped = args
                .max_tokens
                .is_some_and(|tokens| self.generated[lane].len() >= tokens);
            let full = prompt.len() + self.generated[lane].len() >= context;
            if stopped || capped || full {
                self.finished[lane] = Some(decode_start.elapsed());
            } else {
                step.push((lane, token));
            }
        }
        step
    }
}

fn timed_step(
    model: &mut Model,
    batch: &mut Batch,
    samplers: &mut [Sampler],
    step: &[(usize, u32)],
    next: &mut [u32],
) -> Result<(), Box<dyn Error>> {
    let timer = timings::start();
    model.batch_decode(batch, step)?;
    timer.stop(Stage::Verify);
    let timer = timings::start();
    sample_step(model, samplers, step, next)?;
    timer.stop(Stage::Accept);
    timings::batch_step(step.len());
    Ok(())
}

fn sample_step(
    model: &mut Model,
    samplers: &mut [Sampler],
    step: &[(usize, u32)],
    next: &mut [u32],
) -> Result<(), Box<dyn Error>> {
    if samplers[0].is_greedy() {
        let predictions = model.batch_predictions(step.len())?;
        for (&(lane, _), &token) in step.iter().zip(&predictions) {
            next[lane] = token;
        }
    } else {
        for (row, &(lane, _)) in step.iter().enumerate() {
            next[lane] = samplers[lane].sample_logits(&model.batch_logits(row)?);
        }
    }
    Ok(())
}

fn report_lanes(
    decoder: &Decoder,
    prompts: &[Vec<u32>],
    lanes: &Lanes,
    prompt_time: Duration,
    decode_time: Duration,
) -> usize {
    let mut total_steps = 0;
    for (lane, generated) in lanes.generated.iter().enumerate() {
        println!("=== lane {lane} ===");
        println!("{}", decoder.decode(generated, true));
        let steps = generated.len().saturating_sub(1);
        total_steps += steps;
        let seconds = lanes.finished[lane]
            .expect("every lane finished")
            .as_secs_f64()
            .max(f64::MIN_POSITIVE);
        eprintln!(
            "lane {lane}: prompt {} tokens, decode {steps} tokens, {:.1} tok/s",
            prompts[lane].len(),
            steps as f64 / seconds
        );
    }
    let lane_count = prompts.len();
    let prompt_tokens: usize = prompts.iter().map(Vec::len).sum();
    eprintln!(
        "batch: {lane_count} lanes, prompt {prompt_tokens} tokens, {:.1} tok/s",
        prompt_tokens as f64 / prompt_time.as_secs_f64()
    );
    eprintln!(
        "batch: decode {total_steps} tokens, {:.1} tok/s total",
        total_steps as f64 / decode_time.as_secs_f64()
    );
    total_steps
}

fn read_prompts(path: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    if text.trim_start().starts_with('[') {
        return Ok(serde_json::from_str(&text)?);
    }
    Ok(text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::to_string)
        .collect())
}
