use std::error::Error;

use jinference::model::{
    MemoryOptions, PlacementRequest, Sampler, SpeculativeOptions, MAX_VERIFY, PAGE_TOKENS,
};

pub const USAGE: &str =
    "usage: jinference --model <file.gguf> --prompt <text> [--tokenizer <tokenizer.json>] \
[--draft-model dspark-head.safetensors] [--draft-vocab DRAFT_VOCAB (0: full head; else the most frequent tokens)] [--draft-max 2] [--draft-min 1] [--draft-p-min 0.5 (the DSpark confidence head's cut)] [--lookup-ngram 0] [--max-tokens N (default: until EOS or the context is full)] [--ctx-size N (default: as many tokens as fit)] [--batch-prompts file (one prompt per line, or a JSON list)] [--temperature 0] [--top-k 40] [--top-p 0.95] [--min-p 0.05] [--seed 0] [--raw] [--gpu-layers N (llama.cpp -ngl; default: as many as fit)] [--vram-cap MiB] [-ctk f32|f16|q8_0] [-ctv f32|f16|q8_0] [--streaming-window tokens] [--prompt-cache] [--repeat N] [--interactive] [--verbose (placement, live-KV and cache lines)] [--timings (synced per-stage times)] (repeat --prompt or --prompt-file (UTF-8 text) for successive requests; --interactive reads turns from stdin)";

pub struct Args {
    pub model: String,
    pub draft_model: Option<String>,
    pub draft_vocab: usize,
    pub speculative: SpeculativeOptions,
    pub tokenizer: String,
    pub prompts: Vec<String>,
    pub batch_prompts: Option<String>,
    pub repeat: usize,
    pub max_tokens: Option<usize>,
    pub ctx_size: Option<usize>,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub raw: bool,
    pub memory: MemoryOptions,
    pub gpu_layers: Option<usize>,
    pub vram_cap_mib: Option<usize>,
    pub interactive: bool,
    pub verbose: bool,
    pub timings: bool,
}

pub const DRAFT_VOCAB: usize = 16384;

impl Args {
    pub fn placement(&self) -> PlacementRequest {
        PlacementRequest {
            gpu_layers: self.gpu_layers,
            vram_cap_mib: self.vram_cap_mib,
        }
    }

    pub fn sampler(&self) -> Sampler {
        Sampler::new(
            self.temperature,
            self.top_k,
            self.top_p,
            self.min_p,
            self.seed,
        )
    }

    pub fn speculates(&self) -> bool {
        self.draft_model.is_some() || self.speculative.lookup != 0
    }
}

pub fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut args = Args::default();
    read_flags(&mut args, std::env::args().skip(1))?;
    check_args(&args)?;
    Ok(args)
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model: String::new(),
            draft_model: None,
            draft_vocab: DRAFT_VOCAB,
            speculative: SpeculativeOptions::default(),
            tokenizer: "models/tokenizer.json".to_string(),
            prompts: Vec::new(),
            batch_prompts: None,
            repeat: 1,
            max_tokens: None,
            ctx_size: None,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: 0,
            raw: false,
            memory: MemoryOptions::default(),
            gpu_layers: None,
            vram_cap_mib: None,
            interactive: false,
            verbose: false,
            timings: false,
        }
    }
}

fn read_flags(
    args: &mut Args,
    mut words: impl Iterator<Item = String>,
) -> Result<(), Box<dyn Error>> {
    while let Some(flag) = words.next() {
        if let Some(switch) = switch(args, &flag) {
            *switch = true;
            continue;
        }
        let value = words
            .next()
            .ok_or_else(|| format!("{flag} needs a value"))?;
        set_value(args, &flag, value)?;
    }
    Ok(())
}

fn switch<'a>(args: &'a mut Args, flag: &str) -> Option<&'a mut bool> {
    match flag {
        "--prompt-cache" => Some(&mut args.memory.prompt_cache),
        "--interactive" => Some(&mut args.interactive),
        "--verbose" => Some(&mut args.verbose),
        "--timings" => Some(&mut args.timings),
        "--raw" => Some(&mut args.raw),
        _ => None,
    }
}

fn set_value(args: &mut Args, flag: &str, value: String) -> Result<(), Box<dyn Error>> {
    match flag {
        "--cache-type-k" | "-ctk" => args.memory.key = value.parse()?,
        "--cache-type-v" | "-ctv" => args.memory.value = value.parse()?,
        "--streaming-window" => {
            let tokens: usize = value.parse()?;
            if tokens == 0 {
                return Err("--streaming-window must be at least 1 token".into());
            }
            args.memory.recent_pages = tokens.div_ceil(PAGE_TOKENS);
        }
        "--draft-model" => args.draft_model = Some(value),
        "--draft-max" => args.speculative.max_draft = value.parse()?,
        "--draft-vocab" => args.draft_vocab = value.parse()?,
        "--draft-min" => args.speculative.min_draft = value.parse()?,
        "--draft-p-min" => args.speculative.probability_cutoff = value.parse()?,
        "--lookup-ngram" => args.speculative.lookup = value.parse()?,
        "--model" => args.model = value,
        "--tokenizer" => args.tokenizer = value,
        "--prompt" => args.prompts.push(value),
        "--prompt-file" => args.prompts.push(std::fs::read_to_string(value)?),
        "--repeat" => args.repeat = value.parse()?,
        "--max-tokens" => args.max_tokens = Some(value.parse()?),
        "--ctx-size" => args.ctx_size = Some(value.parse()?),
        "--batch-prompts" => args.batch_prompts = Some(value),
        "--temperature" => args.temperature = value.parse()?,
        "--top-k" => args.top_k = value.parse()?,
        "--top-p" => args.top_p = value.parse()?,
        "--min-p" => args.min_p = value.parse()?,
        "--seed" => args.seed = value.parse()?,
        "--gpu-layers" => args.gpu_layers = Some(value.parse()?),
        "--vram-cap" => args.vram_cap_mib = Some(value.parse()?),
        _ => return Err(format!("unknown flag {flag}\n{USAGE}").into()),
    }
    Ok(())
}

fn check_args(args: &Args) -> Result<(), Box<dyn Error>> {
    let no_prompt = args.prompts.is_empty() && args.batch_prompts.is_none() && !args.interactive;
    if args.model.is_empty() || no_prompt || args.prompts.iter().any(String::is_empty) {
        return Err(USAGE.into());
    }
    if args.interactive && (!args.prompts.is_empty() || args.batch_prompts.is_some()) {
        return Err("--interactive reads its prompts from stdin".into());
    }
    if args.batch_prompts.is_some() && args.speculates() {
        return Err("--batch-prompts decodes without speculation".into());
    }
    if args.speculative.max_draft >= MAX_VERIFY
        || args.speculative.min_draft > args.speculative.max_draft
    {
        return Err(format!("draft length requires min <= max < {MAX_VERIFY}").into());
    }
    if args.speculates() && args.memory.recent_pages != 0 {
        return Err(
            "speculation requires full paged KV; StreamingLLM evicts committed pages".into(),
        );
    }
    if args.draft_model.is_some() && args.memory.prompt_cache {
        return Err("a DSpark --draft-model cannot combine with --prompt-cache".into());
    }
    Ok(())
}
