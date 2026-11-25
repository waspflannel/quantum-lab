mod cli;

use std::error::Error;
use std::path::Path;

use jinference::model::{set_verbose, PREFILL_CHUNK};
use jinference::timings::{self, Stage};
use jinference::tokenizer::decode::Decoder;
use jinference::tokenizer::loader::load;
use jinference::weightloader::qwen3::Qwen3;

use cli::args::parse_args;
use cli::prompt::PromptEncoder;
use cli::session::{print_text, Session};

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    if args.timings {
        timings::enable();
    }
    set_verbose(args.verbose);
    if args.interactive {
        cli::interactive::announce_loading(&args.model);
    }
    let timer = timings::start();
    let tokenizer = load(Path::new(&args.tokenizer))?;
    let encoder = PromptEncoder::new(&tokenizer);
    let decoder = Decoder::new(&tokenizer.model.vocab, &tokenizer.added_tokens);
    timer.stop_startup("tokenizer load");
    let timer = timings::start();
    let qwen3 = Qwen3::load(Path::new(&args.model))?;
    timer.stop_startup("target GGUF map");
    if let Some(path) = &args.batch_prompts {
        return cli::batch::run(&args, &encoder, &decoder, &qwen3, path);
    }
    let timer = timings::start();
    let mut prompts = Vec::new();
    for prompt in &args.prompts {
        prompts.push(encoder.encode_prompt(prompt, args.raw)?);
    }
    timer.stop(Stage::Tokenize);
    let max_prompt = if args.interactive {
        PREFILL_CHUNK
    } else {
        prompts
            .iter()
            .map(Vec::len)
            .max()
            .expect("parse_args requires a prompt")
    };
    let mut session = Session::new(&args, &tokenizer, &qwen3, max_prompt)?;
    timings::report_startup();
    if args.interactive {
        return cli::interactive::run(&mut session, &encoder, &decoder, &args);
    }
    for prompt_ids in &prompts {
        for _ in 0..args.repeat {
            let mut sampler = args.sampler();
            let mut history = prompt_ids.clone();
            session.reset();
            session.reply(&mut sampler, &decoder, &mut history, &mut print_text)?;
            timings::report_reply();
        }
    }
    Ok(())
}
