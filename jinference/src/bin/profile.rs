#[allow(dead_code)]
#[path = "../cli/mod.rs"]
mod cli;

use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::error::Error;
use std::ffi::CStr;
use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use cudarc::cupti::result::{activity, CuptiError};
use cudarc::cupti::sys::{self, CUptiResult, CUpti_ActivityKind};
use cudarc::driver;
use jinference::model::set_verbose;
use jinference::timings;
use jinference::tokenizer::decode::Decoder;
use jinference::tokenizer::loader::load;
use jinference::weightloader::qwen3::Qwen3;

use cli::args::{parse_args, Args};
use cli::prompt::PromptEncoder;
use cli::session::Session;

const BUFFER_BYTES: usize = 8 << 20;
const BUFFER_ALIGN: usize = 8;
const KERNEL_ACTIVITY: CUpti_ActivityKind =
    CUpti_ActivityKind::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;

#[derive(Default)]
struct Kernels {
    by_name: HashMap<(u32, String), (usize, u64)>,
    first_start: u64,
    last_end: u64,
}

static KERNELS: Mutex<Option<Kernels>> = Mutex::new(None);

struct Phase {
    wall: Duration,
    kernels: Kernels,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    if args.interactive || args.batch_prompts.is_some() {
        return Err("profile runs --prompt or --prompt-file replies".into());
    }
    if args.timings {
        timings::enable();
    }
    set_verbose(args.verbose);
    let tokenizer = load(Path::new(&args.tokenizer))?;
    let encoder = PromptEncoder::new(&tokenizer);
    let decoder = Decoder::new(&tokenizer.model.vocab, &tokenizer.added_tokens);
    let qwen3 = Qwen3::load(Path::new(&args.model))?;
    let prompts = encode_prompts(&encoder, &args)?;
    let max_prompt = prompts
        .iter()
        .map(Vec::len)
        .max()
        .expect("parse_args requires a prompt");
    let mut session = Session::new(&args, &tokenizer, &qwen3, max_prompt)?;
    activity::register_callbacks(Some(buffer_requested), Some(buffer_complete))?;
    for prompt_ids in &prompts {
        for _ in 0..args.repeat {
            profile_reply(&mut session, &args, &decoder, prompt_ids)?;
        }
    }
    Ok(())
}

fn encode_prompts(encoder: &PromptEncoder, args: &Args) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    let mut prompts = Vec::new();
    for prompt in &args.prompts {
        prompts.push(encoder.encode_prompt(prompt, args.raw)?);
    }
    Ok(prompts)
}

fn profile_reply(
    session: &mut Session,
    args: &Args,
    decoder: &Decoder,
    prompt_ids: &[u32],
) -> Result<(), Box<dyn Error>> {
    let mut sampler = args.sampler();
    let mut history = prompt_ids.to_vec();
    session.reset();
    let mut prompt = None;
    let mut started = start_recording()?;
    let summary = session.reply(&mut sampler, decoder, &mut history, &mut |_text| {
        if prompt.is_none() {
            prompt = Some(stop_recording(started).map_err(io::Error::other)?);
            started = start_recording().map_err(io::Error::other)?;
        }
        Ok(true)
    })?;
    let decode = stop_recording(started)?;
    let prompt = prompt.ok_or("the reply printed no text")?;
    print_phase("prompt", prompt_ids.len(), prompt);
    print_phase("decode", summary.generated - 1, decode);
    Ok(())
}

fn start_recording() -> Result<Instant, CuptiError> {
    *KERNELS.lock().expect("no thread panics holding KERNELS") = Some(Kernels::default());
    activity::enable(KERNEL_ACTIVITY)?;
    Ok(Instant::now())
}

fn stop_recording(started: Instant) -> Result<Phase, CuptiError> {
    let wall = started.elapsed();
    activity::flush_all(1)?;
    activity::disable(KERNEL_ACTIVITY)?;
    let kernels = KERNELS
        .lock()
        .expect("no thread panics holding KERNELS")
        .take()
        .expect("start_recording ran first");
    Ok(Phase { wall, kernels })
}

fn print_phase(name: &str, tokens: usize, phase: Phase) {
    let per_token = |nanoseconds: f64| nanoseconds / tokens as f64;
    let mut rows: Vec<_> = phase.kernels.by_name.into_iter().collect();
    rows.sort_by_key(|(_, (_, total))| std::cmp::Reverse(*total));
    let busy: u64 = rows.iter().map(|(_, (_, total))| total).sum();
    let span = phase
        .kernels
        .last_end
        .saturating_sub(phase.kernels.first_start);
    println!(
        "{name}: {tokens} tokens, per token: wall {:.3} ms, kernel time {:.3} ms, first-to-last kernel {:.3} ms",
        per_token(phase.wall.as_secs_f64() * 1e9) / 1e6,
        per_token(busy as f64) / 1e6,
        per_token(span as f64) / 1e6
    );
    println!("stream,kernel,launches_per_token,us_per_token,us_per_launch,percent");
    for ((stream, kernel), (launches, total)) in rows {
        println!(
            "{stream},{kernel},{:.2},{:.1},{:.2},{:.1}",
            launches as f64 / tokens as f64,
            per_token(total as f64) / 1e3,
            total as f64 / 1e3 / launches as f64,
            total as f64 * 100.0 / busy as f64
        );
    }
}

fn buffer_layout() -> Layout {
    Layout::from_size_align(BUFFER_BYTES, BUFFER_ALIGN).expect("BUFFER_ALIGN is a power of two")
}

extern "C" fn buffer_requested(buffer: *mut *mut u8, size: *mut usize, max_records: *mut usize) {
    unsafe {
        *buffer = alloc(buffer_layout());
        *size = BUFFER_BYTES;
        *max_records = 0;
    }
}

extern "C" fn buffer_complete(
    _context: driver::sys::CUcontext,
    _stream: u32,
    buffer: *mut u8,
    _size: usize,
    valid: usize,
) {
    let mut kernels = KERNELS.lock().expect("no thread panics holding KERNELS");
    let mut record: *mut sys::CUpti_Activity = std::ptr::null_mut();
    loop {
        match unsafe { activity::get_next_record(buffer, valid, &mut record) } {
            Err(CuptiError(CUptiResult::CUPTI_ERROR_MAX_LIMIT_REACHED)) => break,
            Err(error) => panic!("CUPTI record: {error:?}"),
            Ok(()) => {}
        }
        if unsafe { (*record).kind } != KERNEL_ACTIVITY {
            continue;
        }
        let kernel = unsafe { &*(record as *const sys::CUpti_ActivityKernel9) };
        let name = unsafe { CStr::from_ptr(kernel.name) }
            .to_string_lossy()
            .into_owned();
        if let Some(kernels) = kernels.as_mut() {
            let (start, end, stream) = (kernel.start, kernel.end, kernel.streamId);
            let entry = kernels.by_name.entry((stream, name)).or_default();
            entry.0 += 1;
            entry.1 += end - start;
            if kernels.first_start == 0 || start < kernels.first_start {
                kernels.first_start = start;
            }
            kernels.last_end = kernels.last_end.max(end);
        }
    }
    unsafe { dealloc(buffer, buffer_layout()) };
}
