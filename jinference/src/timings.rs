use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;

static ON: AtomicBool = AtomicBool::new(false);
static CONTEXT: OnceLock<Arc<CudaContext>> = OnceLock::new();
static RECORD: Mutex<Record> = Mutex::new(Record::new());

#[derive(Clone, Copy)]
pub enum Stage {
    Tokenize,
    PrefillTarget,
    PrefillDraft,
    DraftForward,
    Drafting,
    Lookup,
    Verify,
    Accept,
    Bookkeeping,
    Print,
}

const STAGE_COUNT: usize = Stage::Print as usize + 1;
const LABELS: [&str; STAGE_COUNT] = [
    "chat template + tokenize",
    "prefill target",
    "prefill draft",
    "draft context entries",
    "drafting (DSpark block)",
    "lookup proposal",
    "target verify forward",
    "accept / sampling",
    "round bookkeeping",
    "detokenize + print",
];
const FIRST_DECODE_STAGE: usize = Stage::DraftForward as usize;

struct Record {
    launched: Option<Instant>,
    startup: Vec<(&'static str, Duration)>,
    startup_charged: Duration,
    stage_time: [Duration; STAGE_COUNT],
    stage_wait: [Duration; STAGE_COUNT],
    passes: usize,
    pass_verify: Duration,
    widths: BTreeMap<usize, (usize, Duration)>,
    positions: Vec<(usize, usize)>,
    decode_wall: Duration,
    decode_tokens: usize,
}

impl Record {
    const fn new() -> Self {
        Self {
            launched: None,
            startup: Vec::new(),
            startup_charged: Duration::ZERO,
            stage_time: [Duration::ZERO; STAGE_COUNT],
            stage_wait: [Duration::ZERO; STAGE_COUNT],
            passes: 0,
            pass_verify: Duration::ZERO,
            widths: BTreeMap::new(),
            positions: Vec::new(),
            decode_wall: Duration::ZERO,
            decode_tokens: 0,
        }
    }
}

pub fn enable() {
    ON.store(true, Ordering::Relaxed);
    record().launched = Some(Instant::now());
}

fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

fn record() -> MutexGuard<'static, Record> {
    RECORD.lock().expect("no thread panics holding RECORD")
}

pub fn watch(context: &Arc<CudaContext>) {
    if on() {
        CONTEXT.get_or_init(|| context.clone());
    }
}

fn sync() -> Duration {
    let start = Instant::now();
    if let Some(context) = CONTEXT.get() {
        context
            .synchronize()
            .expect("synchronize the GPU for --timings");
    }
    start.elapsed()
}

pub struct Timer(Option<(Instant, Duration)>);

pub fn start() -> Timer {
    if !on() {
        return Timer(None);
    }
    sync();
    let charged = record().startup_charged;
    Timer(Some((Instant::now(), charged)))
}

impl Timer {
    pub fn stop(self, stage: Stage) {
        let Some((start, _)) = self.0 else {
            return;
        };
        let wait = sync();
        let elapsed = start.elapsed();
        let mut record = record();
        record.stage_time[stage as usize] += elapsed;
        record.stage_wait[stage as usize] += wait;
        if let Stage::Verify = stage {
            record.pass_verify += elapsed;
        }
    }

    pub fn lap(&mut self, stage: Stage) {
        if let Some((_, charged)) = self.0 {
            Timer(self.0).stop(stage);
            self.0 = Some((Instant::now(), charged));
        }
    }

    pub fn stop_startup(self, name: &'static str) {
        let Some((start, charged_before)) = self.0 else {
            return;
        };
        sync();
        let elapsed = start.elapsed();
        let mut record = record();
        let own = elapsed.saturating_sub(record.startup_charged - charged_before);
        record.startup_charged += own;
        match record.startup.iter_mut().find(|(step, _)| *step == name) {
            Some((_, total)) => *total += own,
            None => record.startup.push((name, own)),
        }
    }
}

pub fn pass(width: usize, accepted: usize) {
    if !on() {
        return;
    }
    let depth = width - 1;
    let mut record = record();
    count_pass(&mut record, width);
    if record.positions.len() < depth {
        record.positions.resize(depth, (0, 0));
    }
    for (index, position) in record.positions[..depth].iter_mut().enumerate() {
        position.0 += 1;
        position.1 += usize::from(index < accepted);
    }
}

pub fn batch_step(lanes: usize) {
    if on() {
        count_pass(&mut record(), lanes);
    }
}

fn count_pass(record: &mut Record, width: usize) {
    record.passes += 1;
    let verify = std::mem::take(&mut record.pass_verify);
    let entry = record.widths.entry(width).or_default();
    entry.0 += 1;
    entry.1 += verify;
}

pub fn decode_finished(wall: Duration, tokens: usize) {
    if on() {
        let mut record = record();
        record.decode_wall = wall;
        record.decode_tokens = tokens;
    }
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

pub fn report_startup() {
    if !on() {
        return;
    }
    let record = record();
    let total = record
        .launched
        .expect("enable runs before report_startup")
        .elapsed();
    eprintln!("timings on: stages are synced, total tok/s is slightly lower");
    eprintln!("startup:");
    let taken = record
        .startup
        .iter()
        .filter(|(_, time)| milliseconds(*time) >= 0.05);
    for (name, time) in taken {
        eprintln!("  {name:<34} {:>9.1} ms", milliseconds(*time));
    }
    let other = total.saturating_sub(record.startup_charged);
    eprintln!("  {:<34} {:>9.1} ms", "other", milliseconds(other));
    eprintln!("  {:<34} {:>9.1} ms", "total to Ready", milliseconds(total));
}

pub fn report_reply() {
    if !on() {
        return;
    }
    let mut record = record();
    eprintln!("timings (stages synced, tok/s slightly lower):");
    let prompt_stages = LABELS.iter().zip(&record.stage_time);
    for (label, time) in prompt_stages.take(FIRST_DECODE_STAGE) {
        eprintln!("  {label:<28} {:>9.1} ms", milliseconds(*time));
    }
    print_decode_stages(&record);
    print_widths(&record);
    print_positions(&record);
    *record = Record::new();
}

fn print_decode_stages(record: &Record) {
    let wall = record.decode_wall;
    let passes = record.passes.max(1) as f64;
    eprintln!(
        "  decode: {:.1} ms wall, {} passes, {:.2} tokens/pass",
        milliseconds(wall),
        record.passes,
        record.decode_tokens as f64 / passes
    );
    eprintln!(
        "    {:<28} {:>9} {:>7} {:>8} {:>9}",
        "stage", "total ms", "% wall", "ms/pass", "GPU wait"
    );
    let mut staged = Duration::ZERO;
    let stages = LABELS
        .iter()
        .zip(&record.stage_time)
        .zip(&record.stage_wait);
    for ((label, &time), &wait) in stages.skip(FIRST_DECODE_STAGE) {
        staged += time;
        print_stage_row(label, time, wait, wall, passes);
    }
    let other = wall.saturating_sub(staged);
    print_stage_row("other", other, Duration::ZERO, wall, passes);
}

fn print_stage_row(label: &str, time: Duration, wait: Duration, wall: Duration, passes: f64) {
    let share = 100.0 * time.as_secs_f64() / wall.as_secs_f64().max(f64::MIN_POSITIVE);
    eprintln!(
        "    {label:<28} {:>9.1} {:>6.1}% {:>8.3} {:>9.1}",
        milliseconds(time),
        share,
        milliseconds(time) / passes,
        milliseconds(wait)
    );
}

fn print_widths(record: &Record) {
    eprintln!("  verify width  passes  mean verify ms");
    for (width, (count, time)) in &record.widths {
        eprintln!(
            "  {width:>12}  {count:>6}  {:>14.3}",
            milliseconds(*time) / *count as f64
        );
    }
}

fn print_positions(record: &Record) {
    if record.positions.is_empty() {
        return;
    }
    eprintln!("  guess  proposed  accepted  rate");
    for (index, (proposed, accepted)) in record.positions.iter().enumerate() {
        eprintln!(
            "  {:>5}  {proposed:>8}  {accepted:>8}  {:>4.0}%",
            index + 1,
            100.0 * *accepted as f64 / *proposed as f64
        );
    }
}
