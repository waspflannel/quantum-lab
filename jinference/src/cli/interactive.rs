use std::error::Error;
use std::io::{self, BufRead};
use std::path::Path;

use jinference::timings::{self, Stage};
use jinference::tokenizer::decode::Decoder;

use super::args::Args;
use super::console::{self, Console};
use super::prompt::PromptEncoder;
use super::session::{ReplySummary, Session};

const BLOCK_FENCE: &str = "\"\"\"";

const HELP: &str =
    "/reset clears the conversation, /exit quits. End a line with \\ to continue it, \
or put \"\"\" alone on a line to start and end a block; a multi-line paste is one turn.";

pub fn announce_loading(model_path: &str) {
    let stem = Path::new(model_path)
        .file_stem()
        .map_or(model_path.into(), |stem| stem.to_string_lossy());
    let name = stem.rsplit_once("-Q").map_or(&*stem, |(name, _)| name);
    println!("Loading {name}...");
}

pub fn run(
    session: &mut Session,
    encoder: &PromptEncoder,
    decoder: &Decoder,
    args: &Args,
) -> Result<(), Box<dyn Error>> {
    let mut console = Console::open();
    console::catch_ctrl_c();
    console.write(&format!(
        "Ready. {} tokens of context.\n",
        session.limits.context
    ))?;
    console.grey(&format!("{HELP}\n"))?;
    console::discard_typed_input();
    let mut input = io::stdin().lock();
    let mut history = Vec::new();
    loop {
        console.prompt("\nYou> ")?;
        let Some(message) = read_turn(&mut input, &mut console)? else {
            break;
        };
        match message.trim() {
            "" => {}
            "/exit" | "/quit" => break,
            "/reset" => {
                session.reset();
                history.clear();
                console.grey("conversation cleared\n")?;
            }
            text => {
                let (text, thinking) = split_think_suffix(text);
                let timer = timings::start();
                let turn = turn_tokens(encoder, text, thinking, history.is_empty())?;
                timer.stop(Stage::Tokenize);
                if !session.limits.fits(history.len() + turn.len()) {
                    console.grey(&format!(
                        "the conversation is full ({} of {} tokens); /reset to start over\n",
                        history.len(),
                        session.limits.context
                    ))?;
                    continue;
                }
                history.extend(turn);
                reply(session, &mut console, decoder, args, &mut history)?;
            }
        }
    }
    Ok(())
}

fn reply(
    session: &mut Session,
    console: &mut Console,
    decoder: &Decoder,
    args: &Args,
    history: &mut Vec<u32>,
) -> Result<(), Box<dyn Error>> {
    console.write("\n")?;
    let mut view = ReplyView::new(console);
    let mut sampler = args.sampler();
    console::start_reply();
    let summary = session.reply(&mut sampler, decoder, history, &mut |text| {
        view.show(text)?;
        Ok(!console::stop_requested())
    });
    console::end_reply();
    let summary = summary?;
    view.end_line()?;
    let line = summary_line(&summary, history.len(), session.limits.context);
    console.grey(&format!("\n{line}\n"))?;
    timings::report_reply();
    Ok(())
}

fn summary_line(summary: &ReplySummary, context_used: usize, context: usize) -> String {
    let mut line = format!(
        "{} tokens, {:.1} tok/s",
        summary.generated, summary.decode_tokens_per_second
    );
    if let Some(acceptance) = summary.acceptance {
        line.push_str(&format!(", {:.0}% accepted", acceptance * 100.0));
    }
    line.push_str(&format!(", context {context_used} of {context}"));
    if console::stop_requested() {
        line.push_str(", stopped");
    }
    line
}

#[derive(PartialEq)]
enum Part {
    Answer,
    Thinking,
}

struct ReplyView<'c> {
    console: &'c mut Console,
    part: Part,
    skip_newlines: bool,
    at_line_start: bool,
}

impl<'c> ReplyView<'c> {
    fn new(console: &'c mut Console) -> Self {
        Self {
            console,
            part: Part::Answer,
            skip_newlines: false,
            at_line_start: true,
        }
    }

    fn show(&mut self, mut text: &str) -> io::Result<()> {
        loop {
            let tag = match self.part {
                Part::Answer => "<think>",
                Part::Thinking => "</think>",
            };
            let Some((before, after)) = text.split_once(tag) else {
                return self.write_part(text);
            };
            self.write_part(before)?;
            self.switch_part()?;
            text = after;
        }
    }

    fn switch_part(&mut self) -> io::Result<()> {
        if self.part == Part::Answer {
            self.part = Part::Thinking;
            self.console.grey("thinking...")?;
            self.at_line_start = false;
        } else {
            self.part = Part::Answer;
            self.end_line()?;
            self.console.write("\n")?;
            self.skip_newlines = true;
        }
        Ok(())
    }

    fn write_part(&mut self, mut text: &str) -> io::Result<()> {
        if self.skip_newlines {
            text = text.trim_start_matches(['\r', '\n']);
            self.skip_newlines = text.is_empty();
        }
        if text.is_empty() {
            return Ok(());
        }
        self.at_line_start = text.ends_with('\n');
        match self.part {
            Part::Answer => self.console.write(text),
            Part::Thinking => self.console.grey(text),
        }
    }

    fn end_line(&mut self) -> io::Result<()> {
        if !self.at_line_start {
            self.console.write("\n")?;
            self.at_line_start = true;
        }
        Ok(())
    }
}

fn read_turn(input: &mut impl BufRead, console: &mut Console) -> io::Result<Option<String>> {
    let Some(mut line) = read_line(input)? else {
        return Ok(None);
    };
    if line.trim() == BLOCK_FENCE {
        return read_block(input, console).map(Some);
    }
    let mut lines = Vec::new();
    loop {
        let continued = line.ends_with('\\');
        if continued {
            line.pop();
            console.grey("... ")?;
        }
        lines.push(line);
        if !continued && !console::paste_pending() {
            break;
        }
        match read_line(input)? {
            Some(next) => line = next,
            None => break,
        }
    }
    Ok(Some(lines.join("\n")))
}

fn read_block(input: &mut impl BufRead, console: &mut Console) -> io::Result<String> {
    let mut lines = Vec::new();
    loop {
        console.grey("... ")?;
        match read_line(input)? {
            Some(line) if line.trim() != BLOCK_FENCE => lines.push(line),
            _ => return Ok(lines.join("\n")),
        }
    }
}

fn read_line(input: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    if input.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let end = line.trim_end_matches(['\r', '\n']).len();
    line.truncate(end);
    Ok(Some(line))
}

fn split_think_suffix(message: &str) -> (&str, bool) {
    if let Some(text) = message.strip_suffix("/no_think") {
        return (text.trim_end(), false);
    }
    match message.strip_suffix("/think") {
        Some(text) => (text.trim_end(), true),
        None => (message, false),
    }
}

fn turn_tokens(
    encoder: &PromptEncoder,
    message: &str,
    thinking: bool,
    first: bool,
) -> Result<Vec<u32>, Box<dyn Error>> {
    if first {
        return encoder.encode_user_turn(message, thinking);
    }
    let mut text =
        format!("<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n");
    if !thinking {
        text.push_str("<think>\n\n</think>\n\n");
    }
    Ok(encoder.encode_text(&text))
}
