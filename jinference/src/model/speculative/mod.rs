mod lookup;

use cudarc::driver::{CudaSlice, DriverError};

use super::weights::Head;
use super::{DSpark, Model, Sampler, MAX_VERIFY};
use crate::timings::{self, Stage};

#[derive(Clone)]
pub struct SpeculativeOptions {
    pub max_draft: usize,
    pub min_draft: usize,
    pub probability_cutoff: f32,
    pub lookup: usize,
}

impl Default for SpeculativeOptions {
    fn default() -> Self {
        Self {
            max_draft: 2,
            min_draft: 1,
            probability_cutoff: 0.5,
            lookup: 0,
        }
    }
}

pub struct Speculation {
    drafter: Option<DSpark>,
    options: SpeculativeOptions,
    proposed: usize,
    accepted: usize,
    passes: usize,
    emitted: usize,
    lookup: lookup::Lookup,
    pending_rows: Vec<i32>,
}

impl Speculation {
    pub fn new(drafter: Option<DSpark>, options: SpeculativeOptions) -> Self {
        Self {
            drafter,
            options,
            proposed: 0,
            accepted: 0,
            passes: 0,
            emitted: 0,
            lookup: lookup::Lookup::default(),
            pending_rows: Vec::new(),
        }
    }

    pub fn prefill(&mut self, target: &mut Model, history: &[u32]) -> Result<(), DriverError> {
        self.proposed = 0;
        self.accepted = 0;
        self.passes = 0;
        self.emitted = 0;
        if target.pos == 0 {
            self.lookup = lookup::Lookup::default();
            self.pending_rows.clear();
        }
        match &mut self.drafter {
            Some(head) => {
                dspark_prefill(head, target, history, &self.pending_rows)?;
                self.pending_rows.clear();
            }
            None => {
                let timer = timings::start();
                target.feed(history)?;
                timer.stop(Stage::PrefillTarget);
            }
        }
        Ok(())
    }

    pub fn truncate(&mut self, target: &mut Model, len: usize) {
        if len >= target.pos {
            return;
        }
        let extra = target.pos - len;
        target.pos = len;
        let kept = self.pending_rows.len().saturating_sub(extra);
        self.pending_rows.truncate(kept);
    }

    pub fn step(
        &mut self,
        target: &mut Model,
        sampler: &mut Sampler,
        history: &[u32],
        remaining: usize,
    ) -> Result<Vec<u32>, DriverError> {
        let pending = *history.last().expect("history ends in the pending token");
        let start = target.pos;
        let limit = self.guess_limit(remaining);
        let guesses = self.propose(target, history, limit)?;
        let output = verify(target, sampler, pending, &guesses, remaining)?;
        self.commit(target, start, &guesses, &output);
        Ok(output)
    }

    fn guess_limit(&self, remaining: usize) -> usize {
        self.options
            .max_draft
            .min(remaining.saturating_sub(1))
            .min(MAX_VERIFY - 1)
    }

    fn propose(
        &mut self,
        target: &Model,
        history: &[u32],
        limit: usize,
    ) -> Result<Vec<u32>, DriverError> {
        let timer = timings::start();
        let width = self.options.lookup;
        let minimum = if self.drafter.is_none() {
            width.min(2)
        } else {
            width
        };
        let lookup = self.lookup.propose(history, minimum..=width, limit);
        timer.stop(Stage::Lookup);
        let lookup_preempts = self.drafter.is_none() || lookup.beats_block;
        let lookup_only = (!lookup.tokens.is_empty() && lookup_preempts) || limit == 0;
        let drafted = self.draft(target, history, limit, !lookup_only)?;
        Ok(if lookup_only { lookup.tokens } else { drafted })
    }

    fn commit(&mut self, target: &mut Model, start: usize, guesses: &[u32], output: &[u32]) {
        let timer = timings::start();
        target.pos = start + output.len();
        self.pending_rows = (0..output.len() as i32).collect();
        self.lookup.observe(output);
        self.proposed += guesses.len();
        self.accepted += output.len() - 1;
        self.passes += 1;
        self.emitted += output.len();
        timer.stop(Stage::Bookkeeping);
        timings::pass(guesses.len() + 1, output.len() - 1);
    }

    fn draft(
        &mut self,
        target: &Model,
        history: &[u32],
        limit: usize,
        drafting: bool,
    ) -> Result<Vec<u32>, DriverError> {
        let Some(head) = &mut self.drafter else {
            return Ok(Vec::new());
        };
        let start = target.pos;
        let rows = std::mem::take(&mut self.pending_rows);
        let first = start - rows.len();
        let features = target.captured_features();
        let mut timer = timings::start();
        head.add_context(features, &rows, first)?;
        target.gpu.stream.join(head.stream())?;
        timer.lap(Stage::DraftForward);
        if !drafting {
            return Ok(Vec::new());
        }
        let pending = *history.last().expect("history ends in the pending token");
        let guesses = dspark_draft(head, pending, start, limit, &self.options)?;
        timer.stop(Stage::Drafting);
        Ok(guesses)
    }

    pub fn acceptance(&self) -> Option<f64> {
        (self.proposed > 0).then(|| self.accepted as f64 / self.proposed as f64)
    }

    pub fn report(&self) {
        let acceptance = self.acceptance().unwrap_or(0.0);
        let per_pass = if self.passes == 0 {
            0.0
        } else {
            self.emitted as f64 / self.passes as f64
        };
        eprintln!(
            "speculation: accepted {}/{} ({:.1}%), {} passes, {:.2} tokens/pass",
            self.accepted,
            self.proposed,
            acceptance * 100.0,
            self.passes,
            per_pass
        );
    }
}

fn dspark_prefill(
    head: &mut DSpark,
    target: &mut Model,
    history: &[u32],
    pending_rows: &[i32],
) -> Result<(), DriverError> {
    let start = target.pos;
    let mut timer = timings::start();
    if !pending_rows.is_empty() {
        let features = target.captured_features();
        head.add_context(features, pending_rows, start - pending_rows.len())?;
        target.gpu.stream.join(head.stream())?;
    }
    timer.lap(Stage::PrefillDraft);
    target.forward_chunks(&history[start..], |target, first, count| {
        timer.lap(Stage::PrefillTarget);
        let rows: Vec<i32> = (0..count as i32).collect();
        head.stream().join(&target.gpu.stream)?;
        let features = target.captured_features();
        head.add_context(features, &rows, start + first)?;
        target.gpu.stream.join(head.stream())?;
        timer.lap(Stage::PrefillDraft);
        Ok(())
    })?;
    timer.stop(Stage::PrefillTarget);
    Ok(())
}

fn verify(
    target: &mut Model,
    sampler: &mut Sampler,
    pending: u32,
    guesses: &[u32],
    remaining: usize,
) -> Result<Vec<u32>, DriverError> {
    let mut timer = timings::start();
    if guesses.is_empty() {
        target.decode(pending)?;
        timer.lap(Stage::Verify);
        let sampled = sampler.sample(target)?;
        timer.stop(Stage::Accept);
        return Ok(vec![sampled]);
    }
    let mut chain = Vec::with_capacity(guesses.len() + 1);
    chain.push(pending);
    chain.extend_from_slice(guesses);
    let output = if sampler.is_greedy() {
        let predictions = target.verify_greedy(&chain)?;
        timer.lap(Stage::Verify);
        accept(guesses, remaining, |row| predictions[row])
    } else {
        let rows = target.verify_rows(&chain)?;
        timer.lap(Stage::Verify);
        accept(guesses, remaining, |row| {
            let probabilities = sampler.distribution(&rows[row]);
            sampler.draw_probabilities(&probabilities)
        })
    };
    timer.stop(Stage::Accept);
    Ok(output)
}

fn accept(guesses: &[u32], limit: usize, mut pick: impl FnMut(usize) -> u32) -> Vec<u32> {
    let mut output = Vec::new();
    loop {
        let row = output.len();
        let token = pick(row);
        output.push(token);
        if row == guesses.len() || guesses[row] != token || output.len() >= limit {
            return output;
        }
    }
}

fn dspark_draft(
    head: &mut DSpark,
    pending: u32,
    start: usize,
    limit: usize,
    options: &SpeculativeOptions,
) -> Result<Vec<u32>, DriverError> {
    let block = head.draft_block(pending, start)?;
    Ok(block
        .into_iter()
        .take(limit)
        .enumerate()
        .take_while(|&(index, (_, accepted))| {
            index < options.min_draft || accepted >= options.probability_cutoff
        })
        .map(|(_, (token, _))| token)
        .collect())
}

impl Model<'_> {
    fn captured_features(&self) -> &CudaSlice<f32> {
        let capture = self.capture.as_ref();
        &capture.expect("a DSpark target captures features").features
    }

    fn verify_rows(&mut self, chain: &[u32]) -> Result<Vec<Vec<f32>>, DriverError> {
        self.run_chain_pass(chain)?;
        let rows = chain.len();
        match &self.head {
            Head::Gpu { .. } => {
                let scores = self.gpu.stream.clone_dtoh(
                    &self
                        .verification_logits
                        .slice(..rows * self.config.vocab_size),
                )?;
                Ok(scores
                    .chunks(self.config.vocab_size)
                    .map(<[f32]>::to_vec)
                    .collect())
            }
            Head::Cpu { .. } => {
                let mut scores = Vec::with_capacity(rows);
                for row in 0..rows {
                    self.row_logits(row)?;
                    scores.push(self.logits()?);
                }
                Ok(scores)
            }
        }
    }

    fn verify_greedy(&mut self, chain: &[u32]) -> Result<Vec<u32>, DriverError> {
        self.run_chain_pass(chain)?;
        match &self.head {
            Head::Gpu { .. } => Ok(self.sampled_ids(0..chain.len())?.to_vec()),
            Head::Cpu { .. } => {
                let mut predictions = Vec::new();
                for row in 0..chain.len() {
                    self.row_logits(row)?;
                    predictions.push(crate::cpu::argmax(&self.host_work.logits));
                }
                Ok(predictions)
            }
        }
    }
}
