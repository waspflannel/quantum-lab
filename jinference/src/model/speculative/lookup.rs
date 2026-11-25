use std::ops::RangeInclusive;

use rustc_hash::FxHashMap;

const DECAY: f64 = 0.9;
const PRIOR_HITS: f64 = 1.0;
const PRIOR_MISSES: f64 = 3.0;
const MINIMUM: f64 = 0.01;
const MAXIMUM: f64 = 0.97;
const MATCH_FLOOR: usize = 8;
const MATCH_LIMIT: usize = 128;
const BEATS_BLOCK: f64 = 0.9;

pub(super) struct Proposal {
    pub tokens: Vec<u32>,
    pub beats_block: bool,
}

#[derive(Default)]
pub(super) struct Lookup {
    indexed: Vec<usize>,
    continuations: FxHashMap<Vec<u32>, usize>,
    hits: f64,
    misses: f64,
    proposed: Vec<u32>,
}

impl Lookup {
    pub fn propose(
        &mut self,
        history: &[u32],
        widths: RangeInclusive<usize>,
        limit: usize,
    ) -> Proposal {
        self.proposed.clear();
        let mut proposal = Proposal {
            tokens: Vec::new(),
            beats_block: false,
        };
        if *widths.end() == 0 || limit == 0 {
            return proposal;
        }
        let Some((width, start)) = self.matching_continuation(history, widths) else {
            return proposal;
        };
        let mut matched = width;
        while matched < MATCH_LIMIT
            && matched < start
            && history[start - 1 - matched] == history[history.len() - 1 - matched]
        {
            matched += 1;
        }
        let copied = matched.saturating_sub(MATCH_FLOOR) as f64;
        let probability = (self.hits + PRIOR_HITS + copied)
            / (self.hits + self.misses + PRIOR_HITS + PRIOR_MISSES + copied);
        let probability = probability.clamp(MINIMUM, MAXIMUM);
        proposal.tokens = history[start..(start + limit).min(history.len())].to_vec();
        proposal.beats_block = probability >= BEATS_BLOCK;
        self.proposed.clone_from(&proposal.tokens);
        proposal
    }

    fn matching_continuation(
        &mut self,
        history: &[u32],
        widths: RangeInclusive<usize>,
    ) -> Option<(usize, usize)> {
        self.indexed.resize(*widths.end() + 1, 0);
        for width in widths.rev() {
            if history.len() <= width {
                continue;
            }
            let indexed = &mut self.indexed[width];
            while *indexed + width < history.len() {
                let end = *indexed + width;
                self.continuations
                    .insert(history[*indexed..end].to_vec(), end);
                *indexed += 1;
            }
            let suffix = &history[history.len() - width..];
            if let Some(&start) = self.continuations.get(suffix) {
                return Some((width, start));
            }
        }
        None
    }

    pub fn observe(&mut self, committed: &[u32]) {
        if self.proposed.is_empty() {
            return;
        }
        let compared = self.proposed.len().min(committed.len());
        let hits = (0..compared)
            .take_while(|&index| self.proposed[index] == committed[index])
            .count();
        self.hits = DECAY * self.hits + hits as f64;
        self.misses = DECAY * self.misses + f64::from(u8::from(hits < compared));
        self.proposed.clear();
    }
}
