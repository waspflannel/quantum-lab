use cudarc::driver::DriverError;

use super::Model;

pub struct Sampler {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rng: SplitMix64,
}

impl Sampler {
    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            min_p,
            rng: SplitMix64::new(seed),
        }
    }

    pub fn sample(&mut self, model: &mut Model) -> Result<u32, DriverError> {
        if self.temperature == 0.0 {
            return model.argmax();
        }
        let probabilities = self.distribution(&model.logits()?);
        Ok(self.draw_probabilities(&probabilities))
    }

    pub fn sample_logits(&mut self, logits: &[f32]) -> u32 {
        let probabilities = self.distribution(logits);
        self.draw_probabilities(&probabilities)
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    pub(super) fn distribution(&self, logits: &[f32]) -> Vec<f32> {
        let mut probabilities = vec![0.0; logits.len()];
        if self.temperature == 0.0 {
            probabilities[crate::cpu::argmax(logits) as usize] = 1.0;
            return probabilities;
        }
        let mut candidates = top_k(logits, self.top_k);
        top_p(&mut candidates, self.top_p);
        min_p(&mut candidates, self.min_p);
        let weights = exp_weights(&candidates, self.temperature);
        let total: f32 = weights.iter().sum();
        for (&(id, _), weight) in candidates.iter().zip(weights) {
            probabilities[id as usize] = weight / total;
        }
        probabilities
    }

    pub(super) fn uniform(&mut self) -> f32 {
        self.rng.next_f32()
    }

    pub(super) fn draw_probabilities(&mut self, probabilities: &[f32]) -> u32 {
        let mut remaining = self.uniform() * probabilities.iter().sum::<f32>();
        let mut last = 0;
        for (id, &probability) in probabilities.iter().enumerate() {
            if probability > 0.0 {
                last = id;
                if remaining < probability {
                    return id as u32;
                }
                remaining -= probability;
            }
        }
        last as u32
    }
}

fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut candidates: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &logit)| (id as u32, logit))
        .collect();
    let highest_first = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
    if k > 0 && k < candidates.len() {
        candidates.select_nth_unstable_by(k - 1, highest_first);
        candidates.truncate(k);
    }
    candidates.sort_unstable_by(highest_first);
    candidates
}

fn top_p(candidates: &mut Vec<(u32, f32)>, p: f32) {
    let weights = exp_weights(candidates, 1.0);
    let target = p * weights.iter().sum::<f32>();
    let mut cumulative = 0.0;
    for (i, weight) in weights.iter().enumerate() {
        cumulative += weight;
        if cumulative >= target {
            candidates.truncate(i + 1);
            return;
        }
    }
}

fn min_p(candidates: &mut Vec<(u32, f32)>, p: f32) {
    let best = candidates[0].1;
    let keep = candidates
        .iter()
        .take_while(|&&(_, logit)| (logit - best).exp() >= p)
        .count();
    candidates.truncate(keep);
}

fn exp_weights(candidates: &[(u32, f32)], temperature: f32) -> Vec<f32> {
    let best = candidates[0].1;
    candidates
        .iter()
        .map(|&(_, logit)| ((logit - best) / temperature).exp())
        .collect()
}

pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}
