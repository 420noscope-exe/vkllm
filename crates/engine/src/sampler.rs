//! Token sampling.
//!
//! Order follows llama.cpp: repetition penalties, top-k, typical-p, top-p,
//! min-p, temperature, then a weighted random draw. Temperature 0 is greedy.
//! Everything after top-k only sees the top-k candidates, so when top-k is
//! set (or sampling is greedy) the GPU applies the penalties and selects the
//! candidates (`Model::eval_top`) and only those cross to the host;
//! otherwise this runs over all the logits.

use serde::{Deserialize, Serialize};

/// Sampling options with Ollama's names and defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplerParams {
    /// Softmax temperature; 0 is greedy.
    pub temperature: f32,
    /// Keep the k most likely tokens (0: all). 1..=256 runs on the GPU.
    pub top_k: usize,
    /// Nucleus sampling: smallest set with this cumulative probability (1: off).
    pub top_p: f32,
    /// Drop tokens below this fraction of the best token's probability (0: off).
    pub min_p: f32,
    /// Locally typical sampling mass (1: off).
    pub typical_p: f32,
    /// Divides positive (multiplies negative) logits of recent tokens (1: off).
    pub repeat_penalty: f32,
    /// How many recent tokens the penalties look at (`usize::MAX`: the whole context).
    pub repeat_last_n: usize,
    /// Subtracted from the logit of every token present in the window.
    pub presence_penalty: f32,
    /// Subtracted per occurrence in the window.
    pub frequency_penalty: f32,
    /// Random seed (`None`: from the clock).
    pub seed: Option<u64>,
}

impl Default for SamplerParams {
    /// Ollama's defaults.
    fn default() -> Self {
        SamplerParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            typical_p: 1.0,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
        }
    }
}

/// Repetition penalties over a context window, in the form the GPU applies them.
#[derive(Debug, Clone, Default)]
pub struct Penalties {
    /// Distinct penalized tokens with their counts in the window.
    pub counts: Vec<(u32, u32)>,
    /// `repeat_penalty`.
    pub repeat: f32,
    /// `frequency_penalty`.
    pub frequency: f32,
    /// `presence_penalty`.
    pub presence: f32,
}

/// Picks tokens from logits (or GPU-selected candidates) with
/// [`SamplerParams`] and its own random state.
pub struct Sampler {
    /// The options in use.
    pub params: SamplerParams,
    rng: u64,
    cand: Vec<(u32, f32)>,
}

impl Sampler {
    /// A sampler seeded from `params.seed`, else from the clock and process id.
    pub fn new(params: SamplerParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            t.as_nanos() as u64 ^ (std::process::id() as u64) << 32
        });
        Sampler { params, rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, cand: Vec::new() }
    }

    fn uniform(&mut self) -> f32 {
        // splitmix64
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The penalties for the next token given the context so far (empty when
    /// they would change nothing).
    pub fn penalties(&self, recent: &[u32]) -> Penalties {
        let p = &self.params;
        let mut pen = Penalties { counts: Vec::new(), repeat: p.repeat_penalty, frequency: p.frequency_penalty, presence: p.presence_penalty };
        if p.repeat_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0 {
            return pen;
        }
        let window = &recent[recent.len().saturating_sub(p.repeat_last_n)..];
        let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for &t in window {
            *counts.entry(t).or_default() += 1;
        }
        pen.counts = counts.into_iter().collect();
        pen.counts.sort_unstable();
        pen
    }

    /// Applies the penalties for `recent` to unpenalized candidates `top`
    /// (best first) and re-sorts them. Penalties with `repeat_penalty` ≥ 1 and
    /// non-negative presence/frequency only lower logits, so if `top` holds the
    /// best `k + w` unpenalized logits (w = distinct tokens in the penalty
    /// window), the first `k` of the result are exactly the best `k` after
    /// penalties.
    pub fn penalize_top(&self, top: &[(u32, f32)], recent: &[u32]) -> Vec<(u32, f32)> {
        let pen = self.penalties(recent);
        let mut out = top.to_vec();
        if !pen.counts.is_empty() {
            for e in out.iter_mut() {
                if let Ok(i) = pen.counts.binary_search_by_key(&e.0, |c| c.0) {
                    let c = pen.counts[i].1;
                    if e.1 > 0.0 { e.1 /= pen.repeat } else { e.1 *= pen.repeat }
                    e.1 -= c as f32 * pen.frequency + pen.presence;
                }
            }
            out.sort_by(by_logit);
        }
        out
    }

    /// Whether the penalties only ever lower logits (see `penalize_top`), and
    /// how many distinct tokens they can touch (their window).
    pub fn penalty_window(&self) -> Option<usize> {
        let p = &self.params;
        if p.repeat_penalty == 1.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0 {
            return Some(0);
        }
        (p.repeat_penalty >= 1.0 && p.presence_penalty >= 0.0 && p.frequency_penalty >= 0.0).then_some(p.repeat_last_n)
    }

    /// How many of the highest logits (after penalties) `sample_top` needs, or
    /// `None` when sampling needs all of them.
    pub fn candidates_needed(&self) -> Option<usize> {
        let p = &self.params;
        if p.temperature <= 0.0 {
            Some(1)
        } else if p.top_k > 0 && p.top_k <= crate::model::TOP_K_MAX {
            Some(p.top_k)
        } else {
            None
        }
    }

    /// Picks the next token from all the logits. `recent` is the context so far (for penalties).
    pub fn sample(&mut self, logits: &[f32], recent: &[u32]) -> u32 {
        let mut cand = std::mem::take(&mut self.cand);
        cand.clear();
        cand.extend(logits.iter().enumerate().map(|(i, &l)| (i as u32, if l.is_nan() { f32::NEG_INFINITY } else { l })));
        let pen = self.penalties(recent);
        for &(t, c) in &pen.counts {
            if let Some(e) = cand.get_mut(t as usize) {
                if e.1 > 0.0 { e.1 /= pen.repeat } else { e.1 *= pen.repeat }
                e.1 -= c as f32 * pen.frequency + pen.presence;
            }
        }

        if self.params.temperature <= 0.0 {
            let best = cand.iter().fold((0u32, f32::NEG_INFINITY), |b, &c| if c.1 > b.1 { c } else { b });
            self.cand = cand;
            return best.0;
        }

        // Top-k (partial selection, then sort what's left).
        let k = self.params.top_k;
        if k > 0 && k < cand.len() {
            cand.select_nth_unstable_by(k - 1, by_logit);
            cand.truncate(k);
        }
        cand.sort_unstable_by(by_logit);
        self.finish(cand)
    }

    /// Picks the next token from `top`: the highest logits after penalties,
    /// best first, at least `candidates_needed()` of them (see `Model::eval_top`).
    pub fn sample_top(&mut self, top: &[(u32, f32)]) -> u32 {
        if top.is_empty() {
            return 0;
        }
        if self.params.temperature <= 0.0 {
            return top[0].0;
        }
        let mut cand = std::mem::take(&mut self.cand);
        cand.clear();
        let k = if self.params.top_k > 0 { self.params.top_k } else { top.len() };
        cand.extend_from_slice(&top[..k.min(top.len())]);
        self.finish(cand)
    }

    /// The steps after top-k, on candidates sorted best first.
    fn finish(&mut self, mut cand: Vec<(u32, f32)>) -> u32 {
        let p = &self.params;
        // Softmax over the candidates.
        let softmax = |c: &mut [(u32, f32)], temp: f32| -> Vec<f32> {
            let m = c[0].1;
            let mut probs: Vec<f32> = c.iter().map(|x| ((x.1 - m) / temp).exp()).collect();
            let s: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|v| *v /= s);
            probs
        };
        let mut probs = softmax(&mut cand, 1.0);

        // Typical-p: keep tokens whose surprise is closest to the entropy.
        if p.typical_p > 0.0 && p.typical_p < 1.0 {
            let ent: f32 = -probs.iter().filter(|&&q| q > 0.0).map(|&q| q * q.ln()).sum::<f32>();
            let mut order: Vec<usize> = (0..cand.len()).collect();
            order.sort_by(|&a, &b| {
                let da = (-probs[a].ln() - ent).abs();
                let db = (-probs[b].ln() - ent).abs();
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut acc = 0.0;
            let mut keep = Vec::new();
            for &i in &order {
                acc += probs[i];
                keep.push(cand[i]);
                if acc >= p.typical_p {
                    break;
                }
            }
            keep.sort_unstable_by(by_logit);
            cand = keep;
            probs = softmax(&mut cand, 1.0);
        }

        // Top-p.
        if p.top_p > 0.0 && p.top_p < 1.0 {
            let mut acc = 0.0;
            let mut n = cand.len();
            for (i, &q) in probs.iter().enumerate() {
                acc += q;
                if acc >= p.top_p {
                    n = i + 1;
                    break;
                }
            }
            cand.truncate(n.max(1));
            probs.truncate(n.max(1));
        }

        // Min-p: drop tokens below min_p times the best probability.
        if p.min_p > 0.0 {
            let cut = probs[0] * p.min_p;
            let n = probs.iter().take_while(|&&q| q >= cut).count().max(1);
            cand.truncate(n);
        }

        let probs = softmax(&mut cand, p.temperature);
        let r = self.uniform();
        let mut acc = 0.0;
        let mut pick = cand[cand.len() - 1].0;
        for (c, q) in cand.iter().zip(&probs) {
            acc += q;
            if r < acc {
                pick = c.0;
                break;
            }
        }
        self.cand = cand;
        pick
    }
}

fn by_logit(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded() {
        let logits = vec![0.1, 2.0, 0.5, 1.9];
        let mut s = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
        assert_eq!(s.sample(&logits, &[]), 1);
        // Penalty flips the choice.
        assert_eq!(s.sample(&logits, &[1]), 3);
        let p = SamplerParams { seed: Some(7), ..Default::default() };
        let a: Vec<u32> = { let mut s = Sampler::new(p.clone()); (0..20).map(|_| s.sample(&logits, &[])).collect() };
        let b: Vec<u32> = { let mut s = Sampler::new(p); (0..20).map(|_| s.sample(&logits, &[])).collect() };
        assert_eq!(a, b);
    }

    /// Sampling from the penalized top candidates (as the GPU returns them)
    /// matches sampling from all the logits.
    #[test]
    fn candidates_match_full_logits() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let logits: Vec<f32> = (0..5000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 40) as f32 / (1u64 << 24) as f32 * 8.0 - 4.0
            })
            .collect();
        let recent: Vec<u32> = (0..80).map(|i| (i * 37 % 300) as u32).collect();
        for params in [
            SamplerParams { temperature: 0.0, ..Default::default() },
            SamplerParams { seed: Some(3), ..Default::default() },
            SamplerParams { seed: Some(5), top_k: 7, top_p: 1.0, min_p: 0.05, typical_p: 0.9, frequency_penalty: 0.3, presence_penalty: 0.2, ..Default::default() },
        ] {
            let mut full = Sampler::new(params.clone());
            let mut top = Sampler::new(params);
            let k = top.candidates_needed().unwrap();
            for step in 0..50 {
                let ctx = &recent[..30 + step];
                let pen = top.penalties(ctx);
                let mut l = logits.clone();
                for &(t, c) in &pen.counts {
                    let e = &mut l[t as usize];
                    if *e > 0.0 { *e /= pen.repeat } else { *e *= pen.repeat }
                    *e -= c as f32 * pen.frequency + pen.presence;
                }
                let mut cand: Vec<(u32, f32)> = l.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
                cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                cand.truncate(k);
                assert_eq!(full.sample(&logits, ctx), top.sample_top(&cand), "step {step}");
            }
        }
    }
}
