//! The generation loop: prompt processing with KV-cache prefix reuse,
//! sampling, stop conditions and streaming output.

use std::time::{Duration, Instant};

use anyhow::Result;

use crate::json::JsonState;
use crate::model::Model;
use crate::sampler::{Sampler, SamplerParams};
use crate::tokenizer::Utf8Stream;

/// Options for one [`generate`] call (Ollama's `options`, see [`apply_options`]).
#[derive(Debug, Clone)]
pub struct GenerateParams {
    /// Sampling options.
    pub sampler: SamplerParams,
    /// Most tokens to generate (`None`: until a stop condition or the context is full).
    pub num_predict: Option<usize>,
    /// Stop strings; generation ends before the first one and it is not emitted.
    pub stop: Vec<String>,
    /// Tokens at the start of the prompt to keep when it must be truncated.
    pub num_keep: usize,
    /// Constrain output to a JSON object.
    pub json: bool,
    /// Include control tokens' text in the output (for formats like harmony
    /// whose structure lives in special tokens).
    pub special: bool,
    /// The most tokens to draft per step for speculative decoding (Ollama's
    /// `draft_num_predict`; 0: off); [`DraftTuner`] picks each step's count
    /// up to it. `None`: the default (see `draft_tokens`).
    pub draft: Option<usize>,
    /// Draft exactly `draft` tokens every step (as `$VKLLM_DRAFT` does), for
    /// tests and measurements.
    pub draft_fixed: bool,
}

impl Default for GenerateParams {
    fn default() -> Self {
        GenerateParams { sampler: SamplerParams::default(), num_predict: None, stop: Vec::new(), num_keep: 4, json: false, special: false, draft: None, draft_fixed: false }
    }
}

/// Why generation ended (Ollama's `done_reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoneReason {
    /// End-of-generation token or stop string.
    Stop,
    /// `num_predict` reached or the context is full.
    Length,
    /// The caller asked to stop.
    Cancelled,
}

impl DoneReason {
    /// `stop`, `length` or `cancel`.
    pub fn as_str(self) -> &'static str {
        match self {
            DoneReason::Stop => "stop",
            DoneReason::Length => "length",
            DoneReason::Cancelled => "cancel",
        }
    }
}

/// Token counts and timings of one generation.
#[derive(Debug, Clone, Default)]
pub struct GenStats {
    /// Prompt tokens after truncation.
    pub prompt_tokens: usize,
    /// Prompt tokens whose KV entries were reused from the previous request.
    pub prompt_cached: usize,
    /// Time to process the uncached prompt tokens.
    pub prompt_time: Duration,
    /// Tokens generated.
    pub gen_tokens: usize,
    /// Time spent generating.
    pub gen_time: Duration,
    /// Speculative decoding: tokens drafted, and how many the model accepted.
    pub drafted: usize,
    pub accepted: usize,
}

/// The result of [`generate`].
pub struct Generation {
    /// Why it ended.
    pub reason: DoneReason,
    /// Counts and timings.
    pub stats: GenStats,
    /// Prompt plus generated tokens (Ollama's `context`).
    pub context: Vec<u32>,
    /// All the generated text (stop string removed).
    pub text: String,
}

/// Holds back text that could be the start of a stop string.
struct StopFilter {
    stops: Vec<String>,
    pending: String,
}

impl StopFilter {
    /// Returns (text safe to emit, whether a stop string was hit).
    fn push(&mut self, s: &str) -> (String, bool) {
        self.pending.push_str(s);
        if self.stops.is_empty() {
            return (std::mem::take(&mut self.pending), false);
        }
        if let Some(pos) = self.stops.iter().filter_map(|st| self.pending.find(st.as_str())).min() {
            let out = self.pending[..pos].to_owned();
            self.pending.clear();
            return (out, true);
        }
        // Longest suffix of pending that is a prefix of some stop string.
        let mut hold = 0;
        for st in &self.stops {
            for (i, _) in st.char_indices().skip(1) {
                if self.pending.ends_with(&st[..i]) {
                    hold = hold.max(i);
                }
            }
        }
        let cut = self.pending.len() - hold;
        let out = self.pending[..cut].to_owned();
        self.pending.drain(..cut);
        (out, false)
    }
}

/// Generates a completion for `prompt`. `on_text` receives text as it is
/// produced and returns `false` to cancel.
pub fn generate(model: &mut Model, prompt: &[u32], params: &GenerateParams, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Generation> {
    let mut prompt = prompt.to_vec();
    if prompt.is_empty() {
        if let Some(b) = model.tokenizer.bos {
            prompt.push(b);
        }
    }
    anyhow::ensure!(!prompt.is_empty(), "empty prompt");

    // Too long for the context: keep the first `num_keep` tokens and the end.
    let limit = model.n_ctx.saturating_sub(params.num_predict.unwrap_or(0).min(model.n_ctx / 4)).max(2) - 1;
    if prompt.len() > limit {
        // Cutting through an image's placeholders would leave half an image.
        anyhow::ensure!(
            !prompt.contains(&crate::model::IMAGE_EMBD),
            "the prompt with its images ({} tokens) doesn't fit the context ({} tokens)",
            prompt.len(),
            model.n_ctx
        );
        let keep = params.num_keep.min(limit / 2);
        let tail = limit - keep;
        let mut p = prompt[..keep].to_vec();
        p.extend_from_slice(&prompt[prompt.len() - tail..]);
        prompt = p;
    }

    let mut stats = GenStats { prompt_tokens: prompt.len(), ..Default::default() };
    // Reuse the cached prefix; at least one token must run to get logits.
    let common = model.reuse_prefix(&prompt)?.min(prompt.len() - 1);
    // Ring caches and recurrent states may not rewind that far: then fewer are kept.
    let common = model.truncate(common);
    stats.prompt_cached = common;
    runlog::record!("{}: generating after {} prompt tokens ({common} cached), context {}", model.hp.arch_name, prompt.len(), model.n_ctx);

    let mut sampler = Sampler::new(params.sampler.clone());
    // Select the candidates on the GPU unless sampling needs every logit.
    // $VKLLM_CPU_SAMPLING=1 always reads back every logit (for diagnosing).
    let cpu = std::env::var_os("VKLLM_CPU_SAMPLING").is_some_and(|v| v != "0");
    let top_k = if params.json || cpu { None } else { sampler.candidates_needed() };
    if let Some(k) = top_k
        && let Some((n_draft, fixed)) = draft_tokens(model, params, &sampler, k)
    {
        let tuner = DraftTuner::new(n_draft, fixed, std::mem::take(&mut model.draft_stats));
        return generate_spec(model, prompt, common, params, sampler, k, tuner, stats, on_text);
    }
    let mut context = prompt.clone();
    let mut logits = Vec::new();
    let mut cand = Vec::new();
    let t0 = Instant::now();
    eval(model, &prompt[common..], top_k, &sampler, &context, &mut logits, &mut cand)?;
    stats.prompt_time = t0.elapsed();

    let mut utf8 = Utf8Stream::default();
    let mut stop = StopFilter { stops: params.stop.iter().filter(|s| !s.is_empty()).cloned().collect(), pending: String::new() };
    let mut text = String::new();
    let mut json = params.json.then(JsonState::default);
    let reason;
    let t1 = Instant::now();
    loop {
        if params.num_predict.is_some_and(|n| stats.gen_tokens >= n) {
            reason = DoneReason::Length;
            break;
        }
        let tok = match &mut json {
            None if top_k.is_some() => sampler.sample_top(&cand),
            None => sampler.sample(&logits, &context),
            Some(js) => match constrained_sample(model, &mut sampler, &mut logits, &context, js) {
                Some(t) => t,
                None => {
                    reason = DoneReason::Stop;
                    break;
                }
            },
        };
        if model.tokenizer.is_eog(tok) {
            reason = DoneReason::Stop;
            break;
        }
        stats.gen_tokens += 1;
        context.push(tok);
        let piece = utf8.push(model.tokenizer.piece(tok, params.special));
        let (out, hit) = stop.push(&piece);
        if !out.is_empty() {
            text.push_str(&out);
            if !on_text(&out) {
                reason = DoneReason::Cancelled;
                break;
            }
        }
        if hit || json.as_ref().is_some_and(|j| j.is_done()) {
            reason = DoneReason::Stop;
            break;
        }
        if model.cached().len() >= model.n_ctx {
            // Context full: like Ollama, keep the first `num_keep` tokens,
            // drop the older half of the rest and carry on (recomputing what
            // stays, since its positions change).
            let keep = params.num_keep.min(context.len() / 2);
            let drop = (context.len() - keep) / 2;
            // As llama.cpp's server: no shifting a context that holds images.
            if drop == 0 || context.contains(&crate::model::IMAGE_EMBD) {
                reason = DoneReason::Length;
                break;
            }
            context.drain(keep..keep + drop);
            // Ring caches and recurrent states may have to start over from 0.
            let kept = model.truncate(keep);
            eval(model, &context[kept..], top_k, &sampler, &context, &mut logits, &mut cand)?;
            continue;
        }
        eval(model, &[tok], top_k, &sampler, &context, &mut logits, &mut cand)?;
    }
    if reason != DoneReason::Cancelled {
        let rest = utf8.finish();
        let (mut out, _) = stop.push(&rest);
        if reason != DoneReason::Stop || stop.pending.is_empty() {
            out.push_str(&std::mem::take(&mut stop.pending));
        }
        if !out.is_empty() {
            text.push_str(&out);
            on_text(&out);
        }
    }
    stats.gen_time = t1.elapsed();
    Ok(Generation { reason, stats, context, text })
}

/// Tokens to draft per step with the model's draft model or multi-token
/// prediction head, or `None` for plain decoding: needs one of them, no JSON
/// output, and penalties that `Sampler::penalize_top` applies exactly (rows
/// are verified without penalties, which are then applied on the host to `k`
/// plus the penalty window's worth of candidates). `$VKLLM_DRAFT=<n>` sets
/// a fixed count, else the `draft_num_predict` option (the Ollama params of
/// nemotron-3.5-lightning and qwen3.6:35b set 2, qwen3.6:27b's 3,
/// inkling-2-mini's 4) the most per step ([`DraftTuner`]); `0` turns
/// drafting off; at most [`Model::max_draft`].
/// Without either, it drafts up to 3 only at temperature ≤ 0.5: on
/// gemma4:31b that made greedy code 26% faster, while at temperature 1 too
/// few drafts were accepted to pay for verifying them. A draft model that
/// tells how sure it is (Ergo's) drafts as many as it can at any temperature,
/// since [`DraftTuner::keep`] then drops those not worth verifying.
/// Returns the count and whether it is fixed.
fn draft_tokens(model: &Model, params: &GenerateParams, sampler: &Sampler, k: usize) -> Option<(usize, bool)> {
    let window = sampler.penalty_window()?;
    if !model.has_draft() || params.json || k.saturating_add(window) > crate::model::TOP_K_MAX {
        return None;
    }
    let (n, fixed) = match (std::env::var("VKLLM_DRAFT").ok().and_then(|v| v.parse::<usize>().ok()), params.draft) {
        (Some(n), _) => (n, true),
        (None, Some(n)) => (n, params.draft_fixed),
        _ if model.draft_tells_confidence() => (model.max_draft(), false),
        _ if sampler.params.temperature <= 0.5 => (3, false),
        _ => (0, false),
    };
    let n = n.min(model.max_draft());
    (n > 0).then_some((n, fixed))
}

/// What [`DraftTuner`] has measured on a model: each draft count's step
/// time and each draft's acceptance. Kept in the [`Model`] between
/// requests, so a request starts from what the last ones found.
#[derive(Clone, Debug, Default)]
pub struct DraftStats {
    /// Seconds per step with n drafts (moving average), once measured.
    cost: Vec<Option<f64>>,
    /// For draft i (from 0): (accepted, tried), tried only when the drafts
    /// before it were accepted.
    acc: Vec<(f64, f64)>,
    /// With a draft model that tells its confidence ([`DraftTuner::keep`]):
    /// decayed sums over the steps of 1, n, n², seconds and n · seconds, for
    /// the line that step time follows in the count n of drafts verified.
    line: [f64; 5],
    /// Decayed sums of (accepted, the confidence in) the drafts tried.
    trust: (f64, f64),
}

/// Share of a step's time that verifying one draft more is taken to add
/// before steps were timed: most of a token's experts are its own.
const DRAFT_COST: f64 = 0.6;
/// Steps' worth of weight that guess keeps beside the measured times.
const LINE_PRIOR: f64 = 4.0;
/// What each step leaves of the weight of those before it.
const LINE_DECAY: f64 = 0.97;
/// What each tried draft leaves of the weight of those before it.
const TRUST_DECAY: f64 = 0.98;

/// Picks how many tokens to draft each step of speculative decoding: the count
/// expected to give the most tokens per second, from each count's measured
/// step time (drafting plus verifying, which grows with the batch: each
/// token of a mixture of experts reads its own experts) and each draft's
/// measured chance of being accepted once the ones before it were.
///
/// It drafts the most (the model's `draft_num_predict` or the default)
/// until the first draft has been tried 8 times, then moves to the best
/// count it has timed, timing an untimed neighbour of it first, and every
/// 32nd step re-times a neighbour. The step times stay with the model; the
/// acceptance carries over at reduced weight (the next request may write
/// other text, at another temperature). On a Tesla P40, inkling-2-mini's 4
/// drafts cost 31% of plain decoding's speed at temperature 1, where the
/// tuner settles on one or none. A fixed count (`$VKLLM_DRAFT`) is used as
/// is.
///
/// A draft model that tells how sure it is of each draft (Ergo's) always
/// drafts the most, which costs it next to nothing, and [`DraftTuner::keep`]
/// decides from that how many of them are worth verifying.
pub struct DraftTuner {
    max: usize,
    fixed: bool,
    stats: DraftStats,
    steps: usize,
    best: usize,
}

impl DraftTuner {
    /// Up to `max` drafts per step (exactly `max` if `fixed`), from what
    /// earlier requests measured (`stats`).
    pub fn new(max: usize, fixed: bool, mut stats: DraftStats) -> Self {
        if stats.cost.len() < max + 1 {
            stats.cost.resize(max + 1, None);
            stats.acc.resize(max, (0.0, 0.0));
        }
        // Earlier requests' acceptance counts as at most 16 tries.
        if let Some(&(_, t)) = stats.acc.first()
            && t > 16.0
        {
            let f = 16.0 / t;
            stats.acc.iter_mut().for_each(|s| *s = (s.0 * f, s.1 * f));
        }
        DraftTuner { max, fixed, stats, steps: 0, best: max }
    }

    /// What was measured, to keep for the next request.
    pub fn into_stats(self) -> DraftStats {
        self.stats
    }

    /// Expected tokens per step with `n` drafts: the verified token plus each
    /// draft's chance of being reached and accepted. Each draft's chance is
    /// its record with a prior worth two tries at the chance of the draft
    /// before it (even odds for the first), so drafts past the counts in use,
    /// rarely tried, are expected to do about as well as the last one tried.
    fn expected(&self, n: usize) -> f64 {
        let mut reach = 1.0;
        let mut sum = 1.0;
        let mut prev = 0.5;
        for &(a, t) in &self.stats.acc[..n] {
            let p = (a + 2.0 * prev) / (t + 2.0);
            reach *= p;
            sum += reach;
            prev = p;
        }
        sum
    }

    /// Drafts for the next step.
    pub fn pick(&mut self) -> usize {
        let cost = &self.stats.cost;
        if self.fixed || cost[self.max].is_none() || self.stats.acc[0].1 < 8.0 {
            return self.max;
        }
        let rate = |n: usize| cost[n].map_or(0.0, |c| self.expected(n) / c);
        self.best = (0..=self.max).max_by(|&a, &b| rate(a).total_cmp(&rate(b))).unwrap();
        let (b, max) = (self.best, self.max);
        if b > 0 && cost[b - 1].is_none() {
            return b - 1;
        }
        if b < max && cost[b + 1].is_none() {
            return b + 1;
        }
        if self.steps % 32 == 31 {
            let up = self.steps % 64 == 31;
            return if (up && b < max) || b == 0 { b + 1 } else { b - 1 };
        }
        b
    }

    /// The most drafts a step may have.
    pub fn max(&self) -> usize {
        self.max
    }

    /// What verifying one more draft adds to a step's time, as a share of a
    /// step without drafts: from the line fitted to the steps so far, which
    /// counts as much as [`LINE_PRIOR`] steps would at [`DRAFT_COST`].
    fn draft_cost(&self) -> f64 {
        let [w, n, nn, t, nt] = self.stats.line;
        if w < 1.0 {
            return DRAFT_COST;
        }
        // Imagined steps with none and with `max` drafts, on a line through
        // the measured mean, keep the fit sensible until counts vary.
        let (mean_n, mean_t, m) = (n / w, t / w, self.max as f64);
        let base = mean_t / (1.0 + DRAFT_COST * mean_n);
        let (w, n, nn) = (w + LINE_PRIOR, n + LINE_PRIOR / 2.0 * m, nn + LINE_PRIOR / 2.0 * m * m);
        let full = base * (1.0 + DRAFT_COST * m);
        let (t, nt) = (t + LINE_PRIOR / 2.0 * (base + full), nt + LINE_PRIOR / 2.0 * m * full);
        let slope = (w * nt - n * t) / (w * nn - n * n);
        let at0 = (t - slope * n) / w;
        if slope <= 0.0 || at0 <= 0.0 { DRAFT_COST } else { slope / at0 }
    }

    /// How many of the drafts just made to verify, given how sure the draft
    /// model is of each (`confidence`: the chance that it is accepted if
    /// those before it are): the count that promises the most tokens per
    /// second. Confidences are scaled by how they did so far.
    pub fn keep(&self, confidence: &[f32]) -> usize {
        if self.fixed {
            return confidence.len();
        }
        let (a, c) = self.stats.trust;
        let scale = (a + 4.0) / (c + 4.0);
        let cost = self.draft_cost();
        let (mut best, mut best_rate) = (0, 1.0);
        let (mut reach, mut tokens) = (1.0, 1.0);
        for (i, &p) in confidence.iter().enumerate() {
            reach *= (p as f64 * scale).clamp(0.0, 1.0);
            tokens += reach;
            let rate = tokens / (1.0 + cost * (i + 1) as f64);
            if rate > best_rate {
                (best, best_rate) = (i + 1, rate);
            }
        }
        best
    }

    /// [`DraftTuner::record`] for a step whose drafts [`DraftTuner::keep`] picked.
    pub fn record_kept(&mut self, confidence: &[f32], a: usize, secs: f64) {
        let n = confidence.len();
        self.record(n, a, secs);
        let x = n as f64;
        for (sum, v) in self.stats.line.iter_mut().zip([1.0, x, x * x, secs, x * secs]) {
            *sum = *sum * LINE_DECAY + v;
        }
        for (i, &p) in confidence.iter().enumerate().take(a + 1) {
            let (acc, conf) = &mut self.stats.trust;
            *acc = *acc * TRUST_DECAY + if i < a { 1.0 } else { 0.0 };
            *conf = *conf * TRUST_DECAY + p as f64;
        }
    }

    /// Records a step with `n` drafts, `a` of them accepted, that took `secs`.
    pub fn record(&mut self, n: usize, a: usize, secs: f64) {
        self.steps += 1;
        let c = &mut self.stats.cost[n];
        *c = Some(c.map_or(secs, |c| c + 0.25 * (secs - c)));
        for (i, s) in self.stats.acc.iter_mut().enumerate().take((a + 1).min(n)) {
            s.1 += 1.0;
            if i < a {
                s.0 += 1.0;
            }
        }
    }
}

/// `generate` with speculative decoding (see `model::draft`): each step drafts
/// tokens with the draft model (as many as `tuner` picks), runs the last
/// token plus the drafts through the model in one batch, samples every row
/// as usual, and keeps the drafts up to the first one that differs from the
/// model's own pick (plus that pick). The output has the same distribution
/// as plain decoding.
#[allow(clippy::too_many_arguments)]
fn generate_spec(
    model: &mut Model,
    prompt: Vec<u32>,
    common: usize,
    params: &GenerateParams,
    mut sampler: Sampler,
    k: usize,
    mut tuner: DraftTuner,
    mut stats: GenStats,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<Generation> {
    let mut context = prompt.clone();
    let t0 = Instant::now();
    // The prompt up to its last token, then the last token alone, whose row
    // gives the first token and the draft model's first hidden state.
    if prompt.len() - 1 > common {
        model.eval_top(&prompt[common..prompt.len() - 1], 1, &crate::sampler::Penalties::default())?;
    }
    let kv = (k + sampler.penalty_window().unwrap_or(0)).min(crate::model::TOP_K_MAX);
    let rows = model.verify_rows(&prompt[prompt.len() - 1..], kv)?;
    model.draft_seed(0)?;
    stats.prompt_time = t0.elapsed();

    // Whether the draft model tells how sure it is of its drafts.
    let sure = model.draft_tells_confidence();
    let timing_steps = std::env::var("VKLLM_DRAFT_TIMING").as_deref() == Ok("2");
    let mut utf8 = Utf8Stream::default();
    let mut stop = StopFilter { stops: params.stop.iter().filter(|s| !s.is_empty()).cloned().collect(), pending: String::new() };
    let mut text = String::new();
    let (mut drafted, mut accepted) = (0usize, 0usize);
    let (mut t_draft, mut t_verify) = (Duration::ZERO, Duration::ZERO);
    let t1 = Instant::now();
    let mut next = sampler.sample_top(&sampler.penalize_top(&rows[0], &context));
    let reason = 'spec: loop {
        // Emit `next`.
        if params.num_predict.is_some_and(|n| stats.gen_tokens >= n) {
            break DoneReason::Length;
        }
        if model.tokenizer.is_eog(next) {
            break DoneReason::Stop;
        }
        stats.gen_tokens += 1;
        context.push(next);
        let piece = utf8.push(model.tokenizer.piece(next, params.special));
        let (out, hit) = stop.push(&piece);
        if !out.is_empty() {
            text.push_str(&out);
            if !on_text(&out) {
                break DoneReason::Cancelled;
            }
        }
        if hit {
            break DoneReason::Stop;
        }
        // Room for the token plus its drafts; when the context fills, finish plainly.
        let room = model.n_ctx.saturating_sub(model.cached().len());
        if room < 2 {
            break DoneReason::Length;
        }
        let mut nd = if sure { tuner.max() } else { tuner.pick() }.min(room - 1);
        // Draft, then verify `next` + drafts in one batch.
        let mut batch = vec![next];
        let td = Instant::now();
        let mut confidence = Vec::new();
        if nd > 0 {
            batch.extend(model.draft_block(next, nd)?);
            if sure {
                confidence.extend_from_slice(model.draft_confidence());
                nd = tuner.keep(&confidence);
                batch.truncate(1 + nd);
            }
        }
        t_draft += td.elapsed();
        drafted += nd;
        let tv = Instant::now();
        let rows = model.verify_rows(&batch, kv)?;
        t_verify += tv.elapsed();
        let t_step = td.elapsed().as_secs_f64();
        let mut a = 0;
        let mut pick = sampler.sample_top(&sampler.penalize_top(&rows[0], &context));
        while a < nd && pick == batch[a + 1] {
            a += 1;
            // Emit the accepted draft (the same checks as `next`).
            if params.num_predict.is_some_and(|n| stats.gen_tokens >= n) {
                break 'spec DoneReason::Length;
            }
            if model.tokenizer.is_eog(pick) {
                break 'spec DoneReason::Stop;
            }
            stats.gen_tokens += 1;
            context.push(pick);
            let piece = utf8.push(model.tokenizer.piece(pick, params.special));
            let (out, hit) = stop.push(&piece);
            if !out.is_empty() {
                text.push_str(&out);
                if !on_text(&out) {
                    break 'spec DoneReason::Cancelled;
                }
            }
            if hit {
                break 'spec DoneReason::Stop;
            }
            pick = sampler.sample_top(&sampler.penalize_top(&rows[a], &context));
        }
        accepted += a;
        if sure {
            if timing_steps {
                runlog::note!("draft step: {nd} of {} verified, {a} accepted, {t_step:.3} s, confidence {confidence:.2?}", confidence.len());
            }
            tuner.record_kept(&confidence[..nd], a, t_step);
        } else {
            tuner.record(nd, a, t_step);
        }
        // Keep `next` and the accepted drafts in the cache; the row after
        // them seeds the next round.
        model.uncache(nd - a)?;
        model.draft_seed(a)?;
        next = pick;
    };
    if reason != DoneReason::Cancelled {
        let rest = utf8.finish();
        let (mut out, _) = stop.push(&rest);
        if reason != DoneReason::Stop || stop.pending.is_empty() {
            out.push_str(&std::mem::take(&mut stop.pending));
        }
        if !out.is_empty() {
            text.push_str(&out);
            on_text(&out);
        }
    }
    stats.gen_time = t1.elapsed();
    stats.drafted = drafted;
    stats.accepted = accepted;
    if std::env::var_os("VKLLM_DRAFT_TIMING").is_some() {
        runlog::note!("draft timing: drafting {:.0} ms ({} tokens), verifying {:.0} ms", t_draft.as_secs_f64() * 1e3, drafted, t_verify.as_secs_f64() * 1e3);
        let costs: Vec<String> = tuner.stats.cost.iter().map(|c| c.map_or("-".into(), |c| format!("{:.1}", c * 1e3))).collect();
        let accs: Vec<String> = tuner.stats.acc.iter().map(|(a, t)| format!("{a:.0}/{t:.0}")).collect();
        runlog::note!("draft tuner: ms per step by drafts [{}], accepted/tried by draft [{}], best {}", costs.join(" "), accs.join(" "), tuner.best);
    }
    model.draft_stats = tuner.into_stats();
    Ok(Generation { reason, stats, context, text })
}

/// Runs `tokens`, leaving either the `top_k` best candidates after the
/// sampler's penalties for `context` (selected on the GPU) in `cand`, or all
/// the logits in `logits`.
fn eval(
    model: &mut Model,
    tokens: &[u32],
    top_k: Option<usize>,
    sampler: &Sampler,
    context: &[u32],
    logits: &mut Vec<f32>,
    cand: &mut Vec<(u32, f32)>,
) -> Result<()> {
    match top_k {
        Some(k) => {
            let top = model.eval_top(tokens, k, &sampler.penalties(context))?;
            cand.clear();
            cand.extend_from_slice(top);
        }
        None => {
            logits.clear();
            logits.extend_from_slice(model.eval(tokens)?);
        }
    }
    Ok(())
}

/// Samples a token whose text keeps the output valid JSON, masking rejected
/// candidates and resampling. Advances `js`. `None`: nothing fits.
fn constrained_sample(model: &Model, sampler: &mut Sampler, logits: &mut [f32], ctx: &[u32], js: &mut JsonState) -> Option<u32> {
    let tok = &model.tokenizer;
    let ok = |t: u32| {
        let piece = tok.piece(t, false);
        !piece.is_empty() && !tok.is_eog(t) && js.accepts(piece)
    };
    for _ in 0..64 {
        let t = sampler.sample(logits, ctx);
        if ok(t) {
            js.feed_all(tok.piece(t, false));
            return Some(t);
        }
        logits[t as usize] = f32::NEG_INFINITY;
    }
    // Fall back to the most likely acceptable token.
    let mut order: Vec<u32> = (0..logits.len() as u32).filter(|&t| logits[t as usize].is_finite()).collect();
    order.sort_unstable_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap_or(std::cmp::Ordering::Equal));
    let t = order.into_iter().find(|&t| ok(t))?;
    js.feed_all(tok.piece(t, false));
    Some(t)
}

// Ollama `options` (and model params layers) → generation parameters.

/// Applies Ollama option keys present in `v` onto `p`.
pub fn apply_options(p: &mut GenerateParams, v: &serde_json::Value) {
    let Some(o) = v.as_object() else { return };
    let f = |k: &str| o.get(k).and_then(serde_json::Value::as_f64).map(|x| x as f32);
    let u = |k: &str| o.get(k).and_then(serde_json::Value::as_i64);
    let s = &mut p.sampler;
    if let Some(x) = f("temperature") {
        s.temperature = x;
    }
    if let Some(x) = u("top_k") {
        s.top_k = x.max(0) as usize;
    }
    if let Some(x) = f("top_p") {
        s.top_p = x;
    }
    if let Some(x) = f("min_p") {
        s.min_p = x;
    }
    if let Some(x) = f("typical_p") {
        s.typical_p = x;
    }
    if let Some(x) = f("repeat_penalty") {
        s.repeat_penalty = x;
    }
    if let Some(x) = u("repeat_last_n") {
        s.repeat_last_n = if x < 0 { usize::MAX } else { x as usize };
    }
    if let Some(x) = f("presence_penalty") {
        s.presence_penalty = x;
    }
    if let Some(x) = f("frequency_penalty") {
        s.frequency_penalty = x;
    }
    if let Some(x) = u("seed") {
        s.seed = (x >= 0).then_some(x as u64);
    }
    if let Some(x) = u("num_predict") {
        p.num_predict = (x >= 0).then_some(x as usize);
    }
    if let Some(x) = u("num_keep") {
        p.num_keep = x.max(0) as usize;
    }
    if let Some(x) = u("draft_num_predict") {
        p.draft = Some(x.max(0) as usize);
    }
    match o.get("stop") {
        Some(serde_json::Value::String(st)) => p.stop = vec![st.clone()],
        Some(serde_json::Value::Array(a)) => p.stop = a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect(),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_filter_holds_partial_matches() {
        let mut f = StopFilter { stops: vec!["<end>".into()], pending: String::new() };
        assert_eq!(f.push("hello <e"), ("hello ".into(), false));
        assert_eq!(f.push("nd> more"), ("".into(), true));
        let mut f = StopFilter { stops: vec!["<end>".into()], pending: String::new() };
        assert_eq!(f.push("a <"), ("a ".into(), false));
        assert_eq!(f.push("b"), ("<b".into(), false));
    }

    /// Runs `keep` on steps that take `1 + slope · n` seconds, with drafts
    /// accepted as often as the confidence says times `truth`.
    fn trained(slope: f64, truth: f64) -> DraftTuner {
        let mut t = DraftTuner::new(8, false, DraftStats::default());
        let mut seed = 1u32;
        for i in 0..200 {
            let conf = vec![0.8f32; [0, 2, 5, 8][i % 4]];
            let mut a = 0;
            while a < conf.len() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if (seed >> 8) as f64 / (1u32 << 24) as f64 >= 0.8 * truth {
                    break;
                }
                a += 1;
            }
            t.record_kept(&conf, a, 1.0 + slope * conf.len() as f64);
        }
        t
    }

    #[test]
    fn confidence_decides_the_drafts() {
        let sure = [0.99, 0.95, 0.9, 0.5, 0.9];
        // Before anything is timed: a draft must be likelier than its share of a step.
        let fresh = DraftTuner::new(8, false, DraftStats::default());
        assert_eq!(fresh.keep(&sure), 3);
        assert_eq!(fresh.keep(&[0.3, 0.99]), 0);
        assert_eq!(fresh.keep(&[]), 0);
        // Verifying is found to cost little: more drafts pay; or a lot: none does.
        let cheap = trained(0.05, 1.0);
        assert!((cheap.draft_cost() - 0.05).abs() < 0.06, "{}", cheap.draft_cost());
        assert!(cheap.keep(&sure) > 3);
        let dear = trained(1.0, 1.0);
        assert!((dear.draft_cost() - 1.0).abs() < 0.1, "{}", dear.draft_cost());
        assert_eq!(dear.keep(&sure), 0);
        // A draft model surer than it should be is believed less.
        assert_eq!(trained(0.5, 1.0).keep(&[0.7]), 1);
        assert_eq!(trained(0.5, 0.5).keep(&[0.7]), 0);
        // A fixed count stays.
        assert_eq!(DraftTuner::new(8, true, DraftStats::default()).keep(&[0.1, 0.1]), 2);
    }
}
