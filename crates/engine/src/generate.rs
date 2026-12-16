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
    /// Tokens to draft per step for speculative decoding (Ollama's
    /// `draft_num_predict`; 0: off). `None`: the default (see `draft_tokens`).
    pub draft: Option<usize>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        GenerateParams { sampler: SamplerParams::default(), num_predict: None, stop: Vec::new(), num_keep: 4, json: false, special: false, draft: None }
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

    let mut sampler = Sampler::new(params.sampler.clone());
    // Select the candidates on the GPU unless sampling needs every logit.
    // $VKLLM_CPU_SAMPLING=1 always reads back every logit (for diagnosing).
    let cpu = std::env::var_os("VKLLM_CPU_SAMPLING").is_some_and(|v| v != "0");
    let top_k = if params.json || cpu { None } else { sampler.candidates_needed() };
    if let Some(k) = top_k
        && let Some(n_draft) = draft_tokens(model, params, &sampler, k)
    {
        return generate_spec(model, prompt, common, params, sampler, k, n_draft, stats, on_text);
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
/// the count, else the `draft_num_predict` option (the Ollama params of
/// nemotron-3.5-lightning and qwen3.6:35b set 2, qwen3.6:27b's 3); `0` turns
/// drafting off; at most [`Model::max_draft`].
/// Without either, it drafts 3 only at temperature ≤ 0.5: on gemma4:31b that
/// made greedy code 26% faster, while at temperature 1 too few drafts were
/// accepted to pay for verifying them.
fn draft_tokens(model: &Model, params: &GenerateParams, sampler: &Sampler, k: usize) -> Option<usize> {
    let window = sampler.penalty_window()?;
    if !model.has_draft() || params.json || k.saturating_add(window) > crate::model::TOP_K_MAX {
        return None;
    }
    let n = match (std::env::var("VKLLM_DRAFT").ok().and_then(|v| v.parse::<usize>().ok()), params.draft) {
        (Some(n), _) | (None, Some(n)) => n,
        _ if sampler.params.temperature <= 0.5 => 3,
        _ => 0,
    };
    let n = n.min(model.max_draft());
    (n > 0).then_some(n)
}

/// `generate` with speculative decoding (see `model::draft`): each step drafts
/// `n_draft` tokens with the draft model, runs the last token plus the drafts
/// through the model in one batch, samples every row as usual, and keeps the
/// drafts up to the first one that differs from the model's own pick (plus
/// that pick). The output has the same distribution as plain decoding.
#[allow(clippy::too_many_arguments)]
fn generate_spec(
    model: &mut Model,
    prompt: Vec<u32>,
    common: usize,
    params: &GenerateParams,
    mut sampler: Sampler,
    k: usize,
    n_draft: usize,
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

    let mut utf8 = Utf8Stream::default();
    let mut stop = StopFilter { stops: params.stop.iter().filter(|s| !s.is_empty()).cloned().collect(), pending: String::new() };
    let mut text = String::new();
    let (mut drafted, mut accepted) = (0usize, 0usize);
    let (mut t_draft, mut t_verify) = (Duration::ZERO, Duration::ZERO);
    let cur_draft = n_draft;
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
        let nd = cur_draft.min(room - 1);
        // Draft, then verify `next` + drafts in one batch.
        let pos = model.cached().len();
        let mut batch = vec![next];
        let mut tok = next;
        let td = Instant::now();
        for _ in 0..nd {
            tok = model.draft_next(tok, pos)?;
            batch.push(tok);
        }
        t_draft += td.elapsed();
        drafted += nd;
        let tv = Instant::now();
        let rows = model.verify_rows(&batch, kv)?;
        t_verify += tv.elapsed();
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
        eprintln!("draft timing: drafting {:.0} ms ({} steps), verifying {:.0} ms", t_draft.as_secs_f64() * 1e3, drafted, t_verify.as_secs_f64() * 1e3);
    }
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
}
