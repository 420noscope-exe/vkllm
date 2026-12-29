//! Automatic placement: which of the selected devices hold which layers
//! when a model is loaded onto two or more devices without `--split`.
//!
//! Devices run a model's layers one after another (see `model.rs`), so a
//! token's time is the sum of each device's share, and more devices add
//! hand-offs rather than speed, except on prompts, whose micro-batches keep
//! several devices busy at once. Which arrangement is fastest therefore
//! depends on the model and on each device's speed for the model's own
//! weight types, not on one memory-read figure. [`plan`] predicts, for every
//! arrangement that holds the model, the time of a reference request
//! ([`Request`], by default a 2,000-token prompt and 200 generated tokens),
//! and picks one by the [`Placement`] rule.
//!
//! # Inputs
//!
//! * A [`DeviceProfile`] per device, measured once and cached
//!   ([`probe`]): matrix-vector read rates per weight type, prompt product
//!   rates per weight type at 16 to 512 tokens (dense and expert), the
//!   prompt attention rate, the cost of a kernel launch, of a submission,
//!   and of copies to and from host memory.
//! * A [`Calibration`] per device: one real layer of each kind of the model,
//!   run alone and timed once per type of device (cached by
//!   `model::place`). Time per layer is dominated by fixed costs per kernel
//!   (expert routing, attention set-up, recording commands on the host) that
//!   the profile alone misses: without it generation on mixture-of-experts
//!   models came out up to 67% too fast.
//! * The model's [`ModelCost`]: per layer, its weight tensors (type, bytes,
//!   multiply-adds per token, experts), how often it runs per token, its
//!   KV cache read per position and attention work, from the same tensors the
//!   loader uploads.
//! * Its [`Budget`] at a context length: the memory per layer, the output
//!   device's fixed share, a draft model's room and each device's scratch,
//!   counted as `Shard::create` allocates them.
//! * The [`Rules`]: device boundaries that may not be used and where a draft
//!   model needs the output device to start.
//!
//! # Steps
//!
//! 1. **Candidates**: every non-empty subset of the selected devices, with
//!    each member as the output device (the one holding the output matrix,
//!    which goes last in the pipeline); the others keep their selection
//!    order. Three devices give 12 candidates.
//! 2. **Context**: a fixed context must fit; an automatic one takes the
//!    largest multiple of 1,024 tokens, from 4,096 up to the wanted size,
//!    at which the candidate holds the model ([`shrink_ctx`]). Beside other
//!    models a candidate that holds less than [`CtxRule::Auto`]'s `least`
//!    is out.
//! 3. **Fit**: every device of the candidate gets at least one layer, each
//!    device's layers, scratch and (on the output device) output weights,
//!    image encoder and draft room must fit in [`FIT_MARGIN`] of its free
//!    memory, and no boundary may fall where [`Rules`] forbid it. The layer
//!    split starts from three arrangements (as many layers as fit on each
//!    device from the front, the same from the back, and shares in
//!    proportion to each device's prompt speed, clamped to memory) and moves
//!    one boundary by one layer at a time while the score improves.
//! 4. **Score**: the predicted seconds of the reference request (below).
//! 5. **Pick** ([`Placement`]): `auto` takes the fastest candidate, unless
//!    one with fewer devices is within [`PLACE_MARGIN`] of it in speed (a
//!    difference that small is within the predictions' error): it takes the
//!    fewest devices among the candidates within that margin of the
//!    fastest. `fewest` takes the fewest devices. Then the fastest with that
//!    many devices,
//!    candidates within [`SAME_SCORE`] of it counting as equal (the first in
//!    selection order wins, so identical cards don't swap on noise). The
//!    rest follow in the same order, as fallbacks: `Model::load` tries the
//!    next when anything of a candidate doesn't fit in VRAM.
//!
//! For one of several models meant to stay loaded together
//! ([`PlanInput::shared`]), only the candidates with the longest context
//! compete for the pick, by the time they would take with the other models
//! running too, and by how much they slow those down ([`Candidate::crowded`]):
//!
//! * Two models that each run all the time meet on a device for about
//!   `c = Σ_d busy_d · share_d` of it, with `busy_d` the share of the loaded
//!   model's time on device `d` ([`PlanDevice::busy`]) and `share_d` the
//!   candidate's (by weights), and both take `1 + c` times as long. (Two
//!   models with half of their layers on each of two P40s: 1.5 predicted,
//!   1.4 and 1.65 measured.) The candidate's own times on those devices
//!   count `1 + busy_d` times, and its score `1 + c` times for the other's.
//! * For the `n` models still to come, a candidate may use its part,
//!   `1 / (n + 1)`, of the free memory for nothing. One that spreads over
//!   more leaves them no devices of their own, so its score grows with it,
//!   up to twice for one on every device.
//!
//! A model with a draft model is planned first with the draft's room and its
//! rule ([`Rules::draft_from`]); when no candidate holds it that way, it is
//! planned again without either, and the draft is not loaded.
//!
//! # Score
//!
//! For a candidate of `k` devices, where device `d` holds layers `L_d`:
//!
//! ```text
//! T_gen    = Σ_d ( rec_d + Σ_{l∈L_d} gen(d, l) + submit_d + copies_d ) + output
//! T_prompt = Σ_batches ( Σ_l prompt(d, l, batch) + submit_d )                     (k = 1)
//!          = Σ_waves ( max_{active d} ( start_d + stage(d, micro-batch) ) + submit ) (k ≥ 2)
//! score    = T_prompt(P tokens) + G · T_gen
//! ```
//!
//! `gen(d, l)` is the bytes the layer reads per token (all of a dense
//! tensor, the `used / experts` share of an expert tensor, the KV cache up
//! to position `P + G/2`) at the device's read rate for each weight type,
//! plus its kernel launches, scaled by its kind's measured layer.
//! `rec_d` is the host's time recording device `d`'s commands (measured, or
//! [`RECORD_DISPATCH`] per kernel). The engine records a device's commands
//! while the one before computes, but runs on one, two and three devices
//! showed no gain from that, so it counts in full. `prompt(d, l, n)` is each
//! tensor's multiply-adds times `n` at the device's rate for `n` tokens (for
//! an expert tensor, at `n · used / experts` pairs per expert), the
//! attention work at its rate, and its launches, scaled by the measured
//! layer (which includes its recording). A layer marked
//! [`LayerCost::last_row`] costs `gen(d, l)` and its recording per batch
//! on the output device instead. On two or more devices a prompt
//! runs in micro-batches of `VKLLM_PIPELINE_CHUNK` tokens (128, or 256 for
//! mixture-of-experts models), and in wave `w` device `i` works on
//! micro-batch `w − i`, so the prompt takes `M + k − 1` waves; each device
//! starts once the host has recorded those before it (`start_d`), and
//! copies its input from and its output to host memory. On one device a
//! prompt runs in batches of `n_batch` tokens.

pub mod probe;

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use anyhow::{Result, bail};
use gguf::GgmlType;
use serde::{Deserialize, Serialize};

use crate::kernels::kernel_type;

/// Token counts at which the prompt products of a [`DeviceProfile`] are measured.
pub const PROBE_TOKENS: [u32; 6] = [16, 32, 64, 128, 256, 512];

/// Matrix rows at which the dense prompt products of a [`DeviceProfile`] are measured.
pub const PROBE_ROWS: [u32; 3] = [1024, 4096, 16384];

/// How much faster (in speed: reference requests per second) a candidate
/// with more devices must be to win under [`Placement::Auto`]: 3%. Closer
/// than that, the predictions can't tell them apart (they are within about
/// 5% of measured speeds, and their ranking of arrangements is better), so
/// the one with fewer devices wins and leaves the others free.
pub const PLACE_MARGIN: f64 = 0.03;

/// Share of a device's free memory that a plan may fill. The rest is
/// headroom for block rounding, the kernel-tuning buffers of a load (about
/// 24 MB), the upload staging buffer and the driver.
pub const FIT_MARGIN: f64 = 0.95;

/// Host seconds to record one kernel launch, for layers whose times weren't
/// measured ([`Calibration`]): about what qwen3-coder:30b's layers take.
pub const RECORD_DISPATCH: f64 = 5e-6;

/// Smallest context the automatic size shrinks to so that a model fits in
/// VRAM (Ollama's smallest default). A model that doesn't fit even then keeps
/// this context and puts what doesn't fit in system memory.
pub const AUTO_CTX_MIN: usize = 4096;

/// The automatic context shrinks in steps of this many tokens.
pub const AUTO_CTX_STEP: usize = 1024;

/// How layers are placed when a model is loaded onto two or more devices
/// without an explicit split (`--placement`, `$VKLLM_PLACEMENT`, config
/// `placement`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Placement {
    /// Predict the reference request's time on every set of devices that
    /// holds the model, and use the fastest; fewer devices win when they
    /// are within [`PLACE_MARGIN`] of it.
    #[default]
    Auto,
    /// The fewest devices that hold the model, and the fastest of those sets.
    Fewest,
    /// The placement before this planner: one F16 read-rate probe per device
    /// at every load, the fastest device moved last, devices filled fastest
    /// first to 85% of their free memory. Kept for comparisons.
    Legacy,
}

impl Placement {
    /// Every value, in the order help texts list them.
    pub const ALL: [Placement; 3] = [Placement::Auto, Placement::Fewest, Placement::Legacy];

    /// The name used by `--placement`, `$VKLLM_PLACEMENT` and the config file.
    pub fn name(self) -> &'static str {
        match self {
            Placement::Auto => "auto",
            Placement::Fewest => "fewest",
            Placement::Legacy => "legacy",
        }
    }

    /// Parses `auto`, `fewest` or `legacy` (case-insensitive).
    pub fn parse(s: &str) -> Result<Placement> {
        let s = s.trim();
        match Placement::ALL.into_iter().find(|p| p.name().eq_ignore_ascii_case(s)) {
            Some(p) => Ok(p),
            None => bail!("unknown placement {s:?} (expected auto, fewest or legacy)"),
        }
    }

    /// `$VKLLM_PLACEMENT`, if set (an unknown value is an error).
    pub fn from_env() -> Result<Option<Placement>> {
        match std::env::var("VKLLM_PLACEMENT") {
            Ok(v) => Placement::parse(&v).map(Some).map_err(|e| e.context("VKLLM_PLACEMENT")),
            Err(_) => Ok(None),
        }
    }

    /// The setting in force: `flag` (`--placement`), else
    /// `$VKLLM_PLACEMENT`, else `saved` (the config file's `placement`),
    /// else [`Placement::Auto`].
    pub fn resolve(flag: Option<Placement>, saved: Option<&str>) -> Result<Placement> {
        if let Some(p) = flag {
            return Ok(p);
        }
        if let Some(p) = Placement::from_env()? {
            return Ok(p);
        }
        match saved {
            Some(s) => Placement::parse(s).map_err(|e| e.context("the config file's placement")),
            None => Ok(Placement::Auto),
        }
    }
}

impl std::str::FromStr for Placement {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Placement::parse(s)
    }
}

impl std::fmt::Display for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The request whose time the planner predicts: a prompt of `prompt` tokens,
/// then `generate` generated tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    /// Prompt tokens.
    pub prompt: usize,
    /// Generated tokens.
    pub generate: usize,
}

impl Default for Request {
    /// 2,000 prompt tokens and 200 generated: close to coding and agent work.
    fn default() -> Self {
        Request { prompt: 2000, generate: 200 }
    }
}

impl Request {
    /// `$VKLLM_PLACE_REQUEST` (`<prompt>,<generated>`, e.g. `500,500`), else
    /// the default. A value that doesn't parse is an error.
    pub fn from_env() -> Result<Request> {
        let Ok(v) = std::env::var("VKLLM_PLACE_REQUEST") else { return Ok(Request::default()) };
        let parts: Vec<&str> = v.split(',').map(str::trim).collect();
        match parts[..] {
            [p, g] => match (p.parse::<usize>(), g.parse::<usize>()) {
                (Ok(prompt), Ok(generate)) if prompt > 0 => Ok(Request { prompt, generate }),
                _ => bail!("VKLLM_PLACE_REQUEST={v:?}: expected two token counts, the prompt at least 1, e.g. 2000,200"),
            },
            _ => bail!("VKLLM_PLACE_REQUEST={v:?}: expected two token counts, the prompt at least 1, e.g. 2000,200"),
        }
    }
}

/// A device's measured speeds (see [`probe`]), cached in
/// `$VKLLM_CACHE/devices.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceProfile {
    /// What it was measured for ([`probe::profile_key`]); a profile whose key
    /// no longer matches the device is measured again.
    pub key: String,
    /// The device's name, for display.
    pub name: String,
    /// Matrix-vector products (one token): bytes of weights in GPU layout
    /// read per second, per weight type with kernels of its own (ggml's name,
    /// e.g. `Q4_K`; see [`kernel_type`]).
    pub read: BTreeMap<String, f64>,
    /// Dense prompt products: multiply-adds per second per weight type, for
    /// each of [`PROBE_ROWS`] (matrices of that many rows of 4,096) at each
    /// of [`PROBE_TOKENS`] tokens: `[row][tokens]`, flattened.
    pub dense: BTreeMap<String, Vec<f64>>,
    /// Expert prompt products: multiply-adds per second per weight type when
    /// each expert gets each of [`PROBE_TOKENS`] (token, slot) pairs.
    pub expert: BTreeMap<String, Vec<f64>>,
    /// Prompt attention (`flash_prefill`): multiply-adds per second, query ·
    /// key and weight · value counted. 0 when the device has no such kernel.
    pub attention: f64,
    /// GPU seconds each small kernel adds (launch and barrier).
    pub dispatch: f64,
    /// Host seconds of one submission's round trip (record, submit, wait).
    pub submit: f64,
    /// Bytes per second the device copies from VRAM to host memory.
    pub host_write: f64,
    /// Bytes per second the device copies from host memory to VRAM.
    pub host_read: f64,
}

impl DeviceProfile {
    /// Slowest positive value of `map` (the fallback for a type that wasn't measured).
    fn slowest(map: &BTreeMap<String, f64>) -> f64 {
        map.values().copied().filter(|v| v.is_finite() && *v > 0.0).fold(f64::INFINITY, f64::min).min(1e15)
    }

    /// Two headline numbers, as `vkllm devices` and the UI show them: bytes
    /// per second reading 4-bit (Q4_K) weights for one token, and
    /// multiply-adds per second on them for a 512-token prompt.
    pub fn headline(&self) -> (f64, f64) {
        (self.read_rate(GgmlType::Q4_K), self.dense_rate(GgmlType::Q4_K, 4096.0, 512.0))
    }

    /// Matrix-vector read rate for `ty` (bytes/s).
    pub fn read_rate(&self, ty: GgmlType) -> f64 {
        match self.read.get(kernel_type(ty).name()) {
            Some(&r) if r.is_finite() && r > 0.0 => r,
            _ => Self::slowest(&self.read),
        }
    }

    /// `map`'s values for `ty` (`len` of them, all positive), else the
    /// slowest measured type's at each place (a type that wasn't measured).
    fn values(map: &BTreeMap<String, Vec<f64>>, ty: GgmlType, len: usize) -> Vec<f64> {
        let ok = |v: &&Vec<f64>| v.len() == len && v.iter().all(|x| x.is_finite() && *x > 0.0);
        match map.get(kernel_type(ty).name()).filter(ok) {
            Some(v) => v.clone(),
            None => {
                let all: Vec<&Vec<f64>> = map.values().filter(ok).collect();
                if all.is_empty() {
                    return vec![1e9; len];
                }
                (0..len).map(|i| all.iter().map(|v| v[i]).fold(f64::INFINITY, f64::min)).collect()
            }
        }
    }

    /// `v` (measured at `at`) at `x`: interpolated in log₂ x, held at the
    /// last value above the range; below it, following the slope of the
    /// first two points in log-log terms (proportional at most).
    fn interp(at: &[f64], v: &[f64], x: f64) -> f64 {
        if x <= at[0] {
            let slope = ((v[1] / v[0]).ln() / (at[1] / at[0]).ln()).clamp(0.0, 1.0);
            return v[0] * (x.max(1.0) / at[0]).powf(slope);
        }
        for i in 0..at.len() - 1 {
            if x < at[i + 1] {
                let t = (x / at[i]).log2() / (at[i + 1] / at[i]).log2();
                return v[i] + t * (v[i + 1] - v[i]);
            }
        }
        v[v.len() - 1]
    }

    /// Dense prompt rate (multiply-adds/s) of `ty` for a matrix of `rows`
    /// rows and `n` tokens: interpolated between the measured rows and token
    /// counts in log2 of each (below the smallest token count along the
    /// measured slope, above the largest held).
    pub fn dense_rate(&self, ty: GgmlType, rows: f64, n: f64) -> f64 {
        let t = PROBE_TOKENS.len();
        let v = Self::values(&self.dense, ty, PROBE_ROWS.len() * t);
        let tokens = PROBE_TOKENS.map(|x| x as f64);
        let by_rows: Vec<f64> = (0..PROBE_ROWS.len()).map(|r| Self::interp(&tokens, &v[r * t..(r + 1) * t], n)).collect();
        Self::interp(&PROBE_ROWS.map(|x| x as f64), &by_rows, rows)
    }

    /// Expert prompt rate (multiply-adds/s) of `ty` with `per` pairs per expert.
    pub fn expert_rate(&self, ty: GgmlType, per: f64) -> f64 {
        Self::interp(&PROBE_TOKENS.map(|x| x as f64), &Self::values(&self.expert, ty, PROBE_TOKENS.len()), per)
    }

    /// Prompt attention rate (multiply-adds/s); the F16 dense rate at 512
    /// tokens when the device has no `flash_prefill`.
    pub fn attention_rate(&self) -> f64 {
        if self.attention.is_finite() && self.attention > 0.0 { self.attention } else { self.dense_rate(GgmlType::F16, 4096.0, 512.0) }
    }

    /// Seconds for tensor `t` on `n` tokens (prompt products for `n` > 1,
    /// matrix-vector products for one).
    pub fn tensor_time(&self, t: &TensorCost, n: f64) -> f64 {
        let read = t.bytes as f64 / self.read_rate(t.ty);
        match t.experts {
            None if n <= 1.0 => read,
            None => {
                let compute = t.macs as f64 * n / self.dense_rate(t.ty, t.rows as f64, n);
                // A few tokens: the weights are still read at least once.
                if n < PROBE_TOKENS[0] as f64 { compute.max(read) } else { compute }
            }
            Some((experts, used)) => {
                let (e, u) = (experts.max(1) as f64, used.max(1) as f64);
                if n <= 1.0 {
                    return read * u / e;
                }
                // Pairs per expert, and the experts the batch touches (each read at least once).
                let per = n * u / e;
                let touched = e * (1.0 - (1.0 - u / e).powf(n));
                let compute = t.macs as f64 / e * n * u / self.expert_rate(t.ty, per);
                compute.max(read * touched / e)
            }
        }
    }
}

/// What one weight tensor costs at run time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorCost {
    /// Its weight type.
    pub ty: GgmlType,
    /// Bytes in GPU layout (all experts, for an expert tensor).
    pub bytes: u64,
    /// Multiply-adds per token of the whole tensor: rows × row length (for an
    /// expert tensor, of all experts; a token runs `used / experts` of it).
    pub macs: u64,
    /// Rows of the matrix (of one expert, for an expert tensor).
    pub rows: u64,
    /// An expert tensor's (experts, experts each token uses); `None` for a dense one.
    pub experts: Option<(u32, u32)>,
}

/// What one layer (or the output, or a prediction head) costs per token,
/// apart from its memory (see [`Budget`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerCost {
    /// Its weight matrices.
    pub tensors: Vec<TensorCost>,
    /// Times it runs per token: Inkling 2's loop core runs once per pass; 1 otherwise.
    pub runs: u32,
    /// Bytes of KV cache read per position a query sees (0 without attention).
    pub kv_bytes: u64,
    /// Attention multiply-adds per (query, position seen) pair.
    pub attn_macs: u64,
    /// Positions a query sees at most (a sliding window); 0: all of them.
    pub window: usize,
    /// Bytes of recurrent state (Mamba2, Gated DeltaNet) read and written
    /// per token, and updated per prompt token.
    pub state: u64,
    /// Kernel launches per run (an estimate).
    pub dispatches: u32,
    /// On the output device, a prompt batch runs it on the batch's last row
    /// alone, which costs as much as a generated token: Gemma 4's layers
    /// that reuse an earlier layer's KV cache add nothing to a cache, so
    /// only the row whose logits are wanted needs them.
    pub last_row: bool,
}

impl Default for LayerCost {
    fn default() -> Self {
        LayerCost { tensors: Vec::new(), runs: 1, kv_bytes: 0, attn_macs: 0, window: 0, state: 0, dispatches: 0, last_row: false }
    }
}

impl LayerCost {
    /// Positions a query at position `p` sees.
    fn seen(&self, p: f64) -> f64 {
        if self.window > 0 { p.min(self.window as f64) } else { p }
    }

    /// Seconds per generated token on `dev` at position `p`.
    fn gen_time(&self, dev: &DeviceProfile, p: f64) -> f64 {
        let weights: f64 = self.tensors.iter().map(|t| dev.tensor_time(t, 1.0)).sum();
        let kv = self.kv_bytes as f64 * self.seen(p) / dev.read_rate(GgmlType::F16);
        let state = 2.0 * self.state as f64 / dev.read_rate(GgmlType::F32);
        (weights + kv + state + self.dispatches as f64 * dev.dispatch) * self.runs as f64
    }

    /// Seconds of the matrix products, state updates and launches of a batch
    /// of `n` tokens on `dev` (a state update counted as one multiply-add
    /// per two bytes of state, at the attention rate).
    fn prompt_products(&self, dev: &DeviceProfile, n: f64) -> f64 {
        let products: f64 = self.tensors.iter().map(|t| dev.tensor_time(t, n)).sum();
        let state = n * self.state as f64 / 2.0 / dev.attention_rate();
        (products + state + self.dispatches as f64 * dev.dispatch) * self.runs as f64
    }

    /// Attention seconds per (query, position seen) pair on `dev`.
    fn attn_coef(&self, dev: &DeviceProfile) -> f64 {
        self.attn_macs as f64 * self.runs as f64 / dev.attention_rate()
    }
}

/// The model's run-time costs (see [`LayerCost`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCost {
    /// One entry per layer.
    pub layers: Vec<LayerCost>,
    /// The output device's own work: the output matrix and norms (once per
    /// generated token; one row per prompt batch).
    pub output: LayerCost,
    /// A multi-token prediction head, which catches up on every batch (prompt
    /// rows and generated tokens) on the output device.
    pub head: Option<LayerCost>,
    /// Floats per token handed from one device to the next.
    pub handoff_floats: usize,
}

/// Memory needs at one context length, in bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Budget {
    /// Per layer: its weights (GPU layout).
    pub layer_weights: Vec<u64>,
    /// Per layer: its KV cache or recurrent state.
    pub layer_cache: Vec<u64>,
    /// The output device's share that costs time per token: the output
    /// matrix and norms, a prediction head and its buffers.
    pub output_weights: u64,
    /// More room on the output device that costs no time per token: image
    /// and audio encoders.
    pub output_room: u64,
    /// Room for the draft model on the output device (0: none).
    pub draft: u64,
    /// Per selected device: its scratch buffers as a device before the
    /// output one, and as the output device.
    pub scratch: Vec<[u64; 2]>,
}

impl Budget {
    /// Bytes device `pos` (in the selected list) needs for `layers`, as the
    /// output device or not, with or without the draft's room.
    pub fn need(&self, pos: usize, layers: Range<usize>, output: bool, draft: bool) -> u64 {
        let l: u64 = layers.map(|l| self.layer_weights[l] + self.layer_cache[l]).sum();
        let fixed = if output { self.output_weights + self.output_room + if draft { self.draft } else { 0 } } else { 0 };
        l + self.scratch[pos][output as usize] + fixed
    }
}

/// A selected device, as the planner sees it.
#[derive(Debug, Clone)]
pub struct PlanDevice {
    /// Vulkan index (as `vkllm devices` lists it).
    pub index: usize,
    /// Its name.
    pub name: String,
    /// Free VRAM, bytes.
    pub free: u64,
    /// Its speeds.
    pub profile: DeviceProfile,
    /// The model's layers as measured on it, if they were.
    pub calibration: Option<Calibration>,
    /// How much of the time other loaded models keep it busy when they
    /// answer (0: not at all). Its GPU times count `1 + busy` times (see the
    /// module docs).
    pub busy: f64,
}

/// What one layer of a model measured on a device: seconds, with each
/// step's submission round trip taken out.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerTimes {
    /// One generated token at position [`Request::prompt`]: host time to
    /// record its commands.
    pub token_rec: f64,
    /// The same token's time from submission to completion.
    pub token_gpu: f64,
    /// The reference prompt in batches of `n_batch` (one device), all of
    /// them, recording included.
    pub batch: f64,
    /// The same in micro-batches (two or more devices).
    pub micro: f64,
}

/// A model's layers as measured on one device: some layers are run for real
/// (one of each kind), and every layer's predicted times are scaled by how
/// far its kind's measured layer was from its own prediction. Time per
/// layer is dominated by fixed costs per kernel (expert routing, attention
/// set-up, recording commands on the host) that the device profile alone
/// doesn't capture.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Calibration {
    /// Per layer of the model: which entry of `measured` stands for it.
    pub of_layer: Vec<Option<usize>>,
    /// Measured layers: (layer index, times).
    pub measured: Vec<(usize, LayerTimes)>,
}

/// Constraints on where devices may meet.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rules {
    /// Boundaries (the first layer of a device after the first) that may not
    /// be used: any `b` inside one of these ranges. Gemma 4's layers that
    /// reuse another layer's KV cache stay with that layer
    /// (`keep_kv_sources`); Inkling 2's loop core stays on one device.
    pub forbidden: Vec<Range<usize>>,
    /// With a draft model: the first layer the output device must hold.
    /// Gemma 4's draft reads the caches of the last sliding-window and the
    /// last global layer; Inkling 2's DSpark draft reads states from across
    /// the model (0: everything on one device).
    pub draft_from: Option<usize>,
}

impl Rules {
    /// Whether a device may start at layer `b` (`with_draft`: the draft's rule applies).
    pub fn allowed(&self, b: usize, with_draft: bool) -> bool {
        !self.forbidden.iter().any(|r| r.contains(&b)) && !(with_draft && self.draft_from.is_some_and(|f| b > f))
    }
}

/// How the context length is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtxRule {
    /// This context (`--ctx`, `num_ctx`): a candidate that can't hold it is out.
    Fixed(usize),
    /// Automatic: the largest that fits on the candidate's devices, at most
    /// `wanted`, at least [`AUTO_CTX_MIN`] (or `wanted`, if smaller).
    Auto {
        /// The size asked for (by total VRAM, capped at the training context).
        wanted: usize,
        /// A candidate that doesn't hold this much (or `wanted`, if smaller)
        /// is out: more than [`AUTO_CTX_MIN`] only beside other models.
        least: usize,
    },
}

/// Everything [`plan`] needs.
pub struct PlanInput<'a> {
    /// The selected devices, in the order given.
    pub devices: &'a [PlanDevice],
    /// The model's run-time costs.
    pub cost: &'a ModelCost,
    /// Its memory needs at a context length.
    pub budget: &'a dyn Fn(usize) -> Budget,
    /// Context length rule.
    pub ctx: CtxRule,
    /// Where devices may meet.
    pub rules: Rules,
    /// Whether a draft model will be loaded (its room is in [`Budget::draft`]).
    pub draft: bool,
    /// The request to predict.
    pub request: Request,
    /// Prompt batch size on one device.
    pub n_batch: usize,
    /// Prompt micro-batch on two or more devices (0: not pipelined).
    pub chunk: usize,
    /// Which candidate to pick.
    pub placement: Placement,
    /// For one of several models meant to stay loaded together: how many of
    /// them are still to be loaded after it.
    pub shared: Option<usize>,
}

/// One arrangement of the model on a set of devices.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Positions in [`PlanInput::devices`] in pipeline order; the last holds the output.
    pub order: Vec<usize>,
    /// Layers per device, in the same order (contiguous, none empty).
    pub ranges: Vec<Range<usize>>,
    /// Context length.
    pub n_ctx: usize,
    /// Bytes each device needs, in the same order.
    pub need: Vec<u64>,
    /// Predicted prompt seconds for the reference request.
    pub prompt_s: f64,
    /// Predicted seconds per generated token.
    pub gen_s: f64,
    /// Predicted seconds of the whole reference request.
    pub score: f64,
    /// The score it competes with: `score`, or more when it slows other
    /// models down (see the module docs).
    pub crowded: f64,
}

impl Candidate {
    /// Predicted prompt speed, tokens/s.
    pub fn prompt_rate(&self, r: Request) -> f64 {
        r.prompt as f64 / self.prompt_s.max(1e-12)
    }

    /// Predicted generation speed, tokens/s.
    pub fn gen_rate(&self) -> f64 {
        1.0 / self.gen_s.max(1e-12)
    }
}

/// A set of devices that can't hold the model, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Rejected {
    /// Positions in [`PlanInput::devices`] in pipeline order.
    pub order: Vec<usize>,
    /// Why.
    pub reason: String,
}

/// What [`plan`] decided.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Every candidate that holds the model, in the order to try them: the
    /// pick first, then the next by the same rule. Empty when none does.
    pub candidates: Vec<Candidate>,
    /// The device sets that don't hold the model.
    pub rejected: Vec<Rejected>,
    /// Whether the draft model fits beside the picked candidate: false when
    /// there is none, or it was planned without it (it is then not loaded).
    pub draft: bool,
    /// Whether a draft model was asked for but doesn't fit anywhere beside
    /// the model, so the candidates were planned without it.
    pub draft_dropped: bool,
    /// The request the scores predict.
    pub request: Request,
    /// Whether it was planned to share the devices ([`PlanInput::shared`]).
    pub shared: bool,
}

/// The arrangement a load used and its predicted speeds (see
/// `Model::placement`).
#[derive(Debug, Clone, PartialEq)]
pub struct Chosen {
    /// The rule it was picked by.
    pub placement: Placement,
    /// Vulkan indices of its devices in pipeline order (the last holds the output).
    pub devices: Vec<usize>,
    /// Layers per device, in the same order.
    pub ranges: Vec<Range<usize>>,
    /// Predicted prompt speed (tokens/s) for [`Chosen::request`].
    pub prompt_rate: f64,
    /// Predicted generation speed (tokens/s).
    pub gen_rate: f64,
    /// The request predicted.
    pub request: Request,
    /// Candidates ranked before it that didn't load (something didn't fit in VRAM).
    pub skipped: usize,
}

impl Chosen {
    /// One line for `vkllm run` and `vkllm bench`, e.g. `placement auto:
    /// devices 1 > 2, predicted 2000-token prompt 812 tok/s, generation 45.1 tok/s`.
    pub fn summary(&self) -> String {
        let devs: Vec<String> = self.devices.iter().map(|d| d.to_string()).collect();
        let skipped = match self.skipped {
            0 => String::new(),
            n => format!(" ({n} better-ranked arrangement{} didn't fit when loaded)", if n == 1 { "" } else { "s" }),
        };
        format!(
            "placement {}: device{} {}, predicted {}-token prompt {:.0} tok/s, generation {:.1} tok/s{skipped}",
            self.placement,
            if devs.len() == 1 { "" } else { "s" },
            devs.join(" > "),
            self.request.prompt,
            self.prompt_rate,
            self.gen_rate
        )
    }
}

/// `bytes` as GB with one decimal.
fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Why `c` ranks below the pick `p` under `placement` (`fastest`: the best
/// score, with the other models counted in).
fn lost(c: &Candidate, p: &Candidate, fastest: f64, placement: Placement, shared: bool) -> String {
    let pct = |a: f64, b: f64| (a / b - 1.0) * 100.0;
    let (n, np) = (c.order.len(), p.order.len());
    if shared && c.n_ctx < p.n_ctx {
        return "a shorter context than the pick".to_owned();
    }
    if c.score < p.score && c.crowded > p.crowded {
        return format!("{:.0}% faster than the pick, but it slows the other models down more", pct(p.score, c.score));
    }
    match placement {
        Placement::Auto if n < np => format!("{:.0}% slower than the fastest (fewer devices win within {:.0}%)", pct(c.crowded, fastest), PLACE_MARGIN * 100.0),
        Placement::Auto if n > np && c.crowded < p.crowded => {
            format!("{:.1}% faster than the pick, within the {:.0}% where fewer devices win", pct(p.crowded, c.crowded), PLACE_MARGIN * 100.0)
        }
        Placement::Fewest | Placement::Legacy if n > np => "more devices than the pick".to_owned(),
        _ if c.crowded <= p.crowded * (1.0 + SAME_SCORE) => "as fast as the pick (the selection order decides)".to_owned(),
        _ => format!("{:.0}% slower than the pick", pct(c.crowded, p.crowded)),
    }
}

/// A table of `plan`'s candidates (the pick first) and rejected device sets,
/// for `vkllm place` and `$VKLLM_VERBOSE`: per candidate its devices
/// (Vulkan indices, the output device last), layers, context, memory per
/// device, predicted speeds and request time, and why it lost.
pub fn describe(plan: &Plan, devices: &[PlanDevice], placement: Placement) -> Vec<String> {
    let mut out = Vec::new();
    let r = plan.request;
    out.push(format!(
        "placement {placement}{}: predicted time of a {}-token prompt and {} generated tokens{}",
        if plan.shared { ", devices shared with other models" } else { "" },
        r.prompt,
        r.generate,
        if plan.draft_dropped { " (the draft model doesn't fit beside the model: not loaded)" } else { "" }
    ));
    let longest = plan.candidates.first().map_or(0, |c| c.n_ctx);
    let fastest = plan.candidates.iter().filter(|c| !plan.shared || c.n_ctx == longest).map(|c| c.crowded).fold(f64::INFINITY, f64::min);
    for (i, c) in plan.candidates.iter().enumerate() {
        let devs: Vec<String> = c.order.iter().map(|&p| devices[p].index.to_string()).collect();
        let layers: Vec<String> = c.ranges.iter().map(|r| format!("{}..{}", r.start, r.end)).collect();
        let why = if i == 0 { "pick".to_owned() } else { lost(c, &plan.candidates[0], fastest, placement, plan.shared) };
        out.push(format!(
            "  {:<2} devices {:<9} layers {:<18} ctx {:>6}  prompt {:>6.0} tok/s  gen {:>6.1} tok/s  {:>7.2} s  {why}",
            if i == 0 { "*" } else { "" },
            devs.join(">"),
            layers.join(" "),
            c.n_ctx,
            c.prompt_rate(r),
            c.gen_rate(),
            c.score
        ));
        let mem: Vec<String> = c.order.iter().zip(&c.need).map(|(&p, &n)| format!("{}: {} of {} free", devices[p].index, gb(n), gb(devices[p].free))).collect();
        out.push(format!("      memory {}", mem.join(", ")));
    }
    for x in &plan.rejected {
        let devs: Vec<String> = x.order.iter().map(|&p| devices[p].index.to_string()).collect();
        out.push(format!("  -  devices {:<9} {}", devs.join(">"), x.reason));
    }
    out
}

/// The largest context below `wanted`, a multiple of [`AUTO_CTX_STEP`] from
/// [`AUTO_CTX_MIN`] up, for which `fits` holds (a binary search: a smaller
/// context never needs more memory); [`AUTO_CTX_MIN`] (or `wanted`, if
/// smaller) when none does.
pub fn shrink_ctx(wanted: usize, mut fits: impl FnMut(usize) -> Result<bool>) -> Result<usize> {
    let floor = AUTO_CTX_MIN.min(wanted);
    let mut best = floor;
    let (mut lo, mut hi) = (floor / AUTO_CTX_STEP + 1, wanted.saturating_sub(1) / AUTO_CTX_STEP);
    while lo <= hi {
        let mid = (lo + hi) / 2;
        if fits(mid * AUTO_CTX_STEP)? {
            best = mid * AUTO_CTX_STEP;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    Ok(best)
}

/// Per selected device: its costs for this model and request, computed once.
struct DevTimes {
    /// Per layer: GPU seconds per generated token.
    token: Vec<f64>,
    /// Per layer: host seconds recording its commands, per step.
    rec: Vec<f64>,
    /// Output and head recording seconds per step (on the output device).
    out_rec: f64,
    /// Per layer: factors on its predicted prompt time in batches of
    /// `n_batch` and in micro-batches (measured / predicted), and whether it
    /// was measured (its recording is then in those times).
    f_batch: Vec<f64>,
    f_micro: Vec<f64>,
    measured: Vec<bool>,
    /// Output and head seconds per generated token (on the output device).
    out_gen: f64,
    /// Per layer, per batch size: product and launch seconds.
    products: HashMap<usize, Vec<f64>>,
    /// Head products per batch size.
    head_products: HashMap<usize, f64>,
    /// Output seconds per prompt batch (one row).
    out_row: f64,
    /// Per layer: attention seconds per (query, position seen).
    attn: Vec<f64>,
    /// Head attention seconds per (query, position seen).
    head_attn: f64,
    submit: f64,
    host_write: f64,
    host_read: f64,
}

/// Predicts candidates' times (see the module docs).
struct Scorer<'a> {
    input: &'a PlanInput<'a>,
    devs: Vec<DevTimes>,
    /// Prompt batches on one device, and micro-batches on several: (tokens, first position).
    batches: Vec<(usize, usize)>,
    micro: Vec<(usize, usize)>,
}

impl<'a> Scorer<'a> {
    fn new(input: &'a PlanInput<'a>) -> Self {
        let r = input.request;
        let split = |size: usize| -> Vec<(usize, usize)> {
            let size = size.max(1);
            (0..r.prompt.div_ceil(size)).map(|i| ((r.prompt - i * size).min(size), i * size)).collect()
        };
        let batches = split(input.n_batch);
        let micro = if input.chunk > 0 && r.prompt > input.chunk { split(input.chunk) } else { batches.clone() };
        let sizes: Vec<usize> = batches.iter().chain(&micro).map(|b| b.0).collect();
        let gen_pos = r.prompt as f64 + r.generate as f64 / 2.0;
        let cost = input.cost;
        let n_layer = cost.layers.len();
        let devs = input
            .devices
            .iter()
            .map(|d| {
                let p = &d.profile;
                let mut products = HashMap::new();
                let mut head_products = HashMap::new();
                for &n in &sizes {
                    products.entry(n).or_insert_with(|| cost.layers.iter().map(|l| l.prompt_products(p, n as f64)).collect::<Vec<f64>>());
                    head_products.entry(n).or_insert_with(|| cost.head.as_ref().map_or(0.0, |h| h.prompt_products(p, n as f64)));
                }
                let attn: Vec<f64> = cost.layers.iter().map(|l| l.attn_coef(p)).collect();
                // A layer's predicted prompt time over `list` (products, attention).
                let prompt_of = |l: usize, list: &[(usize, usize)]| -> f64 {
                    list.iter().map(|&(n, p0)| products[&n][l] + attn[l] * n as f64 * cost.layers[l].seen(p0 as f64 + (n as f64 + 1.0) / 2.0)).sum()
                };
                let mut token: Vec<f64> = cost.layers.iter().map(|l| l.gen_time(p, gen_pos)).collect();
                let mut rec: Vec<f64> = cost.layers.iter().map(|l| l.dispatches as f64 * l.runs as f64 * RECORD_DISPATCH).collect();
                let mut f_batch = vec![1.0; n_layer];
                let mut f_micro = vec![1.0; n_layer];
                let mut measured = vec![false; n_layer];
                if let Some(c) = &d.calibration {
                    // Factors of each measured layer, clamped against a bad measurement.
                    let ratio = |m: f64, p: f64| if m > 0.0 && p > 0.0 { (m / p).clamp(0.1, 10.0) } else { 1.0 };
                    let factors: Vec<(f64, f64, f64)> = c
                        .measured
                        .iter()
                        .map(|&(r0, t)| {
                            let r0 = r0.min(n_layer - 1);
                            let gpu = ratio(t.token_gpu, cost.layers[r0].gen_time(p, r.prompt as f64));
                            // A measured prompt includes its recording, which
                            // `stage` then leaves out for the layers it stands for.
                            (gpu, ratio(t.batch, prompt_of(r0, &batches)), ratio(t.micro, prompt_of(r0, &micro)))
                        })
                        .collect();
                    for l in 0..n_layer {
                        let Some(i) = c.of_layer.get(l).copied().flatten().filter(|&i| i < c.measured.len()) else { continue };
                        let (r0, t) = c.measured[i];
                        let r0 = r0.min(n_layer - 1);
                        token[l] *= factors[i].0;
                        // Recording scales with the layer's kernels.
                        let k = |x: usize| cost.layers[x].dispatches.max(1) as f64 * cost.layers[x].runs as f64;
                        rec[l] = t.token_rec * k(l) / k(r0);
                        f_batch[l] = factors[i].1;
                        f_micro[l] = factors[i].2;
                        measured[l] = true;
                    }
                }
                // Other models' work takes its turns between this one's.
                let slow = 1.0 + d.busy.max(0.0);
                if slow > 1.0 {
                    token.iter_mut().for_each(|t| *t *= slow);
                    f_batch.iter_mut().chain(&mut f_micro).chain(head_products.values_mut()).for_each(|f| *f *= slow);
                }
                let out_rec = (cost.output.dispatches as f64 + cost.head.as_ref().map_or(0.0, |h| h.dispatches as f64)) * RECORD_DISPATCH;
                DevTimes {
                    token,
                    rec,
                    out_rec,
                    f_batch,
                    f_micro,
                    measured,
                    out_gen: slow * (cost.output.gen_time(p, gen_pos) + cost.head.as_ref().map_or(0.0, |h| h.gen_time(p, gen_pos))),
                    products,
                    head_products,
                    out_row: slow * cost.output.gen_time(p, 0.0),
                    attn,
                    head_attn: slow * cost.head.as_ref().map_or(0.0, |h| h.attn_coef(p)),
                    submit: p.submit.max(0.0),
                    host_write: p.host_write.max(1e6),
                    host_read: p.host_read.max(1e6),
                }
            })
            .collect();
        Scorer { input, devs, batches, micro }
    }

    /// Seconds device `pos` spends on `layers` for a batch of `n` tokens
    /// from position `p0`, recording included (`micro`: a micro-batch of a
    /// pipelined prompt).
    fn stage(&self, pos: usize, layers: Range<usize>, (n, p0): (usize, usize), output: bool, last_batch: bool, micro: bool) -> f64 {
        let d = &self.devs[pos];
        let cost = self.input.cost;
        let prods = &d.products[&n];
        // Positions seen, on average over the batch's queries.
        let mid = p0 as f64 + (n as f64 + 1.0) / 2.0;
        let mut t: f64 = layers
            .map(|l| {
                if output && cost.layers[l].last_row {
                    return d.token[l] + d.rec[l];
                }
                let f = if micro { d.f_micro[l] } else { d.f_batch[l] };
                let rec = if d.measured[l] { 0.0 } else { d.rec[l] };
                (prods[l] + d.attn[l] * n as f64 * cost.layers[l].seen(mid) + rec) * f
            })
            .sum();
        if output {
            t += d.out_rec;
            t += d.head_products[&n] + cost.head.as_ref().map_or(0.0, |h| d.head_attn * n as f64 * h.seen(mid));
            if last_batch {
                t += d.out_row;
            }
        }
        t
    }

    /// (prompt seconds, seconds per generated token) of `order` holding `ranges`.
    fn times(&self, order: &[usize], ranges: &[Range<usize>]) -> (f64, f64) {
        let k = order.len();
        let hand = (self.input.cost.handoff_floats * 4) as f64;
        // Generation: every device in turn, then the output. The engine
        // records a device's commands while the device before it computes,
        // but runs of one, two and three devices show no gain from that
        // (the wait for each device costs about as much), so each device's
        // recording counts in full. Every device copies its input rows from
        // host memory (the first, the token embeddings) and all but the last
        // its output rows back.
        let gpu = |i: usize| -> f64 {
            let d = &self.devs[order[i]];
            let mut t = ranges[i].clone().map(|l| d.token[l]).sum::<f64>() + d.submit + hand / d.host_read;
            if i + 1 < k {
                t += hand / d.host_write;
            }
            if i + 1 == k {
                t += d.out_gen;
            }
            t
        };
        let rec = |i: usize| -> f64 {
            let d = &self.devs[order[i]];
            ranges[i].clone().map(|l| d.rec[l]).sum::<f64>() + if i + 1 == k { d.out_rec } else { 0.0 }
        };
        let per_token: f64 = (0..k).map(|i| rec(i) + gpu(i)).sum();
        // Prompt.
        let prompt = if k == 1 {
            let pos = order[0];
            let d = &self.devs[pos];
            let nb = self.batches.len();
            self.batches.iter().enumerate().map(|(j, &b)| self.stage(pos, ranges[0].clone(), b, true, j + 1 == nb, false) + d.submit + b.0 as f64 * hand / d.host_read).sum()
        } else if self.micro.len() == 1 || self.input.chunk == 0 {
            // Not pipelined: each batch runs the devices one after another.
            let nb = self.batches.len();
            self.batches
                .iter()
                .enumerate()
                .map(|(j, &b)| {
                    (0..k)
                        .map(|i| {
                            let d = &self.devs[order[i]];
                            let io = if i + 1 < k { b.0 as f64 * hand / d.host_write } else { 0.0 } + b.0 as f64 * hand / d.host_read;
                            self.stage(order[i], ranges[i].clone(), b, i + 1 == k, j + 1 == nb, false) + io + d.submit
                        })
                        .sum::<f64>()
                })
                .sum()
        } else {
            // In each wave the host records and submits the active devices
            // one after another, so a device starts once those before it are
            // recorded: its stage (recording included) starts after theirs.
            let m = self.micro.len();
            let mut total = 0.0;
            for w in 0..m + k - 1 {
                let mut slowest = 0f64;
                let mut submit = 0f64;
                let mut started = 0f64;
                for i in 0..k {
                    let Some(j) = w.checked_sub(i).filter(|&j| j < m) else { continue };
                    let b = self.micro[j];
                    let d = &self.devs[order[i]];
                    let io = if i + 1 < k { b.0 as f64 * hand / d.host_write } else { 0.0 } + b.0 as f64 * hand / d.host_read;
                    slowest = slowest.max(started + self.stage(order[i], ranges[i].clone(), b, i + 1 == k, j + 1 == m, true) + io);
                    started += rec(i);
                    submit = submit.max(d.submit);
                }
                total += slowest + submit;
            }
            total
        };
        (prompt, per_token)
    }

    fn score(&self, order: &[usize], ranges: &[Range<usize>]) -> (f64, f64, f64) {
        let (p, g) = self.times(order, ranges);
        (p, g, p + self.input.request.generate as f64 * g)
    }
}

/// Layer ranges from the ends of all devices but the last.
fn to_ranges(ends: &[usize], n_layer: usize) -> Vec<Range<usize>> {
    let mut start = 0;
    let mut out = Vec::with_capacity(ends.len() + 1);
    for &e in ends.iter().chain(std::iter::once(&n_layer)) {
        out.push(start..e);
        start = e;
    }
    out
}

struct Fitter<'a> {
    input: &'a PlanInput<'a>,
    order: &'a [usize],
    budget: &'a Budget,
    draft: bool,
    n_layer: usize,
}

impl Fitter<'_> {
    /// Whether device `i` of the order fits holding `layers`.
    fn fits(&self, i: usize, layers: Range<usize>) -> bool {
        let pos = self.order[i];
        let output = i + 1 == self.order.len();
        !layers.is_empty() && self.budget.need(pos, layers, output, self.draft) as f64 <= self.input.devices[pos].free as f64 * FIT_MARGIN
    }

    fn allowed(&self, b: usize) -> bool {
        self.input.rules.allowed(b, self.draft)
    }

    /// Whether every device fits and every boundary is allowed.
    fn valid(&self, ends: &[usize]) -> bool {
        ends.iter().all(|&b| self.allowed(b)) && to_ranges(ends, self.n_layer).into_iter().enumerate().all(|(i, r)| self.fits(i, r))
    }

    /// As many layers as fit on each device from the front (`front`) or the back.
    fn greedy(&self, front: bool) -> Option<Vec<usize>> {
        let k = self.order.len();
        let n = self.n_layer;
        if k > n {
            return None;
        }
        let mut ends = vec![0; k - 1];
        if front {
            let mut start = 0;
            for (i, end) in ends.iter_mut().enumerate() {
                // Leave a layer for each later device.
                let max = n - (k - 1 - i);
                *end = (start + 1..=max).rev().find(|&e| self.allowed(e) && self.fits(i, start..e))?;
                start = *end;
            }
        } else {
            let mut end = n;
            for i in (1..k).rev() {
                let min = i;
                let start = (min..end).find(|&s| self.allowed(s) && self.fits(i, s..end))?;
                ends[i - 1] = start;
                end = start;
            }
        }
        self.valid(&ends).then_some(ends)
    }

    /// Shares in proportion to each device's prompt speed, clamped to memory.
    fn proportional(&self, s: &Scorer) -> Option<Vec<usize>> {
        let k = self.order.len();
        let n = self.n_layer;
        if k > n {
            return None;
        }
        let micro = s.micro[0].0;
        let speed: Vec<f64> = self.order.iter().map(|&p| 1.0 / s.devs[p].products[&micro].iter().sum::<f64>().max(1e-12)).collect();
        let total: f64 = speed.iter().sum();
        let mut ends = Vec::with_capacity(k - 1);
        let mut acc = 0.0;
        let mut start = 0;
        for (i, sp) in speed.iter().take(k - 1).enumerate() {
            acc += sp / total;
            let max = n - (k - 1 - i);
            let mut e = ((acc * n as f64).round() as usize).clamp(start + 1, max);
            while e > start + 1 && (!self.allowed(e) || !self.fits(i, start..e)) {
                e -= 1;
            }
            ends.push(e);
            start = e;
        }
        self.valid(&ends).then_some(ends)
    }

    /// Moves one boundary by one allowed step at a time while the score improves.
    fn improve(&self, s: &Scorer, mut ends: Vec<usize>) -> (Vec<usize>, (f64, f64, f64)) {
        let mut best = s.score(self.order, &to_ranges(&ends, self.n_layer));
        for _ in 0..self.n_layer * self.order.len() * 4 {
            let mut moved = false;
            for i in 0..ends.len() {
                let lo = if i == 0 { 0 } else { ends[i - 1] };
                let hi = if i + 1 == ends.len() { self.n_layer } else { ends[i + 1] };
                let down = (lo + 1..ends[i]).rev().find(|&b| self.allowed(b));
                let up = (ends[i] + 1..hi).find(|&b| self.allowed(b));
                for b in [down, up].into_iter().flatten() {
                    let mut e = ends.clone();
                    e[i] = b;
                    let r = to_ranges(&e, self.n_layer);
                    if !(self.fits(i, r[i].clone()) && self.fits(i + 1, r[i + 1].clone())) {
                        continue;
                    }
                    let sc = s.score(self.order, &r);
                    if sc.2 < best.2 * (1.0 - 1e-9) {
                        best = sc;
                        ends = e;
                        moved = true;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        (ends, best)
    }
}

/// Every candidate order: each non-empty subset of the devices (in their
/// order), with each member as the output device (last).
fn orders(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for mask in 1u64..(1u64 << n.min(16)) {
        let members: Vec<usize> = (0..n).filter(|i| mask & (1 << i) != 0).collect();
        for &o in &members {
            let mut order: Vec<usize> = members.iter().copied().filter(|&m| m != o).collect();
            order.push(o);
            out.push(order);
        }
    }
    out
}

/// How much the score of `order` of the devices with `weights` bytes on each
/// grows for what it costs the other models (see the module docs).
fn crowding(input: &PlanInput, order: &[usize], weights: &[u64]) -> f64 {
    let sum = weights.iter().sum::<u64>().max(1) as f64;
    let meet: f64 = order.iter().zip(weights).map(|(&p, &w)| input.devices[p].busy.max(0.0) * w as f64 / sum).sum();
    let loaded = 1.0 + meet;
    let Some(coming) = input.shared.filter(|&n| n > 0) else { return loaded };
    let all: u64 = input.devices.iter().map(|d| d.free).sum();
    let used: u64 = order.iter().map(|&p| input.devices[p].free).sum();
    let part = 1.0 / (coming + 1) as f64;
    loaded * (1.0 + ((used as f64 / all.max(1) as f64 - part) / (1.0 - part)).clamp(0.0, 1.0))
}

/// Plans every candidate with or without the draft's room and rule.
fn evaluate(input: &PlanInput, draft: bool) -> (Vec<Candidate>, Vec<Rejected>) {
    let scorer = Scorer::new(input);
    let mut budgets: HashMap<usize, Budget> = HashMap::new();
    let mut budget_at = |c: usize| -> Budget { budgets.entry(c).or_insert_with(|| (input.budget)(c)).clone() };
    let n_layer = input.cost.layers.len();
    let mut found = Vec::new();
    let mut rejected = Vec::new();
    for order in orders(input.devices.len()) {
        let feasible = |b: &Budget| {
            let f = Fitter { input, order: &order, budget: b, draft, n_layer };
            f.greedy(true).is_some() || f.greedy(false).is_some()
        };
        let n_ctx = match input.ctx {
            CtxRule::Fixed(c) => c,
            CtxRule::Auto { wanted, .. } => {
                if feasible(&budget_at(wanted)) {
                    wanted
                } else {
                    shrink_ctx(wanted, |c| Ok(feasible(&budget_at(c)))).unwrap_or(AUTO_CTX_MIN.min(wanted))
                }
            }
        };
        let budget = budget_at(n_ctx);
        let fitter = Fitter { input, order: &order, budget: &budget, draft, n_layer };
        if let CtxRule::Auto { wanted, least } = input.ctx
            && n_ctx < least.min(wanted)
            && feasible(&budget)
        {
            let reason = format!("holds the model with a {n_ctx}-token context at most, less than the {} wanted beside other models", least.min(wanted));
            rejected.push(Rejected { order, reason });
            continue;
        }
        let starts: Vec<Vec<usize>> = [fitter.greedy(true), fitter.greedy(false), fitter.proportional(&scorer)].into_iter().flatten().collect();
        if starts.is_empty() {
            // Boundaries the rules leave, with and without the draft's.
            let open = |with_draft: bool| (1..n_layer).filter(|&b| input.rules.allowed(b, with_draft)).count();
            let reason = if order.len() > n_layer {
                format!("more devices than the model's {n_layer} layers")
            } else if open(draft) < order.len() - 1 {
                if open(false) >= order.len() - 1 {
                    "the draft model needs the layers it reads on its own device, which leaves no room to split this way".to_owned()
                } else {
                    "the model's layers that must stay together leave no room to split this way".to_owned()
                }
            } else {
                match input.ctx {
                    CtxRule::Fixed(c) => format!("doesn't hold the model with a {c}-token context"),
                    CtxRule::Auto { .. } => format!("doesn't hold the model even with a {n_ctx}-token context"),
                }
            };
            rejected.push(Rejected { order, reason });
            continue;
        }
        let (ends, (prompt_s, gen_s, score)) = starts
            .into_iter()
            .map(|e| fitter.improve(&scorer, e))
            .min_by(|a, b| a.1.2.total_cmp(&b.1.2))
            .unwrap();
        let ranges = to_ranges(&ends, n_layer);
        let need = order.iter().zip(&ranges).enumerate().map(|(i, (&p, r))| budget.need(p, r.clone(), i + 1 == order.len(), draft)).collect();
        let weights: Vec<u64> = ranges.iter().map(|r| budget.layer_weights[r.clone()].iter().sum()).collect();
        let crowded = score * crowding(input, &order, &weights);
        found.push(Candidate { order, ranges, n_ctx, need, prompt_s, gen_s, score, crowded });
    }
    (found, rejected)
}

/// Scores this close (a share) count as equal, so that the pick between
/// identical devices follows their selection order rather than noise.
pub const SAME_SCORE: f64 = 0.005;

/// Sorts `c` into the order to try them under `placement` (see the module
/// docs); `shared`: the longest context first.
fn rank(mut c: Vec<Candidate>, placement: Placement, shared: bool) -> Vec<Candidate> {
    let mut out = Vec::with_capacity(c.len());
    if shared {
        while let Some(longest) = c.iter().map(|x| x.n_ctx).max() {
            let (now, later) = c.into_iter().partition(|x| x.n_ctx == longest);
            out.extend(rank(now, placement, false));
            c = later;
        }
        return out;
    }
    while !c.is_empty() {
        let best = c.iter().map(|x| x.crowded).fold(f64::INFINITY, f64::min);
        // Eligible under `auto`: no candidate is PLACE_MARGIN or more faster
        // (in speed: requests per second).
        let eligible: Vec<usize> = (0..c.len()).filter(|&i| placement != Placement::Auto || c[i].crowded < (1.0 + PLACE_MARGIN) * best).collect();
        let fewest = eligible.iter().map(|&i| c[i].order.len()).min().unwrap();
        let fastest = eligible.iter().filter(|&&i| c[i].order.len() == fewest).map(|&i| c[i].crowded).fold(f64::INFINITY, f64::min);
        let pick = eligible
            .into_iter()
            .filter(|&i| c[i].order.len() == fewest && c[i].crowded <= fastest * (1.0 + SAME_SCORE))
            .min_by(|&a, &b| c[a].order.cmp(&c[b].order))
            .unwrap();
        out.push(c.swap_remove(pick));
    }
    out
}

/// Plans the model's placement (see the module docs).
pub fn plan(input: &PlanInput) -> Plan {
    let (mut found, mut rejected) = evaluate(input, input.draft);
    let mut draft = input.draft;
    if draft && found.is_empty() {
        (found, rejected) = evaluate(input, false);
        draft = false;
    }
    Plan {
        candidates: rank(found, input.placement, input.shared.is_some()),
        rejected,
        draft,
        draft_dropped: input.draft && !draft,
        request: input.request,
        shared: input.shared.is_some(),
    }
}

#[cfg(test)]
mod tests;
