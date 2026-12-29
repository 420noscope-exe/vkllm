//! Inkling 2 (GGUF arch `inkling2`, and `inkling2_loop` as in Ollama's
//! `inkling-2-mini`), following llama.cpp's `src/models/inkling2.cpp` and
//! `inkling2-loop.cpp`.
//!
//! **Depth mixing.** Layers come in blocks of `block` (6). The first layer
//! of a block starts a new residual stream: its attention output replaces
//! the stream, which joins the list of finished block outputs. Every
//! sub-block input (and the final output) is an attention over the depth
//! ([`InklingKernels::mix`]): the finished block outputs and the current
//! stream, each RMS-normed, weighted by a softmax of their dot products
//! with a learned query. A token's hidden state between layers (and between
//! devices) is therefore the current stream plus up to
//! `n_layer / block` block outputs, `act.x` holding them stream by stream:
//! `[slot][token][n_embd]`, slot 0 the current stream and slot 1 + j block
//! output j (so each one is a plain `[token][n_embd]` matrix for a batch).
//!
//! **Attention** has no positional encoding. Queries are scaled per channel
//! and capped to an L2 norm of `qk_clip` per head, keys capped the same way,
//! values RMS-normed. Each query head also projects `n_rel` (16)
//! relative-position features, capped at `rel_clip`, whose product with a
//! learned table gives a bias per distance (0 past the table), and a sink
//! logit per token and head joins the softmax's denominator (see
//! `ink_softmax.wgsl`). The output is gated by a sigmoid. Five of six layers
//! attend over a 1024-position sliding window (a ring cache, as Gemma's);
//! the sixth attends over everything, with its own Q, K and V inputs
//! (three depth-mixing queries and input norms), and scales queries and
//! relative features by `1 + alpha · ln(max(1, (pos + 1) / floor))`.
//!
//! **Short convolutions** (4 causal taps plus the input itself, then a
//! fixed rescale) follow the key and value projections (the full-attention
//! layers add per-token, per-head taps projected from the input) and both
//! sub-blocks' outputs. Their inputs from earlier positions live in a ring
//! of [`CONV_RING`] positions per layer run, so the cache can be rewound by
//! up to `CONV_RING - taps + 1` positions (see `Model::can_rewind`).
//!
//! **Experts**: 8 of 128, picked by sigmoid weight plus a selection bias,
//! renormalised and scaled by `expert_scale`, with the SITU activation on
//! fused gate/up rows. Robit's conversions keep their experts in NVFP4 with
//! a per-expert scale on each product (`ffn_*_exps.scale`).
//!
//! **The loop** (`inkling2_loop`): the core layers `loop_start..loop_end`
//! run `passes` times in a row. Every pass starts again from the prelude's
//! output and block list; each layer run has its own KV cache and
//! convolution history. In the later passes each core layer first mixes
//! the previous pass's later block outputs and final stream with four
//! learned queries into "messages" for its Q, K, V and FFN inputs, which a
//! low-rank controller blends in: `x - tanh(forget) · x + tanh(gain) · m`,
//! both gates projected from the normed `[x | m]`. The core must sit on one
//! device (`keep_loop_core`).

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use gguf::GgmlType;
use gpu::{Buffer, Device, MemoryKind, Recorder};

use super::hybrid::Ctx;
use super::{MoeAct, RopeTables, Shard, Tensor, need_tensor as need, rows_threads, take_tensor as take, tensor_rows as rows};
use crate::arch::{HParams, InklingShape};
use crate::kernels::*;

/// Positions of convolution inputs each layer run keeps (a ring): enough
/// for the taps, plus the slack within which the cache can be rewound
/// without starting over.
pub(super) const CONV_RING: usize = 64;
/// Most states and queries `ink_mix` mixes (MAXS, MAXQ in the shader).
const MIX_MAX_STATES: usize = 6;
const MIX_MAX_QUERIES: usize = 4;
/// Most convolution taps `ink_conv` handles (MAXT in the shader).
const CONV_MAX_TAPS: usize = 8;
/// Most relative-position features per head `ink_softmax` holds (MAXR).
const MAX_REL: usize = 32;
/// The loop controllers, in llama.cpp's order (its `LOOP_CTRL_*`).
const CTRL_Q: usize = 0;
const CTRL_FFN: usize = 3;
/// llama.cpp adds this to the sum of the picked experts' weights before
/// dividing by it (`expert_weights_norm_eps`).
const ROUTE_EPS: f32 = 1e-20;

fn shape(hp: &HParams) -> Result<&InklingShape> {
    hp.inkling.as_ref().context("not an Inkling 2 model")
}

/// Convolution channels a layer run keeps history for: its keys, values,
/// attention output and FFN output (llama.cpp's `n_sconv_channels`).
fn conv_channels(hp: &HParams) -> usize {
    let kd = hp.n_head_kv * hp.head_dim;
    2 * kd + 2 * hp.n_embd
}

/// Bytes of state physical layer `l` keeps besides one KV cache of
/// `cache_len` positions: the KV caches of its later passes over the loop
/// core and the convolution history of every run.
pub(super) fn state_bytes(hp: &HParams, l: usize, cache_len: usize) -> u64 {
    let Some(s) = hp.inkling.as_ref() else { return 0 };
    let a = hp.attn(l);
    let kv = 2 * (a.n_head_kv * cache_len * a.head_dim * 2) as u64;
    let hist = (CONV_RING * conv_channels(hp) * 4) as u64;
    (s.visits(l) as u64 - 1) * kv + s.visits(l) as u64 * hist
}

/// Checks that the kernels handle the model's shapes.
pub(super) fn check_shape(hp: &HParams) -> Result<()> {
    let s = shape(hp)?;
    ensure!(hp.n_expert > 0 && hp.n_ff_exp > 0, "Inkling 2 without experts is not supported");
    ensure!(1 + s.blocks_before(hp.n_layer) <= MIX_MAX_STATES, "Inkling 2 with {} blocks is not supported", s.blocks_before(hp.n_layer));
    ensure!(s.conv_len <= CONV_MAX_TAPS && s.conv_len <= CONV_RING, "Inkling 2 convolutions of {} taps are not supported", s.conv_len);
    ensure!(s.n_rel <= MAX_REL, "Inkling 2 with {} relative-position features is not supported", s.n_rel);
    ensure!(hp.head_dim <= 512 && hp.head_dim % 2 == 0, "Inkling 2 heads of {} are not supported", hp.head_dim);
    ensure!(s.loop_end <= hp.n_layer, "Inkling 2 loop past the last layer");
    for l in 0..hp.n_layer {
        ensure!(hp.attn(l).n_head_kv == hp.n_head_kv && hp.attn(l).n_rot == 0, "Inkling 2 layer {l} has another attention shape");
    }
    Ok(())
}

/// Tensors of the output head on the last device: the final depth-mixing
/// query and the output norm.
pub(super) fn head_tensor_names() -> [&'static str; 2] {
    ["output_res_query.weight", "output_norm.weight"]
}

/// Moves device boundaries out of the loop core, to whichever of its ends
/// is nearer, so that one device runs every pass.
pub(super) fn keep_loop_core(hp: &HParams, ranges: &mut [Range<usize>]) {
    let Some(s) = hp.inkling.as_ref().filter(|s| s.loop_end > s.loop_start) else { return };
    let mut start = 0;
    for r in ranges.iter_mut() {
        let mut end = r.end.max(start);
        if end > s.loop_start && end < s.loop_end {
            end = if end - s.loop_start <= s.loop_end - end { s.loop_start } else { s.loop_end };
        }
        let end = end.max(start);
        *r = start..end;
        start = end;
    }
}

/// Layer runs per token: every layer once, the loop core `passes` times.
pub(super) fn visits(s: &InklingShape, n_layer: usize) -> usize {
    n_layer + (s.passes - 1) * (s.loop_end - s.loop_start)
}

/// The index of pass `pass`'s run of layer `l` among a token's layer runs,
/// as llama.cpp numbers them (`t_layer_inp`): the layers before the core,
/// then each pass over the core, then the layers after it.
pub(super) fn visit_index(s: &InklingShape, l: usize, pass: usize) -> usize {
    let core = s.loop_end - s.loop_start;
    if s.passes > 1 && l >= s.loop_end {
        l + (s.passes - 1) * core
    } else if s.passes > 1 && l >= s.loop_start {
        s.loop_start + pass * core + (l - s.loop_start)
    } else {
        l
    }
}

/// The layer that run `v` of [`visit_index`] runs.
pub(super) fn visit_layer(s: &InklingShape, v: usize) -> usize {
    let core = s.loop_end - s.loop_start;
    if s.passes <= 1 || v < s.loop_start {
        v
    } else if v < s.loop_start + s.passes * core {
        s.loop_start + (v - s.loop_start) % core
    } else {
        v - (s.passes - 1) * core
    }
}

/// A loop controller: the normed `[x | message]` → `down` (2·n_embd →
/// rank) → `gain` and `forget` logits (rank → n_embd).
struct Ctrl {
    down: Tensor,
    gain: Tensor,
    forget: Tensor,
}

/// A core layer's message queries (q, k, v, ffn) and controllers.
struct Loop {
    msg_query: Tensor,
    ctrl: [Ctrl; 4],
}

/// One run of a layer: its KV cache and its convolution history ring
/// (`[CONV_RING][conv_channels]` f32: keys, values, attention output, FFN output).
struct Visit {
    k_cache: Buffer,
    v_cache: Buffer,
    hist: Buffer,
}

/// One physical Inkling 2 layer and its runs.
struct Block {
    l: usize,
    /// Full attention (else a sliding window).
    full: bool,
    window: usize,
    cache_len: usize,
    /// Depth-mixing queries of the attention input (1 row, or 3 for Q, K
    /// and V in full-attention layers); none in layer 0.
    attn_res_query: Option<Tensor>,
    /// `attn_norm`, or the Q, K and V input norms.
    norms: Vec<Tensor>,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    wgate: Tensor,
    wrel: Tensor,
    wsink: Tensor,
    /// Full attention: the per-token, per-head taps of the K and V convolutions.
    k_taps: Option<Tensor>,
    v_taps: Option<Tensor>,
    q_clip: Tensor,
    rel_clip: Tensor,
    /// `[distance][n_rel]` for distances below `extent`.
    rel_bias: Tensor,
    extent: usize,
    k_conv: Tensor,
    v_conv: Tensor,
    attn_post_conv: Tensor,
    ffn_post_conv: Tensor,
    ffn_res_query: Tensor,
    ffn_norm: Tensor,
    router: Tensor,
    sel_bias: Tensor,
    gate_up: Tensor,
    down: Tensor,
    /// NVFP4 experts' per-expert scales of the gate/up and down products.
    gate_up_scale: Option<Tensor>,
    down_scale: Option<Tensor>,
    ctl: Option<Loop>,
    /// One per pass (one outside the loop core).
    visits: Vec<Visit>,
}

/// Scratch beyond the shared `Act` buffers, sized for a batch.
struct Scratch {
    /// Depth-mixing outputs, `[query][token][n_embd]` (up to 3 queries).
    mix: Buffer,
    /// The loop's messages, `[q/k/v/ffn][token][n_embd]`, and the
    /// controlled inputs, `[q/k/v][token][n_embd]` (the FFN's in slot 0).
    msg: Buffer,
    ctl: Buffer,
    /// The normed attention inputs (Q, K, V; sliding-window layers without
    /// messages use the first for all three).
    inp: [Buffer; 3],
    /// Controller input `[token][2 · n_embd]`, its low-rank projection, and
    /// the gain and forget logits.
    cat: Buffer,
    lo: Buffer,
    gain: Buffer,
    forget: Buffer,
    /// The previous pass's later block outputs and final stream, `[state][token][n_embd]`.
    bank: Buffer,
    /// Keys and values before their convolutions, and their dynamic taps
    /// (`[token][n_kv][taps]`, full-attention layers).
    kpre: Buffer,
    vpre: Buffer,
    taps: [Buffer; 2],
    /// The attention gate logits, relative-position features and sink logits.
    gate: Buffer,
    rel: Buffer,
    sink: Buffer,
    /// A sub-block's output before its convolution, `[token][n_embd]`.
    out: Buffer,
}

/// A shard's Inkling 2 layers, its output head (last device) and kernels.
pub(super) struct Inkling {
    blocks: Vec<Block>,
    /// `output_res_query`, `output_norm`.
    head: Option<(Tensor, Tensor)>,
    k: InklingKernels,
    s: Scratch,
    /// States the later passes' messages mix: the core's later block outputs and its output.
    bank_states: usize,
}

/// Sizes of the [`Scratch`] buffers, in field order (arrays element by element).
fn scratch_sizes(hp: &HParams, s: &InklingShape, n_batch: usize) -> Vec<u64> {
    let (nb, f, e) = (n_batch as u64, 4u64, hp.n_embd as u64);
    let kd = (hp.n_head_kv * hp.head_dim) as u64;
    let qd = (hp.n_head * hp.head_dim) as u64;
    let looped = s.passes > 1;
    let lp = |v: u64| if looped { v } else { 16 };
    let bank = (s.loop_end - s.loop_start).div_ceil(s.block).max(1) as u64;
    vec![
        3 * nb * e * f,                                       // mix
        lp(4 * nb * e * f),                                   // msg
        lp(3 * nb * e * f),                                   // ctl
        nb * e * f,                                           // inp q
        nb * e * f,                                           // inp k
        nb * e * f,                                           // inp v
        lp(2 * nb * e * f),                                   // cat
        lp(nb * s.gate_rank.max(1) as u64 * f),               // lo
        lp(nb * e * f),                                       // gain
        lp(nb * e * f),                                       // forget
        lp(bank * nb * e * f),                                // bank
        nb * kd * f,                                          // kpre
        nb * kd * f,                                          // vpre
        nb * (hp.n_head_kv * s.conv_len) as u64 * f,          // k taps
        nb * (hp.n_head_kv * s.conv_len) as u64 * f,          // v taps
        nb * qd * f,                                          // gate
        nb * (hp.n_head * s.n_rel) as u64 * f,                // rel
        nb * hp.n_head as u64 * f,                            // sink
        nb * e * f,                                           // out
    ]
}

/// Bytes of Inkling 2 scratch for batches of `n_batch` (beyond what
/// `Model::scratch_bytes` counts for every model).
pub(super) fn scratch_bytes(hp: &HParams, n_batch: usize) -> u64 {
    match hp.inkling.as_ref() {
        Some(s) => scratch_sizes(hp, s, n_batch).iter().sum(),
        None => 0,
    }
}

/// Allocates `sizes` in device memory, else (if allowed) host memory.
fn alloc(dev: &Device, sizes: &[u64], allow_host_memory: bool) -> Result<Vec<Buffer>> {
    dev.create_buffers(sizes, MemoryKind::Device).or_else(|e| if allow_host_memory { dev.create_buffers(sizes, MemoryKind::Host) } else { Err(e) })
}

/// Checks that `t` is F32 and holds `n` values.
fn f32_of(t: &Tensor, n: usize, name: &str) -> Result<()> {
    ensure!(t.ty == GgmlType::F32 && t.k as usize * rows(t) == n, "{name} should be {n} F32 values");
    Ok(())
}

/// Builds the layers `layers` (and on the last device the output head) from
/// the uploaded `tensors`, taking what they use, and allocates the later
/// passes' KV caches, every run's convolution history and the scratch.
/// `caches` yields each layer's first K and V cache in order. Returns the
/// shard's Inkling 2 part and the bytes of state it allocated.
#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    dev: &Device,
    hp: &HParams,
    layers: Range<usize>,
    last: bool,
    tensors: &mut Vec<(String, Tensor)>,
    caches: &mut dyn Iterator<Item = Buffer>,
    rope: &RopeTables,
    n_batch: usize,
    allow_host_memory: bool,
) -> Result<(Inkling, u64)> {
    let s = shape(hp)?;
    check_shape(hp)?;
    let core = s.loop_start..s.loop_end;
    ensure!(
        core.is_empty() || layers.end <= core.start || layers.start >= core.end || (layers.start <= core.start && layers.end >= core.end),
        "layers {layers:?} split the loop core {core:?} across devices"
    );
    let (e, hd, h, kh) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv);
    let (qd, kd) = (h * hd, kh * hd);
    let align = dev.info().min_storage_offset_alignment;
    ensure!((e as u64 * 4) % align == 0, "Inkling 2 rows of {e} floats don't start at bindable offsets on this device");
    let f = 4u64;
    let mut state_bytes = 0u64;
    let mut blocks = Vec::with_capacity(layers.len());
    for l in layers.clone() {
        let w = |n: &str| format!("blk.{l}.{n}");
        let a = hp.attn(l);
        let full = a.window == 0;
        let cache_len = rope.cache_lens[l];
        let mut visits = Vec::with_capacity(s.visits(l));
        let kv_bytes = (kh * cache_len * hd * 2) as u64;
        let hist_bytes = (CONV_RING * conv_channels(hp)) as u64 * f;
        for v in 0..s.visits(l) {
            let (k_cache, v_cache) = if v == 0 {
                (caches.next().context("missing KV cache")?, caches.next().context("missing KV cache")?)
            } else {
                let mut b = alloc(dev, &[kv_bytes, kv_bytes], allow_host_memory)?;
                state_bytes += 2 * kv_bytes;
                let vc = b.pop().unwrap();
                (b.pop().unwrap(), vc)
            };
            let hist = alloc(dev, &[hist_bytes], allow_host_memory)?.pop().unwrap();
            state_bytes += hist_bytes;
            visits.push(Visit { k_cache, v_cache, hist });
        }
        let t = &mut *tensors;
        let norms = if full {
            vec![need(t, &w("attn_q_inp_norm.weight"))?, need(t, &w("attn_k_inp_norm.weight"))?, need(t, &w("attn_v_inp_norm.weight"))?]
        } else {
            vec![need(t, &w("attn_norm.weight"))?]
        };
        let ctl = if s.in_core(l) && s.passes > 1 {
            let c = |n: &str, t: &mut Vec<(String, Tensor)>| -> Result<Ctrl> {
                Ok(Ctrl {
                    down: need(t, &w(&format!("loop_{n}_ctrl_down.weight")))?,
                    gain: need(t, &w(&format!("loop_{n}_ctrl_gain.weight")))?,
                    forget: need(t, &w(&format!("loop_{n}_ctrl_forget.weight")))?,
                })
            };
            Some(Loop { msg_query: need(t, &w("loop_msg_query.weight"))?, ctrl: [c("q", t)?, c("k", t)?, c("v", t)?, c("ffn", t)?] })
        } else {
            None
        };
        let b = Block {
            l,
            full,
            window: a.window,
            cache_len,
            attn_res_query: take(t, &w("attn_res_query.weight")),
            norms,
            wq: need(t, &w("attn_q.weight"))?,
            wk: need(t, &w("attn_k.weight"))?,
            wv: need(t, &w("attn_v.weight"))?,
            wo: need(t, &w("attn_output.weight"))?,
            wgate: need(t, &w("attn_gate.weight"))?,
            wrel: need(t, &w("attn_rel.weight"))?,
            wsink: need(t, &w("attn_sink_proj.weight"))?,
            k_taps: if full { Some(need(t, &w("attn_k_conv_proj.weight"))?) } else { None },
            v_taps: if full { Some(need(t, &w("attn_v_conv_proj.weight"))?) } else { None },
            q_clip: need(t, &w("attn_q_clip.weight"))?,
            rel_clip: need(t, &w("attn_rel_clip.weight"))?,
            extent: 0,
            rel_bias: need(t, &w("attn_rel_bias.weight"))?,
            k_conv: need(t, &w("attn_k_conv.weight"))?,
            v_conv: need(t, &w("attn_v_conv.weight"))?,
            attn_post_conv: need(t, &w("attn_post_conv.weight"))?,
            ffn_post_conv: need(t, &w("ffn_post_conv.weight"))?,
            ffn_res_query: need(t, &w("ffn_res_query.weight"))?,
            ffn_norm: need(t, &w("ffn_norm.weight"))?,
            router: need(t, &w("ffn_gate_inp.weight"))?,
            sel_bias: need(t, &w("exp_probs_b.bias"))?,
            gate_up: need(t, &w("ffn_gate_up_exps.weight"))?,
            down: need(t, &w("ffn_down_exps.weight"))?,
            gate_up_scale: take(t, &w("ffn_gate_up_exps.scale")),
            down_scale: take(t, &w("ffn_down_exps.scale")),
            ctl,
            visits,
        };
        let b = Block { extent: rows(&b.rel_bias), ..b };
        // Shapes the kernels rely on.
        let nq = if full { 3 } else { 1 };
        match &b.attn_res_query {
            Some(q) => f32_of(q, nq * e, &w("attn_res_query.weight"))?,
            None => ensure!(l == 0, "layer {l} has no attn_res_query"),
        }
        for (i, n) in b.norms.iter().enumerate() {
            f32_of(n, e, &format!("layer {l} input norm {i}"))?;
        }
        f32_of(&b.ffn_res_query, e, &w("ffn_res_query.weight"))?;
        f32_of(&b.ffn_norm, e, &w("ffn_norm.weight"))?;
        f32_of(&b.q_clip, qd, &w("attn_q_clip.weight"))?;
        f32_of(&b.rel_clip, h * s.n_rel, &w("attn_rel_clip.weight"))?;
        ensure!(b.rel_bias.ty == GgmlType::F32 && b.rel_bias.k as usize == s.n_rel, "{} should be F32 rows of {}", w("attn_rel_bias.weight"), s.n_rel);
        ensure!(b.rel_bias.chunks.len() == 1, "{} is split", w("attn_rel_bias.weight"));
        ensure!(full || b.extent >= b.window, "layer {l}: the relative bias covers {} distances, less than the window {}", b.extent, b.window);
        f32_of(&b.k_conv, kd * s.conv_len, &w("attn_k_conv.weight"))?;
        f32_of(&b.v_conv, kd * s.conv_len, &w("attn_v_conv.weight"))?;
        f32_of(&b.attn_post_conv, e * s.conv_len, &w("attn_post_conv.weight"))?;
        f32_of(&b.ffn_post_conv, e * s.conv_len, &w("ffn_post_conv.weight"))?;
        f32_of(&b.sel_bias, hp.n_expert, &w("exp_probs_b.bias"))?;
        for (t, name) in [(&b.gate_up_scale, "ffn_gate_up_exps.scale"), (&b.down_scale, "ffn_down_exps.scale")] {
            if let Some(t) = t {
                f32_of(t, hp.n_expert, &w(name))?;
            }
        }
        ensure!(rows(&b.wq) == qd && rows(&b.wgate) == qd && rows(&b.wk) == kd && rows(&b.wv) == kd, "layer {l}: unexpected attention shapes");
        ensure!(rows(&b.wrel) == h * s.n_rel && rows(&b.wsink) == h && rows(&b.wo) == e, "layer {l}: unexpected attention shapes");
        for t in [&b.k_taps, &b.v_taps].into_iter().flatten() {
            ensure!(rows(t) == kh * s.conv_len, "layer {l}: the convolution tap projections should have {} rows", kh * s.conv_len);
        }
        ensure!(rows(&b.router) == hp.n_expert, "layer {l}: unexpected router shape");
        ensure!(b.gate_up.rows_per_expert as usize == 2 * hp.n_ff_exp, "layer {l}: ffn_gate_up_exps holds {} rows per expert", b.gate_up.rows_per_expert);
        ensure!(b.down.rows_per_expert as usize == e, "layer {l}: ffn_down_exps holds {} rows per expert", b.down.rows_per_expert);
        if let Some(c) = &b.ctl {
            f32_of(&c.msg_query, 4 * e, &w("loop_msg_query.weight"))?;
            for x in &c.ctrl {
                ensure!(x.down.k as usize == 2 * e && rows(&x.down) == s.gate_rank, "layer {l}: unexpected loop controller shape");
                ensure!(x.gain.k as usize == s.gate_rank && rows(&x.gain) == e && x.forget.k as usize == s.gate_rank && rows(&x.forget) == e, "layer {l}: unexpected loop controller shape");
            }
        }
        if let Some((name, _)) = tensors.iter().find(|(n, _)| n.starts_with(&w(""))) {
            runlog::note!("note: tensor {name} is not used");
        }
        blocks.push(b);
    }
    let head = if last {
        let q = need(tensors, "output_res_query.weight")?;
        let n = need(tensors, "output_norm.weight")?;
        f32_of(&q, e, "output_res_query.weight")?;
        f32_of(&n, e, "output_norm.weight")?;
        Some((q, n))
    } else {
        None
    };
    let sizes = scratch_sizes(hp, s, n_batch);
    let mut it = alloc(dev, &sizes, allow_host_memory)?.into_iter();
    let mut next = || it.next().unwrap();
    let sc = Scratch {
        mix: next(),
        msg: next(),
        ctl: next(),
        inp: [next(), next(), next()],
        cat: next(),
        lo: next(),
        gain: next(),
        forget: next(),
        bank: next(),
        kpre: next(),
        vpre: next(),
        taps: [next(), next()],
        gate: next(),
        rel: next(),
        sink: next(),
        out: next(),
    };
    let bank_states = (s.loop_end - s.loop_start) / s.block.max(1);
    ensure!(s.passes == 1 || (1..=MIX_MAX_STATES).contains(&bank_states), "Inkling 2 loop core of {} blocks is not supported", bank_states);
    Ok((Inkling { blocks, head, k: InklingKernels::new(dev)?, s: sc, bank_states }, state_bytes))
}

/// Matmul FLOPs per token of one run of a block (active experts only).
fn block_params(hp: &HParams, b: &Block, msgs: bool) -> u64 {
    let p = |t: &Tensor| rows(t) as u64 * t.k as u64;
    let po = |t: &Option<Tensor>| t.as_ref().map_or(0, p);
    let attn = p(&b.wq) + p(&b.wk) + p(&b.wv) + p(&b.wo) + p(&b.wgate) + p(&b.wrel) + p(&b.wsink) + po(&b.k_taps) + po(&b.v_taps);
    let experts = (p(&b.gate_up) + p(&b.down)) / hp.n_expert.max(1) as u64 * hp.n_expert_used as u64;
    let ctl = match (&b.ctl, msgs) {
        (Some(c), true) => c.ctrl.iter().map(|x| p(&x.down) + p(&x.gain) + p(&x.forget)).sum(),
        _ => 0,
    };
    attn + p(&b.router) + experts + ctl
}

impl Shard {
    /// Records the Inkling 2 layers of this shard for `n` tokens at `pos0..`
    /// (the current stream and the block outputs in and out in `act.x`),
    /// running the loop core's passes when the shard holds it, and
    /// splitting submissions every ~`submit_flops`. With `taps` (a draft
    /// model's feature buffer and layer runs, see `spark`), the current
    /// stream going into run `taps.1[j]` is copied to rows `j·n..` of
    /// `taps.0`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_inkling(
        rec: &mut Recorder,
        c: &Ctx,
        hp: &HParams,
        ink: &Inkling,
        n: usize,
        pos0: usize,
        n_ctx: usize,
        taps: Option<(&Buffer, &[usize])>,
    ) -> Result<()> {
        let s = shape(hp)?;
        let mut runs: Vec<(&Block, usize)> = Vec::new();
        let mut i = 0;
        while i < ink.blocks.len() {
            let b = &ink.blocks[i];
            if b.l == s.loop_start && s.passes > 1 {
                let core = s.loop_end - s.loop_start;
                for pass in 0..s.passes {
                    runs.extend(ink.blocks[i..i + core].iter().map(|b| (b, pass)));
                }
                i += core;
            } else {
                runs.push((b, 0));
                i += 1;
            }
        }
        let mut pending = 0u64;
        for (ri, &(b, pass)) in runs.iter().enumerate() {
            let flops = 2 * n as u64 * block_params(hp, b, pass > 0) + 4 * (n * (pos0 + n).min(if b.full { n_ctx } else { b.window + n }) * hp.n_head * hp.head_dim) as u64;
            if ri > 0 && pending + flops > c.submit_flops {
                rec.split()?;
                pending = 0;
            }
            pending += flops;
            if pass > 0 && b.l == s.loop_start {
                Self::ink_start_pass(rec, c, hp, ink, n)?;
            }
            if let Some((buf, runs)) = taps {
                let v = visit_index(s, b.l, pass);
                let row = (n * hp.n_embd) as u64 * 4;
                for (j, _) in runs.iter().enumerate().filter(|&(_, &r)| r == v) {
                    rec.copy(c.act.x.slice(0, row), buf.slice(j as u64 * row, row))?;
                }
            }
            Self::ink_layer(rec, c, hp, ink, b, pass, n, pos0)?;
        }
        Ok(())
    }

    /// The start of a later pass over the loop core: the previous pass's
    /// later block outputs and final stream go to the bank its messages
    /// mix, and the current stream starts again from the prelude's output
    /// (the block output the core's first layer saved).
    fn ink_start_pass(rec: &mut Recorder, c: &Ctx, hp: &HParams, ink: &Inkling, n: usize) -> Result<()> {
        let s = shape(hp)?;
        let row = (n * hp.n_embd) as u64 * 4;
        let x = &c.act.x;
        // Block j sits in slot 1 + j; the core's first layer saved block P.
        let prelude = s.blocks_before(s.loop_start);
        let later = ink.bank_states - 1;
        for j in 0..later {
            let src = (2 + prelude + j) as u64;
            rec.copy(x.slice(src * row, row), ink.s.bank.slice(j as u64 * row, row))?;
        }
        rec.copy(x.slice(0, row), ink.s.bank.slice(later as u64 * row, row))?;
        rec.copy(x.slice((1 + prelude) as u64 * row, row), x.slice(0, row))
    }

    /// `ink_mix` over the first `ns` states of `x` (stream-major, `n` tokens)
    /// for tokens `t0..t0 + rows`, by the `nq` query rows of `q`, into `out`.
    #[allow(clippy::too_many_arguments)]
    fn ink_mix(rec: &mut Recorder, ink: &Inkling, hp: &HParams, x: &Buffer, ns: usize, n: usize, q: &Tensor, nq: usize, t0: usize, rows: usize, out: &Buffer) -> Result<()> {
        ensure!(ns <= MIX_MAX_STATES && nq <= MIX_MAX_QUERIES, "depth mixing of {ns} states by {nq} queries");
        let e = hp.n_embd;
        let p = InkMixParams { n: e as u32, ns: ns as u32, nq: nq as u32, slot: (n * e) as u32, t0: t0 as u32, rows: rows as u32 };
        rec.dispatch(&ink.k.mix, &[x.whole(), q.whole(), out.whole()], p.bytes(), rows_threads(rows as u64))
    }

    /// A loop controller: `out = x - tanh(forget) · x + tanh(gain) · m`, the
    /// gates projected from the normed `[x | m]` (`x` at float `x_off` of
    /// `xb`, `m` at `m_off` of `mb`; `out` at `o_off` of `ob`).
    #[allow(clippy::too_many_arguments)]
    fn ink_control(rec: &mut Recorder, c: &Ctx, hp: &HParams, ink: &Inkling, ctrl: &Ctrl, n: usize, (xb, x_off): (&Buffer, usize), (mb, m_off): (&Buffer, usize), (ob, o_off): (&Buffer, usize)) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let s = &ink.s;
        let e = hp.n_embd;
        let len = (n * e) as u64 * 4;
        let (xs, ms) = (xb.slice(x_off as u64 * 4, len), mb.slice(m_off as u64 * 4, len));
        let np = InkCatNormParams { n: e as u32, n_tok: n as u32 };
        let [gx, gy, _] = rows_threads(n as u64);
        rec.dispatch(&ink.k.cat_norm, &[xs, ms, s.cat.whole()], np.bytes(), [gx, gy, 2])?;
        let rank = rows(&ctrl.down);
        Self::matmul(rec, k, dummy, q8, sg, &ctrl.down, &s.cat, &s.lo, n, rank, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &ctrl.gain, &s.lo, &s.gain, n, e, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &ctrl.forget, &s.lo, &s.forget, n, e, None, false)?;
        let p = InkEwParams { n: (n * e) as u32 };
        rec.dispatch(
            &ink.k.ctrl,
            &[xb.slice(x_off as u64 * 4, len), mb.slice(m_off as u64 * 4, len), s.gain.whole(), s.forget.whole(), ob.slice(o_off as u64 * 4, len)],
            p.bytes(),
            groups_1d((n * e) as u64, 256),
        )
    }

    /// A short convolution of `ch` channels from `input` into `out` (added
    /// with `add`), with the run's history from column `c_off`, and with
    /// per-head taps from `taps` when given.
    #[allow(clippy::too_many_arguments)]
    fn ink_conv(rec: &mut Recorder, c: &Ctx, hp: &HParams, ink: &Inkling, v: &Visit, w: &Tensor, input: &Buffer, taps: Option<&Buffer>, out: &Buffer, ch: usize, c_off: usize, add: bool, n: usize, pos0: usize) -> Result<()> {
        let s = shape(hp)?;
        let dynamic = taps.is_some();
        let p = InkConvParams {
            n_tok: n as u32,
            ch: ch as u32,
            pos0: pos0 as u32,
            ring: CONV_RING as u32,
            stride: conv_channels(hp) as u32,
            c_off: c_off as u32,
            taps: s.conv_len as u32,
            head_ch: if dynamic { hp.head_dim as u32 } else { 0 },
            add: add as u32,
            scale: 1.0 / (((if dynamic { 2 } else { 1 }) * s.conv_len + 1) as f32).sqrt(),
        };
        let t = taps.map_or(c.dummy.whole(), |b| b.whole());
        rec.dispatch(&ink.k.conv, &[input.whole(), w.whole(), t, v.hist.whole(), out.whole()], p.bytes(), groups_1d(ch as u64, 64))
    }

    /// One run of layer `b` (pass `pass` over the loop core) for `n` tokens at `pos0..`.
    #[allow(clippy::too_many_arguments)]
    fn ink_layer(rec: &mut Recorder, c: &Ctx, hp: &HParams, ink: &Inkling, b: &Block, pass: usize, n: usize, pos0: usize) -> Result<()> {
        let sh = shape(hp)?;
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let s = &ink.s;
        let v = &b.visits[pass];
        let (e, hd, h, kh) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv);
        let (qd, kd) = (h * hd, kh * hd);
        let ne = n * e;
        let x = &act.x;
        let blocks = sh.blocks_before(b.l);
        let push = b.l % sh.block == 0;
        let msgs = match (&b.ctl, pass > 0) {
            (Some(l), true) => Some(l),
            (None, true) => bail!("layer {} runs again without loop controllers", b.l),
            _ => None,
        };

        // The attention inputs: the depth mix (one query, or Q, K and V),
        // or in layer 0 the stream itself; (buffer, float offset) each.
        let nq = if b.full { 3 } else { 1 };
        let mut inputs: [(&Buffer, usize); 3] = [(x, 0); 3];
        if let Some(q) = &b.attn_res_query {
            Self::ink_mix(rec, ink, hp, x, blocks + 1, n, q, nq, 0, n, &s.mix)?;
            for (j, i) in inputs.iter_mut().enumerate() {
                *i = (&s.mix, if b.full { j * ne } else { 0 });
            }
        }
        if let Some(lp) = msgs {
            Self::ink_mix(rec, ink, hp, &s.bank, ink.bank_states, n, &lp.msg_query, 4, 0, n, &s.msg)?;
            for (j, i) in inputs.iter_mut().enumerate() {
                Self::ink_control(rec, c, hp, ink, &lp.ctrl[CTRL_Q + j], n, *i, (&s.msg, (CTRL_Q + j) * ne), (&s.ctl, j * ne))?;
                *i = (&s.ctl, j * ne);
            }
        }
        // Their norms: a sliding-window layer's single input once, unless
        // the messages made the three differ.
        let distinct = b.full || msgs.is_some();
        for j in 0..if distinct { 3 } else { 1 } {
            let norm = &b.norms[if b.full { j } else { 0 }];
            Self::rms(rec, k, inputs[j].0, inputs[j].1, norm, &s.inp[j], n, e, hp.rms_eps)?;
        }
        let (in0, in1, in2) = if distinct { (&s.inp[0], &s.inp[1], &s.inp[2]) } else { (&s.inp[0], &s.inp[0], &s.inp[0]) };

        // Projections.
        Self::matmul(rec, k, dummy, q8, sg, &b.wq, in0, &act.q, n, qd, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &b.wgate, in0, &s.gate, n, qd, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &b.wrel, in0, &s.rel, n, h * sh.n_rel, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &b.wsink, in0, &s.sink, n, h, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &b.wk, in1, &s.kpre, n, kd, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &b.wv, in2, &s.vpre, n, kd, None, false)?;
        let tw = kh * sh.conv_len;
        if let (Some(kt), Some(vt)) = (&b.k_taps, &b.v_taps) {
            Self::matmul(rec, k, dummy, q8, sg, kt, in1, &s.taps[0], n, tw, None, false)?;
            Self::matmul(rec, k, dummy, q8, sg, vt, in2, &s.taps[1], n, tw, None, false)?;
        }
        let (kt, vt) = if b.full { (Some(&s.taps[0]), Some(&s.taps[1])) } else { (None, None) };
        Self::ink_conv(rec, c, hp, ink, v, &b.k_conv, &s.kpre, kt, &act.k, kd, 0, false, n, pos0)?;
        Self::ink_conv(rec, c, hp, ink, v, &b.v_conv, &s.vpre, vt, &act.v, kd, kd, false, n, pos0)?;

        // Caps and norms, then the keys and values into the run's caches.
        let qp = InkQkvParams {
            n_tok: n as u32,
            n_head: h as u32,
            n_kv: kh as u32,
            head_dim: hd as u32,
            n_rel: sh.n_rel as u32,
            pos0: pos0 as u32,
            ctx: b.cache_len as u32,
            full: b.full as u32,
            qk_clip: sh.qk_clip,
            rel_clip: sh.rel_clip,
            eps: hp.rms_eps,
            log_floor: sh.log_floor,
            log_alpha: sh.log_alpha,
        };
        rec.dispatch(
            &ink.k.qkv,
            &[act.q.whole(), act.k.whole(), act.v.whole(), v.k_cache.whole(), v.v_cache.whole(), b.q_clip.whole(), s.rel.whole(), b.rel_clip.whole()],
            qp.bytes(),
            rows_threads((n * (h + 2 * kh)) as u64),
        )?;
        Self::ink_attend(rec, c, hp, ink, b, v, n, pos0)?;
        let gp = InkEwParams { n: (n * qd) as u32 };
        rec.dispatch(&ink.k.gate, &[act.att.whole(), s.gate.whole()], gp.bytes(), groups_1d((n * qd) as u64, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, &b.wo, &act.att, &s.out, n, e, None, false)?;

        // The first layer of a block saves the stream as a block output and
        // restarts it from the attention output; the others add to it.
        let row = ne as u64 * 4;
        if push {
            rec.copy(x.slice(0, row), x.slice((1 + blocks) as u64 * row, row))?;
        }
        Self::ink_conv(rec, c, hp, ink, v, &b.attn_post_conv, &s.out, None, x, e, 2 * kd, !push, n, pos0)?;
        let blocks = blocks + push as usize;

        // The mixture of experts on the depth mix of the stream.
        Self::ink_mix(rec, ink, hp, x, blocks + 1, n, &b.ffn_res_query, 1, 0, n, &s.mix)?;
        let mut ffn_in: (&Buffer, usize) = (&s.mix, 0);
        if let Some(lp) = msgs {
            Self::ink_control(rec, c, hp, ink, &lp.ctrl[CTRL_FFN], n, ffn_in, (&s.msg, CTRL_FFN * ne), (&s.ctl, 0))?;
            ffn_in = (&s.ctl, 0);
        }
        Self::rms(rec, k, ffn_in.0, ffn_in.1, &b.ffn_norm, &act.cur, n, e, hp.rms_eps)?;
        Self::ink_moe(rec, c, hp, ink, b, n)?;
        Self::ink_conv(rec, c, hp, ink, v, &b.ffn_post_conv, &s.out, None, x, e, 2 * kd + e, true, n, pos0)
    }

    /// Causal attention of the queries in `act.q` (at `pos0..`) over the
    /// run's cache, into `act.att`: scores, softmax with the relative bias
    /// and sinks, and values, a chunk of queries at a time.
    #[allow(clippy::too_many_arguments)]
    fn ink_attend(rec: &mut Recorder, c: &Ctx, hp: &HParams, ink: &Inkling, b: &Block, v: &Visit, n: usize, pos0: usize) -> Result<()> {
        let (k, act) = (c.k, c.act);
        let sh = shape(hp)?;
        let f = 4u64;
        let (hd, kh) = (hp.head_dim, hp.n_head_kv);
        let qd = hp.n_head * hd;
        let n_rep = (hp.n_head / kh) as u32;
        let rep = attn_rep(hd);
        let rep_groups = n_rep.div_ceil(rep);
        let scale = 1.0 / (hd as f32).sqrt();
        let window = b.window as u32;
        let mut t0 = 0;
        while t0 < n {
            let nt = c.q_chunk.min(n - t0);
            let p0 = pos0 + t0;
            let kv_len = p0 + nt;
            let q = act.q.slice((t0 * qd) as u64 * f, (nt * qd) as u64 * f);
            let att = act.att.slice((t0 * qd) as u64 * f, (nt * qd) as u64 * f);
            let mut ap = AttnParams {
                n_tok: nt as u32,
                n_head: hp.n_head as u32,
                n_kv: kh as u32,
                head_dim: hd as u32,
                pos0: p0 as u32,
                kv_len: kv_len as u32,
                ctx: b.cache_len as u32,
                rep_groups,
                extra: scale.to_bits(),
                window,
                bidir: 0,
            };
            let (scores_k, values_k) = if rep == ATTN_REP { (&k.attn_scores, &k.attn_values) } else { (&k.attn_scores_rep4, &k.attn_values_rep4) };
            rec.dispatch(scores_k, &[q, v.k_cache.whole(), act.scores.whole()], ap.bytes(), [kv_len.div_ceil(64) as u32, kh as u32 * rep_groups, nt as u32])?;
            let sp = InkSoftmaxParams {
                n_head: hp.n_head as u32,
                pos0: p0 as u32,
                kv_len: kv_len as u32,
                window,
                n_rel: sh.n_rel as u32,
                extent: b.extent as u32,
                t0: t0 as u32,
            };
            rec.dispatch(&ink.k.softmax, &[act.scores.whole(), ink.s.rel.whole(), b.rel_bias.whole(), ink.s.sink.whole()], sp.bytes(), [hp.n_head as u32, nt as u32, 1])?;
            let splits = if nt == 1 { kv_len.div_ceil(c.split_len) } else { 1 };
            let groups = [splits as u32, kh as u32 * rep_groups, nt as u32];
            if splits > 1 {
                ap.extra = c.split_len as u32;
                rec.dispatch(values_k, &[act.scores.whole(), v.v_cache.whole(), act.part.whole()], ap.bytes(), groups)?;
                let mp = MergeParams { n: qd as u32, splits: splits as u32 };
                rec.dispatch(&k.attn_merge, &[act.part.whole(), att], mp.bytes(), groups_1d(qd as u64, 256))?;
            } else {
                ap.extra = kv_len as u32;
                rec.dispatch(values_k, &[act.scores.whole(), v.v_cache.whole(), att], ap.bytes(), groups)?;
            }
            t0 += nt;
        }
        Ok(())
    }

    /// The mixture of experts on the normed input in `act.cur`, into `s.out`.
    fn ink_moe(rec: &mut Recorder, c: &Ctx, hp: &HParams, ink: &Inkling, b: &Block, n: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let sh = shape(hp)?;
        let e = hp.n_embd;
        let m: &MoeAct = act.moe.as_ref().context("no expert scratch")?;
        let kx = hp.n_expert_used;
        let pairs = (n * kx) as u32;
        Self::matmul(rec, k, dummy, q8, sg, &b.router, &act.cur, &m.router, n, hp.n_expert, None, false)?;
        let rp = SigmoidRouteParams { n_tok: n as u32, n_expert: hp.n_expert as u32, k: kx as u32, norm: 1, scale: sh.expert_scale, floor: ROUTE_EPS };
        rec.dispatch(&k.moe_route_sigmoid, &[m.router.whole(), b.sel_bias.whole(), m.ids.whole(), m.wts.whole()], rp.bytes(), [(n as u32).div_ceil(64), 1, 1])?;
        let sz = (n, kx, hp.n_expert);
        let up = InkSituParams { pairs, ff: hp.n_ff_exp as u32, beta: sh.situ_beta, lb: sh.situ_linear_beta, scaled: b.gate_up_scale.is_some() as u32 };
        let scale = b.gate_up_scale.as_ref().map_or(dummy.whole(), |t| t.whole());
        Self::with_experts(rec, k, q8, m, &[&b.gate_up, &b.down], sz, |rec| {
            Self::experts(rec, k, dummy, q8, sg, m, &b.gate_up, None, &act.cur, &m.up, sz, kx as u32, false)?;
            rec.dispatch(&ink.k.situ, &[m.up.whole(), m.gate.whole(), m.ids.whole(), scale], up.bytes(), groups_1d(pairs as u64 * hp.n_ff_exp as u64, 256))?;
            Self::experts(rec, k, dummy, q8, sg, m, &b.down, None, &m.gate, &m.down, sz, 1, false)?;
            Ok(())
        })?;
        if let Some(ds) = &b.down_scale {
            let wp = AddParams { n: pairs };
            rec.dispatch(&k.moe_wscale, &[m.wts.whole(), m.ids.whole(), ds.whole()], wp.bytes(), [pairs.div_ceil(64), 1, 1])?;
        }
        let out = &ink.s.out;
        rec.fill(out.slice(0, (n * e) as u64 * 4), 0)?;
        let cp = CombineParams { n_tok: n as u32, n: e as u32, k: kx as u32 };
        rec.dispatch(&k.moe_combine, &[out.whole(), m.down.whole(), m.wts.whole()], cp.bytes(), groups_1d((n * e) as u64, 256))
    }

    /// The output head over tokens `row0..row0 + rows` of a batch of `n`:
    /// the final depth mix, normed into `act.cur` (rows from 0).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_inkling_head(rec: &mut Recorder, c: &Ctx, hp: &HParams, ink: &Inkling, n: usize, row0: usize, rows: usize) -> Result<()> {
        let sh = shape(hp)?;
        let (q, norm) = ink.head.as_ref().context("this device has no Inkling 2 output head")?;
        Self::ink_mix(rec, ink, hp, &c.act.x, 1 + sh.blocks_before(hp.n_layer), n, q, 1, row0, rows, &ink.s.mix)?;
        Self::rms(rec, c.k, &ink.s.mix, 0, norm, &c.act.cur, rows, hp.n_embd, hp.rms_eps)
    }
}
