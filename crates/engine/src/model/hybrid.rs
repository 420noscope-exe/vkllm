//! Nemotron-H's hybrid blocks (GGUF arch `nemotron_h` / `nemotron_h_moe`),
//! following llama.cpp's `nemotron-h.cpp` and `mamba-base.cpp`.
//!
//! Every block is `x += mixer(rms_norm(x) * attn_norm)` with one mixer:
//!
//! * **Mamba2**: `ssm_in` projects to z, x, B, C and per-head time steps;
//!   x, B and C go through a causal depthwise convolution (with bias and
//!   SiLU, the last `d_conv - 1` inputs kept as state); the selective scan
//!   runs a `d_state`-wide recurrent state per inner dimension, decaying by
//!   `exp(softplus(dt) * A)` per head; then `+ D * x`, a gate `silu(z)`, an
//!   RMS norm per group, and `ssm_out`.
//! * **Attention** without positional encoding (no RoPE), GQA, f16 KV cache.
//! * **MLP**: `down(relu(up(x))²)`, optionally with biases.
//! * **Mixture of experts** (`nemotron_h_moe`): sigmoid router weights,
//!   experts picked by weight plus a learned selection bias, renormalised
//!   and scaled; each expert is an ungated ReLU² MLP; a shared expert (also
//!   ReLU²) is added to the routed ones.
//!
//! The Mamba2 state has a fixed size whatever the context, but it only moves
//! forward: the model's cache can't be rewound (see `Model::truncate`), and
//! a step at position 0 starts from a zeroed state. For speculative decoding
//! (Nemotron 3.5's multi-token prediction head, `model/mtp.rs`) each Mamba2
//! block keeps a few snapshots: a verification batch also writes the states
//! after each of its first tokens, and rejecting drafts copies the state
//! after the last accepted token back ([`restore_states`]).
//!
//! The multi-token prediction block itself (`blk.{n_layer}`) is built here
//! too ([`build_nextn`]): an attention sub-block and a mixture-of-experts
//! sub-block, recorded like the trunk's blocks.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use gguf::GgmlType;
use gpu::{Buffer, Device, MemoryKind, Recorder};

use super::{Act, MoeAct, Shard, Tensor, rows_threads};
use crate::arch::{HParams, LayerAttn, LayerKind, Ssm};
use crate::kernels::*;

/// Threads per workgroup of `ssm_scan` (one row per subgroup).
const SCAN_WG: usize = 128;
/// Widest state `ssm_scan` keeps in registers: 16 values per lane, with
/// subgroups of at least 8 lanes.
const SCAN_MAX_STATE: usize = 128;
/// Widest convolution `ssm_conv` handles.
const CONV_MAX: usize = 8;
/// The smallest sum Nemotron-H's expert weights are divided by (llama.cpp
/// clamps it to the smallest normal f16).
pub(super) const SIGMOID_ROUTE_FLOOR: f32 = 6.103515625e-5;

/// A Mamba2 mixer's weights and its recurrent state.
pub(super) struct Mamba {
    /// `ssm_in`: n_embd → z, x, B, C, dt (`Ssm::d_in_proj` rows).
    in_proj: Tensor,
    /// `ssm_conv1d.weight`: `d_conv` taps per channel (F32).
    conv_w: Tensor,
    conv_b: Option<Tensor>,
    /// Per-head time-step bias, decay `A` (already `-exp(A_log)`) and skip `D` (F32).
    dt_bias: Tensor,
    a: Tensor,
    d: Tensor,
    /// Weight of the grouped RMS norm (F32, `d_inner`).
    norm: Tensor,
    /// `ssm_out`: d_inner → n_embd.
    out_proj: Tensor,
    /// The last `d_conv - 1` convolution inputs per channel, `[channel][tap]` f32.
    conv_state: Buffer,
    /// The scan state, `[d_inner][d_state]` f32.
    ssm_state: Buffer,
    /// Speculative decoding: the states after each of the first tokens of a
    /// verification batch, `[snapshot][..]` like `conv_state` and
    /// `ssm_state` (16-byte placeholders without snapshots).
    snap_conv: Buffer,
    snap_ssm: Buffer,
}

/// An attention mixer (no RoPE, no norms on q/k).
pub(super) struct Attention {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    bq: Option<Tensor>,
    bk: Option<Tensor>,
    bv: Option<Tensor>,
    bo: Option<Tensor>,
    attn: LayerAttn,
    /// f16 caches, `[kv_head][position][dim]`.
    k_cache: Buffer,
    v_cache: Buffer,
}

/// A dense ReLU² MLP.
pub(super) struct Mlp {
    up: Tensor,
    up_b: Option<Tensor>,
    down: Tensor,
    down_b: Option<Tensor>,
}

/// A mixture of ReLU² experts beside a shared ReLU² expert.
pub(super) struct Moe {
    /// `ffn_gate_inp`: router logits.
    router: Tensor,
    /// `exp_probs_b`: per-expert bias for choosing experts (not for their weights).
    sel_bias: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
    up_shexp: Tensor,
    down_shexp: Tensor,
}

pub(super) enum Mixer {
    Mamba(Mamba),
    Attention(Attention),
    Mlp(Mlp),
    Moe(Moe),
}

/// One Nemotron-H block: pre-norm, mixer, residual.
pub(super) struct Block {
    norm: Tensor,
    mixer: Mixer,
}

/// Mamba2 scratch: the in-projection (z, x, B, C, dt per token), the
/// convolution output (x, B, C) and the scan output (normed in place).
pub(super) struct SsmAct {
    zx: Buffer,
    xbc: Buffer,
    y: Buffer,
}

impl SsmAct {
    /// Bytes of scratch for `n_batch` tokens.
    pub(super) fn sizes(s: &Ssm, n_batch: usize) -> [u64; 3] {
        let f = 4 * n_batch as u64;
        [s.d_in_proj() as u64 * f, s.conv_channels() as u64 * f, s.d_inner as u64 * f]
    }

    pub(super) fn new(mut next: impl FnMut() -> Buffer) -> Self {
        SsmAct { zx: next(), xbc: next(), y: next() }
    }
}

/// Bytes of recurrent state of one Mamba2 block, with `snaps` snapshots of it.
pub(super) fn state_bytes(s: &Ssm, snaps: usize) -> u64 {
    4 * (s.conv_state_len() + s.ssm_state_len()) as u64 * (1 + snaps as u64)
}

/// Checks that the kernels handle the model's Mamba2 shape.
pub(super) fn check_shape(s: &Ssm) -> Result<()> {
    ensure!(s.d_conv <= CONV_MAX, "Mamba2 convolution of width {} is not supported (at most {CONV_MAX})", s.d_conv);
    ensure!(s.d_state <= SCAN_MAX_STATE, "Mamba2 state of {} is not supported (at most {SCAN_MAX_STATE})", s.d_state);
    Ok(())
}

fn take(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Option<Tensor> {
    let i = tensors.iter().position(|(n, _)| n == name)?;
    Some(tensors.swap_remove(i).1)
}

fn need(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Result<Tensor> {
    take(tensors, name).with_context(|| format!("missing {name}"))
}

fn rows(t: &Tensor) -> usize {
    t.chunks.iter().map(|c| c.rows as usize).sum()
}

/// Builds the blocks `layers` from the uploaded `tensors` (taking what they
/// use) and allocates the Mamba2 states, each with room for `snaps`
/// snapshots (see the module docs). `caches` yields each layer's K and V
/// cache buffers in order (placeholders for blocks without attention).
/// Returns the blocks and the bytes of recurrent state.
pub(super) fn build(
    dev: &Device,
    hp: &HParams,
    layers: Range<usize>,
    tensors: &mut Vec<(String, Tensor)>,
    caches: &mut dyn Iterator<Item = Buffer>,
    allow_host_memory: bool,
    snaps: usize,
) -> Result<(Vec<Block>, u64)> {
    let mut blocks = Vec::with_capacity(layers.len());
    let mut state_total = 0;
    for l in layers {
        let w = |n: &str| format!("blk.{l}.{n}");
        let (k_cache, v_cache) = (caches.next().context("missing KV cache")?, caches.next().context("missing KV cache")?);
        let norm = need(tensors, &w("attn_norm.weight"))?;
        let mixer = match hp.kinds[l] {
            LayerKind::Mamba => {
                let s = hp.ssm.context("Mamba2 block without ssm shapes")?;
                let (conv, ssm) = (4 * s.conv_state_len() as u64, 4 * s.ssm_state_len() as u64);
                let sizes = [conv, ssm, (conv * snaps as u64).max(16), (ssm * snaps as u64).max(16)];
                let mut st = dev.create_buffers(&sizes, MemoryKind::Device).or_else(|e| {
                    if allow_host_memory { dev.create_buffers(&sizes, MemoryKind::Host) } else { Err(e) }
                })?;
                state_total += sizes.iter().sum::<u64>();
                let snap_ssm = st.pop().unwrap();
                let snap_conv = st.pop().unwrap();
                let ssm_state = st.pop().unwrap();
                let conv_state = st.pop().unwrap();
                let m = Mamba {
                    in_proj: need(tensors, &w("ssm_in.weight"))?,
                    conv_w: need(tensors, &w("ssm_conv1d.weight"))?,
                    conv_b: take(tensors, &w("ssm_conv1d.bias")),
                    dt_bias: need(tensors, &w("ssm_dt.bias"))?,
                    a: need(tensors, &w("ssm_a"))?,
                    d: need(tensors, &w("ssm_d"))?,
                    norm: need(tensors, &w("ssm_norm.weight"))?,
                    out_proj: need(tensors, &w("ssm_out.weight"))?,
                    conv_state,
                    ssm_state,
                    snap_conv,
                    snap_ssm,
                };
                for t in [Some(&m.conv_w), m.conv_b.as_ref(), Some(&m.dt_bias), Some(&m.a), Some(&m.d), Some(&m.norm)].into_iter().flatten() {
                    ensure!(t.ty == GgmlType::F32, "layer {l}: Mamba2 convolution, time-step, A, D and norm tensors must be F32");
                }
                ensure!(rows(&m.in_proj) == s.d_in_proj(), "layer {l}: ssm_in has {} rows, expected {}", rows(&m.in_proj), s.d_in_proj());
                ensure!(
                    m.conv_w.k as usize == s.d_conv && rows(&m.conv_w) == s.conv_channels(),
                    "layer {l}: ssm_conv1d is {}x{}, expected {}x{}",
                    rows(&m.conv_w),
                    m.conv_w.k,
                    s.conv_channels(),
                    s.d_conv
                );
                Mixer::Mamba(m)
            }
            LayerKind::Attention => Mixer::Attention(Attention {
                wq: need(tensors, &w("attn_q.weight"))?,
                wk: need(tensors, &w("attn_k.weight"))?,
                wv: need(tensors, &w("attn_v.weight"))?,
                wo: need(tensors, &w("attn_output.weight"))?,
                bq: take(tensors, &w("attn_q.bias")),
                bk: take(tensors, &w("attn_k.bias")),
                bv: take(tensors, &w("attn_v.bias")),
                bo: take(tensors, &w("attn_output.bias")),
                attn: *hp.attn(l),
                k_cache,
                v_cache,
            }),
            LayerKind::Ffn if take_exists(tensors, &w("ffn_gate_inp.weight")) => Mixer::Moe(Moe {
                router: need(tensors, &w("ffn_gate_inp.weight"))?,
                sel_bias: match take(tensors, &w("exp_probs_b.bias")) {
                    Some(t) => t,
                    None => need(tensors, &w("exp_probs_b"))?,
                },
                up_exps: need(tensors, &w("ffn_up_exps.weight"))?,
                down_exps: need(tensors, &w("ffn_down_exps.weight"))?,
                up_shexp: need(tensors, &w("ffn_up_shexp.weight"))?,
                down_shexp: need(tensors, &w("ffn_down_shexp.weight"))?,
            }),
            LayerKind::Ffn => Mixer::Mlp(Mlp {
                up: need(tensors, &w("ffn_up.weight"))?,
                up_b: take(tensors, &w("ffn_up.bias")),
                down: need(tensors, &w("ffn_down.weight"))?,
                down_b: take(tensors, &w("ffn_down.bias")),
            }),
            LayerKind::Transformer | LayerKind::CrossAttention | LayerKind::DeltaNet => bail!("layer {l}: not a Nemotron-H block"),
        };
        ensure!(norm.ty == GgmlType::F32, "layer {l}: norm weights must be F32");
        match &mixer {
            Mixer::Attention(a) => {
                for b in [&a.bq, &a.bk, &a.bv, &a.bo].into_iter().flatten() {
                    ensure!(b.ty == GgmlType::F32, "layer {l}: biases must be F32");
                }
            }
            Mixer::Mlp(m) => {
                for b in [&m.up_b, &m.down_b].into_iter().flatten() {
                    ensure!(b.ty == GgmlType::F32, "layer {l}: biases must be F32");
                }
            }
            Mixer::Moe(m) => {
                ensure!(m.sel_bias.ty == GgmlType::F32, "layer {l}: exp_probs_b must be F32");
                ensure!(
                    m.up_exps.rows_per_expert as usize == hp.n_ff_exp && m.down_exps.rows_per_expert as usize == hp.n_embd,
                    "layer {l}: expert shapes {}/{} differ from the model's {}/{}",
                    m.up_exps.rows_per_expert,
                    m.down_exps.rows_per_expert,
                    hp.n_ff_exp,
                    hp.n_embd
                );
            }
            Mixer::Mamba(_) => {}
        }
        if let Some((name, _)) = tensors.iter().find(|(n, _)| n.starts_with(&w(""))) {
            runlog::note!("note: tensor {name} is not used");
        }
        blocks.push(Block { norm, mixer });
    }
    Ok((blocks, state_total))
}

/// Records copying every Mamba2 block's snapshot `t` (the state after token
/// `t` of the last verification batch) back into its state.
pub(super) fn restore_states(rec: &mut Recorder, blocks: &[Block], t: usize) -> Result<()> {
    for b in blocks {
        if let Mixer::Mamba(m) = &b.mixer {
            for (state, snaps) in [(&m.conv_state, &m.snap_conv), (&m.ssm_state, &m.snap_ssm)] {
                let len = state.size();
                ensure!(snaps.size() >= (t as u64 + 1) * len, "no Mamba2 state snapshot {t}");
                rec.copy(snaps.slice(t as u64 * len, len), state.whole())?;
            }
        }
    }
    Ok(())
}

/// Builds the two sub-blocks of the multi-token prediction block `l`
/// (`blk.{l}`, right after the trunk) from the uploaded `tensors`: attention
/// (`attn_norm`, no positional encoding, its own cache `k_cache`/`v_cache`)
/// and the mixture of experts (`post_attention_norm`), each recorded like a
/// trunk block (`x += mixer(rms(x) · norm)`).
pub(super) fn build_nextn(hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>, k_cache: Buffer, v_cache: Buffer) -> Result<[Block; 2]> {
    let w = |n: &str| format!("blk.{l}.{n}");
    let attn = LayerAttn { n_head_kv: hp.nextn_head_kv, head_dim: hp.head_dim, n_rot: 0, rope_base: hp.rope_base, rope_factors: false, rope_scaled: false, window: 0, v_from_k: false };
    let attn = Block {
        norm: need(tensors, &w("attn_norm.weight"))?,
        mixer: Mixer::Attention(Attention {
            wq: need(tensors, &w("attn_q.weight"))?,
            wk: need(tensors, &w("attn_k.weight"))?,
            wv: need(tensors, &w("attn_v.weight"))?,
            wo: need(tensors, &w("attn_output.weight"))?,
            bq: take(tensors, &w("attn_q.bias")),
            bk: take(tensors, &w("attn_k.bias")),
            bv: take(tensors, &w("attn_v.bias")),
            bo: take(tensors, &w("attn_output.bias")),
            attn,
            k_cache,
            v_cache,
        }),
    };
    let moe = Moe {
        router: need(tensors, &w("ffn_gate_inp.weight"))?,
        sel_bias: match take(tensors, &w("exp_probs_b.bias")) {
            Some(t) => t,
            None => need(tensors, &w("exp_probs_b"))?,
        },
        up_exps: need(tensors, &w("ffn_up_exps.weight"))?,
        down_exps: need(tensors, &w("ffn_down_exps.weight"))?,
        up_shexp: need(tensors, &w("ffn_up_shexp.weight"))?,
        down_shexp: need(tensors, &w("ffn_down_shexp.weight"))?,
    };
    ensure!(hp.n_expert > 0, "multi-token prediction block {l}: the model has no experts");
    ensure!(moe.sel_bias.ty == GgmlType::F32, "multi-token prediction block {l}: exp_probs_b must be F32");
    ensure!(
        moe.up_exps.rows_per_expert as usize == hp.n_ff_exp && moe.down_exps.rows_per_expert as usize == hp.n_embd,
        "multi-token prediction block {l}: expert shapes {}/{} differ from the model's {}/{}",
        moe.up_exps.rows_per_expert,
        moe.down_exps.rows_per_expert,
        hp.n_ff_exp,
        hp.n_embd
    );
    let moe = Block { norm: need(tensors, &w("post_attention_norm.weight"))?, mixer: Mixer::Moe(moe) };
    for b in [&attn, &moe] {
        ensure!(b.norm.ty == GgmlType::F32, "multi-token prediction block {l}: norm weights must be F32");
    }
    if let Mixer::Attention(a) = &attn.mixer {
        for b in [&a.bq, &a.bk, &a.bv, &a.bo].into_iter().flatten() {
            ensure!(b.ty == GgmlType::F32, "multi-token prediction block {l}: biases must be F32");
        }
        ensure!(rows(&a.wk) == hp.nextn_head_kv * hp.head_dim, "multi-token prediction block {l}: attn_k has {} rows", rows(&a.wk));
    }
    Ok([attn, moe])
}

fn take_exists(tensors: &[(String, Tensor)], name: &str) -> bool {
    tensors.iter().any(|(n, _)| n == name)
}

/// Matmul FLOPs per token of a block (active experts only).
fn block_params(hp: &HParams, b: &Block) -> u64 {
    let p = |t: &Tensor| rows(t) as u64 * t.k as u64;
    match &b.mixer {
        Mixer::Mamba(m) => p(&m.in_proj) + p(&m.out_proj),
        Mixer::Attention(a) => p(&a.wq) + p(&a.wk) + p(&a.wv) + p(&a.wo),
        Mixer::Mlp(m) => p(&m.up) + p(&m.down),
        Mixer::Moe(m) => {
            p(&m.router) + p(&m.up_shexp) + p(&m.down_shexp) + (p(&m.up_exps) + p(&m.down_exps)) / hp.n_expert.max(1) as u64 * hp.n_expert_used as u64
        }
    }
}

/// What the block recording needs from its shard besides the recorder.
pub(super) struct Ctx<'a> {
    pub k: &'a Kernels,
    pub act: &'a Act,
    pub dummy: &'a Buffer,
    pub sg: u32,
    pub q_chunk: usize,
    pub split_len: usize,
    pub ml_off: u64,
    pub submit_flops: u64,
}

impl Shard {
    /// Records `blocks` for `n` tokens at `pos0..` (input and output in
    /// `act.x`), splitting submissions every ~`submit_flops`. A step at
    /// position 0 starts the Mamba2 states from zero. The Mamba2 states
    /// after each of the first `snap` tokens also go to the blocks'
    /// snapshots (at most as many as [`build`] made room for).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_hybrid(rec: &mut Recorder, c: &Ctx, hp: &HParams, blocks: &[Block], n: usize, pos0: usize, n_ctx: usize, snap: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let e = hp.n_embd;
        let mut pending = 0u64;
        for (bi, block) in blocks.iter().enumerate() {
            let attn_flops = match &block.mixer {
                Mixer::Attention(a) => 4 * (n * (pos0 + n) * hp.n_head * a.attn.head_dim) as u64,
                _ => 0,
            };
            let flops = 2 * n as u64 * block_params(hp, block) + attn_flops;
            if bi > 0 && pending + flops > c.submit_flops {
                rec.split()?;
                pending = 0;
            }
            pending += flops;
            Self::rms(rec, k, &act.x, 0, &block.norm, &act.cur, n, e, hp.rms_eps)?;
            match &block.mixer {
                Mixer::Mamba(m) => {
                    let s = hp.ssm.context("Mamba2 block without ssm shapes")?;
                    let sa = act.ssm.as_ref().context("no Mamba2 scratch")?;
                    if pos0 == 0 {
                        rec.fill(m.conv_state.whole(), 0)?;
                        rec.fill(m.ssm_state.whole(), 0)?;
                    }
                    let snap = snap.min(n) as u32;
                    ensure!(
                        snap == 0 || m.snap_ssm.size() >= snap as u64 * m.ssm_state.size(),
                        "no room for {snap} Mamba2 state snapshots"
                    );
                    let d_in = s.d_in_proj();
                    Self::matmul(rec, k, dummy, q8, sg, &m.in_proj, &act.cur, &sa.zx, n, d_in, None, false)?;
                    let ch = s.conv_channels();
                    let cp = SsmConvParams {
                        n_tok: n as u32,
                        ch: ch as u32,
                        d_conv: s.d_conv as u32,
                        in_stride: d_in as u32,
                        in_off: s.d_inner as u32,
                        has_bias: m.conv_b.is_some() as u32,
                        snap,
                    };
                    let bias = m.conv_b.as_ref().map_or(dummy.whole(), |b| b.whole());
                    // Only verification batches take the snapshot kernels;
                    // everything else runs the plain ones.
                    let conv_in = [sa.zx.whole(), m.conv_w.whole(), bias, m.conv_state.whole(), sa.xbc.whole()];
                    if snap > 0 {
                        let b = [conv_in[0], conv_in[1], conv_in[2], conv_in[3], conv_in[4], m.snap_conv.whole()];
                        rec.dispatch(&k.ssm_conv_snap, &b, cp.bytes(), groups_1d(ch as u64, 256))?;
                    } else {
                        rec.dispatch(&k.ssm_conv, &conv_in, cp.bytes(), groups_1d(ch as u64, 256))?;
                    }
                    let gs = s.n_group * s.d_state;
                    let sp = SsmScanParams {
                        n_tok: n as u32,
                        d_inner: s.d_inner as u32,
                        head_dim: s.head_dim() as u32,
                        d_state: s.d_state as u32,
                        heads_per_group: (s.n_head / s.n_group) as u32,
                        x_stride: ch as u32,
                        b_off: s.d_inner as u32,
                        c_off: (s.d_inner + gs) as u32,
                        dt_stride: d_in as u32,
                        dt_off: (2 * s.d_inner + 2 * gs) as u32,
                        snap,
                    };
                    // One row (ssm_scan_r4: four rows of a head) per subgroup; the
                    // kernel strides over rows, so fewer workgroups than rows (or a
                    // different subgroup size) still cover them.
                    let r4 = s.head_dim() % 4 == 0 && s.d_state <= 4 * sg as usize;
                    let rows_per_wg = (SCAN_WG / sg.max(1) as usize).max(1) * if r4 { 4 } else { 1 };
                    let scan_in = [sa.xbc.whole(), sa.zx.whole(), m.dt_bias.whole(), m.a.whole(), m.d.whole(), m.ssm_state.whole(), sa.y.whole()];
                    let groups = [s.d_inner.div_ceil(rows_per_wg).min(65535) as u32, 1, 1];
                    if snap > 0 {
                        let mut b = scan_in.to_vec();
                        b.push(m.snap_ssm.whole());
                        rec.dispatch(if r4 { &k.ssm_scan_r4_snap } else { &k.ssm_scan_snap }, &b, sp.bytes(), groups)?;
                    } else {
                        rec.dispatch(if r4 { &k.ssm_scan_r4 } else { &k.ssm_scan }, &scan_in, sp.bytes(), groups)?;
                    }
                    let np = SsmNormParams {
                        d_inner: s.d_inner as u32,
                        group_len: (s.d_inner / s.n_group) as u32,
                        z_stride: d_in as u32,
                        eps: hp.rms_eps,
                    };
                    rec.dispatch(&k.ssm_norm, &[sa.y.whole(), sa.zx.whole(), m.norm.whole()], np.bytes(), [s.n_group as u32, n as u32, 1])?;
                    Self::matmul(rec, k, dummy, q8, sg, &m.out_proj, &sa.y, &act.x, n, e, None, true)?;
                }
                Mixer::Attention(a) => Self::hybrid_attention(rec, c, hp, a, n, pos0, n_ctx)?,
                Mixer::Mlp(m) => {
                    let ff = rows(&m.up);
                    Self::matmul(rec, k, dummy, q8, sg, &m.up, &act.cur, &act.gate, n, ff, m.up_b.as_ref(), false)?;
                    let gp = GluParams { n: (n * ff) as u32, mode: 3, alpha: 0.0, limit: 0.0 };
                    rec.dispatch(&k.glu, &[act.gate.whole(), dummy.whole()], gp.bytes(), groups_1d((n * ff) as u64, 256))?;
                    Self::matmul(rec, k, dummy, q8, sg, &m.down, &act.gate, &act.x, n, e, m.down_b.as_ref(), true)?;
                }
                Mixer::Moe(m) => Self::hybrid_moe(rec, c, hp, m, n)?,
            }
        }
        Ok(())
    }

    /// Routed ReLU² experts plus the shared expert, added to `act.x`.
    fn hybrid_moe(rec: &mut Recorder, c: &Ctx, hp: &HParams, m: &Moe, n: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let e = hp.n_embd;
        let ma: &MoeAct = act.moe.as_ref().context("no expert scratch")?;
        let kx = hp.n_expert_used;
        let pairs = (n * kx) as u32;
        let crate::arch::Gating::Sigmoid { norm, scale } = hp.gating else { bail!("Nemotron-H experts need sigmoid gating") };
        Self::matmul(rec, k, dummy, q8, sg, &m.router, &act.cur, &ma.router, n, hp.n_expert, None, false)?;
        let rp = SigmoidRouteParams { n_tok: n as u32, n_expert: hp.n_expert as u32, k: kx as u32, norm: norm as u32, scale, floor: SIGMOID_ROUTE_FLOOR };
        rec.dispatch(
            &k.moe_route_sigmoid,
            &[ma.router.whole(), m.sel_bias.whole(), ma.ids.whole(), ma.wts.whole()],
            rp.bytes(),
            [(n as u32).div_ceil(64), 1, 1],
        )?;
        let sz = (n, kx, hp.n_expert);
        Self::with_experts(rec, k, q8, ma, &[&m.up_exps, &m.down_exps], sz, |rec| {
            Self::experts(rec, k, dummy, q8, sg, ma, &m.up_exps, None, &act.cur, &ma.gate, sz, kx as u32, false)?;
            let gn = pairs as u64 * hp.n_ff_exp as u64;
            let gp = GluParams { n: gn as u32, mode: 3, alpha: 0.0, limit: 0.0 };
            rec.dispatch(&k.glu, &[ma.gate.whole(), dummy.whole()], gp.bytes(), groups_1d(gn, 256))?;
            Self::experts(rec, k, dummy, q8, sg, ma, &m.down_exps, None, &ma.gate, &ma.down, sz, 1, false)?;
            Ok(())
        })?;
        let cp = CombineParams { n_tok: n as u32, n: e as u32, k: kx as u32 };
        rec.dispatch(&k.moe_combine, &[act.x.whole(), ma.down.whole(), ma.wts.whole()], cp.bytes(), groups_1d((n * e) as u64, 256))?;
        // The shared expert reads the same normed input.
        let ff = rows(&m.up_shexp);
        Self::matmul(rec, k, dummy, q8, sg, &m.up_shexp, &act.cur, &act.gate, n, ff, None, false)?;
        let gp = GluParams { n: (n * ff) as u32, mode: 3, alpha: 0.0, limit: 0.0 };
        rec.dispatch(&k.glu, &[act.gate.whole(), dummy.whole()], gp.bytes(), groups_1d((n * ff) as u64, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, &m.down_shexp, &act.gate, &act.x, n, e, None, true)
    }

    /// Attention without positional encoding, added to `act.x`: the same
    /// kernels as the transformer path (flash prefill and decode where they
    /// fit the head size, else scores, softmax and values in query chunks).
    fn hybrid_attention(rec: &mut Recorder, c: &Ctx, hp: &HParams, a: &Attention, n: usize, pos0: usize, n_ctx: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let e = hp.n_embd;
        let f = 4u64;
        let hd = a.attn.head_dim;
        let n_kv = a.attn.n_head_kv;
        let qd = hp.n_head * hd;
        let kd = n_kv * hd;
        let n_rep = (hp.n_head / n_kv) as u32;
        let rep = attn_rep(hd);
        let rep_groups = n_rep.div_ceil(rep);
        let scale = hp.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
        Self::matmul(rec, k, dummy, q8, sg, &a.wq, &act.cur, &act.q, n, qd, a.bq.as_ref(), false)?;
        Self::matmul(rec, k, dummy, q8, sg, &a.wk, &act.cur, &act.k, n, kd, a.bk.as_ref(), false)?;
        Self::matmul(rec, k, dummy, q8, sg, &a.wv, &act.cur, &act.v, n, kd, a.bv.as_ref(), false)?;
        // No norms and no rotation (n_rot 0): just the cache write.
        let qp = QkRopeParams {
            n_tok: n as u32,
            n_head: hp.n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            n_rot: 0,
            pos0: pos0 as u32,
            mode: hp.rope_mode,
            mscale: 1.0,
            ctx: n_ctx as u32,
            norm: 0,
            eps: hp.rms_eps,
            vnorm: 0,
        };
        rec.dispatch(
            &k.qk_rope_store,
            &[act.q.whole(), act.k.whole(), act.v.whole(), a.k_cache.whole(), a.v_cache.whole(), dummy.whole(), dummy.whole(), dummy.whole()],
            qp.bytes(),
            rows_threads((n * (hp.n_head + n_kv)) as u64),
        )?;
        let flash = if n > 1 { k.flash_prefill_for(hd) } else { None };
        if let Some(kern) = flash {
            let p = FlashPrefillParams {
                n_tok: n as u32,
                n_head: hp.n_head as u32,
                n_kv: n_kv as u32,
                pos0: pos0 as u32,
                ctx: n_ctx as u32,
                window: 0,
                has_sink: 0,
                scale,
                ring: 0,
                kv_len: 0,
            };
            rec.dispatch(
                kern,
                &[act.q.slice(0, (n * qd) as u64 * f), a.k_cache.whole(), a.v_cache.whole(), act.att.slice(0, (n * qd) as u64 * f), dummy.whole()],
                p.bytes(),
                [(n as u32).div_ceil(64), hp.n_head as u32, 1],
            )?;
        }
        let decode = match (&k.flash_decode, &k.flash_decode_rep4) {
            (Some((kern, merge)), _) if n == 1 && hd % 8 == 0 && rep == ATTN_REP => Some((kern, merge)),
            (Some((_, merge)), Some(kern)) if n == 1 && hd % 8 == 0 && hd <= crate::arch::MAX_HEAD_DIM => Some((kern, merge)),
            _ => None,
        };
        if let Some((kern, merge)) = decode {
            let vis = pos0 + 1;
            let wgs = n_kv * rep_groups as usize;
            let max_splits = n_ctx.div_ceil(c.split_len);
            let len = vis.div_ceil(64usize.div_ceil(wgs)).max(64).div_ceil(64) * 64;
            let len = len.max(vis.div_ceil(max_splits));
            let splits = vis.div_ceil(len);
            let p = FlashDecodeParams {
                n_head: hp.n_head as u32,
                n_kv: n_kv as u32,
                head_dim: hd as u32,
                ctx: n_ctx as u32,
                rep_groups,
                p_start: 0,
                p_end: vis as u32,
                split_len: len as u32,
                splits: splits as u32,
                has_sink: 0,
                scale,
            };
            let att = act.att.slice(0, qd as u64 * f);
            let part = act.part.slice(0, (splits * qd) as u64 * f);
            let ml = act.part.slice(c.ml_off, (splits * hp.n_head * 2) as u64 * f);
            let out = if splits == 1 { att } else { part };
            rec.dispatch(kern, &[act.q.slice(0, qd as u64 * f), a.k_cache.whole(), a.v_cache.whole(), out, ml, dummy.whole()], p.bytes(), [
                splits as u32,
                n_kv as u32 * rep_groups,
                1,
            ])?;
            if splits > 1 {
                let mp = FlashDecodeMergeParams { n_head: hp.n_head as u32, head_dim: hd as u32, splits: splits as u32, has_sink: 0 };
                rec.dispatch(merge, &[part, ml, dummy.whole(), att], mp.bytes(), [hp.n_head as u32, 1, 1])?;
            }
        }
        let mut t0 = if flash.is_some() || decode.is_some() { n } else { 0 };
        while t0 < n {
            let nt = c.q_chunk.min(n - t0);
            let p0 = pos0 + t0;
            let kv_len = p0 + nt;
            let q = act.q.slice((t0 * qd) as u64 * f, (nt * qd) as u64 * f);
            let att = act.att.slice((t0 * qd) as u64 * f, (nt * qd) as u64 * f);
            let mut ap = AttnParams {
                n_tok: nt as u32,
                n_head: hp.n_head as u32,
                n_kv: n_kv as u32,
                head_dim: hd as u32,
                pos0: p0 as u32,
                kv_len: kv_len as u32,
                ctx: n_ctx as u32,
                rep_groups,
                extra: scale.to_bits(),
                window: 0,
                bidir: 0,
            };
            let (scores_k, values_k) = if rep == ATTN_REP { (&k.attn_scores, &k.attn_values) } else { (&k.attn_scores_rep4, &k.attn_values_rep4) };
            rec.dispatch(scores_k, &[q, a.k_cache.whole(), act.scores.whole()], ap.bytes(), [kv_len.div_ceil(64) as u32, n_kv as u32 * rep_groups, nt as u32])?;
            let sp = SoftmaxParams { n_head: hp.n_head as u32, pos0: p0 as u32, kv_len: kv_len as u32, window: 0, has_sink: 0, bidir: 0 };
            rec.dispatch(&k.softmax, &[act.scores.whole(), dummy.whole()], sp.bytes(), [hp.n_head as u32, nt as u32, 1])?;
            let splits = if nt == 1 { kv_len.div_ceil(c.split_len) } else { 1 };
            let groups = [splits as u32, n_kv as u32 * rep_groups, nt as u32];
            if splits > 1 {
                ap.extra = c.split_len as u32;
                rec.dispatch(values_k, &[act.scores.whole(), a.v_cache.whole(), act.part.whole()], ap.bytes(), groups)?;
                let mp = MergeParams { n: qd as u32, splits: splits as u32 };
                rec.dispatch(&k.attn_merge, &[act.part.whole(), att], mp.bytes(), groups_1d(qd as u64, 256))?;
            } else {
                ap.extra = kv_len as u32;
                rec.dispatch(values_k, &[act.scores.whole(), a.v_cache.whole(), att], ap.bytes(), groups)?;
            }
            t0 += nt;
        }
        Self::matmul(rec, k, dummy, q8, sg, &a.wo, &act.att, &act.x, n, e, a.bo.as_ref(), true)
    }
}
