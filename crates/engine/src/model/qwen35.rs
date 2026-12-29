//! Qwen 3.5 and 3.6 (GGUF arch `qwen35`, dense, and `qwen35moe`, a
//! mixture of experts; Ollama's `qwen3.5` and `qwen3.6`), following
//! llama.cpp's `src/models/qwen35.cpp` and `qwen35moe.cpp` and Hugging
//! Face's `qwen3_5` and `qwen3_5_moe` modelling code.
//!
//! A pre-norm residual stack, like Qwen3-Next's. Each layer RMS-norms its
//! input (`attn_norm`), runs its token mixer and adds the output to the
//! residual, then RMS-norms the sum (`post_attention_norm`, the pre-FFN
//! norm) and adds its feed-forward output. The token mixer is **Gated
//! DeltaNet** linear attention ([`super::gdn`], output gated by `silu(z)`)
//! in three layers of four, and **gated full attention**
//! ([`super::gated_attn`]) in the fourth (`(l + 1) %
//! full_attention_interval == 0`). The feed-forward is a SwiGLU MLP
//! (`qwen35`), or (`qwen35moe`) a mixture of SwiGLU experts (softmax over
//! all experts, the top `expert_used_count` renormalised) plus a SwiGLU
//! shared expert whose output is scaled per token by the sigmoid of
//! `ffn_gate_inp_shexp · x` (`shexp_add.wgsl`). The output head is the
//! usual `output_norm` and `output`.
//!
//! The norm weights in the GGUF already hold `1 + w` (the converters fold
//! the offset of `Qwen3_5RMSNorm` in), except the gated norm's
//! (`ssm_norm`), which is used as it is.
//!
//! Like Nemotron-H's and Qwen 4's, the linear-attention state only moves
//! forward, so the cache can't be rewound (`Model::truncate`). Images go
//! in as rows of embeddings from the vision encoder (`qwen_vision.rs`, a
//! separate projector file in Ollama) at M-RoPE positions (see
//! `model/images.rs`). The multi-token prediction block after the
//! trunk (`blk.{n_layer}`, counted by `nextn_predict_layers`), a gated
//! full-attention block with the trunk's feed-forward, drafts tokens for
//! speculative decoding when it is loaded (see `mtp.rs` and
//! [`build_nextn`]); the linear-attention layers then keep state snapshots
//! so rejected drafts can be stepped back.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use gguf::GgmlType;
use gpu::{Buffer, Device, MemoryKind, Recorder};

use super::gated_attn::{self, Attention};
use super::gdn::{self, DeltaNet, OutGate};
use super::hybrid::Ctx;
use super::{RopeTables, Shard, Tensor, need_tensor as need, take_tensor as take, tensor_rows as rows};
use crate::arch::{Arch, DeltaNet as DeltaShape, HParams, LayerKind};
use crate::kernels::*;

/// A layer's token mixer.
enum Mixer {
    DeltaNet(DeltaNet),
    Attention(Attention),
}

/// The shared expert of a `qwen35moe` layer.
struct Shared {
    /// `ffn_gate_inp_shexp`: one row, the shared expert's gate logit.
    gate_inp: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

/// The mixture of SwiGLU experts of a `qwen35moe` layer.
struct Moe {
    router: Tensor,
    /// `ffn_gate_up_exps` (gate, then up rows per expert), or separate gate and up.
    gate_up: Option<Tensor>,
    gate: Option<Tensor>,
    up: Option<Tensor>,
    down: Tensor,
    shared: Option<Shared>,
}

/// A layer's feed-forward block.
enum Ffn {
    /// `qwen35`: `down(silu(gate · x) * (up · x))`.
    Dense { gate: Tensor, up: Tensor, down: Tensor },
    Moe(Moe),
}

/// One Qwen 3.5 layer (or the multi-token prediction block).
pub(super) struct Block {
    attn_norm: Tensor,
    mixer: Mixer,
    /// `post_attention_norm`: the norm before the feed-forward block.
    ffn_norm: Tensor,
    ffn: Ffn,
}

/// Scratch beyond the shared `Act` buffers, sized for a batch.
struct Scratch {
    /// Full attention: per head query and gate, `[token][2 · n_head · head_dim]`.
    qg: Buffer,
    /// Linear attention (see [`gdn::Bufs`]).
    qkvz: Buffer,
    conv: Buffer,
    ba: Buffer,
    y: Buffer,
    /// The shared expert's output (`[token][n_embd]`) and gate logit (`[token]`).
    shx: Buffer,
    sg: Buffer,
}

/// A shard's Qwen 3.5 layers, their kernels and scratch.
pub(super) struct Qwen35 {
    blocks: Vec<Block>,
    k: Qwen4Kernels,
    s: Scratch,
    /// Rotary positions of the batch's tokens (`[token][temporal, height,
    /// width, extra]`, `u32`), written here (host memory) and copied to
    /// `pos` (device memory, read by the attention layers) when `use_pos` is
    /// set: prompts with images, whose tokens' positions aren't their cache
    /// slots (see `Model::fill_positions`).
    pub pos_host: Buffer,
    pos: Buffer,
    pub use_pos: bool,
}

fn delta(hp: &HParams) -> Result<&DeltaShape> {
    hp.delta.as_ref().context("Qwen 3.5 without linear-attention shapes (ssm.*)")
}

/// Bytes of Qwen 3.5 scratch for batches of `n_batch` (beyond what
/// `Model::scratch_bytes` counts for every model).
pub(super) fn scratch_bytes(hp: &HParams, n_batch: usize) -> u64 {
    match (hp.arch, &hp.delta) {
        (Arch::Qwen35, Some(d)) => scratch_sizes(hp, d, n_batch).iter().sum(),
        _ => 0,
    }
}

/// Sizes of the [`Scratch`] buffers, in field order.
fn scratch_sizes(hp: &HParams, d: &DeltaShape, n_batch: usize) -> [u64; 7] {
    let (nb, f) = (n_batch as u64, 4u64);
    let [qkvz, conv, ba, y] = gdn::scratch_sizes(d, n_batch);
    let shared = hp.n_ff_shexp > 0;
    [
        nb * gated_attn::qg_floats(hp) as u64 * f,            // qg
        qkvz,                                                 // qkvz
        conv,                                                 // conv
        ba,                                                   // ba
        y,                                                    // y
        if shared { nb * hp.n_embd as u64 * f } else { 16 },  // shx
        if shared { nb * f } else { 16 },                     // sg
    ]
}

/// Checks that the kernels handle the model's shapes.
pub(super) fn check_shape(hp: &HParams) -> Result<()> {
    gdn::check_shape(delta(hp)?)?;
    ensure!(hp.head_dim == hp.head_dim_v, "Qwen 3.5 with keys of {} and values of {} is not supported", hp.head_dim, hp.head_dim_v);
    if hp.n_expert > 0 {
        ensure!(hp.n_expert_used > 0 && hp.n_ff_exp > 0, "Qwen 3.5 experts without a width or a count to use");
    }
    Ok(())
}

/// Allocates `sizes` in device memory, else (if allowed) host memory.
fn alloc(dev: &Device, sizes: &[u64], allow_host_memory: bool) -> Result<Vec<Buffer>> {
    dev.create_buffers(sizes, MemoryKind::Device).or_else(|e| if allow_host_memory { dev.create_buffers(sizes, MemoryKind::Host) } else { Err(e) })
}

/// Takes layer `l`'s experts (and shared expert, if it has one) from `tensors`.
fn moe(hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>) -> Result<Moe> {
    let w = |n: &str| format!("blk.{l}.{n}");
    let e = hp.n_embd;
    let shared = match take(tensors, &w("ffn_up_shexp.weight")) {
        Some(up) => Some(Shared {
            gate_inp: need(tensors, &w("ffn_gate_inp_shexp.weight"))?,
            gate: need(tensors, &w("ffn_gate_shexp.weight"))?,
            up,
            down: need(tensors, &w("ffn_down_shexp.weight"))?,
        }),
        None => None,
    };
    let m = Moe {
        router: need(tensors, &w("ffn_gate_inp.weight"))?,
        gate_up: take(tensors, &w("ffn_gate_up_exps.weight")),
        gate: take(tensors, &w("ffn_gate_exps.weight")),
        up: take(tensors, &w("ffn_up_exps.weight")),
        down: need(tensors, &w("ffn_down_exps.weight"))?,
        shared,
    };
    ensure!(rows(&m.router) == hp.n_expert, "layer {l}: the router scores {} experts, expected {}", rows(&m.router), hp.n_expert);
    match (&m.gate_up, &m.gate, &m.up) {
        (Some(gu), None, None) => ensure!(gu.rows_per_expert as usize == 2 * hp.n_ff_exp, "layer {l}: ffn_gate_up_exps holds {} rows per expert", gu.rows_per_expert),
        (None, Some(g), Some(u)) => ensure!(
            g.rows_per_expert as usize == hp.n_ff_exp && u.rows_per_expert as usize == hp.n_ff_exp,
            "layer {l}: expert gate/up hold {}/{} rows per expert, expected {}",
            g.rows_per_expert,
            u.rows_per_expert,
            hp.n_ff_exp
        ),
        _ => bail!("layer {l}: needs either ffn_gate_up_exps or ffn_gate_exps and ffn_up_exps"),
    }
    ensure!(m.down.rows_per_expert as usize == e, "layer {l}: ffn_down_exps holds {} rows per expert", m.down.rows_per_expert);
    match &m.shared {
        Some(sh) => {
            ensure!(sh.gate_inp.k as usize == e && rows(&sh.gate_inp) == 1, "layer {l}: ffn_gate_inp_shexp should be one row");
            ensure!(
                rows(&sh.gate) == hp.n_ff_shexp && rows(&sh.up) == hp.n_ff_shexp && sh.down.k as usize == hp.n_ff_shexp,
                "layer {l}: the shared expert is {} wide, expected {} (expert_shared_feed_forward_length)",
                rows(&sh.up),
                hp.n_ff_shexp
            );
        }
        None => ensure!(hp.n_ff_shexp == 0, "layer {l}: missing the shared expert"),
    }
    Ok(m)
}

/// Builds the layers `layers` from the uploaded `tensors`, taking what they
/// use, and allocates their linear-attention states (each with room for
/// `snaps` snapshots, see `gdn.rs`) and the scratch. `caches` yields each
/// layer's K and V cache buffers in order (placeholders for
/// linear-attention layers). Returns the shard's Qwen 3.5 part and the
/// bytes of state it allocated.
#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    dev: &Device,
    hp: &HParams,
    layers: Range<usize>,
    tensors: &mut Vec<(String, Tensor)>,
    caches: &mut dyn Iterator<Item = Buffer>,
    rope: &RopeTables,
    n_batch: usize,
    allow_host_memory: bool,
    snaps: usize,
) -> Result<(Qwen35, u64)> {
    check_shape(hp)?;
    let d = delta(hp)?;
    let mut state_bytes = 0;
    let mut blocks = Vec::with_capacity(layers.len());
    for l in layers {
        let w = |n: &str| format!("blk.{l}.{n}");
        let (k_cache, v_cache) = (caches.next().context("missing KV cache")?, caches.next().context("missing KV cache")?);
        let attn_norm = need(tensors, &w("attn_norm.weight"))?;
        let ffn_norm = need(tensors, &w("post_attention_norm.weight"))?;
        ensure!(attn_norm.ty == GgmlType::F32 && ffn_norm.ty == GgmlType::F32, "layer {l}: norm weights must be F32");
        let mixer = match hp.kinds[l] {
            LayerKind::DeltaNet => {
                let (m, bytes) = gdn::build(dev, d, l, tensors, allow_host_memory, snaps)?;
                state_bytes += bytes;
                Mixer::DeltaNet(m)
            }
            LayerKind::Transformer => Mixer::Attention(gated_attn::build(hp, l, tensors, rope, k_cache, v_cache)?),
            k => bail!("layer {l}: {k:?} is not a Qwen 3.5 layer"),
        };
        let ffn = ffn(hp, l, tensors)?;
        if let Some((name, _)) = tensors.iter().find(|(n, _)| n.starts_with(&w(""))) {
            runlog::note!("note: tensor {name} is not used");
        }
        blocks.push(Block { attn_norm, mixer, ffn_norm, ffn });
    }
    let mut it = alloc(dev, &scratch_sizes(hp, d, n_batch), allow_host_memory)?.into_iter();
    let mut next = || it.next().unwrap();
    let s = Scratch { qg: next(), qkvz: next(), conv: next(), ba: next(), y: next(), shx: next(), sg: next() };
    let pos_host = dev.create_buffer((n_batch * 16) as u64, MemoryKind::Host)?;
    let pos = dev.create_buffer((n_batch * 16) as u64, MemoryKind::Device).or_else(|_| dev.create_buffer((n_batch * 16) as u64, MemoryKind::Host))?;
    Ok((Qwen35 { blocks, k: Qwen4Kernels::new(dev)?, s, pos_host, pos, use_pos: false }, state_bytes))
}

/// Takes block `l`'s feed-forward tensors: the experts (`qwen35moe`) or the MLP.
fn ffn(hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>) -> Result<Ffn> {
    if hp.n_expert > 0 {
        return Ok(Ffn::Moe(moe(hp, l, tensors)?));
    }
    let w = |n: &str| format!("blk.{l}.{n}");
    let (gate, up, down) = (need(tensors, &w("ffn_gate.weight"))?, need(tensors, &w("ffn_up.weight"))?, need(tensors, &w("ffn_down.weight"))?);
    ensure!(rows(&gate) == hp.n_ff && rows(&up) == hp.n_ff && down.k as usize == hp.n_ff, "layer {l}: the MLP is {} wide, expected {}", rows(&up), hp.n_ff);
    Ok(Ffn::Dense { gate, up, down })
}

/// Builds the multi-token prediction block `l` (`blk.{n_layer}`) from the
/// uploaded `tensors`, following llama.cpp's `qwen35moe.cpp` (`graph_mtp`):
/// a full-attention block shaped like the trunk's last one (`attn_q` with
/// the output gate, `attn_k`, `attn_v`, `attn_output`, q/k norms, the same
/// RoPE), with `k_cache` and `v_cache` as its KV cache, and the trunk's
/// feed-forward (experts plus the gated shared expert, or the MLP).
pub(super) fn build_nextn(hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>, rope: &RopeTables, k_cache: Buffer, v_cache: Buffer) -> Result<Block> {
    let w = |n: &str| format!("blk.{l}.{n}");
    let like = (0..hp.n_layer).rev().find(|&i| hp.kinds[i] == LayerKind::Transformer).context("no full-attention layer to shape the prediction block on")?;
    let attn_norm = need(tensors, &w("attn_norm.weight"))?;
    let ffn_norm = need(tensors, &w("post_attention_norm.weight"))?;
    ensure!(attn_norm.ty == GgmlType::F32 && ffn_norm.ty == GgmlType::F32, "block {l}: norm weights must be F32");
    let mixer = Mixer::Attention(gated_attn::build_like(hp, l, like, tensors, rope, k_cache, v_cache)?);
    Ok(Block { attn_norm, mixer, ffn_norm, ffn: ffn(hp, l, tensors)? })
}

/// Records copying every linear-attention layer's snapshot `t` (its states
/// after row `t` of the last verification batch) back into its states.
pub(super) fn restore_states(rec: &mut Recorder, q: &Qwen35, t: usize) -> Result<()> {
    for b in &q.blocks {
        if let Mixer::DeltaNet(m) = &b.mixer {
            gdn::restore_states(rec, m, t)?;
        }
    }
    Ok(())
}

/// Weight elements a token multiplies through in a block (active experts only).
fn block_params(hp: &HParams, b: &Block) -> u64 {
    let p = |t: &Tensor| rows(t) as u64 * t.k as u64;
    let po = |t: &Option<Tensor>| t.as_ref().map_or(0, p);
    let mixer = match &b.mixer {
        Mixer::DeltaNet(d) => gdn::params(d),
        Mixer::Attention(a) => gated_attn::params(a),
    };
    let ffn = match &b.ffn {
        Ffn::Dense { gate, up, down } => p(gate) + p(up) + p(down),
        Ffn::Moe(m) => {
            let experts = (po(&m.gate_up) + po(&m.gate) + po(&m.up) + p(&m.down)) / hp.n_expert.max(1) as u64 * hp.n_expert_used as u64;
            let shared = m.shared.as_ref().map_or(0, |sh| p(&sh.gate_inp) + p(&sh.gate) + p(&sh.up) + p(&sh.down));
            p(&m.router) + experts + shared
        }
    };
    mixer + ffn
}

impl Shard {
    /// Records the Qwen 3.5 layers of this shard for `n` tokens at `pos0..`
    /// (the residual in and out in `act.x`), splitting submissions every
    /// ~`submit_flops`. A step at position 0 starts the linear-attention
    /// states from zero; their states after each of the first `snap` tokens
    /// also go to their snapshots (speculative decoding).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_qwen35(rec: &mut Recorder, c: &Ctx, hp: &HParams, q: &Qwen35, rope_tables: &[Buffer], n: usize, pos0: usize, n_ctx: usize, snap: usize) -> Result<()> {
        if q.use_pos {
            rec.copy(q.pos_host.slice(0, n as u64 * 16), q.pos.slice(0, n as u64 * 16))?;
        }
        let mrope = q.use_pos.then_some(&q.pos);
        let mut pending = 0u64;
        for (bi, b) in q.blocks.iter().enumerate() {
            let attn_flops = match &b.mixer {
                Mixer::Attention(_) => 4 * (n * (pos0 + n) * hp.n_head * hp.head_dim) as u64,
                Mixer::DeltaNet(_) => 0,
            };
            let flops = 2 * n as u64 * block_params(hp, b) + attn_flops;
            if bi > 0 && pending + flops > c.submit_flops {
                rec.split()?;
                pending = 0;
            }
            pending += flops;
            Self::q35_block(rec, c, hp, q, b, rope_tables, mrope, n, pos0, n_ctx, snap)?;
        }
        Ok(())
    }

    /// Records the multi-token prediction block `b` (see [`build_nextn`])
    /// for `n` rows (input and output in `act.x`) at cache slots `slot0..`,
    /// with the shard's Qwen 3.5 scratch and kernels; with `mrope`, each
    /// row's rotary positions come from that buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_qwen35_nextn(
        rec: &mut Recorder,
        c: &Ctx,
        hp: &HParams,
        q: &Qwen35,
        b: &Block,
        rope_tables: &[Buffer],
        mrope: Option<&Buffer>,
        n: usize,
        slot0: usize,
        n_ctx: usize,
    ) -> Result<()> {
        Self::q35_block(rec, c, hp, q, b, rope_tables, mrope, n, slot0, n_ctx, 0)
    }

    /// One block: `x += mixer(norm(x))`, then `x += ffn(norm(x))`.
    #[allow(clippy::too_many_arguments)]
    fn q35_block(
        rec: &mut Recorder,
        c: &Ctx,
        hp: &HParams,
        q: &Qwen35,
        b: &Block,
        rope_tables: &[Buffer],
        mrope: Option<&Buffer>,
        n: usize,
        pos0: usize,
        n_ctx: usize,
        snap: usize,
    ) -> Result<()> {
        let (k, act) = (c.k, c.act);
        let e = hp.n_embd;
        let s = &q.s;
        Self::rms(rec, k, &act.x, 0, &b.attn_norm, &act.cur, n, e, hp.rms_eps)?;
        match &b.mixer {
            Mixer::DeltaNet(m) => {
                let bufs = gdn::Bufs { qkvz: &s.qkvz, conv: &s.conv, ba: &s.ba, y: &s.y };
                Self::record_delta_net(rec, c, &q.k, delta(hp)?, hp.rms_eps, &bufs, m, OutGate::Silu, n, pos0, &act.x, true, snap)?
            }
            Mixer::Attention(a) => {
                Self::record_gated_qkv(rec, c, &q.k, hp, a, &s.qg, rope_tables, mrope, n, pos0, n_ctx)?;
                Self::record_attend(rec, c, hp, a, n, pos0, n_ctx, None)?;
                Self::record_gated_out(rec, c, &q.k, hp, a, &s.qg, n, &act.x, true)?;
            }
        }
        Self::rms(rec, k, &act.x, 0, &b.ffn_norm, &act.cur, n, e, hp.rms_eps)?;
        match &b.ffn {
            Ffn::Dense { gate, up, down } => Self::q35_swiglu(rec, c, hp.n_ff, gate, up, down, &act.x, n, e, true),
            Ffn::Moe(m) => Self::q35_moe(rec, c, hp, q, m, n),
        }
    }

    /// `out (+)= down(silu(gate · cur) * (up · cur))` for `n` tokens of the
    /// normed input `act.cur`, through the dense gate/up scratch (`ff` wide).
    #[allow(clippy::too_many_arguments)]
    fn q35_swiglu(rec: &mut Recorder, c: &Ctx, ff: usize, gate: &Tensor, up: &Tensor, down: &Tensor, out: &Buffer, n: usize, rows: usize, accumulate: bool) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        Self::matmul(rec, k, dummy, q8, sg, gate, &act.cur, &act.gate, n, ff, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, up, &act.cur, &act.up, n, ff, None, false)?;
        let gp = GluParams { n: (n * ff) as u32, mode: 0, alpha: 0.0, limit: 0.0 };
        rec.dispatch(&k.glu, &[act.gate.whole(), act.up.whole()], gp.bytes(), groups_1d((n * ff) as u64, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, down, &act.gate, out, n, rows, None, accumulate)
    }

    /// The routed experts, then the gated shared expert, added to `act.x`.
    fn q35_moe(rec: &mut Recorder, c: &Ctx, hp: &HParams, q: &Qwen35, m: &Moe, n: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let (k4, s) = (&q.k, &q.s);
        let q8 = act.q8.as_ref();
        let e = hp.n_embd;
        let ma = act.moe.as_ref().context("no expert scratch")?;
        let kx = hp.n_expert_used;
        let pairs = n * kx;
        let ff = hp.n_ff_exp;
        Self::matmul(rec, k, dummy, q8, sg, &m.router, &act.cur, &ma.router, n, hp.n_expert, None, false)?;
        let rp = RouteParams { n_tok: n as u32, n_expert: hp.n_expert as u32, k: kx as u32, mode: 0, norm: 1 };
        rec.dispatch(&k.moe_route, &[ma.router.whole(), ma.ids.whole(), ma.wts.whole()], rp.bytes(), [(n as u32).div_ceil(64), 1, 1])?;
        let sz = (n, kx, hp.n_expert);
        let ws: Vec<&Tensor> = m.gate_up.iter().chain(&m.gate).chain(&m.up).chain([&m.down]).collect();
        Self::with_experts(rec, k, q8, ma, &ws, sz, |rec| {
            match (&m.gate_up, &m.gate, &m.up) {
                (Some(gu), _, _) => {
                    Self::experts(rec, k, dummy, q8, sg, ma, gu, None, &act.cur, &ma.up, sz, kx as u32, false)?;
                    let p = SplitGluParams { n_tok: pairs as u32, half: ff as u32, in_stride: 2 * ff as u32, in_off: 0, out_stride: ff as u32, out_off: 0 };
                    rec.dispatch(&k4.swiglu, &[ma.up.whole(), ma.gate.whole()], p.bytes(), groups_1d((pairs * ff) as u64, 256))?;
                }
                (None, Some(gate), Some(up)) => {
                    let quantized = Self::experts(rec, k, dummy, q8, sg, ma, gate, None, &act.cur, &ma.gate, sz, kx as u32, false)?;
                    Self::experts(rec, k, dummy, q8, sg, ma, up, None, &act.cur, &ma.up, sz, kx as u32, quantized && up.k == gate.k)?;
                    let gp = GluParams { n: (pairs * ff) as u32, mode: 0, alpha: 0.0, limit: 0.0 };
                    rec.dispatch(&k.glu, &[ma.gate.whole(), ma.up.whole()], gp.bytes(), groups_1d((pairs * ff) as u64, 256))?;
                }
                _ => bail!("expert gate/up tensors missing"),
            }
            Self::experts(rec, k, dummy, q8, sg, ma, &m.down, None, &ma.gate, &ma.down, sz, 1, false)?;
            Ok(())
        })?;
        let cp = CombineParams { n_tok: n as u32, n: e as u32, k: kx as u32 };
        rec.dispatch(&k.moe_combine, &[act.x.whole(), ma.down.whole(), ma.wts.whole()], cp.bytes(), groups_1d((n * e) as u64, 256))?;
        if let Some(sh) = &m.shared {
            // The shared expert reads the same normed input; its output is
            // added scaled by the sigmoid of its gate logit.
            Self::q35_swiglu(rec, c, hp.n_ff_shexp, &sh.gate, &sh.up, &sh.down, &s.shx, n, e, false)?;
            Self::matmul(rec, k, dummy, q8, sg, &sh.gate_inp, &act.cur, &s.sg, n, 1, None, false)?;
            let p = ShexpAddParams { n_tok: n as u32, n: e as u32, g_stride: 1, g_off: 0 };
            rec.dispatch(&k.shexp_add, &[act.x.whole(), s.shx.whole(), s.sg.whole()], p.bytes(), groups_1d((n * e) as u64, 256))?;
        }
        Ok(())
    }
}
