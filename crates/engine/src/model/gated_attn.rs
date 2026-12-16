//! Gated full attention, the token mixer of every fourth layer of Qwen
//! 3.5/3.6 (`qwen35.rs`) and Qwen 4 (`qwen4.rs`), following llama.cpp's
//! `src/models/qwen35.cpp` (`build_layer_attn`) and Transformers'
//! `Qwen3_5Attention`.
//!
//! One projection gives every head's query and an output gate (`attn_q`:
//! per head `head_dim` query rows, then `head_dim` gate rows); `attn_k` and
//! `attn_v` give the keys and values. Queries and keys are RMS-normed per
//! head (`attn_q_norm`, `attn_k_norm`) and rotated by partial NeoX RoPE on
//! the first `n_rot` values of each head (the models' interleaved M-RoPE is
//! that for text, whose position is the same in every section). Causal
//! softmax attention, scaled by `1/√head_dim`, gives each head's output,
//! which is multiplied by the sigmoid of the head's gate before
//! `attn_output` projects it back.
//!
//! [`Shard::record_attend`] is the attention itself, with the same kernels
//! as the other models: flash attention for a prompt, split-K flash decode
//! for one token, and otherwise scores, softmax and values a chunk of
//! queries at a time, where a caller can change the scores before the
//! softmax (Qwen 4's QSA masks unpicked blocks there).

use anyhow::{Context, Result, ensure};
use gguf::GgmlType;
use gpu::{Buffer, Recorder};

use super::hybrid::Ctx;
use super::{RopeTables, Shard, Tensor, need_tensor as need, rows_threads, tensor_rows as rows};
use crate::arch::HParams;
use crate::kernels::*;

/// A gated full-attention layer's weights and KV cache.
pub(super) struct Attention {
    /// Per head the query, then the output gate (`2 · head_dim` rows).
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    /// Per-head RMS norm weights of queries and keys (F32).
    q_norm: Tensor,
    k_norm: Tensor,
    /// Rotary size and the layer's table in `Shard::rope_tables`.
    pub n_rot: usize,
    pub rope: usize,
    /// f16 caches, `[kv_head][position][dim]`.
    k_cache: Buffer,
    v_cache: Buffer,
}

/// Floats per token of the query-and-gate scratch ([`Shard::record_gated_qkv`]'s `qg`).
pub(super) fn qg_floats(hp: &HParams) -> usize {
    2 * hp.n_head * hp.head_dim
}

/// Takes layer `l`'s attention tensors from the uploaded `tensors` and
/// checks their shapes; `k_cache` and `v_cache` are its KV cache.
pub(super) fn build(hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>, rope: &RopeTables, k_cache: Buffer, v_cache: Buffer) -> Result<Attention> {
    build_like(hp, l, l, tensors, rope, k_cache, v_cache)
}

/// [`build`] for block `l` shaped like trunk layer `like` (head width,
/// KV heads, rotary size and table): the multi-token prediction block after
/// the trunk, which `hp`'s per-layer shapes don't cover.
pub(super) fn build_like(
    hp: &HParams,
    l: usize,
    like: usize,
    tensors: &mut Vec<(String, Tensor)>,
    rope: &RopeTables,
    k_cache: Buffer,
    v_cache: Buffer,
) -> Result<Attention> {
    let w = |n: &str| format!("blk.{l}.{n}");
    let a = hp.attn(like);
    let m = Attention {
        wq: need(tensors, &w("attn_q.weight"))?,
        wk: need(tensors, &w("attn_k.weight"))?,
        wv: need(tensors, &w("attn_v.weight"))?,
        wo: need(tensors, &w("attn_output.weight"))?,
        q_norm: need(tensors, &w("attn_q_norm.weight"))?,
        k_norm: need(tensors, &w("attn_k_norm.weight"))?,
        n_rot: a.n_rot,
        rope: rope.of_layer[like],
        k_cache,
        v_cache,
    };
    ensure!(a.head_dim == hp.head_dim && hp.head_dim_v == hp.head_dim, "layer {l}: gated attention needs keys and values of one head width");
    ensure!(rows(&m.wq) == 2 * hp.n_head * a.head_dim, "layer {l}: attn_q has {} rows, expected query and gate", rows(&m.wq));
    ensure!(rows(&m.wk) == a.n_head_kv * a.head_dim && rows(&m.wv) == a.n_head_kv * a.head_dim, "layer {l}: unexpected attn_k/attn_v shape");
    ensure!(a.n_head_kv == hp.n_head_kv, "layer {l}: gated attention with {} KV heads, the model's widest has {}", a.n_head_kv, hp.n_head_kv);
    ensure!(m.wo.k as usize == hp.n_head * a.head_dim, "layer {l}: attn_output reads {} values", m.wo.k);
    ensure!(m.q_norm.ty == GgmlType::F32 && m.k_norm.ty == GgmlType::F32, "layer {l}: q/k norms must be F32");
    Ok(m)
}

/// Weight elements a token multiplies through in the layer (for splitting
/// submissions by work).
pub(super) fn params(a: &Attention) -> u64 {
    [&a.wq, &a.wk, &a.wv, &a.wo].iter().map(|t| rows(t) as u64 * t.k as u64).sum()
}

/// Changes the scores of queries `t0..t0 + nt` of a batch (in
/// `act.scores`) before their softmax: see [`Shard::record_attend`].
pub(super) type ScoreMask<'a> = &'a dyn Fn(&mut Recorder, usize, usize) -> Result<()>;

impl Shard {
    /// The projections of the normed input `act.cur`: queries (normed per
    /// head and rotated) in `act.q`, the gate rows left in `qg` (`[token]
    /// [head][query | gate]`, [`qg_floats`] per token), and the normed,
    /// rotated keys and the values stored in the cache at `pos0..`. With
    /// `mrope`, each token's rotary positions come from that buffer (four
    /// `u32` per token, see `qk_rope_store_mrope`); the cache slots stay `pos0..`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_gated_qkv(
        rec: &mut Recorder,
        c: &Ctx,
        k4: &Qwen4Kernels,
        hp: &HParams,
        a: &Attention,
        qg: &Buffer,
        rope_tables: &[Buffer],
        mrope: Option<&Buffer>,
        n: usize,
        pos0: usize,
        n_ctx: usize,
    ) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let hd = hp.head_dim;
        let n_kv = hp.n_head_kv;
        let qd = hp.n_head * hd;
        let kd = n_kv * hd;
        Self::matmul(rec, k, dummy, q8, sg, &a.wq, &act.cur, qg, n, 2 * qd, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &a.wk, &act.cur, &act.k, n, kd, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &a.wv, &act.cur, &act.v, n, kd, None, false)?;
        let gp = AttnGateParams { n_tok: n as u32, n_head: hp.n_head as u32, hd: hd as u32, mode: 0 };
        rec.dispatch(&k4.attn_gate, &[act.q.whole(), qg.whole()], gp.bytes(), groups_1d((n * qd) as u64, 256))?;
        let qp = QkRopeParams {
            n_tok: n as u32,
            n_head: hp.n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            n_rot: a.n_rot as u32,
            pos0: pos0 as u32,
            mode: hp.rope_mode,
            mscale: 1.0,
            ctx: n_ctx as u32,
            norm: 1,
            eps: hp.rms_eps,
            vnorm: 0,
        };
        let table = rope_tables.get(a.rope).context("missing RoPE table")?;
        let bufs = [act.q.whole(), act.k.whole(), act.v.whole(), a.k_cache.whole(), a.v_cache.whole(), table.whole(), a.q_norm.whole(), a.k_norm.whole()];
        let threads = rows_threads((n * (hp.n_head + n_kv)) as u64);
        match mrope {
            None => rec.dispatch(&k.qk_rope_store, &bufs, qp.bytes(), threads),
            Some(pos) => {
                let [sec0, sec1, sec2, sec3] = hp.rope_sections;
                ensure!(sec0 + sec1 + sec2 + sec3 > 0, "M-RoPE positions for a model without rope.dimension_sections");
                let mp = QkRopeMropeParams {
                    n_tok: qp.n_tok,
                    n_head: qp.n_head,
                    n_kv: qp.n_kv,
                    head_dim: qp.head_dim,
                    n_rot: qp.n_rot,
                    pos0: qp.pos0,
                    mode: qp.mode,
                    mscale: qp.mscale,
                    ctx: qp.ctx,
                    norm: qp.norm,
                    eps: qp.eps,
                    vnorm: qp.vnorm,
                    sec0,
                    sec1,
                    sec2,
                    sec3,
                };
                let mut b = bufs.to_vec();
                b.push(pos.whole());
                rec.dispatch(&k4.qk_rope_mrope, &b, mp.bytes(), threads)
            }
        }
    }

    /// Causal attention of the queries in `act.q` (at `pos0..`) over the
    /// layer's cache, into `act.att`. Without `mask` a prompt runs the flash
    /// prefill kernel and one token split-K flash decode, where the device
    /// has them for the head width; otherwise (and with `mask`, which is
    /// called after the scores of each chunk of queries) scores, softmax and
    /// values run a chunk of queries at a time.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_attend(rec: &mut Recorder, c: &Ctx, hp: &HParams, a: &Attention, n: usize, pos0: usize, n_ctx: usize, mask: Option<ScoreMask>) -> Result<()> {
        let (k, act, dummy) = (c.k, c.act, c.dummy);
        let f = 4u64;
        let hd = hp.head_dim;
        let n_kv = hp.n_head_kv;
        let qd = hp.n_head * hd;
        let n_rep = (hp.n_head / n_kv) as u32;
        let rep = attn_rep(hd);
        let rep_groups = n_rep.div_ceil(rep);
        let scale = hp.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());

        let flash = if n > 1 && mask.is_none() { k.flash_prefill_for(hd) } else { None };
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
            _ if mask.is_some() || n != 1 || hd % 8 != 0 => None,
            (Some((kern, merge)), _) if rep == ATTN_REP => Some((kern, merge)),
            (Some((_, merge)), Some(kern)) if hd <= crate::arch::MAX_HEAD_DIM => Some((kern, merge)),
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
        // Scores, (mask,) softmax and values, a chunk of queries at a time.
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
            if let Some(mask) = mask {
                mask(rec, t0, nt)?;
            }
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
        Ok(())
    }

    /// Gates the attention output `act.att` by the sigmoid of the gate rows
    /// in `qg` and projects it into `out` (added to what is there with
    /// `accumulate`, which makes it the residual add).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_gated_out(rec: &mut Recorder, c: &Ctx, k4: &Qwen4Kernels, hp: &HParams, a: &Attention, qg: &Buffer, n: usize, out: &Buffer, accumulate: bool) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let qd = hp.n_head * hp.head_dim;
        let gp = AttnGateParams { n_tok: n as u32, n_head: hp.n_head as u32, hd: hp.head_dim as u32, mode: 1 };
        rec.dispatch(&k4.attn_gate, &[act.att.whole(), qg.whole()], gp.bytes(), groups_1d((n * qd) as u64, 256))?;
        Self::matmul(rec, k, dummy, act.q8.as_ref(), sg, &a.wo, &act.att, out, n, hp.n_embd, None, accumulate)
    }
}
