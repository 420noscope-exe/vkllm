//! Amazon Ergo (`ergo`): a transformer whose blocks norm both sides of every
//! sub-block and scale the residual per channel, following llama.cpp's
//! `src/models/ergo.cpp`.
//!
//! With `rms` the RMS norm without weights and `·` per channel, a layer is
//!
//! ```text
//! h = rms(attention(rms(x) · attn_norm)) · post_attention_norm + x · attn_resid_scale
//! x = rms(ffn(rms(h) · ffn_norm)) · post_ffw_norm + h · ffn_resid_scale
//! ```
//!
//! * Attention: queries and keys RMS-normed per head; a sliding window with
//!   RoPE (adjacent pairs) in three layers of four, and the whole context
//!   without any positional encoding in the fourth.
//! * Feed-forward: `down(relu(up(x))²)`, without a gate. The first layers
//!   (`leading_dense_block_count`) are dense. The rest route each token to 8
//!   of 256 experts by sigmoid weights (picked with a selection bias, then
//!   renormalised and scaled); every expert's output goes through an RMS norm
//!   with weights of its own before the weighted sum, and a shared expert
//!   with its own norm is added.
//!
//! Everything but the experts runs on the kernels of the other transformer
//! models (`Shard::record`); this module holds the mixture of experts and
//! the names. Two conversions of the model are in use, llama.cpp's and
//! antirez's. They name tensors differently, and antirez's keeps the
//! residual gates of the original model where llama.cpp's has the scales
//! they stand for. [`normalize`] makes both look like llama.cpp's.

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile};
use gpu::Recorder;

use super::hybrid::{Ctx, SIGMOID_ROUTE_FLOOR};
use super::{Shard, Tensor, need_tensor as need, rows_threads, tensor_rows as rows};
use crate::arch::HParams;
use crate::kernels::*;

/// Tensor names in antirez's conversion and in llama.cpp's.
const NAMES: [(&str, &str); 5] = [
    ("post_attn_norm.weight", "post_attention_norm.weight"),
    ("post_ffn_norm.weight", "post_ffw_norm.weight"),
    ("exp_probs_b.weight", "exp_probs_b.bias"),
    ("ffn_exp_norm.weight", "ffn_post_exp_norm.weight"),
    ("ffn_shexp_norm.weight", "ffn_post_shexp_norm.weight"),
];

/// Residual gates in antirez's conversion, the scales llama.cpp's has in
/// their place, and the norm of the branch each gate also scales.
const GATES: [(&str, &str, &str); 2] = [
    ("attn_residual.weight", "attn_resid_scale.weight", "post_attention_norm.weight"),
    ("ffn_residual.weight", "ffn_resid_scale.weight", "post_ffw_norm.weight"),
];

/// Gives the tensors llama.cpp's names and form, and splits the fused query,
/// key and value projection (`attn_qkv`: the rows of each after the other),
/// so that the rest of the engine sees the tensors of any other transformer.
///
/// A gate `g` mixes a sub-block's normed output `b` into its input `x` as
/// `s · b + √(1 - s²) · x`, with `s = sigmoid(g)` (which keeps the variance):
/// `s` goes into the norm's weights, and the rest is the residual's scale.
pub(super) fn normalize(gguf: &mut GgufFile, hp: &HParams) -> Result<()> {
    gguf.rename_tensors(|name| {
        let (blk, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
        let (_, to) = NAMES.iter().find(|(from, _)| *from == suffix)?;
        Some(format!("blk.{blk}.{to}"))
    })?;
    for l in 0..hp.n_layer {
        for (gate, scale, norm) in GATES {
            let w = |n: &str| format!("blk.{l}.{n}");
            if gguf.tensor(&w(gate)).is_none() {
                continue;
            }
            let read = |name: &str| -> Result<Vec<f32>> {
                let t = gguf.tensor(name).with_context(|| format!("missing {name}"))?;
                let mut v = vec![0f32; t.n_elements() as usize];
                gguf::dequant::dequantize(t.ty, gguf.tensor_data(t), &mut v)?;
                Ok(v)
            };
            let (g, mut b) = (read(&w(gate))?, read(&w(norm))?);
            ensure!(g.len() == b.len(), "{} and {} differ in size", w(gate), w(norm));
            let mut x = Vec::with_capacity(g.len());
            for (g, b) in g.iter().zip(&mut b) {
                // 1 - s² = (1 + s)(1 - s), with 1 - s = sigmoid(-g).
                let (s, rest) = (1.0 / (1.0 + (-*g as f64).exp()), 1.0 / (1.0 + (*g as f64).exp()));
                *b = (*b as f64 * s) as f32;
                x.push(((1.0 + s) * rest).sqrt() as f32);
            }
            gguf.replace_f32(&w(norm), &b)?;
            gguf.replace_f32(&w(gate), &x)?;
            gguf.rename_tensor(&w(gate), &w(scale))?;
        }
        let fused = format!("blk.{l}.attn_qkv.weight");
        if gguf.tensor(&fused).is_some() {
            let a = hp.attn(l);
            let kv = (a.n_head_kv * a.head_dim) as u64;
            let part = |n: &str| format!("blk.{l}.attn_{n}.weight");
            gguf.split_tensor(&fused, &[(part("q"), (hp.n_head * a.head_dim) as u64), (part("k"), kv), (part("v"), kv)])?;
        }
    }
    Ok(())
}

/// A layer's mixture of experts.
pub(super) struct Moe {
    router: Tensor,
    /// Added to the experts' weights when picking them, not when using them.
    sel_bias: Tensor,
    pub up_exps: Tensor,
    pub down_exps: Tensor,
    /// `[expert][n_embd]` weights of the norm on each expert's output.
    exp_norm: Tensor,
    up_shexp: Tensor,
    down_shexp: Tensor,
    shexp_norm: Tensor,
}

impl Moe {
    /// Takes layer `l`'s expert tensors from the uploaded `tensors`.
    pub fn take(hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>) -> Result<Moe> {
        let w = |n: &str| format!("blk.{l}.{n}");
        let m = Moe {
            router: need(tensors, &w("ffn_gate_inp.weight"))?,
            sel_bias: need(tensors, &w("exp_probs_b.bias"))?,
            up_exps: need(tensors, &w("ffn_up_exps.weight"))?,
            down_exps: need(tensors, &w("ffn_down_exps.weight"))?,
            exp_norm: need(tensors, &w("ffn_post_exp_norm.weight"))?,
            up_shexp: need(tensors, &w("ffn_up_shexp.weight"))?,
            down_shexp: need(tensors, &w("ffn_down_shexp.weight"))?,
            shexp_norm: need(tensors, &w("ffn_post_shexp_norm.weight"))?,
        };
        for t in [&m.sel_bias, &m.exp_norm, &m.shexp_norm] {
            ensure!(t.ty == GgmlType::F32 && t.chunks.len() <= 1, "layer {l}: expert norms and the selection bias must be F32");
        }
        ensure!(rows(&m.up_shexp) == hp.n_ff_shexp, "layer {l}: the shared expert is {} wide, expected {}", rows(&m.up_shexp), hp.n_ff_shexp);
        ensure!(m.up_exps.rows_per_expert as usize == hp.n_ff_exp, "layer {l}: experts are {} wide, expected {}", m.up_exps.rows_per_expert, hp.n_ff_exp);
        Ok(m)
    }

    /// Weights a token multiplies through (for splitting submissions by work).
    pub fn params(&self, hp: &HParams) -> u64 {
        [&self.router, &self.up_shexp, &self.down_shexp].iter().map(|t| t.params()).sum::<u64>()
            + (self.up_exps.params() + self.down_exps.params()) / hp.n_expert as u64 * hp.n_expert_used as u64
    }
}

impl Shard {
    /// `y = y · s + rms(x) · w` over `rows` rows of `n`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rms_resid(rec: &mut Recorder, k: &Kernels, x: &gpu::Buffer, w: &Tensor, s: &Tensor, y: &gpu::Buffer, rows: usize, n: usize, eps: f32) -> Result<()> {
        let p = RmsResidParams { n: n as u32, rows: rows as u32, eps };
        rec.dispatch(&k.rms_resid, &[x.whole(), w.whole(), s.whole(), y.whole()], p.bytes(), rows_threads(rows as u64))
    }

    /// Ergo's experts and shared expert on the normed input `act.cur`, their
    /// sum into `act.q` (`act.cur` is overwritten).
    pub(super) fn record_ergo_moe(rec: &mut Recorder, c: &Ctx, hp: &HParams, l: &Moe, n: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let e = hp.n_embd;
        let f = 4u64;
        let Some(m) = act.moe.as_ref() else { bail!("no expert scratch") };
        let kx = hp.n_expert_used;
        let pairs = (n * kx) as u32;
        let crate::arch::Gating::Sigmoid { norm, scale } = hp.gating else { bail!("Ergo's experts need sigmoid gating") };
        Self::matmul(rec, k, dummy, q8, sg, &l.router, &act.cur, &m.router, n, hp.n_expert, None, false)?;
        let rp = SigmoidRouteParams { n_tok: n as u32, n_expert: hp.n_expert as u32, k: kx as u32, norm: norm as u32, scale, floor: SIGMOID_ROUTE_FLOOR };
        rec.dispatch(&k.moe_route_sigmoid, &[m.router.whole(), l.sel_bias.whole(), m.ids.whole(), m.wts.whole()], rp.bytes(), [(n as u32).div_ceil(64), 1, 1])?;
        let sz = (n, kx, hp.n_expert);
        Self::with_experts(rec, k, q8, m, &[&l.up_exps, &l.down_exps, &l.exp_norm], sz, |rec| {
            Self::experts(rec, k, dummy, q8, sg, m, &l.up_exps, None, &act.cur, &m.gate, sz, kx as u32, false)?;
            let gn = pairs as u64 * hp.n_ff_exp as u64;
            let gp = GluParams { n: gn as u32, mode: 3, alpha: 0.0, limit: 0.0 };
            rec.dispatch(&k.glu, &[m.gate.whole(), dummy.whole()], gp.bytes(), groups_1d(gn, 256))?;
            Self::experts(rec, k, dummy, q8, sg, m, &l.down_exps, None, &m.gate, &m.down, sz, 1, false)?;
            // Each output's norm, once: with streamed experts only the pairs of this pass.
            let mut p = RmsExpertParams { n: e as u32, pairs, eps: hp.rms_eps, list: u32::MAX };
            match m.view(&l.exp_norm)? {
                Some(v) => {
                    (p.list, p.pairs) = v.pairs(0, v.n_slots);
                    rec.dispatch(&k.rms_expert, &[m.down.whole(), v.chunks[0].buf.whole(), v.ids], p.bytes(), rows_threads(p.pairs as u64))
                }
                None => rec.dispatch(&k.rms_expert, &[m.down.whole(), l.exp_norm.whole(), m.ids.whole()], p.bytes(), rows_threads(pairs as u64)),
            }
        })?;
        rec.fill(act.q.slice(0, (n * e) as u64 * f), 0)?;
        let cp = CombineParams { n_tok: n as u32, n: e as u32, k: kx as u32 };
        rec.dispatch(&k.moe_combine, &[act.q.whole(), m.down.whole(), m.wts.whole()], cp.bytes(), groups_1d((n * e) as u64, 256))?;
        // The shared expert reads the same normed input.
        Self::plain_ffn(rec, c, &l.up_shexp, &l.down_shexp, n, e)?;
        Self::rms_add(rec, k, &act.cur, &l.shexp_norm, &act.q, n, e, hp.rms_eps)
    }

    /// `act.cur = down(relu(up(act.cur))²)`.
    pub(super) fn plain_ffn(rec: &mut Recorder, c: &Ctx, up: &Tensor, down: &Tensor, n: usize, n_embd: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let ff = rows(up);
        Self::matmul(rec, k, dummy, q8, sg, up, &act.cur, &act.gate, n, ff, None, false)?;
        let gp = GluParams { n: (n * ff) as u32, mode: 3, alpha: 0.0, limit: 0.0 };
        rec.dispatch(&k.glu, &[act.gate.whole(), dummy.whole()], gp.bytes(), groups_1d((n * ff) as u64, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, down, &act.gate, &act.cur, n, n_embd, None, false)
    }
}
