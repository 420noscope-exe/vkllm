//! Llama 3.2 Vision's cross-attention layers (GGUF arch `mllama`), following
//! Meta's reference implementation.
//!
//! A cross-attention layer replaces self-attention with attention from the
//! text to the image's tokens, and gates both of its residual branches:
//!
//! ```text
//! x += tanh(attn_gate) · Wo · attention(q_norm(Wq · rms(x)), K, V)
//! x += tanh(mlp_gate) · down(silu(gate · rms(x)) · up · rms(x))
//! ```
//!
//! K and V are `k_norm(Wk · s)` and `Wv · s` of the image encoder's states
//! `s` (no RoPE, grouped heads as in the text layers), computed once per
//! image into the layer's cache. Tokens before the first image token, and
//! every token when the prompt has no image, pass through unchanged (Meta
//! zeroes both branches for text rows that see no image; transformers skips
//! the layers when there is no image).
//!
//! Several images follow transformers' `cross_attention_mask`: the tokens
//! from an `<|image|>` token up to the next one see that image; image tokens
//! in a row make a group, and the tokens after the group's last one see all
//! of its images (each image token itself sees the group's images up to
//! it). The caches hold one group at a time, its images one after another
//! from slot 0, so the images a token sees are always the first `len`
//! slots ([`Seen`]); a batch never spans two groups (see
//! `Model::cross_parts`). Up to [`cross_images`] images fit in a row.

use anyhow::{Context, Result, ensure};
use gguf::{GgmlType, GgufFile};
use gpu::{Buffer, Recorder};

use super::{Act, Ffn, Layer, RopeTables, Shard, Tensor, rows_threads, tensor_info};
use crate::arch::HParams;
use crate::kernels::*;

/// How many full-size (4-tile) images' tokens the cross-attention caches
/// hold, so how many image tokens may come in a row:
/// `$VKLLM_CROSS_IMAGES`, 2 by default (smaller images take less room).
/// Each costs its share of the caches (Llama 3.2 Vision 11b: 6404 tokens ×
/// 8 layers × 4 KiB of f16 keys and values, ~200 MiB).
pub fn cross_images() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VKLLM_CROSS_IMAGES").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(2))
}

/// Positions `from..to` attend to the first `len` image tokens in the
/// cross-attention caches (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Seen {
    pub from: usize,
    pub to: usize,
    pub len: usize,
}

/// What `record_cross` needs from its shard.
pub(super) struct Ctx<'a> {
    pub k: &'a Kernels,
    pub act: &'a Act,
    pub dummy: &'a Buffer,
    pub rope_tables: &'a [Buffer],
    pub sg: u32,
    pub split_len: usize,
    pub ml_off: u64,
}

fn take(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Option<Tensor> {
    let i = tensors.iter().position(|(n, _)| n == name)?;
    Some(tensors.swap_remove(i).1)
}

fn need(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Result<Tensor> {
    take(tensors, name).with_context(|| format!("missing {name}"))
}

/// tanh of a one-value gate tensor.
fn gate(f: &GgufFile, name: &str) -> Result<f32> {
    let t = tensor_info(f, name)?;
    let mut v = vec![0f32; t.n_elements() as usize];
    gguf::dequant::dequantize(t.ty, f.tensor_data(t), &mut v)?;
    ensure!(v.len() == 1, "{name} should hold one value");
    Ok(v[0].tanh())
}

/// Builds cross-attention layer `l` from its uploaded tensors.
pub(super) fn build(
    f: &GgufFile,
    hp: &HParams,
    l: usize,
    tensors: &mut Vec<(String, Tensor)>,
    rope: &RopeTables,
    caches: &mut impl Iterator<Item = Buffer>,
) -> Result<Layer> {
    let w = |n: &str| format!("blk.{l}.{n}");
    let gates = (gate(f, &w("cross_attn_attn_gate"))?, gate(f, &w("cross_attn_mlp_gate"))?);
    take(tensors, &w("cross_attn_attn_gate"));
    take(tensors, &w("cross_attn_mlp_gate"));
    let layer = Layer {
        attn_norm: need(tensors, &w("attn_norm.weight"))?,
        wq: need(tensors, &w("cross_attn_q_proj.weight"))?,
        wk: Some(need(tensors, &w("cross_attn_k_proj.weight"))?),
        wv: Some(need(tensors, &w("cross_attn_v_proj.weight"))?),
        wo: need(tensors, &w("cross_attn_o_proj.weight"))?,
        bq: None,
        bk: None,
        bv: None,
        bo: None,
        q_norm: Some(need(tensors, &w("cross_attn_q_norm.weight"))?),
        k_norm: Some(need(tensors, &w("cross_attn_k_norm.weight"))?),
        sinks: None,
        window: 0,
        attn: *hp.attn(l),
        rope: rope.of_layer[l],
        cache_len: rope.cache_lens[l] as u32,
        ffn_norm: need(tensors, &w("ffn_norm.weight"))?,
        ffn: Ffn::Dense { gate: need(tensors, &w("ffn_gate.weight"))?, up: need(tensors, &w("ffn_up.weight"))?, down: need(tensors, &w("ffn_down.weight"))? },
        post_attn_norm: None,
        resid: None,
        post_ffn_norm: None,
        out_scale: 1.0,
        cross: Some(gates),
        kv_src: None,
        ple: None,
        k_cache: caches.next().context("no cache for a cross-attention layer")?,
        v_cache: caches.next().context("no cache for a cross-attention layer")?,
    };
    for t in [&layer.attn_norm, &layer.ffn_norm, layer.q_norm.as_ref().unwrap(), layer.k_norm.as_ref().unwrap()] {
        ensure!(t.ty == GgmlType::F32, "layer {l}: norm weights must be F32");
    }
    ensure!(layer.q_norm.as_ref().unwrap().k as usize == layer.attn.head_dim, "layer {l}: cross-attention norms must span one head");
    if let Some((name, _)) = tensors.iter().find(|(n, _)| n.starts_with(&w(""))) {
        runlog::note!("note: tensor {name} is not used");
    }
    Ok(layer)
}

impl Shard {
    /// Puts the keys and values of `n_img` image states (`n_embd` floats
    /// each, from the image encoder) into this device's cross-attention
    /// caches from slot `at` on, `n_batch` states at a time.
    pub(super) fn load_cross(&mut self, hp: &HParams, states: &[f32], n_img: usize, at: usize, n_batch: usize) -> Result<()> {
        let Some(cap) = self.layers.iter().find(|l| l.cross.is_some()).map(|l| l.cache_len as usize) else {
            return Ok(());
        };
        ensure!(states.len() == n_img * hp.n_embd, "{} image states for {n_img} tokens", states.len() / hp.n_embd);
        ensure!(
            at + n_img <= cap,
            "the images in a row ({} tokens) don't fit the cross-attention caches ({cap}); $VKLLM_CROSS_IMAGES sets how many images fit",
            at + n_img
        );
        let sg = self.sg();
        let e = hp.n_embd;
        let f = 4u64;
        for c0 in (0..n_img).step_by(n_batch) {
            let n = n_batch.min(n_img - c0);
            {
                let input = self.io_in.mapped_mut().context("input buffer is not mapped")?;
                for (d, v) in input[..n * e * 4].chunks_exact_mut(4).zip(&states[c0 * e..(c0 + n) * e]) {
                    d.copy_from_slice(&v.to_le_bytes());
                }
            }
            self.io_in.flush(0, (n * e) as u64 * f)?;
            let Shard { rec, layers, act, io_in, dummy, rope_tables, kernels: k, .. } = self;
            let q8 = act.q8.as_ref();
            rec.begin()?;
            rec.copy(io_in.slice(0, (n * e) as u64 * f), act.cur.slice(0, (n * e) as u64 * f))?;
            for layer in layers.iter().filter(|l| l.cross.is_some()) {
                let (hd, n_kv) = (layer.attn.head_dim, layer.attn.n_head_kv);
                let kd = n_kv * hd;
                let wv = layer.wv.as_ref().context("cross-attention layer without values")?;
                let wk = layer.wk.as_ref().context("cross-attention layer without keys")?;
                Self::matmul(rec, k, dummy, q8, sg, wk, &act.cur, &act.k, n, kd, None, false)?;
                Self::matmul(rec, k, dummy, q8, sg, wv, &act.cur, &act.v, n, kd, None, false)?;
                // Key norms and the cache write (no queries, no rotation).
                let kn = layer.k_norm.as_ref().context("cross-attention layer without key norms")?.whole();
                let qp = QkRopeParams {
                    n_tok: n as u32,
                    n_head: 0,
                    n_kv: n_kv as u32,
                    head_dim: hd as u32,
                    n_rot: 0,
                    pos0: (at + c0) as u32,
                    mode: 0,
                    mscale: 1.0,
                    ctx: layer.cache_len,
                    norm: 1,
                    eps: hp.rms_eps,
                    vnorm: 0,
                };
                rec.dispatch(
                    &k.qk_rope_store,
                    &[act.q.whole(), act.k.whole(), act.v.whole(), layer.k_cache.whole(), layer.v_cache.whole(), rope_tables[layer.rope].whole(), kn, kn],
                    qp.bytes(),
                    rows_threads((n * n_kv) as u64),
                )?;
                rec.split()?;
            }
            rec.submit_and_wait()?;
        }
        Ok(())
    }

    /// Records cross-attention layer `layer` for `n` tokens at positions
    /// from `pos0`, which see the image tokens `seen` gives them (sorted by
    /// position, from the first image token on); the tokens before the first
    /// pass through unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_cross(
        rec: &mut Recorder,
        c: &Ctx,
        hp: &HParams,
        layer: &Layer,
        (g_attn, g_mlp): (f32, f32),
        n: usize,
        pos0: usize,
        seen: &[Seen],
        n_ctx: usize,
    ) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let f = 4u64;
        let e = hp.n_embd;
        let (hd, n_kv) = (layer.attn.head_dim, layer.attn.n_head_kv);
        let qd = hp.n_head * hd;
        let n_rep = (hp.n_head / n_kv) as u32;
        let rep = attn_rep(hd);
        let rep_groups = n_rep.div_ceil(rep);
        let scale = 1.0 / (hd as f32).sqrt();
        // This batch's rows of each run, and how many image tokens they see.
        let runs: Vec<(usize, usize, usize)> = seen
            .iter()
            .map(|s| (s.from.max(pos0).min(pos0 + n) - pos0, s.to.max(pos0).min(pos0 + n) - pos0, s.len))
            .filter(|&(a, b, _)| a < b)
            .collect();
        ensure!(!runs.is_empty() && runs.iter().all(|r| r.2 > 0), "no image in the cross-attention caches for these tokens");
        ensure!(runs.windows(2).all(|w| w[0].1 == w[1].0) && runs.last().unwrap().1 == n, "the image runs don't cover the batch");
        let t0 = runs[0].0;

        Self::rms(rec, k, &act.x, 0, &layer.attn_norm, &act.cur, n, e, hp.rms_eps)?;
        Self::matmul(rec, k, dummy, q8, sg, &layer.wq, &act.cur, &act.q, n, qd, None, false)?;
        // Query norms in place (no keys, no rotation).
        let qn = layer.q_norm.as_ref().context("cross-attention layer without query norms")?.whole();
        let qp = QkRopeParams {
            n_tok: n as u32,
            n_head: hp.n_head as u32,
            n_kv: 0,
            head_dim: hd as u32,
            n_rot: 0,
            pos0: 0,
            mode: 0,
            mscale: 1.0,
            ctx: layer.cache_len,
            norm: 1,
            eps: hp.rms_eps,
            vnorm: 0,
        };
        rec.dispatch(
            &k.qk_rope_store,
            &[act.q.whole(), act.k.whole(), act.v.whole(), layer.k_cache.whole(), layer.v_cache.whole(), c.rope_tables[layer.rope].whole(), qn, qn],
            qp.bytes(),
            rows_threads((n * hp.n_head) as u64),
        )?;

        let att_all = act.att.slice(0, (n * qd) as u64 * f);
        let flash = if n > 1 { k.flash_prefill_for(hd) } else { None };
        let decode = match (&k.flash_decode, &k.flash_decode_rep4) {
            (Some((kern, merge)), _) if n == 1 && hd % 8 == 0 && rep == ATTN_REP => Some((kern, merge)),
            (Some((_, merge)), Some(kern)) if n == 1 && hd % 8 == 0 => Some((kern, merge)),
            _ => None,
        };
        for &(a, b, n_img) in &runs {
            let m = b - a;
            let q_rows = act.q.slice((a * qd) as u64 * f, (m * qd) as u64 * f);
            let att_rows = act.att.slice((a * qd) as u64 * f, (m * qd) as u64 * f);
            // Every query of the run sees the first `n_img` image tokens.
            if let Some(kern) = flash {
                let p = FlashPrefillParams {
                    n_tok: m as u32,
                    n_head: hp.n_head as u32,
                    n_kv: n_kv as u32,
                    pos0: 0,
                    ctx: layer.cache_len,
                    window: 0,
                    has_sink: 0,
                    scale,
                    ring: 0,
                    kv_len: n_img as u32,
                };
                rec.dispatch(
                    kern,
                    &[q_rows, layer.k_cache.whole(), layer.v_cache.whole(), att_rows, dummy.whole()],
                    p.bytes(),
                    [(m as u32).div_ceil(64), hp.n_head as u32, 1],
                )?;
            } else if let Some((kern, merge)) = decode {
                // Enough splits for ~64 workgroups, of at least 64 positions, within `part`.
                let wgs = n_kv * rep_groups as usize;
                let max_splits = n_ctx.div_ceil(c.split_len);
                let len = n_img.div_ceil(64usize.div_ceil(wgs)).max(64).div_ceil(64) * 64;
                let len = len.max(n_img.div_ceil(max_splits));
                let splits = n_img.div_ceil(len);
                let p = FlashDecodeParams {
                    n_head: hp.n_head as u32,
                    n_kv: n_kv as u32,
                    head_dim: hd as u32,
                    ctx: layer.cache_len,
                    rep_groups,
                    p_start: 0,
                    p_end: n_img as u32,
                    split_len: len as u32,
                    splits: splits as u32,
                    has_sink: 0,
                    scale,
                };
                let part = act.part.slice(0, (splits * qd) as u64 * f);
                let ml = act.part.slice(c.ml_off, (splits * hp.n_head * 2) as u64 * f);
                let out = if splits == 1 { att_rows } else { part };
                rec.dispatch(
                    kern,
                    &[q_rows, layer.k_cache.whole(), layer.v_cache.whole(), out, ml, dummy.whole()],
                    p.bytes(),
                    [splits as u32, n_kv as u32 * rep_groups, 1],
                )?;
                if splits > 1 {
                    let mp = FlashDecodeMergeParams { n_head: hp.n_head as u32, head_dim: hd as u32, splits: splits as u32, has_sink: 0 };
                    rec.dispatch(merge, &[part, ml, dummy.whole(), att_rows], mp.bytes(), [hp.n_head as u32, 1, 1])?;
                }
            } else {
                // One query at a time, as the last of `n_img` positions (the
                // scores buffer holds a row of every head for that many).
                let (scores_k, values_k) = if rep == ATTN_REP { (&k.attn_scores, &k.attn_values) } else { (&k.attn_scores_rep4, &k.attn_values_rep4) };
                for t in a..b {
                    let q = act.q.slice((t * qd) as u64 * f, qd as u64 * f);
                    let att = act.att.slice((t * qd) as u64 * f, qd as u64 * f);
                    let mut ap = AttnParams {
                        n_tok: 1,
                        n_head: hp.n_head as u32,
                        n_kv: n_kv as u32,
                        head_dim: hd as u32,
                        pos0: (n_img - 1) as u32,
                        kv_len: n_img as u32,
                        ctx: layer.cache_len,
                        rep_groups,
                        extra: scale.to_bits(),
                        window: 0,
                        bidir: 0,
                    };
                    rec.dispatch(scores_k, &[q, layer.k_cache.whole(), act.scores.whole()], ap.bytes(), [n_img.div_ceil(64) as u32, n_kv as u32 * rep_groups, 1])?;
                    let sp = SoftmaxParams { n_head: hp.n_head as u32, pos0: (n_img - 1) as u32, kv_len: n_img as u32, window: 0, has_sink: 0, bidir: 0 };
                    rec.dispatch(&k.softmax, &[act.scores.whole(), dummy.whole()], sp.bytes(), [hp.n_head as u32, 1, 1])?;
                    ap.extra = n_img as u32;
                    rec.dispatch(values_k, &[act.scores.whole(), layer.v_cache.whole(), att], ap.bytes(), [1, n_kv as u32 * rep_groups, 1])?;
                }
            }
        }

        // x += tanh(attn_gate) · Wo · attention, rows from t0 on.
        if t0 > 0 {
            rec.fill(act.att.slice(0, (t0 * qd) as u64 * f), 0)?;
        }
        let sp = ScaleParams { n: (n * qd) as u32, s: g_attn, cap: 0.0 };
        rec.dispatch(&k.scale, &[att_all], sp.bytes(), groups_1d((n * qd) as u64, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, &layer.wo, &act.att, &act.x, n, e, None, true)?;

        // x += tanh(mlp_gate) · MLP(rms(x)), rows from t0 on.
        let Ffn::Dense { gate, up, down } = &layer.ffn else { unreachable!("cross-attention layers have dense MLPs") };
        Self::rms(rec, k, &act.x, 0, &layer.ffn_norm, &act.cur, n, e, hp.rms_eps)?;
        Self::matmul(rec, k, dummy, q8, sg, gate, &act.cur, &act.gate, n, hp.n_ff, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, up, &act.cur, &act.up, n, hp.n_ff, None, false)?;
        let gn = (n * hp.n_ff) as u64;
        let gp = GluParams { n: gn as u32, mode: 0, alpha: 0.0, limit: 0.0 };
        rec.dispatch(&k.glu, &[act.gate.whole(), act.up.whole()], gp.bytes(), groups_1d(gn, 256))?;
        if t0 > 0 {
            rec.fill(act.gate.slice(0, (t0 * hp.n_ff) as u64 * f), 0)?;
        }
        let sp = ScaleParams { n: gn as u32, s: g_mlp, cap: 0.0 };
        rec.dispatch(&k.scale, &[act.gate.slice(0, gn * f)], sp.bytes(), groups_1d(gn, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, down, &act.gate, &act.x, n, e, None, true)
    }
}
