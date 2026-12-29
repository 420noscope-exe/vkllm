//! Speculative decoding with DSpark draft models (GGUF arch `dflash` with a
//! Markov head): Inkling 2's (shipped by Ollama as the `inkling-2-mini`
//! manifest's `image.draft` layer) and Amazon Ergo's (`Ergo-dspark-*.gguf`),
//! following llama.cpp's `src/models/dflash.cpp`, `src/models/dspark.cpp`
//! and the `draft-dspark` driver of `common/speculative.cpp`.
//!
//! **Features.** The draft reads some of the main model's hidden states per
//! token (`dflash.target_layers`, the layers whose input it takes, counting
//! layer runs as llama.cpp numbers them, see `inkling::visit_index`). Every
//! batch the main model runs (prompts, image tokens, verified drafts, plain
//! decoding) is *injected*: the features become keys (RMS-normed per head,
//! then rotated at the token's position) and values in the draft's own KV
//! cache. How differs:
//!
//! * Inkling 2 reads four states: the current stream going into runs 5, 23
//!   and 41 (one in the prelude, one in each later pass over the loop core)
//!   and, for the number of runs (48), the final-normed output. Each draft
//!   layer takes their learned weighted sum, RMS-normed, through key and
//!   value projections of its own; the same mix with the Markov head's
//!   weights (`f_rnn`) is kept for the last [`FRNN_RING`] positions. It is
//!   recorded with the main model's last commands, so the layers whose
//!   inputs it reads must be on the last device (with Inkling 2's loop, the
//!   whole model).
//! * Ergo's reads five (the input of layers 2, 17, 32, 47 and 62), side by
//!   side through one projection (`fc`) and an RMS norm, then each draft
//!   layer's ordinary key and value projections. The main model is spread
//!   over every device (and its experts over the disk), so each device
//!   copies the states of its layers to host memory ([`Tap`]), and they are
//!   injected after the batch ([`Model::inject_taps`]).
//!
//! **A block** drafts several tokens at once: its first row is the sampled
//! but not yet cached token (the main model's embedding; Inkling 2's is
//! RMS-normed with the draft's `token_embd_norm`), the others mask rows
//! (Inkling 2: learned per place; Ergo: the embedding of the vocabulary's
//! mask token), at the positions they will take. The layers attend over the
//! cache and the whole block without a causal mask (in Inkling 2's, every
//! row with the first row's window); the final-normed rows go through the
//! main model's output head (no softcap). Inkling 2's drafts are read from the mask rows
//! (`block_size - 1`, 7 at most), Ergo's from the first row on
//! (`sample_from_anchor`: `block_size`, 8 at most).
//!
//! **The Markov head** then picks the drafts one by one, adding a bias
//! computed from the token before to the row's logits (argmax):
//!
//! * Ergo: `markov_w2 · markov_w1[previous token]`, a 256-wide factoring of
//!   a table of token pairs. Its confidence head, `sigmoid(conf_proj ·
//!   [hidden row | markov_w1 row] + b)`, estimates how likely each draft is
//!   to be accepted if those before it are ([`Model::draft_confidence`]).
//! * Inkling 2: from a 256-wide state (zeros at first), the previous
//!   token's `markov_w1` row (the block's first token, then each draft),
//!   the row's hidden state and the `f_rnn` of the token before the block, a
//!   joint projection gives a gate, a candidate and the head's output:
//!   state = cand + gate · (state − cand), and `markov_w2 · tanh(output) +
//!   bias`, added to the row's logits and softcapped at 30.
//!
//! A whole block runs on the GPU in one submission. The main model then
//! verifies the block's first token plus the drafts in one batch, as with
//! the other draft models (see `generate`). Keys and values that rejected
//! drafts left in the draft's cache sit at positions the next block
//! overwrites before it reads them.

use super::draft::load_tensors;
use super::*;

/// Positions whose Markov context state (`f_rnn`) is kept (a ring): the
/// block reads the one before its first token.
const FRNN_RING: usize = 16;
/// Most rows in a block (`dflash.block_size` may not exceed it).
const MAX_BLOCK: usize = 8;
/// Most rows verified at once: a token and a block's drafts.
pub(super) const MAX_ROWS: usize = MAX_BLOCK + 1;
/// Where the confidence head's values start in the drafts' result buffer.
const CONF_OFFSET: u64 = MAX_BLOCK as u64 * 8;
/// Rows of features fused at a time when they come from host memory (Ergo).
const FUSE_ROWS: usize = 128;

/// The draft's shape, from its GGUF's `dflash.*` keys and tensors.
struct Shape {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rope_base: f32,
    eps: f32,
    /// Positions a sliding-window layer's queries see, their own included.
    window: usize,
    swa: Vec<bool>,
    softcap: f32,
    block_size: usize,
    /// The main model's layer runs whose input it reads; the number of runs
    /// stands for the final-normed output.
    targets: Vec<usize>,
    /// Inkling 2's kind: features mixed per layer, a recurrent Markov head.
    /// Otherwise one projection fuses them and the head has no state.
    recurrent: bool,
    /// Drafts are read from the block's first row on, not from its second.
    anchor: bool,
    /// Width of the Markov head's state.
    rank: usize,
    /// Rows of `markov_w2`: the vocabulary it biases.
    n_vocab: usize,
}

fn shape(g: &GgufFile) -> Result<Shape> {
    let arch = g.get_str("general.architecture").unwrap_or_default();
    ensure!(arch == "dflash", "draft model architecture is {arch}, expected dflash");
    let key = |k: &str| format!("dflash.{k}");
    let u = |k: &str| g.get_u64(&key(k)).with_context(|| format!("draft model is missing {}", key(k))).map(|v| v as usize);
    let flag = |k: &str| g.get_bool(&key(k)).unwrap_or(false);
    let has = |n: &str| g.tensor(n).is_some();
    ensure!(has("markov_w1.weight"), "only DFlash drafts with a Markov head (DSpark) are supported");
    ensure!(!has("d2t"), "DSpark drafts with a vocabulary of their own are not supported");
    let recurrent = has("joint_proj.weight");
    let anchor = g.get_bool(&key("sample_from_anchor")).unwrap_or(!recurrent);
    if recurrent {
        ensure!(has("mask_embd.weight") && flag("has_markov_context") && !anchor, "unsupported DSpark draft: a recurrent Markov head needs mask_embd, has_markov_context and no sample_from_anchor");
        ensure!(!has("conf_proj.weight") && !has("fc.weight"), "unsupported DSpark draft (confidence head or shared projection with a recurrent Markov head)");
    } else {
        ensure!(has("fc.weight") && has("enc.output_norm.weight"), "unsupported DSpark draft: no projection of the main model's states (fc)");
        for n in ["mask_embd.weight", "fc_norm.weight", "token_embd.weight", "token_embd_norm.weight", "output.weight", "rope_freqs.weight", "blk.0.attn_gate.weight", "blk.0.post_attention_norm.weight"] {
            ensure!(!has(n), "unsupported DSpark draft (it has {n})");
        }
        for k in ["embedding_scale", "attention.scale", "attention.value_scale", "attention.kv_lora_rank", "hyper_connection.count", "rope.dimension_sections", "target_feature_tap"] {
            let k = key(k);
            ensure!(g.metadata.iter().all(|(n, _)| *n != k), "unsupported DSpark draft (it sets {k})");
        }
        ensure!(g.get_str(&key("hidden_activation")).is_none_or(|a| a == "silu"), "unsupported DSpark draft (its activation isn't SiLU)");
    }
    let n_layer = u("block_count")?;
    let n_embd = u("embedding_length")?;
    let n_head = u("attention.head_count")?;
    let head_dim = u("attention.key_length")?;
    ensure!(g.get_u64(&key("attention.value_length")).is_none_or(|v| v as usize == head_dim), "draft keys and values differ in width");
    let swa = match g.get_array(&key("attention.sliding_window_pattern")) {
        Some(gguf::Array::Bool(v)) => v.clone(),
        _ => vec![false; n_layer],
    };
    ensure!(swa.len() == n_layer, "bad draft sliding_window_pattern");
    let targets: Vec<usize> = match g.get_array(&key("target_layers")) {
        Some(a) => a.as_i64_vec().filter(|v| v.iter().all(|&x| x >= 0)).context("bad dflash.target_layers")?.into_iter().map(|v| v as usize).collect(),
        None => bail!("draft model is missing dflash.target_layers"),
    };
    ensure!(!targets.is_empty(), "draft model reads no layers");
    let w1 = g.tensor("markov_w1.weight").unwrap();
    let w2 = g.tensor("markov_w2.weight").context("draft model is missing markov_w2.weight")?;
    Ok(Shape {
        n_layer,
        n_embd,
        n_ff: u("feed_forward_length")?,
        n_head,
        n_kv: u("attention.head_count_kv")?,
        head_dim,
        n_rot: u("rope.dimension_count").unwrap_or(head_dim),
        rope_base: g.get_f32(&key("rope.freq_base")).unwrap_or(10000.0),
        eps: g.get_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6),
        window: g.get_u64(&key("attention.sliding_window")).unwrap_or(0) as usize,
        swa,
        softcap: g.get_f32(&key("final_logit_softcapping")).unwrap_or(0.0),
        block_size: u("block_size")?,
        targets,
        recurrent,
        anchor,
        rank: w1.dims[0] as usize,
        n_vocab: w2.dims[1] as usize,
    })
}

/// Positions each draft layer's KV cache holds: the sliding-window layers a
/// ring of the window plus one batch and one block (so the rewinds the main
/// model allows find their keys), the full layer the whole context.
fn cache_lens(s: &Shape, n_ctx: usize, n_batch: usize) -> Vec<usize> {
    s.swa.iter().map(|&w| if w && s.window > 0 { n_ctx.min(s.window + n_batch + MAX_BLOCK) } else { n_ctx }).collect()
}

/// Rows of features turned into keys and values at a time.
fn inject_rows(s: &Shape, n_batch: usize) -> usize {
    if s.recurrent { n_batch } else { n_batch.min(FUSE_ROWS) }
}

/// Bytes of the draft's buffers besides its weights, for a context of
/// `n_ctx` and batches of `n_batch`: KV caches, the features of a batch and
/// their projections, a block's scratch and logits.
fn buffer_bytes_of(s: &Shape, n_ctx: usize, n_batch: usize) -> u64 {
    let f = 4u64;
    let (e, kd, qd, ff, v) = (s.n_embd as u64, (s.n_kv * s.head_dim) as u64, (s.n_head * s.head_dim) as u64, s.n_ff as u64, s.n_vocab as u64);
    let (nb, b) = (inject_rows(s, n_batch) as u64, MAX_BLOCK as u64);
    let kv: u64 = cache_lens(s, n_ctx, n_batch).iter().map(|&c| 2 * c as u64 * kd * 2).sum();
    let inject = s.targets.len() as u64 * nb * e * f + 2 * nb * e * f + 2 * nb * kd * f + FRNN_RING as u64 * e * f;
    let splits = max_splits(n_ctx) as u64;
    let vlogits = MAX_ROWS as u64 * draft::logits_stride(s.n_vocab) as u64 * f;
    let block = b * (4 * e + 2 * qd + 2 * kd + 2 * ff) * f + splits * qd * f * 2 + b * v * f + vlogits + v * f + (3 * s.rank as u64 + 2 * e) * f;
    // (`markov_w1` is stored as BF16, whatever the file has.)
    let w1 = if s.recurrent { 0 } else { v * s.rank as u64 * 2 };
    kv + inject + block + w1 + 2 * topk_scratch_bytes(v as u32, TOP_K_MAX as u32) + (8 << 20)
}

/// Bytes to keep free on the last device for the draft at `path` besides
/// its weights (see `draft::reserve_bytes`); `None` if it isn't one.
pub(super) fn buffer_bytes(g: &GgufFile, n_ctx: usize, n_batch: usize) -> Option<u64> {
    shape(g).ok().map(|s| buffer_bytes_of(&s, n_ctx, n_batch))
}

/// Positions per split of a block row's attention (flash decoding).
fn split_len(n_ctx: usize) -> usize {
    256usize.max(n_ctx.div_ceil(64))
}

/// Most splits of a block row's attention.
fn max_splits(n_ctx: usize) -> usize {
    n_ctx.div_ceil(split_len(n_ctx))
}

/// Inkling 2: a layer's weights for the features, their norm, and its own
/// projections of the mix to context keys and values.
struct CtxMix {
    mix: Tensor,
    norm: Tensor,
    wk: Tensor,
    wv: Tensor,
    k_norm: Tensor,
}

struct SparkLayer {
    ctx: Option<CtxMix>,
    attn_norm: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    wo: Tensor,
    ffn_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    /// Positions a block row sees up to the block's first one (0: all).
    window: usize,
    cache_len: usize,
    k_cache: Buffer,
    v_cache: Buffer,
}

/// Ergo: the projection of a token's features, side by side, to one state,
/// and its norm.
struct Fuse {
    fc: Tensor,
    norm: Tensor,
    /// The features as the host writes them, `[token][feature][n_embd]`.
    staging: Buffer,
    /// The projection before its norm.
    raw: Buffer,
}

/// Inkling 2's recurrent Markov head.
struct Rnn {
    ctx_mix: Tensor,
    ctx_norm: Tensor,
    joint: Tensor,
    joint_b: Tensor,
    w2_b: Tensor,
    /// `f_rnn` of recent positions, slot `pos % FRNN_RING`.
    frnn: Buffer,
    /// The joint projection.
    jout: Buffer,
}

/// The confidence head: one row of weights, and its bias.
struct Confidence {
    proj: Tensor,
    bias: f32,
    /// Each draft's value before the bias and the sigmoid.
    raw: Buffer,
}

/// Where a device copies the input of one of its layers for a draft model
/// on another device.
pub(super) struct Tap {
    /// The layer, counted from the device's first.
    pub layer: usize,
    /// The feature it is.
    pub feature: usize,
    /// The batch's rows.
    pub buf: Buffer,
}

/// The DSpark draft, on the main model's last device.
pub(super) struct Spark {
    layers: Vec<SparkLayer>,
    /// The main model's layer runs whose input feature `j` is (`runs`:
    /// the final-normed output).
    targets: Vec<usize>,
    runs: usize,
    fuse: Option<Fuse>,
    rnn: Option<Rnn>,
    conf: Option<Confidence>,
    /// Drafts are read from the block's first row on, not from its second.
    anchor: bool,
    /// `[n_vocab][rank]` BF16, read a row at a time by token.
    w1: Tensor,
    w2: Tensor,
    out_norm: Tensor,
    /// Norm of the block's first row.
    tok_norm: Option<Tensor>,
    /// Rotary frequencies (NeoX pairs).
    rope: Buffer,
    k: SparkKernels,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rank: usize,
    eps: f32,
    softcap: f32,
    block_size: usize,
    /// Most splits of a block row's attention.
    max_splits: usize,
    /// A batch's features (`[feature][token][n_embd]`; with `fuse`, some of
    /// its rows as `[token][feature][n_embd]`), their mix and its keys and values.
    feat: Buffer,
    mix: Buffer,
    kin: Buffer,
    vin: Buffer,
    /// Block input rows written by the host: the first token's embedding, then the mask rows.
    xin: Buffer,
    x: Buffer,
    cur: Buffer,
    q: Buffer,
    kb: Buffer,
    vb: Buffer,
    att: Buffer,
    part: Buffer,
    ml_off: u64,
    gate: Buffer,
    up: Buffer,
    /// The block's final-normed rows and their logits.
    hidden: Buffer,
    base: Buffer,
    /// One row's biased logits.
    col: Buffer,
    /// `[state | markov_w1 row | hidden row | f_rnn]`, the recurrent head's
    /// input, or `[hidden row | markov_w1 row]`, the confidence head's.
    jin: Buffer,
    /// What `markov_w2` projects to the bias.
    markov: Buffer,
    /// The block's first token, for its `markov_w1` row (host-written).
    tok: Buffer,
    top_a: Buffer,
    top_b: Buffer,
    /// Each draft's (logit bits, token), then their confidence head values.
    top_out: Buffer,
    /// Rows the last block had.
    last_rows: usize,
    /// How likely each of its drafts is to be accepted if those before it
    /// are, by the confidence head (empty without one).
    confidence: Vec<f32>,
    /// Logits of the rows being verified, and per row the `TOP_K_MAX` best pairs.
    pub(super) vlogits: Buffer,
    pub(super) vtop_out: Buffer,
}

impl Spark {
    /// The batch features buffer and the layer runs it takes (for `record_inkling`).
    pub(super) fn taps(&self) -> (&Buffer, &[usize]) {
        (&self.feat, &self.targets)
    }

    /// How `qk_rope_store` caches values: Ergo's draft model was trained with
    /// 16-bit "brain" floats and has values above 100,000 in its last layers,
    /// beyond what the f16 cache holds, so they are stored scaled down.
    fn v_mode(&self) -> u32 {
        if self.fuse.is_some() { 2 } else { 0 }
    }

    /// Most tokens a block drafts.
    pub(super) fn max_draft(&self) -> usize {
        self.block_size - self.first_draft()
    }

    /// The first block row a draft is read from.
    fn first_draft(&self) -> usize {
        usize::from(!self.anchor)
    }

    /// Records the keys (`wk`, normed by `k_norm`) and values (`wv`) of `n`
    /// context rows in `mix` into layer `l`'s cache at `pos0..`.
    #[allow(clippy::too_many_arguments)]
    fn record_context(&self, rec: &mut Recorder, kr: &Kernels, dummy: &Buffer, sg: u32, l: &SparkLayer, (wk, wv, k_norm): (&Tensor, &Tensor, &Tensor), n: usize, pos0: usize) -> Result<()> {
        let kd = self.n_kv * self.head_dim;
        Shard::matmul(rec, kr, dummy, None, sg, wk, &self.mix, &self.kin, n, kd, None, false)?;
        Shard::matmul(rec, kr, dummy, None, sg, wv, &self.mix, &self.vin, n, kd, None, false)?;
        // Keys: per-head norm and rotation; both into the cache.
        let qp = QkRopeParams {
            n_tok: n as u32,
            n_head: 0,
            n_kv: self.n_kv as u32,
            head_dim: self.head_dim as u32,
            n_rot: self.n_rot as u32,
            pos0: pos0 as u32,
            mode: 1,
            mscale: 1.0,
            ctx: l.cache_len as u32,
            norm: 1,
            eps: self.eps,
            vnorm: self.v_mode(),
        };
        rec.dispatch(
            &kr.qk_rope_store,
            &[dummy.whole(), self.kin.whole(), self.vin.whole(), l.k_cache.whole(), l.v_cache.whole(), self.rope.whole(), k_norm.whole(), k_norm.whole()],
            qp.bytes(),
            rows_threads((n * self.n_kv) as u64),
        )
    }

    /// Records the injection of `n` tokens at `pos0..` whose features are in
    /// the staging buffer (Ergo's kind of draft).
    fn record_fused(&self, rec: &mut Recorder, kr: &Kernels, dummy: &Buffer, sg: u32, n: usize, pos0: usize) -> Result<()> {
        let fuse = self.fuse.as_ref().context("this draft model takes its features as they are computed")?;
        let e = self.n_embd;
        let bytes = (n * self.targets.len() * e) as u64 * 4;
        rec.copy(fuse.staging.slice(0, bytes), self.feat.slice(0, bytes))?;
        Shard::matmul(rec, kr, dummy, None, sg, &fuse.fc, &self.feat, &fuse.raw, n, e, None, false)?;
        Shard::rms(rec, kr, &fuse.raw, 0, &fuse.norm, &self.mix, n, e, self.eps)?;
        for l in &self.layers {
            self.record_context(rec, kr, dummy, sg, l, (&l.wk, &l.wv, &l.k_norm), n, pos0)?;
        }
        Ok(())
    }

    /// Records the injection of a batch of `n` tokens at `pos0..` the main
    /// model just ran (its taps in `feat`, its final-normed rows in `cur`):
    /// every draft layer's context keys and values, and the last rows'
    /// `f_rnn`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_inject(&self, rec: &mut Recorder, kr: &Kernels, dummy: &Buffer, sg: u32, cur: &Buffer, n: usize, pos0: usize) -> Result<()> {
        let rnn = self.rnn.as_ref().context("this draft model takes its features from host memory")?;
        let e = self.n_embd;
        let row = (n * e) as u64 * 4;
        for (j, _) in self.targets.iter().enumerate().filter(|&(_, &t)| t == self.runs) {
            rec.copy(cur.slice(0, row), self.feat.slice(j as u64 * row, row))?;
        }
        let ns = self.targets.len();
        for l in &self.layers {
            let c = l.ctx.as_ref().context("a draft layer has no feature mix")?;
            let mp = SparkMixParams { n: e as u32, ns: ns as u32, slot: (n * e) as u32, t0: 0, rows: n as u32, ring: 0, pos0: 0, eps: self.eps };
            rec.dispatch(&self.k.mix, &[self.feat.whole(), c.mix.whole(), c.norm.whole(), self.mix.whole()], mp.bytes(), rows_threads(n as u64))?;
            self.record_context(rec, kr, dummy, sg, l, (&c.wk, &c.wv, &c.k_norm), n, pos0)?;
        }
        let m = n.min(FRNN_RING);
        let mp = SparkMixParams {
            n: e as u32,
            ns: ns as u32,
            slot: (n * e) as u32,
            t0: (n - m) as u32,
            rows: m as u32,
            ring: FRNN_RING as u32,
            pos0: pos0 as u32,
            eps: self.eps,
        };
        rec.dispatch(&self.k.mix, &[self.feat.whole(), rnn.ctx_mix.whole(), rnn.ctx_norm.whole(), rnn.frnn.whole()], mp.bytes(), rows_threads(m as u64))
    }

    /// Records a block of `nb` rows at `pos0..` (its input in `xin`, the
    /// first token in `tok`): the layers, the main model's output head
    /// (`out`) and the Markov head's drafts into `top_out`, one for each row
    /// from [`Self::first_draft`] on.
    #[allow(clippy::too_many_arguments)]
    fn record_block(&self, rec: &mut Recorder, kr: &Kernels, dummy: &Buffer, sg: u32, out: &Tensor, n_vocab: usize, nb: usize, pos0: usize) -> Result<()> {
        let f = 4u64;
        let (e, ff, hd, kd) = (self.n_embd, self.n_ff, self.head_dim, self.n_kv * self.head_dim);
        let qd = self.n_head * hd;
        let re = e as u64 * f;
        // Input: the first token's (normed) embedding, then the mask rows.
        let copy0 = if let Some(norm) = &self.tok_norm {
            Shard::rms(rec, kr, &self.xin, 0, norm, &self.x, 1, e, self.eps)?;
            1
        } else {
            0
        };
        if nb > copy0 {
            let (off, len) = (copy0 as u64 * re, (nb - copy0) as u64 * re);
            rec.copy(self.xin.slice(off, len), self.x.slice(off, len))?;
        }
        let n_rep = (self.n_head / self.n_kv) as u32;
        let rep = attn_rep(hd);
        let rep_groups = n_rep.div_ceil(rep);
        let (kern, merge) = match (&kr.flash_decode, &kr.flash_decode_rep4) {
            (Some((kern, merge)), _) if rep == ATTN_REP => (kern, merge),
            (Some((_, merge)), Some(kern)) => (kern, merge),
            _ => bail!("the draft model needs the flash decode kernels"),
        };
        for l in &self.layers {
            Shard::rms(rec, kr, &self.x, 0, &l.attn_norm, &self.cur, nb, e, self.eps)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.wq, &self.cur, &self.q, nb, qd, None, false)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.wk, &self.cur, &self.kb, nb, kd, None, false)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.wv, &self.cur, &self.vb, nb, kd, None, false)?;
            let qp = QkRopeParams {
                n_tok: nb as u32,
                n_head: self.n_head as u32,
                n_kv: self.n_kv as u32,
                head_dim: hd as u32,
                n_rot: self.n_rot as u32,
                pos0: pos0 as u32,
                mode: 1,
                mscale: 1.0,
                ctx: l.cache_len as u32,
                norm: 1,
                eps: self.eps,
                vnorm: self.v_mode(),
            };
            rec.dispatch(
                &kr.qk_rope_store,
                &[self.q.whole(), self.kb.whole(), self.vb.whole(), l.k_cache.whole(), l.v_cache.whole(), self.rope.whole(), l.q_norm.whole(), l.k_norm.whole()],
                qp.bytes(),
                rows_threads((nb * (self.n_head + self.n_kv)) as u64),
            )?;
            // Every row sees the whole block, and before it what its window
            // does (Inkling 2: the first row's).
            let p_end = pos0 + nb;
            let rq = qd as u64 * f;
            for r in 0..nb {
                let at = if self.rnn.is_some() { pos0 } else { pos0 + r };
                let p_start = if l.window > 0 { (at + 1).saturating_sub(l.window) } else { 0 };
                let vis = p_end - p_start;
                let wgs = self.n_kv * rep_groups as usize;
                let len = vis.div_ceil(64usize.div_ceil(wgs)).max(64).div_ceil(64) * 64;
                let len = len.max(vis.div_ceil(self.max_splits));
                let splits = vis.div_ceil(len);
                let p = FlashDecodeParams {
                    n_head: self.n_head as u32,
                    n_kv: self.n_kv as u32,
                    head_dim: hd as u32,
                    ctx: l.cache_len as u32,
                    rep_groups,
                    p_start: p_start as u32,
                    p_end: p_end as u32,
                    split_len: len as u32,
                    splits: splits as u32,
                    has_sink: 0,
                    scale: 1.0 / (hd as f32).sqrt(),
                };
                let part = self.part.slice(0, splits as u64 * rq);
                let mlb = self.part.slice(self.ml_off, (splits * self.n_head * 2) as u64 * f);
                let att = self.att.slice(r as u64 * rq, rq);
                let o = if splits == 1 { att } else { part };
                rec.dispatch(kern, &[self.q.slice(r as u64 * rq, rq), l.k_cache.whole(), l.v_cache.whole(), o, mlb, dummy.whole()], p.bytes(), [splits as u32, self.n_kv as u32 * rep_groups, 1])?;
                if splits > 1 {
                    let mp = FlashDecodeMergeParams { n_head: self.n_head as u32, head_dim: hd as u32, splits: splits as u32, has_sink: 0 };
                    rec.dispatch(merge, &[part, mlb, dummy.whole(), att], mp.bytes(), [self.n_head as u32, 1, 1])?;
                }
            }
            if self.v_mode() == 2 {
                let sp = ScaleParams { n: (nb * qd) as u32, s: V_SCALE, cap: 0.0 };
                rec.dispatch(&kr.scale, &[self.att.slice(0, nb as u64 * rq)], sp.bytes(), groups_1d((nb * qd) as u64, 256))?;
            }
            Shard::matmul(rec, kr, dummy, None, sg, &l.wo, &self.att, &self.x, nb, e, None, true)?;
            Shard::rms(rec, kr, &self.x, 0, &l.ffn_norm, &self.cur, nb, e, self.eps)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.gate, &self.cur, &self.gate, nb, ff, None, false)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.up, &self.cur, &self.up, nb, ff, None, false)?;
            let gp = GluParams { n: (nb * ff) as u32, mode: 0, alpha: 0.0, limit: 0.0 };
            rec.dispatch(&kr.glu, &[self.gate.whole(), self.up.whole()], gp.bytes(), groups_1d((nb * ff) as u64, 256))?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.down, &self.gate, &self.x, nb, e, None, true)?;
        }
        Shard::rms(rec, kr, &self.x, 0, &self.out_norm, &self.hidden, nb, e, self.eps)?;
        Shard::matmul(rec, kr, dummy, None, sg, out, &self.hidden, &self.base, nb, n_vocab, None, false)?;

        // The Markov head, one draft at a time.
        let r = self.rank;
        let rb = r as u64 * f;
        if let Some(rnn) = &self.rnn {
            rec.fill(self.jin.slice(0, rb), 0)?;
            let slot = (pos0 - 1) % FRNN_RING;
            rec.copy(rnn.frnn.slice(slot as u64 * re, re), self.jin.slice(2 * rb + re, re))?;
        }
        let vb = n_vocab as u64 * f;
        let first = self.first_draft();
        let mut prev: (&Buffer, u32) = (&self.tok, 0);
        for i in first..nb {
            let row = self.hidden.slice(i as u64 * re, re);
            // The bias's input: the previous token's row, through the
            // recurrent head's state with one.
            let gather = |rec: &mut Recorder, dst: &Buffer, off: usize| {
                let gp = SparkGatherParams { n: r as u32, idx_off: prev.1, dst_off: off as u32 };
                rec.dispatch(&self.k.gather, &[prev.0.whole(), self.w1.whole(), dst.whole()], gp.bytes(), groups_1d(r as u64, 256))
            };
            let bias = if let Some(rnn) = &self.rnn {
                gather(rec, &self.jin, r)?;
                rec.copy(row, self.jin.slice(2 * rb, re))?;
                Shard::matmul(rec, kr, dummy, None, sg, &rnn.joint, &self.jin, &rnn.jout, 1, 3 * r, Some(&rnn.joint_b), false)?;
                let sp = SparkGateParams { n: r as u32, s_off: 0 };
                rec.dispatch(&self.k.gate, &[rnn.jout.whole(), self.jin.whole(), self.markov.whole()], sp.bytes(), groups_1d(r as u64, 256))?;
                Some(&rnn.w2_b)
            } else {
                gather(rec, &self.markov, 0)?;
                None
            };
            rec.copy(self.base.slice(i as u64 * vb, vb), self.col.slice(0, vb))?;
            Shard::matmul(rec, kr, dummy, None, sg, &self.w2, &self.markov, &self.col, 1, n_vocab, bias, true)?;
            if self.softcap > 0.0 {
                let cp = ScaleParams { n: n_vocab as u32, s: 1.0, cap: self.softcap };
                rec.dispatch(&kr.scale, &[self.col.slice(0, vb)], cp.bytes(), groups_1d(n_vocab as u64, 256))?;
            }
            let d = (i - first) as u64;
            if let Some(c) = &self.conf {
                rec.copy(row, self.jin.slice(0, re))?;
                rec.copy(self.markov.slice(0, rb), self.jin.slice(re, rb))?;
                Shard::matmul(rec, kr, dummy, None, sg, &c.proj, &self.jin, &c.raw, 1, 1, None, false)?;
                rec.copy(c.raw.slice(0, f), self.top_out.slice(CONF_OFFSET + d * f, f))?;
            }
            let in_a = kr.top_k(rec, self.col.slice(0, vb), n_vocab as u32, 1, self.top_a.whole(), self.top_b.whole())?;
            let src = if in_a { &self.top_a } else { &self.top_b };
            rec.copy(src.slice(0, 8), self.top_out.slice(d * 8, 8))?;
            prev = (src, 1);
        }
        Ok(())
    }
}

/// `markov_w1` as one BF16 buffer, which `spark_gather` reads, whatever
/// type the file has it in.
fn load_w1(dev: &Device, gguf: &GgufFile, rank: usize) -> Result<Tensor> {
    let t = gguf.tensor("markov_w1.weight").context("draft model is missing markov_w1.weight")?;
    ensure!(t.dims[0] as usize == rank && rank.is_multiple_of(2), "markov_w1 has rows of {} values", t.dims[0]);
    let mut bytes = Vec::with_capacity(t.n_elements() as usize * 2);
    if t.ty == GgmlType::BF16 {
        bytes.extend_from_slice(gguf.tensor_data(t));
    } else {
        let (data, rb) = (gguf.tensor_data(t), t.row_bytes() as usize);
        let mut row = vec![0f32; rank];
        for r in data.chunks_exact(rb) {
            gguf::dequant::dequantize(t.ty, r, &mut row)?;
            for v in &row {
                // The nearest BF16 value, ties to even.
                let b = v.to_bits();
                let up = (b & 0xffff) + (b >> 16 & 1) > 0x8000;
                bytes.extend_from_slice(&((b >> 16) as u16 + up as u16).to_le_bytes());
            }
        }
    }
    ensure!(bytes.len() as u64 <= dev.info().max_storage_buffer_range, "markov_w1 is too large for one buffer");
    let mut buf = dev.create_buffer(bytes.len() as u64, MemoryKind::Device)?;
    let mut rec = dev.recorder()?;
    upload(dev, &mut rec, &mut None, GgmlType::BF16, &bytes, &mut buf).context("uploading markov_w1")?;
    let rows = (bytes.len() / 2 / rank) as u32;
    Ok(Tensor { ty: GgmlType::BF16, k: rank as u32, rows_per_expert: 0, chunks: vec![Chunk { buf, row0: 0, rows, d_off: 0 }], stream: None })
}

/// The one value of a tensor of one element.
fn scalar(gguf: &GgufFile, name: &str) -> Result<Option<f32>> {
    let Some(t) = gguf.tensor(name) else { return Ok(None) };
    ensure!(t.n_elements() == 1, "{name} has {} values, expected one", t.n_elements());
    let mut v = [0f32];
    gguf::dequant::dequantize(t.ty, gguf.tensor_data(t), &mut v)?;
    Ok(Some(v[0]))
}

impl Model {
    /// Whether a DSpark draft model is loaded (see `spark`).
    pub(super) fn has_spark(&self) -> bool {
        self.shards.last().is_some_and(|s| s.spark.is_some())
    }

    /// Loads the DSpark draft `gguf` onto the last device (see [`Model::load_draft`]).
    pub(super) fn load_spark(&mut self, gguf: &GgufFile) -> Result<()> {
        let s = shape(gguf)?;
        ensure!(s.n_embd == self.hp.n_embd, "draft model is for a {}-wide model, this one is {}", s.n_embd, self.hp.n_embd);
        ensure!(s.n_vocab == self.hp.n_vocab, "draft model's vocabulary has {} tokens, this model's {}", s.n_vocab, self.hp.n_vocab);
        ensure!((2..=MAX_BLOCK).contains(&s.block_size), "draft blocks of {} tokens are not supported", s.block_size);
        ensure!(s.n_head % s.n_kv == 0 && s.head_dim % 8 == 0 && s.n_rot <= s.head_dim && s.rank % 2 == 0, "unsupported draft model shape");
        let runs = if s.recurrent {
            ensure!(self.hp.arch == Arch::Inkling2, "this DSpark draft model needs an Inkling 2 model");
            self.check_inkling_taps(&s)?
        } else {
            ensure!(self.hp.arch == Arch::Ergo, "this DSpark draft model needs an Ergo model");
            for &t in &s.targets {
                ensure!(t < self.hp.n_layer, "draft model reads layer {t}, but the model has {}", self.hp.n_layer);
            }
            self.hp.n_layer
        };
        let (n_ctx, n_batch) = (self.n_ctx, self.n_batch);
        let e = s.n_embd;
        // The rows after the block's first token: the learned masks, or the
        // mask token's embedding in each.
        let masks = if s.recurrent {
            let mask = gguf.tensor("mask_embd.weight").context("draft model is missing mask_embd.weight")?;
            let mut rows = vec![0f32; mask.n_elements() as usize];
            gguf::dequant::dequantize(mask.ty, gguf.tensor_data(mask), &mut rows)?;
            ensure!(rows.len() >= (s.block_size - 1) * e, "mask_embd has too few rows");
            rows.truncate((s.block_size - 1) * e);
            rows
        } else {
            let id = gguf.get_u64("tokenizer.ggml.mask_token_id").context("draft model is missing tokenizer.ggml.mask_token_id")?;
            ensure!((id as usize) < self.hp.n_vocab, "the draft model's mask token {id} is outside the vocabulary");
            self.read_embedding(id as u32)?;
            self.embd_row.repeat(s.block_size - 1)
        };
        // Devices copy the states the draft reads to host memory.
        if !s.recurrent {
            for sh in &mut self.shards {
                let held = sh.info.layers.clone();
                let mut taps = Vec::new();
                for (feature, &t) in s.targets.iter().enumerate().filter(|(_, t)| held.contains(t)) {
                    let buf = sh.dev.create_buffer((n_batch * e * 4) as u64, MemoryKind::Readback)?;
                    taps.push(Tap { layer: t - held.start, feature, buf });
                }
                sh.taps = taps;
            }
        }
        let shard = self.shards.last_mut().unwrap();
        let dev = shard.dev.clone();
        let mut per = vec![
            "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight",
            "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        ];
        let mut names = vec!["markov_w2.weight", "output_norm.weight"];
        if s.recurrent {
            per.extend(["ctx_mix.weight", "ctx_norm.weight", "attn_k_ctx.weight", "attn_v_ctx.weight", "attn_k_ctx_norm.weight"]);
            names.extend(["markov_ctx_mix.weight", "markov_ctx_norm.weight", "markov_w2.bias", "joint_proj.weight", "joint_proj.bias", "token_embd_norm.weight"]);
        } else {
            names.extend(["fc.weight", "enc.output_norm.weight"]);
            ensure!(gguf.tensor("markov_w2.bias").is_none(), "unsupported DSpark draft (it has markov_w2.bias)");
        }
        let has_conf = gguf.tensor("conf_proj.weight").is_some();
        if has_conf {
            names.push("conf_proj.weight");
        }
        let mut names: Vec<String> = names.into_iter().map(str::to_owned).collect();
        for l in 0..s.n_layer {
            names.extend(per.iter().map(|n| format!("blk.{l}.{n}")));
        }
        let mut tensors = load_tensors(&dev, gguf, &names)?;
        let mut take = |name: &str| need_tensor(&mut tensors, name).context("draft model");
        let lens = cache_lens(&s, n_ctx, n_batch);
        let (kd, qd) = (s.n_kv * s.head_dim, s.n_head * s.head_dim);
        let ns = s.targets.len();
        let mut layers = Vec::with_capacity(s.n_layer);
        for (l, &cache_len) in lens.iter().enumerate() {
            let w = |n: &str| format!("blk.{l}.{n}");
            let kv = (s.n_kv * cache_len * s.head_dim * 2) as u64;
            let mut caches = dev.create_buffers(&[kv, kv], MemoryKind::Device)?.into_iter();
            let ctx = if s.recurrent {
                Some(CtxMix {
                    mix: take(&w("ctx_mix.weight"))?,
                    norm: take(&w("ctx_norm.weight"))?,
                    wk: take(&w("attn_k_ctx.weight"))?,
                    wv: take(&w("attn_v_ctx.weight"))?,
                    k_norm: take(&w("attn_k_ctx_norm.weight"))?,
                })
            } else {
                None
            };
            let layer = SparkLayer {
                ctx,
                attn_norm: take(&w("attn_norm.weight"))?,
                wq: take(&w("attn_q.weight"))?,
                wk: take(&w("attn_k.weight"))?,
                wv: take(&w("attn_v.weight"))?,
                q_norm: take(&w("attn_q_norm.weight"))?,
                k_norm: take(&w("attn_k_norm.weight"))?,
                wo: take(&w("attn_output.weight"))?,
                ffn_norm: take(&w("ffn_norm.weight"))?,
                gate: take(&w("ffn_gate.weight"))?,
                up: take(&w("ffn_up.weight"))?,
                down: take(&w("ffn_down.weight"))?,
                window: if s.swa[l] { s.window } else { 0 },
                cache_len,
                k_cache: caches.next().unwrap(),
                v_cache: caches.next().unwrap(),
            };
            let mut vectors = vec![(&layer.q_norm, s.head_dim), (&layer.k_norm, s.head_dim)];
            if let Some(c) = &layer.ctx {
                vectors.extend([(&c.mix, ns), (&c.norm, e), (&c.k_norm, s.head_dim)]);
                ensure!(tensor_rows(&c.wk) == kd && tensor_rows(&c.wv) == kd, "draft layer {l}: unexpected context projection shape");
            }
            for (t, n) in vectors {
                ensure!(t.ty == GgmlType::F32 && t.k as usize * tensor_rows(t) == n, "draft layer {l}: a norm or mix of the wrong size");
            }
            ensure!(tensor_rows(&layer.wq) == qd && tensor_rows(&layer.wk) == kd && tensor_rows(&layer.wv) == kd, "draft layer {l}: unexpected attention shape");
            layers.push(layer);
        }
        let w1 = load_w1(&dev, gguf, s.rank)?;
        let w2 = take("markov_w2.weight")?;
        ensure!(w2.k as usize == s.rank && tensor_rows(&w1) >= s.n_vocab, "the Markov head's matrices have unexpected shapes");
        let out_norm = take("output_norm.weight")?;

        let mut xin = dev.create_buffer((MAX_BLOCK * e * 4) as u64, MemoryKind::Host)?;
        xin.write_f32((e * 4) as u64, &masks)?;
        let half = s.n_rot / 2;
        let inv: Vec<f32> = (0..half).map(|i| (s.rope_base as f64).powf(-2.0 * i as f64 / s.n_rot as f64) as f32).collect();
        let mut rope = dev.create_buffer((half.max(4) * 4) as u64, MemoryKind::Host)?;
        rope.write_f32(0, &inv)?;

        let f = 4u64;
        let (nb, b, v) = (inject_rows(&s, n_batch) as u64, MAX_BLOCK as u64, s.n_vocab as u64);
        let (e64, kd64, qd64, ff64, r64) = (e as u64, kd as u64, qd as u64, s.n_ff as u64, s.rank as u64);
        let feat = ns as u64 * nb * e64 * f;
        let splits = max_splits(n_ctx) as u64;
        let align = dev.info().min_storage_offset_alignment;
        let ml_off = (splits * qd64 * f).div_ceil(align) * align;
        let sizes = [
            feat,                                  // feat
            nb * e64 * f,                          // mix
            nb * kd64 * f,                         // kin
            nb * kd64 * f,                         // vin
            b * e64 * f,                           // x
            b * e64 * f,                           // cur
            b * qd64 * f,                          // q
            b * kd64 * f,                          // kb
            b * kd64 * f,                          // vb
            b * qd64 * f,                          // att
            ml_off + splits * s.n_head as u64 * 2 * f, // part
            b * ff64 * f,                          // gate
            b * ff64 * f,                          // up
            b * e64 * f,                           // hidden
            b * v * f,                             // base
            v * f,                                 // col
            (2 * r64 + 2 * e64) * f,               // jin
            r64 * f,                               // markov
            MAX_ROWS as u64 * draft::logits_stride(s.n_vocab) as u64 * f, // vlogits
        ];
        let mut bufs = dev.create_buffers(&sizes, MemoryKind::Device)?.into_iter();
        let mut next = || bufs.next().unwrap();
        let (rnn, fuse) = if s.recurrent {
            let joint = take("joint_proj.weight")?;
            ensure!(joint.k as usize == 2 * s.rank + 2 * e && tensor_rows(&joint) == 3 * s.rank, "joint_proj has an unexpected shape");
            let rnn = Rnn {
                ctx_mix: take("markov_ctx_mix.weight")?,
                ctx_norm: take("markov_ctx_norm.weight")?,
                joint,
                joint_b: take("joint_proj.bias")?,
                w2_b: take("markov_w2.bias")?,
                frnn: dev.create_buffer(FRNN_RING as u64 * e64 * f, MemoryKind::Device)?,
                jout: dev.create_buffer(3 * r64 * f, MemoryKind::Device)?,
            };
            (Some(rnn), None)
        } else {
            let (fc, norm) = (take("fc.weight")?, take("enc.output_norm.weight")?);
            ensure!(fc.k as usize == ns * e && tensor_rows(&fc) == e, "fc has an unexpected shape");
            let staging = dev.create_buffer(feat, MemoryKind::Host)?;
            (None, Some(Fuse { fc, norm, staging, raw: dev.create_buffer(nb * e64 * f, MemoryKind::Device)? }))
        };
        let conf = if has_conf {
            let proj = take("conf_proj.weight")?;
            ensure!(proj.k as usize == e + s.rank && tensor_rows(&proj) == 1, "conf_proj has an unexpected shape");
            Some(Confidence { proj, bias: scalar(gguf, "conf_proj.bias")?.unwrap_or(0.0), raw: dev.create_buffer(16, MemoryKind::Device)? })
        } else {
            None
        };
        let tok_norm = if s.recurrent { Some(take("token_embd_norm.weight")?) } else { None };
        let topk = topk_scratch_bytes(s.n_vocab as u32, TOP_K_MAX as u32);
        let spark = Spark {
            k: SparkKernels::new(&dev)?,
            targets: s.targets.clone(),
            runs,
            fuse,
            rnn,
            conf,
            anchor: s.anchor,
            layers,
            w1,
            w2,
            out_norm,
            tok_norm,
            rope,
            n_embd: e,
            n_ff: s.n_ff,
            n_head: s.n_head,
            n_kv: s.n_kv,
            head_dim: s.head_dim,
            n_rot: s.n_rot,
            rank: s.rank,
            eps: s.eps,
            softcap: s.softcap,
            block_size: s.block_size,
            max_splits: splits as usize,
            feat: next(),
            mix: next(),
            kin: next(),
            vin: next(),
            xin,
            x: next(),
            cur: next(),
            q: next(),
            kb: next(),
            vb: next(),
            att: next(),
            part: next(),
            ml_off,
            gate: next(),
            up: next(),
            hidden: next(),
            base: next(),
            col: next(),
            jin: next(),
            markov: next(),
            tok: dev.create_buffer(16, MemoryKind::Host)?,
            top_a: dev.create_buffer(topk, MemoryKind::Device)?,
            top_b: dev.create_buffer(topk, MemoryKind::Device)?,
            top_out: dev.create_buffer(CONF_OFFSET + b * f, MemoryKind::Readback)?,
            last_rows: 0,
            confidence: Vec::new(),
            vlogits: next(),
            vtop_out: dev.create_buffer(MAX_ROWS as u64 * TOP_K_MAX as u64 * 8, MemoryKind::Readback)?,
        };
        if let Some((name, _)) = tensors.first() {
            runlog::note!("note: draft tensor {name} is not used");
        }
        shard.spark = Some(spark);
        Ok(())
    }

    /// Checks that the last device holds every layer Inkling 2's draft
    /// reads; returns the model's number of layer runs.
    fn check_inkling_taps(&self, s: &Shape) -> Result<usize> {
        let ish = self.hp.inkling.as_ref().context("no Inkling 2 shape")?;
        let runs = inkling::visits(ish, self.hp.n_layer);
        let shard = self.shards.last().unwrap();
        ensure!(shard.inkling.is_some(), "no Inkling 2 layers on the last device");
        let held = &shard.info.layers;
        for &t in &s.targets {
            ensure!(t <= runs, "draft model reads layer run {t}, but the model has {runs}");
            if t < runs {
                let l = inkling::visit_layer(ish, t);
                ensure!(held.contains(&l), "the draft model reads layer {l}, which isn't on the last device (it holds {}..{}): it runs only with the whole model on one device", held.start, held.end);
            }
        }
        Ok(runs)
    }

    /// Reads token `tok`'s embedding, unscaled, into `embd_row`.
    fn read_embedding(&mut self, tok: u32) -> Result<()> {
        let rb = self.embd.row_bytes() as usize;
        gguf::dequant::dequantize(self.embd.ty, &self.gguf.read_range(&self.embd, tok as usize * rb, rb)?, &mut self.embd_row)
    }

    /// Injects the batch of `n` tokens at `pos0..` the main model just ran
    /// into the cache of a draft model that takes its features from host
    /// memory (Ergo's): gathers each device's [`Tap`]s and runs the draft's
    /// context projections on the last device. Does nothing without one.
    pub(super) fn inject_taps(&mut self, n: usize, pos0: usize) -> Result<()> {
        let (last, before) = self.shards.split_last_mut().unwrap();
        let sg = last.sg();
        let Shard { rec, dummy, kernels: kr, spark, taps, .. } = last;
        let Some(sp) = spark.as_mut().filter(|s| s.fuse.is_some()) else { return Ok(()) };
        let (ns, rb) = (sp.targets.len(), sp.n_embd * 4);
        let taps: Vec<&Tap> = before.iter().flat_map(|s| &s.taps).chain(taps.iter()).collect();
        ensure!(taps.len() == ns, "the draft model reads {ns} layers, {} of them were copied", taps.len());
        // A sliding-window cache keeps only the last rows of a long batch.
        let keep = sp.layers.iter().map(|l| l.cache_len).max().unwrap_or(0);
        let mut t0 = n.saturating_sub(keep);
        while t0 < n {
            let m = (n - t0).min(FUSE_ROWS);
            let staging = &mut sp.fuse.as_mut().unwrap().staging;
            let bytes = m * ns * rb;
            let dst = &mut staging.mapped_mut().context("the draft's input buffer is not mapped")?[..bytes];
            for tap in &taps {
                for r in 0..m {
                    let off = (r * ns + tap.feature) * rb;
                    tap.buf.read(((t0 + r) * rb) as u64, &mut dst[off..off + rb])?;
                }
            }
            staging.flush(0, bytes as u64)?;
            rec.begin()?;
            sp.record_fused(rec, kr, dummy, sg, m, pos0 + t0)?;
            rec.submit_and_wait()?;
            t0 += m;
        }
        Ok(())
    }

    /// [`Model::draft_block`] with a DSpark draft: a block of `tok` (the
    /// sampled token the cache doesn't hold yet) and mask rows, enough for
    /// `n` drafts, from the end of the cache.
    pub(super) fn spark_draft(&mut self, tok: u32, n: usize) -> Result<Vec<u32>> {
        let _step = crate::quiet::step();
        let pos0 = self.cache.len();
        ensure!(pos0 > 0, "nothing to draft from");
        ensure!(pos0 + n < self.n_ctx, "context is full");
        let n_vocab = self.hp.n_vocab;
        self.read_embedding(tok)?;
        let sh = self.shards.last_mut().unwrap();
        let sg = sh.sg();
        let Shard { rec, output, dummy, kernels: kr, spark, .. } = sh;
        let sp = spark.as_mut().context("no DSpark draft model")?;
        ensure!((1..=sp.max_draft()).contains(&n), "a block drafts 1..={} tokens, not {n}", sp.max_draft());
        sp.xin.write_f32(0, &self.embd_row[..sp.n_embd])?;
        sp.tok.write(0, &tok.to_le_bytes())?;
        let out = output.as_ref().context("no output head")?;
        let rows = n + sp.first_draft();
        rec.begin()?;
        sp.record_block(rec, kr, dummy, sg, out, n_vocab, rows, pos0)?;
        rec.submit_and_wait()?;
        sp.last_rows = rows;
        sp.confidence.clear();
        if let Some(c) = &sp.conf {
            sp.confidence.resize(n, 0.0);
            sp.top_out.read_f32(CONF_OFFSET, &mut sp.confidence)?;
            sp.confidence.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-(*v + c.bias)).exp()));
        }
        let mut raw = vec![0u32; 2 * n];
        // SAFETY: plain u32 data viewed as bytes.
        sp.top_out.read(0, unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, raw.len() * 4) })?;
        Ok(raw.chunks_exact(2).map(|p| p[1]).collect())
    }

    /// For each token of the last [`Model::draft_block`], how likely the
    /// draft model thinks it is to be accepted if those before it are; empty
    /// for draft models without a confidence head (all but Ergo's).
    pub fn draft_confidence(&self) -> &[f32] {
        self.shards.last().and_then(|s| s.spark.as_ref()).map_or(&[], |s| &s.confidence)
    }

    /// Whether the draft model has a confidence head ([`Model::draft_confidence`]).
    pub fn draft_tells_confidence(&self) -> bool {
        self.shards.last().and_then(|s| s.spark.as_ref()).is_some_and(|s| s.conf.is_some())
    }

    /// The logits of the last draft block's rows before the Markov head's
    /// bias (`rows` × n_vocab, the first token's row first), read back from
    /// the device: for comparing them with a reference.
    pub fn draft_block_logits(&mut self) -> Result<Vec<f32>> {
        let n_vocab = self.hp.n_vocab;
        let sh = self.shards.last_mut().unwrap();
        let sp = sh.spark.as_ref().context("no DSpark draft model")?;
        let bytes = (sp.last_rows * n_vocab) as u64 * 4;
        ensure!(bytes > 0, "no block drafted yet");
        let rb = sh.dev.create_buffer(bytes, MemoryKind::Readback)?;
        sh.rec.begin()?;
        sh.rec.copy(sp.base.slice(0, bytes), rb.whole())?;
        sh.rec.submit_and_wait()?;
        let mut v = vec![0f32; sp.last_rows * n_vocab];
        rb.read_f32(0, &mut v)?;
        Ok(v)
    }
}
