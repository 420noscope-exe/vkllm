//! Qwen 4 (GGUF arch `qwen4exp`, Ollama's `qwen4`), following llama.cpp's
//! `src/models/qwen4exp.cpp` and Hugging Face's `qwen4_exp` modelling code.
//!
//! The hidden state of a token is `hc` residual streams of `n_embd`
//! (hyper-connections), `[token][stream][n_embd]` in `act.x`, which is
//! also what crosses devices. The embedding starts as `hc` copies. Each
//! layer has two sub-blocks, each wrapped by a mixer ([`Mix`]):
//!
//! * **mix**: every stream is RMS-normed with its own weight row; a
//!   low-rank projection (`down`, scaled by 1/hc, SiLU, `up`) gives a gate
//!   per stream and channel, and the sub-block input is the mean over the
//!   streams of the normed streams times the sigmoid of their gates. The
//!   same `down` matmul also yields one injection logit per stream.
//! * **combine**: the sub-block output is added to every stream, weighted
//!   by `2 · sigmoid(injection / hc)`.
//!
//! The first sub-block is the token mixer: **Gated DeltaNet** linear
//! attention in three layers of four (a causal convolution over q, k and v,
//! L2-normed q and k, then a fixed-size state per value head updated by the
//! delta rule with a learned decay, and an RMS norm gated by the sigmoid of
//! z; see [`super::gdn`], shared with Qwen 3.5), or **gated full attention**
//! in the fourth (q and a per-head output gate from one projection,
//! per-head q/k RMS norms, partial NeoX RoPE; see [`super::gated_attn`]).
//! Full attention is **QSA**: an indexer scores blocks of `block` (4)
//! positions by one pooled key each and every query attends only to its
//! `top_k / block` best blocks plus its own incomplete block. While a query
//! sees at most that many blocks (the first ~2K positions) that is plain
//! causal attention, and the fast attention kernels run; past that, the
//! scores path masks out the unpicked blocks (see `qsa_*.wgsl`). The second
//! sub-block is a mixture of 8 of 256 SwiGLU experts (softmax routing,
//! renormalised) plus a shared expert gated per token by a sigmoid.
//!
//! **Engram** (`ple.*`): before its mixers, layer 1 adds an embedding of the
//! token's n-grams (2- and 3-grams of token ids, hashed into rows of a
//! ~14 GB table read from the memory-mapped file on the host, see
//! [`crate::arch::Ple::rows`]) through a per-stream key/query gate and a
//! dilated causal convolution over time.
//!
//! The linear-attention states, the Engram convolution history and the
//! pooled QSA keys only move forward: like Nemotron-H's, the model's cache
//! can't be rewound (`Model::truncate`), and a step at position 0 starts
//! from zeroed states. The final mixer (no injection) replaces the output
//! norm. The multi-token prediction block (`blk.{n_layer}`) is not loaded.
//!
//! **Images** come from Qwen 3.5's image encoder ([`crate::qwen_vision`],
//! the same `qwen3vl_merger` projector shape) and sit in the prompt as in
//! Qwen 3.5 (`model/images.rs`): placeholders between
//! `<|vision_start|>` and `<|vision_end|>`, M-RoPE positions for the image
//! and the text after it (in the attention layers' queries and keys, the
//! QSA indexer's queries and the pooled block keys, each block by its first
//! member's position), and `<|image_pad|>` (`ple.image_token_id`) in the
//! Engram hash for every image position.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile};
use gpu::{Buffer, Device, MemoryKind, Recorder};

use super::gated_attn::{self, Attention};
use super::gdn::{self, DeltaNet, OutGate};
use super::hybrid::Ctx;
use super::{RopeTables, Shard, Tensor, need_tensor as need, rows_threads, take_tensor as take, tensor_rows as rows};
use crate::arch::{HParams, LayerKind, Qwen4Shape};
use crate::kernels::*;

/// Widest Engram convolution history `ple_conv` keeps (MAXH in the shader).
const PLE_MAX_HIST: usize = 32;
/// Most Engram convolution taps (MAXK in the shader).
const PLE_MAX_TAPS: usize = 8;
/// Widest indexer key `qsa_pool` handles (MAXD in the shader).
const QSA_MAX_DIM: usize = 512;
/// Most indexer query values per token `qsa_score` holds (MAXQ in the shader).
const QSA_MAX_Q: usize = 2048;

/// A hyper-connection mixer: the per-stream norm weights (`[hc][n_embd]`,
/// F32, already `1 + w`), `down` (hc·n_embd → the low rank, followed by the
/// `hc` injection rows when merged) or separate `inject` rows, and `up`
/// (low rank → hc·n_embd gates). The final mixer has no injection.
pub(super) struct Mix {
    norm: Tensor,
    down: Tensor,
    inject: Option<Tensor>,
    up: Tensor,
}

/// The QSA indexer of a full-attention layer and its caches.
struct Indexer {
    q_proj: Tensor,
    k_proj: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    /// Pooled, normed and rotated key of every complete block, `[block][dim]` f32.
    pool: Buffer,
    /// Raw keys of the latest `block` positions, position p in slot p % block.
    ring: Buffer,
}

enum Mixer {
    DeltaNet(DeltaNet),
    /// Gated full attention, with its QSA indexer if the model has one.
    Attention(Attention, Option<Indexer>),
}

/// The Engram block of layer `Ple::layer`.
struct Engram {
    /// n-gram rows (heads × head_dim) → hc·n_embd keys, and → n_embd values.
    key: Tensor,
    value: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// `[channel][tap]` f32 (converted from the file's type at load).
    conv_w: Buffer,
    /// The last `(taps - 1) · ngram` normed inputs per channel, `[channel][..]` f32.
    state: Buffer,
}

/// The mixture of SwiGLU experts and the gated shared expert.
struct Moe {
    router: Tensor,
    /// `ffn_gate_up_exps` (gate, then up rows per expert), or separate gate and up.
    gate_up: Option<Tensor>,
    gate: Option<Tensor>,
    up: Option<Tensor>,
    down: Tensor,
    /// `ffn_gate_inp_shexp`: one row, the shared expert's gate logit.
    shared_gate: Tensor,
    gate_sh: Tensor,
    up_sh: Tensor,
    down_sh: Tensor,
}

/// One Qwen 4 layer.
pub(super) struct Block {
    attn_mix: Mix,
    mixer: Mixer,
    ffn_mix: Mix,
    moe: Moe,
    ple: Option<Engram>,
}

/// Scratch beyond the shared `Act` buffers, sized for a batch.
struct Scratch {
    /// Normed streams and their gates, `[token][hc][n_embd]`.
    xn: Buffer,
    gate: Buffer,
    /// Mixer down projections, `[token][low rank + hc]` (gate input, then injection logits).
    dn: Buffer,
    /// The gate input after SiLU, `[token][low rank]`.
    lo: Buffer,
    /// A sub-block's output, `[token][n_embd]`; the shared expert's output
    /// and gate logit.
    blk: Buffer,
    shx: Buffer,
    sg: Buffer,
    /// Full attention: per head query and gate, `[token][2 · n_head · head_dim]`.
    qg: Buffer,
    /// Linear attention: q, k, v, z rows; the convolved q, k, v; beta and
    /// alpha (then decay); the recurrence output.
    qkvz: Buffer,
    conv: Buffer,
    ba: Buffer,
    y: Buffer,
    /// QSA: indexer queries (raw, then normed and rotated), raw keys, block
    /// scores of a query chunk and each query's threshold.
    iq: Buffer,
    iqn: Buffer,
    ik: Buffer,
    isc: Buffer,
    ith: Buffer,
    /// Engram: the n-gram rows (written by the host), their copy on the
    /// device, and the normed gated values.
    ple_in: Option<Buffer>,
    ple_e: Buffer,
    ple_n: Buffer,
}

/// A shard's Qwen 4 layers, its final mixer (last device) and kernels.
pub(super) struct Qwen4 {
    blocks: Vec<Block>,
    head: Option<Mix>,
    k: Qwen4Kernels,
    s: Scratch,
    /// Rotary positions of the batch's tokens (`[token][temporal, height,
    /// width, extra]`, `u32`) and of the first member of each QSA block the
    /// batch completes (`[block - pos0 / block][…]`), written here (host
    /// memory) and copied to `pos` and `pool_pos` (device memory) when
    /// `use_pos` is set: prompts with images, whose tokens' positions aren't
    /// their cache slots (see `Model::fill_positions`).
    pub pos_host: Buffer,
    pub pool_host: Buffer,
    pos: Buffer,
    pool_pos: Buffer,
    pub use_pos: bool,
}

impl Qwen4 {
    /// The host-visible buffer the n-gram rows of a batch go into
    /// (`[token][heads · head_dim]` f32), if this shard holds the Engram layer.
    pub(super) fn ple_input(&self) -> Option<&Buffer> {
        self.s.ple_in.as_ref()
    }
}

fn shape(hp: &HParams) -> Result<&Qwen4Shape> {
    hp.qwen4.as_ref().context("not a Qwen 4 model")
}

/// Bytes of state layer `l` keeps besides its weights and KV cache (or, in
/// a linear-attention layer, its state: see `gdn::state_bytes`) at a
/// context of `n_ctx`: the pooled QSA keys of full attention, plus the
/// Engram history on its layer.
pub(super) fn state_bytes(hp: &HParams, l: usize, n_ctx: usize) -> u64 {
    let Some(q) = hp.qwen4.as_ref() else { return 0 };
    let f = 4u64;
    let ple = match &q.ple {
        Some(p) if p.layer == l => (p.conv_history() * q.hc * hp.n_embd) as u64 * f,
        _ => 0,
    };
    let own = match hp.kinds[l] {
        LayerKind::DeltaNet => 0,
        _ => q.indexer.map_or(0, |ix| ((n_ctx / ix.block + 1) * ix.head_dim + ix.block * ix.head_dim) as u64 * f),
    };
    own + ple
}

/// Bytes of Qwen 4 scratch for batches of `n_batch` (beyond what
/// `Model::scratch_bytes` counts for every model).
pub(super) fn scratch_bytes(hp: &HParams, n_ctx: usize, n_batch: usize) -> u64 {
    let Some(q) = hp.qwen4.as_ref() else { return 0 };
    let sizes = scratch_sizes(hp, q, n_ctx, n_batch, n_batch);
    sizes.iter().sum::<u64>() + q.ple.as_ref().map_or(0, |p| (n_batch * p.width()) as u64 * 4)
}

/// Sizes of the [`Scratch`] device buffers, in field order (without `ple_in`).
fn scratch_sizes(hp: &HParams, q: &Qwen4Shape, n_ctx: usize, n_batch: usize, q_chunk: usize) -> Vec<u64> {
    let (nb, f, e) = (n_batch as u64, 4u64, hp.n_embd as u64);
    let hcd = q.hc as u64 * e;
    let [qkvz, conv, ba, y] = hp.delta.as_ref().map_or([16; 4], |d| gdn::scratch_sizes(d, n_batch));
    let (iq, ik, blocks) = match q.indexer {
        Some(ix) => ((ix.n_head * ix.head_dim) as u64, ix.head_dim as u64, (n_ctx / ix.block).max(1) as u64),
        None => (4, 4, 1),
    };
    let pw = q.ple.as_ref().map_or(4, |p| p.width() as u64);
    vec![
        nb * hcd * f,                                    // xn
        nb * hcd * f,                                    // gate
        nb * (q.hc_rank + q.hc) as u64 * f,              // dn
        nb * q.hc_rank as u64 * f,                       // lo
        nb * e * f,                                      // blk
        nb * e * f,                                      // shx
        nb * f,                                          // sg
        nb * (2 * hp.n_head * hp.head_dim) as u64 * f,   // qg
        qkvz,                                            // qkvz
        conv,                                            // conv
        ba,                                              // ba
        y,                                               // y
        nb * iq * f,                                     // iq
        nb * iq * f,                                     // iqn
        nb * ik * f,                                     // ik
        q_chunk as u64 * blocks * f,                     // isc
        q_chunk as u64 * f,                              // ith
        nb * pw * f,                                     // ple_e
        if q.ple.is_some() { nb * hcd * f } else { 16 }, // ple_n
    ]
}

/// Checks that the kernels handle the model's shapes.
pub(super) fn check_shape(hp: &HParams) -> Result<()> {
    let q = shape(hp)?;
    gdn::check_shape(hp.delta.as_ref().context("Qwen 4 without linear-attention shapes")?)?;
    if let Some(ix) = q.indexer {
        ensure!(ix.head_dim <= QSA_MAX_DIM && ix.n_head * ix.head_dim <= QSA_MAX_Q, "unsupported QSA indexer {ix:?}");
        ensure!(ix.top_blocks() > 0, "QSA picks no blocks");
    }
    if let Some(p) = &q.ple {
        ensure!(p.conv_history() <= PLE_MAX_HIST && p.conv_kernel <= PLE_MAX_TAPS, "unsupported Engram convolution ({} taps, dilation {})", p.conv_kernel, p.ngram);
        ensure!(p.width() == hp.n_embd, "Engram rows of {} values for a model of width {} are not supported", p.width(), hp.n_embd);
    }
    ensure!(hp.n_expert > 0 && hp.n_ff_shexp > 0, "Qwen 4 without experts or a shared expert is not supported");
    Ok(())
}

/// Tensors of the output head on the last device (no `output_norm`: the
/// final mixer replaces it).
pub(super) fn head_tensor_names() -> [&'static str; 3] {
    ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"]
}

/// Takes a mixer's tensors `{prefix}_norm`, `{prefix}_down_inject` (or
/// `{prefix}_down` and `{prefix}_inject`) and `{prefix}_up`.
fn mix(tensors: &mut Vec<(String, Tensor)>, hp: &HParams, prefix: &str, inject: bool) -> Result<Mix> {
    let q = shape(hp)?;
    let (hc, lr, hcd) = (q.hc, q.hc_rank, q.hc * hp.n_embd);
    let norm = need(tensors, &format!("{prefix}_norm.weight"))?;
    let (down, inj) = match take(tensors, &format!("{prefix}_down_inject.weight")) {
        Some(t) if inject => (t, None),
        Some(_) => bail!("{prefix} has injection rows but shouldn't"),
        None => (need(tensors, &format!("{prefix}_down.weight"))?, if inject { Some(need(tensors, &format!("{prefix}_inject.weight"))?) } else { None }),
    };
    let up = need(tensors, &format!("{prefix}_up.weight"))?;
    ensure!(norm.ty == GgmlType::F32 && norm.k as usize * rows(&norm) == hcd, "{prefix}_norm should be {hcd} F32 values");
    let merged_rows = if inj.is_none() && inject { lr + hc } else { lr };
    ensure!(down.k as usize == hcd && rows(&down) == merged_rows, "{prefix}_down: unexpected shape {}x{}", rows(&down), down.k);
    if let Some(t) = &inj {
        ensure!(t.k as usize == hcd && rows(t) == hc, "{prefix}_inject: unexpected shape {}x{}", rows(t), t.k);
    }
    ensure!(up.k as usize == lr && rows(&up) == hcd, "{prefix}_up: unexpected shape {}x{}", rows(&up), up.k);
    Ok(Mix { norm, down, inject: inj, up })
}

/// Allocates `sizes` in device memory, else (if allowed) host memory.
fn alloc(dev: &Device, sizes: &[u64], allow_host_memory: bool) -> Result<Vec<Buffer>> {
    dev.create_buffers(sizes, MemoryKind::Device).or_else(|e| if allow_host_memory { dev.create_buffers(sizes, MemoryKind::Host) } else { Err(e) })
}

/// Builds the layers `layers` (and on the last device the final mixer) from
/// the uploaded `tensors`, taking what they use, and allocates their states
/// and the scratch. `caches` yields each layer's K and V cache buffers in
/// order (placeholders for linear-attention layers). Returns the shard's
/// Qwen 4 part and the bytes of state it allocated.
#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    dev: &Device,
    gguf: &GgufFile,
    hp: &HParams,
    layers: Range<usize>,
    last: bool,
    tensors: &mut Vec<(String, Tensor)>,
    caches: &mut dyn Iterator<Item = Buffer>,
    rope: &RopeTables,
    n_ctx: usize,
    n_batch: usize,
    q_chunk: usize,
    allow_host_memory: bool,
) -> Result<(Qwen4, u64)> {
    let q = shape(hp)?;
    check_shape(hp)?;
    let (e, hc) = (hp.n_embd, q.hc);
    let d = hp.delta.as_ref().context("Qwen 4 without linear-attention shapes")?;
    let f = 4u64;
    let mut state_bytes = 0;
    let mut blocks = Vec::with_capacity(layers.len());
    for l in layers.clone() {
        let w = |n: &str| format!("blk.{l}.{n}");
        let (k_cache, v_cache) = (caches.next().context("missing KV cache")?, caches.next().context("missing KV cache")?);
        let attn_mix = mix(tensors, hp, &w("hc_attn"), true)?;
        let ffn_mix = mix(tensors, hp, &w("hc_ffn"), true)?;
        let mixer = match hp.kinds[l] {
            LayerKind::DeltaNet => {
                let (m, bytes) = gdn::build(dev, d, l, tensors, allow_host_memory, 0)?;
                state_bytes += bytes;
                Mixer::DeltaNet(m)
            }
            LayerKind::Transformer => {
                let ix = match q.indexer {
                    Some(ixs) => {
                        let sizes = [((n_ctx / ixs.block + 1) * ixs.head_dim) as u64 * f, (ixs.block * ixs.head_dim) as u64 * f];
                        let mut st = alloc(dev, &sizes, allow_host_memory)?;
                        state_bytes += sizes.iter().sum::<u64>();
                        let ring = st.pop().unwrap();
                        let pool = st.pop().unwrap();
                        let ix = Indexer {
                            q_proj: need(tensors, &w("indexer.q_proj.weight"))?,
                            k_proj: need(tensors, &w("indexer.k_proj.weight"))?,
                            q_norm: need(tensors, &w("indexer.q_norm.weight"))?,
                            k_norm: need(tensors, &w("indexer.k_norm.weight"))?,
                            pool,
                            ring,
                        };
                        ensure!(ix.q_norm.ty == GgmlType::F32 && ix.k_norm.ty == GgmlType::F32, "layer {l}: indexer norms must be F32");
                        ensure!(rows(&ix.q_proj) == ixs.n_head * ixs.head_dim && rows(&ix.k_proj) == ixs.head_dim, "layer {l}: unexpected indexer projections");
                        Some(ix)
                    }
                    None => None,
                };
                Mixer::Attention(gated_attn::build(hp, l, tensors, rope, k_cache, v_cache)?, ix)
            }
            k => bail!("layer {l}: {k:?} is not a Qwen 4 layer"),
        };
        let ple = match &q.ple {
            Some(p) if p.layer == l => {
                ensure!(matches!(mixer, Mixer::DeltaNet(_)), "the Engram layer {l} is not a linear-attention layer");
                let name = w("ple_conv1d.weight");
                let ti = gguf.tensor(&name).with_context(|| format!("missing {name}"))?;
                ensure!(ti.n_elements() as usize == p.conv_kernel * hc * e, "{name} has {} values", ti.n_elements());
                let mut cw = vec![0f32; ti.n_elements() as usize];
                gguf::dequant::dequantize(ti.ty, gguf.tensor_data(ti), &mut cw).with_context(|| format!("reading {name}"))?;
                take(tensors, &name);
                let sizes = [cw.len() as u64 * f, (p.conv_history() * hc * e) as u64 * f];
                let mut st = alloc(dev, &sizes, allow_host_memory)?;
                state_bytes += sizes[1];
                let state = st.pop().unwrap();
                let mut conv_w = st.pop().unwrap();
                super::upload(dev, &mut dev.recorder()?, &mut None, GgmlType::F32, bytes_of(&cw), &mut conv_w)?;
                let g = Engram {
                    key: need(tensors, &w("ple_key.weight"))?,
                    value: need(tensors, &w("ple_value.weight"))?,
                    norm_key: need(tensors, &w("ple_norm_key.weight"))?,
                    norm_query: need(tensors, &w("ple_norm_query.weight"))?,
                    norm_conv: need(tensors, &w("ple_norm_conv.weight"))?,
                    conv_w,
                    state,
                };
                for t in [&g.norm_key, &g.norm_query, &g.norm_conv] {
                    ensure!(t.ty == GgmlType::F32 && t.k as usize * rows(t) == hc * e, "layer {l}: Engram norms should be {} F32 values", hc * e);
                }
                ensure!(g.key.k as usize == p.width() && rows(&g.key) == hc * e, "layer {l}: unexpected ple_key shape");
                ensure!(g.value.k as usize == p.width() && rows(&g.value) == e, "layer {l}: unexpected ple_value shape");
                Some(g)
            }
            _ => None,
        };
        let moe = Moe {
            router: need(tensors, &w("ffn_gate_inp.weight"))?,
            gate_up: take(tensors, &w("ffn_gate_up_exps.weight")),
            gate: take(tensors, &w("ffn_gate_exps.weight")),
            up: take(tensors, &w("ffn_up_exps.weight")),
            down: need(tensors, &w("ffn_down_exps.weight"))?,
            shared_gate: need(tensors, &w("ffn_gate_inp_shexp.weight"))?,
            gate_sh: need(tensors, &w("ffn_gate_shexp.weight"))?,
            up_sh: need(tensors, &w("ffn_up_shexp.weight"))?,
            down_sh: need(tensors, &w("ffn_down_shexp.weight"))?,
        };
        match (&moe.gate_up, &moe.gate, &moe.up) {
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
        ensure!(moe.down.rows_per_expert as usize == e, "layer {l}: ffn_down_exps holds {} rows per expert", moe.down.rows_per_expert);
        ensure!(moe.shared_gate.k as usize == e && rows(&moe.shared_gate) == 1, "layer {l}: ffn_gate_inp_shexp should be one row");
        ensure!(rows(&moe.gate_sh) == hp.n_ff_shexp && rows(&moe.up_sh) == hp.n_ff_shexp, "layer {l}: unexpected shared expert width");
        if let Some((name, _)) = tensors.iter().find(|(n, _)| n.starts_with(&w(""))) {
            runlog::note!("note: tensor {name} is not used");
        }
        blocks.push(Block { attn_mix, mixer, ffn_mix, moe, ple });
    }
    let head = if last {
        let mut t = Vec::new();
        for name in head_tensor_names() {
            t.push((name.trim_end_matches(".weight").to_owned(), need(tensors, name)?));
        }
        // The final mixer's tensors carry `output_hc_` names; `mix` wants a prefix.
        let mut named: Vec<(String, Tensor)> = t.into_iter().map(|(n, t)| (n.replace("output_hc_", "head_") + ".weight", t)).collect();
        Some(mix(&mut named, hp, "head", false)?)
    } else {
        None
    };

    let sizes = scratch_sizes(hp, q, n_ctx, n_batch, q_chunk);
    let mut it = alloc(dev, &sizes, allow_host_memory)?.into_iter();
    let mut next = || it.next().unwrap();
    let has_ple = blocks.iter().any(|b| b.ple.is_some());
    let s = Scratch {
        xn: next(),
        gate: next(),
        dn: next(),
        lo: next(),
        blk: next(),
        shx: next(),
        sg: next(),
        qg: next(),
        qkvz: next(),
        conv: next(),
        ba: next(),
        y: next(),
        iq: next(),
        iqn: next(),
        ik: next(),
        isc: next(),
        ith: next(),
        ple_e: next(),
        ple_n: next(),
        ple_in: match (&q.ple, has_ple) {
            (Some(p), true) => Some(dev.create_buffer((n_batch * p.width()) as u64 * f, MemoryKind::Host)?),
            _ => None,
        },
    };
    let pos_bytes = (n_batch * 16) as u64;
    let pool_bytes = (pool_blocks(hp, n_batch) * 16) as u64;
    let device = |bytes: u64| dev.create_buffer(bytes, MemoryKind::Device).or_else(|_| dev.create_buffer(bytes, MemoryKind::Host));
    Ok((
        Qwen4 {
            blocks,
            head,
            k: Qwen4Kernels::new(dev)?,
            s,
            pos_host: dev.create_buffer(pos_bytes, MemoryKind::Host)?,
            pool_host: dev.create_buffer(pool_bytes, MemoryKind::Host)?,
            pos: device(pos_bytes)?,
            pool_pos: device(pool_bytes)?,
            use_pos: false,
        },
        state_bytes,
    ))
}

/// The most QSA blocks a batch of `n_batch` tokens completes (at least 1).
pub(super) fn pool_blocks(hp: &HParams, n_batch: usize) -> usize {
    let block = hp.qwen4.as_ref().and_then(|q| q.indexer.as_ref()).map_or(1, |ix| ix.block.max(1));
    n_batch / block + 2
}

fn bytes_of(v: &[f32]) -> &[u8] {
    // SAFETY: plain f32 data viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// Matmul FLOPs per token of a block (active experts only).
fn block_params(hp: &HParams, b: &Block) -> u64 {
    let p = |t: &Tensor| rows(t) as u64 * t.k as u64;
    let po = |t: &Option<Tensor>| t.as_ref().map_or(0, p);
    let mixp = |m: &Mix| p(&m.down) + po(&m.inject) + p(&m.up);
    let mixer = match &b.mixer {
        Mixer::DeltaNet(d) => gdn::params(d),
        Mixer::Attention(a, ix) => gated_attn::params(a) + ix.as_ref().map_or(0, |ix| p(&ix.q_proj) + p(&ix.k_proj)),
    };
    let m = &b.moe;
    let experts = (po(&m.gate_up) + po(&m.gate) + po(&m.up) + p(&m.down)) / hp.n_expert.max(1) as u64 * hp.n_expert_used as u64;
    let ple = b.ple.as_ref().map_or(0, |g| p(&g.key) + p(&g.value));
    mixp(&b.attn_mix) + mixp(&b.ffn_mix) + mixer + p(&m.router) + p(&m.gate_sh) + p(&m.up_sh) + p(&m.down_sh) + experts + ple
}

impl Shard {
    /// Records the Qwen 4 layers of this shard for `n` tokens at `pos0..`
    /// (the `hc` streams in and out in `act.x`), splitting submissions
    /// every ~`submit_flops`. A step at position 0 starts the recurrent
    /// states from zero.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_qwen4(rec: &mut Recorder, c: &Ctx, hp: &HParams, q4: &Qwen4, rope_tables: &[Buffer], n: usize, pos0: usize, n_ctx: usize) -> Result<()> {
        if q4.use_pos {
            rec.copy(q4.pos_host.slice(0, n as u64 * 16), q4.pos.slice(0, n as u64 * 16))?;
            rec.copy(q4.pool_host.whole(), q4.pool_pos.whole())?;
        }
        let mut pending = 0u64;
        for (bi, b) in q4.blocks.iter().enumerate() {
            let attn_flops = match &b.mixer {
                Mixer::Attention(..) => 4 * (n * (pos0 + n) * hp.n_head * hp.head_dim) as u64,
                Mixer::DeltaNet(_) => 0,
            };
            let flops = 2 * n as u64 * block_params(hp, b) + attn_flops;
            if bi > 0 && pending + flops > c.submit_flops {
                rec.split()?;
                pending = 0;
            }
            pending += flops;
            if let Some(g) = &b.ple {
                Self::q4_engram(rec, c, hp, q4, g, n, pos0)?;
            }
            Self::q4_mix(rec, c, hp, q4, &b.attn_mix, 0, n)?;
            match &b.mixer {
                Mixer::DeltaNet(d) => Self::q4_delta_net(rec, c, hp, q4, d, n, pos0)?,
                Mixer::Attention(a, ix) => Self::q4_attention(rec, c, hp, q4, a, ix.as_ref(), rope_tables, n, pos0, n_ctx)?,
            }
            Self::q4_combine(rec, c, hp, q4, n, false)?;
            Self::q4_mix(rec, c, hp, q4, &b.ffn_mix, 0, n)?;
            Self::q4_moe(rec, c, hp, q4, &b.moe, n)?;
            Self::q4_combine(rec, c, hp, q4, n, true)?;
        }
        Ok(())
    }

    /// The final mixer over the streams of tokens `row0..row0 + rows` of
    /// `act.x`, into `act.cur` (rows from 0): the model's normed output.
    pub(super) fn record_qwen4_head(rec: &mut Recorder, c: &Ctx, hp: &HParams, q4: &Qwen4, row0: usize, rows: usize) -> Result<()> {
        let head = q4.head.as_ref().context("this device has no Qwen 4 output mixer")?;
        Self::q4_mix(rec, c, hp, q4, head, row0, rows)
    }

    /// A hyper-connection mixer over tokens `row0..row0 + rows` of `act.x`:
    /// the mixed input in `act.cur`, the injection logits in `s.dn`.
    fn q4_mix(rec: &mut Recorder, c: &Ctx, hp: &HParams, q4: &Qwen4, m: &Mix, row0: usize, rows: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let (k4, s) = (&q4.k, &q4.s);
        let q8 = act.q8.as_ref();
        let sh = shape(hp)?;
        let (e, hc, lr) = (hp.n_embd, sh.hc, sh.hc_rank);
        let ds = lr + hc;
        let inv = 1.0 / hc as f32;
        let np = HcNormParams { n: e as u32, rows: (rows * hc) as u32, x_off: (row0 * hc * e) as u32, period: hc as u32, eps: hp.rms_eps };
        rec.dispatch(&k4.hc_norm, &[act.x.whole(), m.norm.whole(), s.xn.whole()], np.bytes(), rows_threads((rows * hc) as u64))?;
        Self::matmul_at(rec, k, dummy, q8, sg, &m.down, &s.xn, &s.dn, rows, ds, 0, None, false)?;
        if let Some(inj) = &m.inject {
            Self::matmul_at(rec, k, dummy, q8, sg, inj, &s.xn, &s.dn, rows, ds, lr, None, false)?;
        }
        let sp = HcSplitParams { n_tok: rows as u32, lr: lr as u32, d_stride: ds as u32, inv };
        rec.dispatch(&k4.hc_split, &[s.dn.whole(), s.lo.whole()], sp.bytes(), groups_1d((rows * lr) as u64, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, &m.up, &s.lo, &s.gate, rows, hc * e, None, false)?;
        let pp = HcPreParams { n_tok: rows as u32, n: e as u32, hc: hc as u32, inv };
        rec.dispatch(&k4.hc_pre, &[s.xn.whole(), s.gate.whole(), act.cur.whole()], pp.bytes(), groups_1d((rows * e) as u64, 256))
    }

    /// Adds the sub-block output `s.blk` (with `shared`, plus the gated
    /// shared expert) to every stream of `act.x`, weighted by the injection
    /// logits the last mixer left in `s.dn`.
    fn q4_combine(rec: &mut Recorder, c: &Ctx, hp: &HParams, q4: &Qwen4, n: usize, shared: bool) -> Result<()> {
        let (k4, s) = (&q4.k, &q4.s);
        let sh = shape(hp)?;
        let (e, hc, lr) = (hp.n_embd, sh.hc, sh.hc_rank);
        let p = HcPostParams { n_tok: n as u32, n: e as u32, hc: hc as u32, d_stride: (lr + hc) as u32, d_off: lr as u32, inv: 1.0 / hc as f32, has_shared: shared as u32 };
        rec.dispatch(
            &k4.hc_post,
            &[c.act.x.whole(), s.blk.whole(), s.dn.whole(), s.shx.whole(), s.sg.whole()],
            p.bytes(),
            groups_1d((n * e) as u64, 256),
        )
    }

    /// The Engram block: n-gram rows (filled on the host) → gated values
    /// added to the streams, plus their dilated causal convolution.
    fn q4_engram(rec: &mut Recorder, c: &Ctx, hp: &HParams, q4: &Qwen4, g: &Engram, n: usize, pos0: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let (k4, s) = (&q4.k, &q4.s);
        let q8 = act.q8.as_ref();
        let sh = shape(hp)?;
        let p = sh.ple.as_ref().context("no Engram shape")?;
        let (e, hc, f) = (hp.n_embd, sh.hc, 4u64);
        let input = s.ple_in.as_ref().context("no Engram input buffer")?;
        let bytes = (n * p.width()) as u64 * f;
        rec.copy(input.slice(0, bytes), s.ple_e.slice(0, bytes))?;
        // Keys into `gate`, values into `blk`, gated values into `xn`.
        Self::matmul(rec, k, dummy, q8, sg, &g.key, &s.ple_e, &s.gate, n, hc * e, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &g.value, &s.ple_e, &s.blk, n, e, None, false)?;
        let gp = PleGateParams { n_tok: n as u32, n: e as u32, hc: hc as u32, eps: hp.rms_eps };
        rec.dispatch(
            &k4.ple_gate,
            &[s.gate.whole(), act.x.whole(), s.blk.whole(), g.norm_key.whole(), g.norm_query.whole(), s.xn.whole()],
            gp.bytes(),
            [hc as u32, n as u32, 1],
        )?;
        let np = HcNormParams { n: e as u32, rows: (n * hc) as u32, x_off: 0, period: hc as u32, eps: hp.rms_eps };
        rec.dispatch(&k4.hc_norm, &[s.xn.whole(), g.norm_conv.whole(), s.ple_n.whole()], np.bytes(), rows_threads((n * hc) as u64))?;
        if pos0 == 0 {
            rec.fill(g.state.whole(), 0)?;
        }
        let ch = hc * e;
        let cp = PleConvParams { n_tok: n as u32, ch: ch as u32, k_len: p.conv_kernel as u32, dil: p.ngram as u32 };
        rec.dispatch(
            &k4.ple_conv,
            &[s.ple_n.whole(), g.conv_w.whole(), g.state.whole(), s.xn.whole(), act.x.whole()],
            cp.bytes(),
            groups_1d(ch as u64, 256),
        )
    }

    /// Gated DeltaNet over the mixed input `act.cur`, into `s.blk`.
    fn q4_delta_net(rec: &mut Recorder, c: &Ctx, hp: &HParams, q4: &Qwen4, m: &DeltaNet, n: usize, pos0: usize) -> Result<()> {
        let s = &q4.s;
        let d = hp.delta.as_ref().context("Qwen 4 without linear-attention shapes")?;
        let bufs = gdn::Bufs { qkvz: &s.qkvz, conv: &s.conv, ba: &s.ba, y: &s.y };
        Self::record_delta_net(rec, c, &q4.k, d, hp.rms_eps, &bufs, m, OutGate::Sigmoid, n, pos0, &s.blk, false, 0)
    }

    /// Gated full attention (QSA) over the mixed input `act.cur`, into
    /// `s.blk`. While every query sees at most the indexer's budget of
    /// blocks, QSA keeps every position, and the flash kernels run;
    /// otherwise the scores of the unpicked blocks are masked before the
    /// softmax. With `use_pos` (a prompt with images), queries, keys,
    /// indexer queries and pooled block keys turn by their M-RoPE positions
    /// (llama.cpp's `inp_pos` and `new_pool_pos`); blocks, causality and
    /// the cache still go by slot.
    #[allow(clippy::too_many_arguments)]
    fn q4_attention(
        rec: &mut Recorder,
        c: &Ctx,
        hp: &HParams,
        q4: &Qwen4,
        a: &Attention,
        ix: Option<&Indexer>,
        rope_tables: &[Buffer],
        n: usize,
        pos0: usize,
        n_ctx: usize,
    ) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let (k4, s) = (&q4.k, &q4.s);
        let q8 = act.q8.as_ref();
        let f = 4u64;
        let table = &rope_tables[a.rope];
        let mrope = q4.use_pos.then_some(&q4.pos);
        Self::record_gated_qkv(rec, c, k4, hp, a, &s.qg, rope_tables, mrope, n, pos0, n_ctx)?;
        let [sec0, sec1, sec2, sec3] = hp.rope_sections;

        // QSA: pool the blocks this batch completes, keep the last raw keys,
        // and see whether any query sees more blocks than it may pick.
        let mut sparse = None;
        if let (Some(ix), Some(ixs)) = (ix, shape(hp)?.indexer) {
            let (dim, block) = (ixs.head_dim, ixs.block);
            Self::matmul(rec, k, dummy, q8, sg, &ix.k_proj, &act.cur, &s.ik, n, dim, None, false)?;
            let (b0, b1) = (pos0 / block, (pos0 + n) / block);
            let mut pp = QsaPoolParams {
                b0: b0 as u32,
                n_tok: n as u32,
                pos0: pos0 as u32,
                dim: dim as u32,
                n_rot: a.n_rot.min(dim) as u32,
                block: block as u32,
                eps: hp.rms_eps,
                mode: 0,
            };
            let pool_in = [s.ik.whole(), ix.ring.whole(), ix.k_norm.whole(), table.whole(), ix.pool.whole()];
            if b1 > b0 && q4.use_pos {
                let mp = QsaPoolMropeParams {
                    b0: pp.b0,
                    n_tok: pp.n_tok,
                    pos0: pp.pos0,
                    dim: pp.dim,
                    n_rot: pp.n_rot,
                    block: pp.block,
                    eps: pp.eps,
                    mode: 0,
                    sec0,
                    sec1,
                    sec2,
                    sec3,
                };
                let mut b = pool_in.to_vec();
                b.push(q4.pool_pos.whole());
                rec.dispatch(&k4.qsa_pool_mrope, &b, mp.bytes(), [(b1 - b0) as u32, 1, 1])?;
            } else if b1 > b0 {
                rec.dispatch(&k4.qsa_pool, &pool_in, pp.bytes(), [(b1 - b0) as u32, 1, 1])?;
            }
            pp.mode = 1;
            rec.dispatch(&k4.qsa_pool, &pool_in, pp.bytes(), [1, 1, 1])?;
            if !ixs.dense_below(pos0 + n) {
                // The indexer queries: normed per head, rotated at the token's position.
                let ih = ixs.n_head;
                Self::matmul(rec, k, dummy, q8, sg, &ix.q_proj, &act.cur, &s.iq, n, ih * dim, None, false)?;
                Self::rms(rec, k, &s.iq, 0, &ix.q_norm, &s.iqn, n * ih, dim, hp.rms_eps)?;
                let rp = RopeParams { n_tok: n as u32, n_heads: ih as u32, head_dim: dim as u32, n_rot: a.n_rot.min(dim) as u32, pos0: pos0 as u32, mode: 1, mscale: 1.0 };
                let groups = groups_1d((n * ih * a.n_rot.min(dim) / 2) as u64, 256);
                match mrope {
                    Some(pos) => {
                        let mp = RopeMropeParams {
                            n_tok: rp.n_tok,
                            n_heads: rp.n_heads,
                            head_dim: rp.head_dim,
                            n_rot: rp.n_rot,
                            pos0: rp.pos0,
                            mode: rp.mode,
                            mscale: rp.mscale,
                            sec0,
                            sec1,
                            sec2,
                            sec3,
                        };
                        rec.dispatch(&k4.rope_mrope, &[s.iqn.whole(), table.whole(), pos.whole()], mp.bytes(), groups)?;
                    }
                    None => rec.dispatch(&k.rope, &[s.iqn.whole(), table.whole()], rp.bytes(), groups)?,
                }
                sparse = Some((ix, ixs));
            }
        }

        match sparse {
            Some((ix, ixs)) => {
                // Mask the scores of the blocks each query of the chunk doesn't pick.
                let mask = |rec: &mut Recorder, t0: usize, nt: usize| -> Result<()> {
                    let (dim, block, ih) = (ixs.head_dim, ixs.block, ixs.n_head);
                    let p0 = pos0 + t0;
                    let kv_len = p0 + nt;
                    let n_blocks = kv_len / block;
                    let iq = s.iqn.slice((t0 * ih * dim) as u64 * f, (nt * ih * dim) as u64 * f);
                    let sp = QsaScoreParams {
                        n_tok: nt as u32,
                        pos0: p0 as u32,
                        n_head: ih as u32,
                        dim: dim as u32,
                        n_blocks: n_blocks as u32,
                        block: block as u32,
                        scale: 1.0 / (dim as f32).sqrt(),
                    };
                    rec.dispatch(&k4.qsa_score, &[iq, ix.pool.whole(), s.isc.whole()], sp.bytes(), [n_blocks.div_ceil(64).max(1) as u32, nt as u32, 1])?;
                    let tp = QsaSelectParams { n_tok: nt as u32, pos0: p0 as u32, n_blocks: n_blocks as u32, block: block as u32, top: ixs.top_blocks() as u32 };
                    rec.dispatch(&k4.qsa_select, &[s.isc.whole(), s.ith.whole()], tp.bytes(), [nt as u32, 1, 1])?;
                    let mp = QsaMaskParams {
                        n_tok: nt as u32,
                        n_head: hp.n_head as u32,
                        pos0: p0 as u32,
                        kv_len: kv_len as u32,
                        n_blocks: n_blocks as u32,
                        block: block as u32,
                    };
                    rec.dispatch(&k4.qsa_mask, &[act.scores.whole(), s.isc.whole(), s.ith.whole()], mp.bytes(), [kv_len.div_ceil(256) as u32, nt as u32, 1])
                };
                Self::record_attend(rec, c, hp, a, n, pos0, n_ctx, Some(&mask))?;
            }
            None => Self::record_attend(rec, c, hp, a, n, pos0, n_ctx, None)?,
        }
        Self::record_gated_out(rec, c, k4, hp, a, &s.qg, n, &s.blk, false)
    }

    /// The routed experts into `s.blk`, and the shared expert's output and
    /// gate logit into `s.shx` and `s.sg` (added by [`Shard::q4_combine`]).
    fn q4_moe(rec: &mut Recorder, c: &Ctx, hp: &HParams, q4: &Qwen4, m: &Moe, n: usize) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let (k4, s) = (&q4.k, &q4.s);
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
        rec.fill(s.blk.slice(0, (n * e) as u64 * 4), 0)?;
        let cp = CombineParams { n_tok: n as u32, n: e as u32, k: kx as u32 };
        rec.dispatch(&k.moe_combine, &[s.blk.whole(), ma.down.whole(), ma.wts.whole()], cp.bytes(), groups_1d((n * e) as u64, 256))?;
        // The shared expert reads the same input.
        let fs = hp.n_ff_shexp;
        Self::matmul(rec, k, dummy, q8, sg, &m.gate_sh, &act.cur, &act.gate, n, fs, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &m.up_sh, &act.cur, &act.up, n, fs, None, false)?;
        let gp = GluParams { n: (n * fs) as u32, mode: 0, alpha: 0.0, limit: 0.0 };
        rec.dispatch(&k.glu, &[act.gate.whole(), act.up.whole()], gp.bytes(), groups_1d((n * fs) as u64, 256))?;
        Self::matmul(rec, k, dummy, q8, sg, &m.down_sh, &act.gate, &s.shx, n, e, None, false)?;
        Self::matmul(rec, k, dummy, q8, sg, &m.shared_gate, &act.cur, &s.sg, n, 1, None, false)
    }
}

impl super::Model {
    /// Engram: writes the n-gram table rows of tokens `t0..t0 + n` of
    /// `tokens` (which start at position `pos`; earlier positions come from
    /// the cache) into the input buffer of the device holding the Engram
    /// layer, if the model has one. Image placeholders ([`super::IMAGE_EMBD`])
    /// hash as [`crate::arch::Ple::image_token`], where they stand and as
    /// predecessors. The hash runs here because it needs
    /// 64-bit integers; the rows are read from the memory-mapped table (the
    /// pages a prompt touches stay in the OS cache), dequantised, and
    /// multiplied by the table's scale if it has one (FP8 checkpoints).
    pub(super) fn fill_ple(&mut self, tokens: &[u32], pos: usize, t0: usize, n: usize) -> Result<()> {
        let super::Model { hp, gguf, shards, cache, .. } = self;
        let Some(p) = hp.qwen4.as_ref().and_then(|q| q.ple.as_ref()) else { return Ok(()) };
        let Some(buf) = shards.iter_mut().find_map(|s| s.qwen4.as_mut().and_then(|q| q.s.ple_in.as_mut())) else { return Ok(()) };
        let table = gguf.tensor("per_layer_token_embd.weight").context("the model has Engram keys but no per_layer_token_embd table")?;
        ensure!(table.row_len() as usize == p.head_dim, "per_layer_token_embd rows hold {} values, expected {}", table.row_len(), p.head_dim);
        let scale = match gguf.tensor("per_layer_token_embd.scale") {
            Some(t) => {
                let mut v = vec![0f32; t.n_elements() as usize];
                gguf::dequant::dequantize(t.ty, gguf.tensor_data(t), &mut v)?;
                ensure!(v.len() == 1, "per_layer_token_embd.scale should hold one value");
                v[0]
            }
            None => 1.0,
        };
        let (rb, n_rows, hd, w) = (table.row_bytes() as usize, table.n_rows(), p.head_dim, p.width());
        let data = gguf.tensor_data(table);
        let cache: &[u32] = cache;
        // Image embeddings hash as the model's image token.
        let image = u32::try_from(p.image_token).unwrap_or(u32::MAX);
        let id = |t: u32| if t == super::IMAGE_EMBD { image } else { t };
        let at = |q: usize| -> Option<u32> { if q >= pos { tokens.get(q - pos).copied().map(id) } else { cache.get(q).copied().map(id) } };
        let fill = |t: usize, dst: &mut [u8]| -> Result<()> {
            let q = pos + t;
            let mut rows = Vec::with_capacity(p.n_heads());
            p.rows(id(tokens[t]), |s| q.checked_sub(s).and_then(at), &mut rows);
            let mut v = vec![0f32; hd];
            for (h, &r) in rows.iter().enumerate() {
                ensure!(r < n_rows, "Engram row {r} is outside the table ({n_rows} rows)");
                let r = r as usize;
                gguf::dequant::dequantize(table.ty, &data[r * rb..(r + 1) * rb], &mut v)?;
                for (d, x) in dst[h * hd * 4..(h + 1) * hd * 4].chunks_exact_mut(4).zip(&v) {
                    d.copy_from_slice(&(x * scale).to_le_bytes());
                }
            }
            Ok(())
        };
        let out = &mut buf.mapped_mut().context("Engram input buffer is not mapped")?[..n * w * 4];
        // Rows of a long prompt are scattered over the table: read them on
        // several threads so that the reads from disk overlap.
        let threads = std::thread::available_parallelism().map_or(4, |c| c.get()).min(16);
        let per = n.div_ceil(threads).max(32);
        std::thread::scope(|sc| -> Result<()> {
            let jobs: Vec<_> = out
                .chunks_mut(per * w * 4)
                .enumerate()
                .map(|(j, part)| {
                    let fill = &fill;
                    sc.spawn(move || -> Result<()> {
                        for (i, dst) in part.chunks_exact_mut(w * 4).enumerate() {
                            fill(t0 + j * per + i, dst)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for j in jobs {
                j.join().map_err(|_| anyhow::anyhow!("an Engram reader thread panicked"))??;
            }
            Ok(())
        })?;
        buf.flush(0, (n * w * 4) as u64)
    }
}
