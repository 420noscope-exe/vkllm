//! Z-Image (Turbo): text-to-image with a Qwen3 text encoder, a single-stream
//! diffusion transformer (S3-DiT) and the FLUX.1 VAE decoder, following
//! diffusers' `ZImagePipeline` and `ZImageTransformer2DModel`.
//!
//! The prompt runs through the encoder's first 35 layers (its second to
//! last hidden state). The transformer embeds the caption (RMS norm, linear)
//! and the latent patches (2x2 latent pixels each) separately, refines each
//! stream with two blocks of its own (the caption ones without timestep
//! modulation, so they run once per image), then runs 30 blocks over the
//! joint sequence `[image | caption]`, each stream padded to a multiple of
//! 32 tokens with a learned pad token. Every block is
//!
//! ```text
//! x += tanh(g1) * RMSNorm2(Attention(RMSNorm1(x) * (1 + s1)))
//! x += tanh(g2) * FFNNorm2(SwiGLU(FFNNorm1(x) * (1 + s2)))
//! ```
//!
//! with `s1, g1, s2, g2` from a linear map of the 256-wide timestep
//! embedding (no modulation in the caption refiners). The query and key heads
//! are RMS-normed and rotated with three-axis RoPE (caption position, image
//! row, image column). Turbo is distilled: no classifier-free guidance, Euler
//! steps on the flow (`latents += (sigma_next - sigma) * -v`) with sigmas
//! `linspace(1, 1/steps)` time-shifted by the scheduler config.
//!
//! The model is too big for one 6-8 GB GPU (about 4 GB of text encoder and
//! 7 GB of transformer at 8 bits), so the pieces are placed across devices in
//! pipeline order (see [`ZImage::plan`]): the text encoder, then the transformer
//! blocks (the hidden state is handed from one device to the next through
//! host memory, once per step and device boundary), then the VAE. Timestep
//! work (embedding, per-block modulation) is a few hundred matrix-vector
//! products per image and runs on the CPU.

use std::ops::Range;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::{Buffer, BufferSlice, Device, DeviceInfo, Recorder};

use super::ops::{FlashParams, Mat, Ops, fs};
use super::qwen3::{self, TextEncoder};
use super::tensors::{HostMatrix, ModelFiles};
use super::vae::{self, Decoder};
use super::{Image, ImageRequest, gaussian};
use crate::tokenizer::Tokenizer;

/// Longest prompt in tokens (diffusers' `max_sequence_length`).
const MAX_PROMPT: usize = 512;
/// Both streams are padded to a multiple of this many tokens.
const SEQ_MULTIPLE: usize = 32;
/// Width of the timestep embedding the modulations read.
const ADALN_DIM: usize = 256;
/// Tokens per feed-forward chunk: bounds the scratch of the widest product.
const FFN_CHUNK: usize = 1024;
/// Fraction of a device's free memory the placement fills.
const VRAM_FILL: f64 = 0.85;
/// Image size the placement reserves activations for (pixels per side).
const PLAN_SIDE: usize = 1024;

/// Transformer hyperparameters (`transformer/config.json`).
#[derive(Clone, Debug)]
struct Config {
    dim: usize,
    heads: usize,
    head_dim: usize,
    /// Feed-forward width (`dim / 3 * 8`).
    hidden: usize,
    n_layers: usize,
    n_refiner: usize,
    eps: f32,
    in_ch: usize,
    patch: usize,
    cap_dim: usize,
    axes: Vec<usize>,
    theta: f64,
    t_scale: f32,
}

/// One transformer block's GPU weights.
struct Block {
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    /// `w1` and `w3` stacked: one product gives `[gate | up]` per token.
    w13: Mat,
    w2: Mat,
    norm_q: Buffer,
    norm_k: Buffer,
}

/// A modulated block's host side: the adaLN map and the four RMS norm
/// weights the modulation is folded into.
struct BlockMod {
    ada: HostMatrix,
    ada_bias: Vec<f32>,
    /// attention_norm1, attention_norm2, ffn_norm1, ffn_norm2.
    norms: [Vec<f32>; 4],
}

/// What the first transformer device holds besides its main blocks.
struct Front {
    x_emb: Mat,
    cap_norm: Buffer,
    cap_emb: Mat,
    x_pad: Buffer,
    cap_pad: Buffer,
    noise: Vec<Block>,
    context: Vec<Block>,
    /// The context refiners' (unmodulated) norm weights, 4 * dim per block.
    ctx_norms: Buffer,
}

/// A device and its kernels.
struct Gpu {
    ops: Ops,
    rec: Recorder,
    /// Vulkan device index, for messages.
    index: usize,
}

/// A run of the transformer on one device.
struct Stage {
    /// Index into [`ZImage::gpus`].
    gpu: usize,
    /// Main layers it runs.
    layers: Range<usize>,
    blocks: Vec<Block>,
    front: Option<Front>,
    /// The final layer's projection (last stage only).
    last: Option<Mat>,
    /// Per-step norm weights: 4 * dim per modulated block (the noise
    /// refiners first on the front stage, then `layers`), then on the last
    /// stage 2 * dim for the final layer's adaLN (`[scale | 0]`).
    modv: Buffer,
}

/// Where each part of the model goes, in Vulkan device indices.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The text encoder's device.
    pub encoder: usize,
    /// Whether the text encoder's weights stay loaded; if not, every new
    /// prompt streams them layer by layer (see [`TextEncoder::load_streaming`]).
    pub encoder_resident: bool,
    /// (device, main layers) per transformer stage, in order; the first
    /// also holds the embedders and refiners, the last the final layer.
    pub stages: Vec<(usize, Range<usize>)>,
    /// The VAE decoder's device.
    pub vae: usize,
}

/// A loaded Z-Image pipeline. Load with [`ZImage::load`], then call
/// [`ZImage::generate`].
pub struct ZImage {
    tok: Tokenizer,
    cfg: Config,
    gpus: Vec<Gpu>,
    enc_gpu: usize,
    enc: TextEncoder,
    stages: Vec<Stage>,
    vae_gpu: usize,
    vae: Decoder,
    vae_scale: f32,
    vae_shift: f32,
    /// Timestep MLP (f32): 256 → 1024, SiLU, → 256.
    t1: (HostMatrix, Vec<f32>),
    t2: (HostMatrix, Vec<f32>),
    /// Noise refiners, then main layers.
    mods: Vec<BlockMod>,
    /// The final layer's adaLN (after SiLU), 256 → dim.
    final_ada: (HostMatrix, Vec<f32>),
    sched: Scheduler,
    /// The last prompt and its caption features, reused when it repeats.
    last_caption: Option<(String, Vec<f32>)>,
    /// Where everything went.
    pub plan: Plan,
}

/// The flow-matching sigma schedule (diffusers' `FlowMatchEulerDiscreteScheduler`
/// with Z-Image's `linspace(1, 1/steps)` sigmas).
#[derive(Clone, Copy, Debug)]
struct Scheduler {
    shift: f64,
    dynamic: bool,
}

impl Scheduler {
    /// Sigmas for `steps` steps over `seq_len` image tokens, then 0.
    fn sigmas(self, steps: usize, seq_len: usize) -> Vec<f32> {
        let mut out: Vec<f32> = (0..steps)
            .map(|i| {
                let s = if steps == 1 { 1.0 } else { 1.0 - i as f64 / (steps - 1) as f64 * (1.0 - 1.0 / steps as f64) };
                let shifted = if self.dynamic {
                    // calculate_shift: mu linear in the token count (256 → 0.5, 4096 → 1.15).
                    let mu = 0.5 + (1.15 - 0.5) / (4096.0 - 256.0) * (seq_len as f64 - 256.0);
                    mu.exp() / (mu.exp() + (1.0 / s - 1.0))
                } else {
                    self.shift * s / (1.0 + (self.shift - 1.0) * s)
                };
                shifted as f32
            })
            .collect();
        out.push(0.0);
        out
    }
}

/// Bytes of the GPU weights of a transformer block (`p` the name prefix).
fn block_bytes(files: &ModelFiles, p: &str) -> Result<u64> {
    let mut b = 0;
    for m in ["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"] {
        b += files.linear_bytes(&format!("{p}.{m}"))?;
    }
    Ok(b)
}

/// Activation bytes of one transformer stage for an image of `side`² pixels
/// and a full-length prompt (see [`Act`]).
fn act_bytes(cfg: &Config, side: usize) -> u64 {
    let n_img = (side / 16).pow(2).next_multiple_of(SEQ_MULTIPLE);
    let n = n_img + MAX_PROMPT;
    ((6 * n * cfg.dim + FFN_CHUNK * 2 * cfg.hidden + n * cfg.head_dim + 2 * MAX_PROMPT * cfg.dim) * 4) as u64
}

/// Places the model on `devices` (in the order to fill them): the text
/// encoder, the transformer (embedders and refiners with layer 0) and the
/// VAE, in that order, each device up to [`VRAM_FILL`] of its free memory
/// (with the activations of a [`PLAN_SIDE`]² image on every transformer
/// device). If that doesn't fit, the text encoder streams its layers instead
/// of keeping them (on the device with the most room left), and what still
/// doesn't fit stays on the last device, where it goes to host memory.
/// `encoder`, `front`, `layer`, `fin` and `vae` are the bytes of each part,
/// `act` the activations of a transformer stage.
#[allow(clippy::too_many_arguments)]
fn place(devices: &[(usize, u64)], encoder: u64, front: u64, layer: &[u64], fin: u64, vae: u64, act: u64) -> Plan {
    let cap: Vec<f64> = devices.iter().map(|d| d.1 as f64 * VRAM_FILL).collect();
    // (plan, room left per device, whether something didn't fit) with the
    // encoder resident, or with it left out.
    let attempt = |with_encoder: bool| -> (Plan, Vec<f64>, bool) {
        let mut used = vec![0f64; devices.len()];
        let mut has_tf = vec![false; devices.len()];
        let mut over = false;
        let mut di = 0;
        // Puts `bytes` on the current device, moving on while it doesn't
        // fit (the last device takes everything left); a device's first
        // transformer part also brings the activations.
        let mut put = |bytes: u64, transformer: bool| -> usize {
            loop {
                let extra = if transformer && !has_tf[di] { act as f64 } else { 0.0 };
                let fits = used[di] + bytes as f64 + extra <= cap[di];
                if fits || di + 1 == devices.len() {
                    over |= !fits;
                    used[di] += bytes as f64 + extra;
                    has_tf[di] |= transformer;
                    return di;
                }
                di += 1;
            }
        };
        let enc = if with_encoder { put(encoder, false) } else { 0 };
        let first = put(front + layer.first().copied().unwrap_or(0), true);
        let mut on = vec![first];
        for &b in &layer[1..] {
            on.push(put(b, true));
        }
        let last_dev = put(fin, true);
        if let Some(l) = on.last_mut() {
            // The final layer stays with the last block (it is tiny).
            *l = (*l).max(last_dev);
        }
        let vae_dev = put(vae, false);
        let mut stages: Vec<(usize, Range<usize>)> = Vec::new();
        for (i, &d) in on.iter().enumerate() {
            match stages.last_mut() {
                Some((sd, r)) if *sd == devices[d].0 => r.end = i + 1,
                _ => stages.push((devices[d].0, i..i + 1)),
            }
        }
        let room: Vec<f64> = cap.iter().zip(&used).map(|(c, u)| c - u).collect();
        (Plan { encoder: devices[enc].0, encoder_resident: with_encoder, stages, vae: devices[vae_dev].0 }, room, over)
    };
    let (plan, _, over) = attempt(true);
    if !over {
        return plan;
    }
    let (mut plan, room, _) = attempt(false);
    let most = (0..devices.len()).max_by(|&a, &b| room[a].total_cmp(&room[b])).unwrap_or(0);
    plan.encoder = devices[most].0;
    plan
}

/// `y = W x + b` on the host for every `x` in `xs` (W in any format
/// [`gguf::dequant`] decodes), row by row.
fn host_gemv(w: &HostMatrix, bias: &[f32], xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let rb = w.data.len() / w.m;
    let mut out = vec![vec![0f32; w.m]; xs.len()];
    let mut row = vec![0f32; w.k];
    for r in 0..w.m {
        gguf::dequant::dequantize(w.ty, &w.data[r * rb..(r + 1) * rb], &mut row)?;
        for (o, x) in out.iter_mut().zip(xs) {
            o[r] = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + bias.get(r).copied().unwrap_or(0.0);
        }
    }
    Ok(out)
}

fn silu(v: &mut [f32]) {
    for x in v {
        *x /= 1.0 + (-*x).exp();
    }
}

/// Per-stage activations for `n` joint tokens (`n_img` image tokens first).
struct Act {
    h: Buffer,
    cur: Buffer,
    /// q, k, v side by side (`n * dim` each); the SwiGLU output of a
    /// feed-forward chunk reuses it.
    qkv: Buffer,
    att: Buffer,
    /// `[gate | up]` for FFN_CHUNK tokens.
    ff: Buffer,
    /// cos/sin table of the joint sequence.
    rope: Buffer,
}

impl Act {
    fn new(ops: &Ops, cfg: &Config, n: usize) -> Result<Act> {
        let d = cfg.dim;
        Ok(Act {
            h: ops.buffer(n * d)?,
            cur: ops.buffer(n * d)?,
            qkv: ops.buffer(3 * n * d)?,
            att: ops.buffer(n * d)?,
            ff: ops.buffer(FFN_CHUNK.min(n) * 2 * cfg.hidden)?,
            rope: ops.buffer(n * cfg.head_dim)?,
        })
    }
}

/// Runs `b` over `rows` tokens of `x` (in place). `norms` holds the four RMS
/// norm weights (modulation folded in), `tab` the RoPE rows of these tokens
/// (`tab_tokens` rows of cos, then as many of sin).
#[allow(clippy::too_many_arguments)]
fn block(ops: &Ops, rec: &mut Recorder, cfg: &Config, b: &Block, a: &Act, x: BufferSlice, rows: usize, norms: BufferSlice, tab: BufferSlice, tab_tokens: usize) -> Result<()> {
    let (d, hd, heads, eps) = (cfg.dim, cfg.head_dim, cfg.heads, cfg.eps);
    let nw = |i: usize| norms.sub((i * d * 4) as u64, (d * 4) as u64);
    let cur = fs(&a.cur, 0, rows * d);
    let q = fs(&a.qkv, 0, rows * d);
    let k = fs(&a.qkv, rows * d, rows * d);
    let v = fs(&a.qkv, 2 * rows * d, rows * d);
    let att = fs(&a.att, 0, rows * d);
    // Attention.
    ops.rms_norm(rec, x, nw(0), cur, rows, d, eps)?;
    ops.matmul(rec, &b.q, cur, q, rows, d, 0, false)?;
    ops.matmul(rec, &b.k, cur, k, rows, d, 0, false)?;
    ops.matmul(rec, &b.v, cur, v, rows, d, 0, false)?;
    ops.rms_norm(rec, q, b.norm_q.whole(), q, rows * heads, hd, eps)?;
    ops.rms_norm(rec, k, b.norm_k.whole(), k, rows * heads, hd, eps)?;
    ops.rope(rec, q, tab, rows, heads, hd, d, 0, tab_tokens)?;
    ops.rope(rec, k, tab, rows, heads, hd, d, 0, tab_tokens)?;
    let p = FlashParams {
        n_q: rows as u32,
        n_kv: rows as u32,
        n_head: heads as u32,
        n_head_kv: heads as u32,
        q_stride: d as u32,
        kv_stride: d as u32,
        o_stride: d as u32,
        causal: 0,
        valid: rows as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        q0: 0,
        ..Default::default()
    };
    ops.attention(rec, q, k, v, att, p, hd)?;
    ops.matmul(rec, &b.out, att, cur, rows, d, 0, false)?;
    ops.rms_norm_add(rec, cur, nw(1), x, rows, d, eps)?;
    // Feed-forward, in chunks of tokens.
    ops.rms_norm(rec, x, nw(2), cur, rows, d, eps)?;
    let mut t0 = 0;
    while t0 < rows {
        let nt = FFN_CHUNK.min(rows - t0);
        let ff = fs(&a.ff, 0, nt * 2 * cfg.hidden);
        let hid = fs(&a.qkv, 0, nt * cfg.hidden);
        ops.matmul(rec, &b.w13, fs(&a.cur, t0 * d, nt * d), ff, nt, 2 * cfg.hidden, 0, false)?;
        ops.swiglu(rec, ff, hid, nt, cfg.hidden, 2 * cfg.hidden, cfg.hidden, 0)?;
        ops.matmul(rec, &b.w2, hid, fs(&a.att, t0 * d, nt * d), nt, d, 0, false)?;
        t0 += nt;
    }
    ops.rms_norm_add(rec, att, nw(3), x, rows, d, eps)
}

impl ZImage {
    /// Plans where the parts of the model in `files` go on `devices` (in
    /// the order to fill them); see `place`.
    pub fn plan(files: &ModelFiles, devices: &[&DeviceInfo]) -> Result<Plan> {
        ensure!(!devices.is_empty(), "no usable Vulkan device");
        let cfg = Self::config(files)?;
        let enc_layers = Self::encoder_layers(files)?;
        let encoder = qwen3::weight_bytes(files, enc_layers)?;
        let mut front = files.linear_bytes("transformer/cap_embedder.1")? + files.linear_bytes(&format!("transformer/all_x_embedder.{}-1", cfg.patch))?;
        for r in 0..cfg.n_refiner {
            front += block_bytes(files, &format!("transformer/noise_refiner.{r}"))?;
            front += block_bytes(files, &format!("transformer/context_refiner.{r}"))?;
        }
        let layers = (0..cfg.n_layers).map(|l| block_bytes(files, &format!("transformer/layers.{l}"))).collect::<Result<Vec<_>>>()?;
        let fin = files.linear_bytes(&format!("transformer/all_final_layer.{}-1.linear", cfg.patch))?;
        let vae = vae::weight_bytes(files) + vae::scratch_bytes(files);
        let devs: Vec<(usize, u64)> = devices.iter().map(|d| (d.index, d.device_local_available())).collect();
        Ok(place(&devs, encoder, front, &layers, fin, vae, act_bytes(&cfg, PLAN_SIDE)))
    }

    fn config(files: &ModelFiles) -> Result<Config> {
        let tc = files.json("transformer/config.json")?;
        let u = |k: &str| tc[k].as_u64().map(|x| x as usize).with_context(|| format!("transformer config has no {k}"));
        let dim = u("dim")?;
        let heads = u("n_heads")?;
        ensure!(u("n_kv_heads")? == heads, "grouped-query attention in the transformer is not supported");
        let first = |k: &str| tc[k].as_array().and_then(|a| a.first()).and_then(|v| v.as_u64()).map(|v| v as usize);
        let patch = first("all_patch_size").unwrap_or(2);
        ensure!(first("all_f_patch_size").unwrap_or(1) == 1, "only single-frame patches are supported");
        let axes: Vec<usize> = tc["axes_dims"].as_array().context("transformer config has no axes_dims")?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
        ensure!(axes.iter().sum::<usize>() == dim / heads && axes.len() == 3, "RoPE axes don't cover the head");
        let w1 = files.tensor("transformer/layers.0.feed_forward.w1.weight")?;
        Ok(Config {
            dim,
            heads,
            head_dim: dim / heads,
            hidden: w1.shape[0],
            n_layers: u("n_layers")?,
            n_refiner: u("n_refiner_layers")?,
            eps: tc["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            in_ch: u("in_channels")?,
            patch,
            cap_dim: u("cap_feat_dim")?,
            axes,
            theta: tc["rope_theta"].as_f64().unwrap_or(256.0),
            t_scale: tc["t_scale"].as_f64().unwrap_or(1000.0) as f32,
        })
    }

    /// Encoder layers to load: up to the second to last hidden state.
    fn encoder_layers(files: &ModelFiles) -> Result<usize> {
        let ec = files.json("text_encoder/config.json")?;
        let n = ec["num_hidden_layers"].as_u64().context("text encoder config has no num_hidden_layers")? as usize;
        Ok(n - 1)
    }

    /// Loads the model onto `devices` as `plan` says (every device the plan
    /// names must be among them).
    pub fn load(devices: &[Device], files: &ModelFiles, plan: Plan) -> Result<ZImage> {
        let t0 = Instant::now();
        let cfg = Self::config(files)?;
        let tok_json = files.json("tokenizer/tokenizer.json")?;
        let tok = Tokenizer::from_hf_json(&tok_json, "qwen2")?;
        // One Gpu per device the plan uses, in first-use order.
        let mut gpus: Vec<Gpu> = Vec::new();
        let gpu_of = |index: usize, gpus: &mut Vec<Gpu>| -> Result<usize> {
            if let Some(i) = gpus.iter().position(|g| g.index == index) {
                return Ok(i);
            }
            let dev = devices.iter().find(|d| d.info().index == index).with_context(|| format!("device {index} is not open"))?;
            gpus.push(Gpu { ops: Ops::new(dev)?, rec: dev.recorder()?, index });
            Ok(gpus.len() - 1)
        };
        let tp = |s: &str| format!("transformer/{s}");
        let d = cfg.dim;

        // Text encoder.
        let enc_gpu = gpu_of(plan.encoder, &mut gpus)?;
        let enc = {
            let g = &mut gpus[enc_gpu];
            let n = Self::encoder_layers(files)?;
            if plan.encoder_resident { TextEncoder::load(&mut g.ops, &mut g.rec, files, n)? } else { TextEncoder::load_streaming(&mut g.ops, &mut g.rec, files, n)? }
        };
        ensure!(enc.dim == cfg.cap_dim, "text encoder width {} is not the transformer's caption width {}", enc.dim, cfg.cap_dim);

        // Transformer stages.
        let load_block = |g: &mut Gpu, p: &str| -> Result<Block> {
            let (ops, rec) = (&mut g.ops, &mut g.rec);
            let w1 = files.linear(&format!("{p}.feed_forward.w1"))?;
            let w3 = files.linear(&format!("{p}.feed_forward.w3"))?;
            ensure!(w1.ty == w3.ty && w1.k == w3.k, "{p}: w1 and w3 differ in format");
            let w13 = HostMatrix { ty: w1.ty, m: w1.m + w3.m, k: w1.k, data: [w1.data, w3.data].concat() };
            Ok(Block {
                q: ops.load_mat(rec, files, &format!("{p}.attention.to_q"))?,
                k: ops.load_mat(rec, files, &format!("{p}.attention.to_k"))?,
                v: ops.load_mat(rec, files, &format!("{p}.attention.to_v"))?,
                out: ops.load_mat(rec, files, &format!("{p}.attention.to_out.0"))?,
                w13: ops.upload_mat(rec, &w13, None)?,
                w2: ops.load_mat(rec, files, &format!("{p}.feed_forward.w2"))?,
                norm_q: ops.norm_vec(rec, files, &format!("{p}.attention.norm_q.weight"))?,
                norm_k: ops.norm_vec(rec, files, &format!("{p}.attention.norm_k.weight"))?,
            })
        };
        let norms = |p: &str| -> Result<[Vec<f32>; 4]> {
            Ok([
                files.f32(&format!("{p}.attention_norm1.weight"))?,
                files.f32(&format!("{p}.attention_norm2.weight"))?,
                files.f32(&format!("{p}.ffn_norm1.weight"))?,
                files.f32(&format!("{p}.ffn_norm2.weight"))?,
            ])
        };
        let block_mod = |p: &str| -> Result<BlockMod> {
            let ada = files.linear(&format!("{p}.adaLN_modulation.0"))?;
            ensure!(ada.m == 4 * d && ada.k == ADALN_DIM, "{p}: unexpected modulation shape {}x{}", ada.m, ada.k);
            Ok(BlockMod { ada, ada_bias: files.f32(&format!("{p}.adaLN_modulation.0.bias"))?, norms: norms(p)? })
        };
        let mut stages = Vec::new();
        let mut mods = Vec::new();
        for r in 0..cfg.n_refiner {
            mods.push(block_mod(&tp(&format!("noise_refiner.{r}")))?);
        }
        let n_stages = plan.stages.len();
        for (si, (dev, layers)) in plan.stages.iter().enumerate() {
            let gi = gpu_of(*dev, &mut gpus)?;
            let g = &mut gpus[gi];
            let front = if si == 0 {
                let x_name = tp(&format!("all_x_embedder.{}-1", cfg.patch));
                let mut ctx_norms = Vec::with_capacity(4 * d * cfg.n_refiner);
                let mut context = Vec::new();
                let mut noise = Vec::new();
                for r in 0..cfg.n_refiner {
                    noise.push(load_block(g, &tp(&format!("noise_refiner.{r}")))?);
                    let p = tp(&format!("context_refiner.{r}"));
                    context.push(load_block(g, &p)?);
                    ctx_norms.extend(norms(&p)?.concat());
                }
                Some(Front {
                    x_emb: g.ops.load_mat(&mut g.rec, files, &x_name)?,
                    cap_norm: g.ops.norm_vec(&mut g.rec, files, &tp("cap_embedder.0.weight"))?,
                    cap_emb: g.ops.load_mat(&mut g.rec, files, &tp("cap_embedder.1"))?,
                    x_pad: g.ops.norm_vec(&mut g.rec, files, &tp("x_pad_token"))?,
                    cap_pad: g.ops.norm_vec(&mut g.rec, files, &tp("cap_pad_token"))?,
                    noise,
                    context,
                    ctx_norms: g.ops.upload_f32(&mut g.rec, &ctx_norms)?,
                })
            } else {
                None
            };
            let mut blocks = Vec::new();
            for l in layers.clone() {
                let p = tp(&format!("layers.{l}"));
                blocks.push(load_block(g, &p)?);
                mods.push(block_mod(&p)?);
            }
            let last = if si + 1 == n_stages { Some(g.ops.load_mat(&mut g.rec, files, &tp(&format!("all_final_layer.{}-1.linear", cfg.patch)))?) } else { None };
            let slots = if si == 0 { cfg.n_refiner } else { 0 } + layers.len();
            let modv = g.ops.buffer(slots * 4 * d + if last.is_some() { 2 * d } else { 0 })?;
            stages.push(Stage { gpu: gi, layers: layers.clone(), blocks, front, last, modv });
        }
        ensure!(stages.last().is_some_and(|s| s.layers.end == cfg.n_layers), "the plan does not cover every layer");
        let host_lin = |name: &str| -> Result<(HostMatrix, Vec<f32>)> { Ok((files.linear(name)?, files.f32(&format!("{name}.bias"))?)) };
        let t1 = host_lin(&tp("t_embedder.mlp.0"))?;
        let t2 = host_lin(&tp("t_embedder.mlp.2"))?;
        let final_ada = host_lin(&tp(&format!("all_final_layer.{}-1.adaLN_modulation.1", cfg.patch)))?;
        ensure!(t1.0.k == ADALN_DIM && t2.0.m == ADALN_DIM && final_ada.0.m == d, "unexpected timestep embedding shapes");

        // VAE decoder.
        let vae_gpu = gpu_of(plan.vae, &mut gpus)?;
        let vc = files.json("vae/config.json")?;
        let vae = {
            let g = &mut gpus[vae_gpu];
            Decoder::load(&mut g.ops, &mut g.rec, files, vc["use_post_quant_conv"].as_bool().unwrap_or(false))?
        };
        ensure!(vae.latent_ch == cfg.in_ch, "VAE latents ({}) don't match the transformer input ({})", vae.latent_ch, cfg.in_ch);
        let sc = files.json("scheduler/scheduler_config.json")?;
        let sched = Scheduler { shift: sc["shift"].as_f64().unwrap_or(3.0), dynamic: sc["use_dynamic_shifting"].as_bool().unwrap_or(false) };
        if std::env::var_os("VKLLM_VERBOSE").is_some() {
            runlog::note!("z-image loaded in {:.1}s: {plan:?}", t0.elapsed().as_secs_f64());
            for g in &gpus {
                let (dv, host) = g.ops.weight_bytes.get();
                runlog::note!("  device {}: {:.2} GB of weights in VRAM, {:.2} GB in host memory", g.index, dv as f64 / 1e9, host as f64 / 1e9);
            }
        }
        Ok(ZImage {
            tok,
            gpus,
            enc_gpu,
            enc,
            stages,
            vae_gpu,
            vae,
            vae_scale: vc["scaling_factor"].as_f64().unwrap_or(0.3611) as f32,
            vae_shift: vc["shift_factor"].as_f64().unwrap_or(0.1159) as f32,
            t1,
            t2,
            mods,
            final_ada,
            sched,
            last_caption: None,
            plan,
            cfg,
        })
    }

    /// Bytes of weights each device holds: (Vulkan index, in VRAM, in host memory).
    pub fn memory(&self) -> Vec<(usize, u64, u64)> {
        self.gpus.iter().map(|g| (g.index, g.ops.weight_bytes.get().0, g.ops.weight_bytes.get().1)).collect()
    }

    /// Generates an image. `progress(step, steps)` is called after each denoising step.
    pub fn generate(&mut self, req: &ImageRequest, progress: &mut dyn FnMut(usize, usize)) -> Result<Image> {
        ensure!(req.width >= 64 && req.height >= 64 && req.width <= 2048 && req.height <= 2048, "image size must be 64..2048 pixels");
        let cfg = self.cfg.clone();
        let (d, ps) = (cfg.dim, cfg.patch);
        // Latent patches are 16 x 16 pixels (8x VAE, 2x2 patches).
        let (w, h) = ((req.width + 8) / 16 * 16, (req.height + 8) / 16 * 16);
        let steps = req.steps.clamp(1, 100);
        let (pw, ph) = (w / 16, h / 16);
        let n_img = pw * ph;
        let n_img_p = n_img.next_multiple_of(SEQ_MULTIPLE);
        let pd = ps * ps * cfg.in_ch;

        // Prompt → caption features (the encoder's second to last hidden state).
        let t0 = Instant::now();
        let text = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", req.prompt);
        let mut ids = self.tok.encode(&text, false, true);
        ids.truncate(MAX_PROMPT);
        let n_cap = ids.len().max(1);
        let n_cap_p = n_cap.next_multiple_of(SEQ_MULTIPLE);
        let n = n_img_p + n_cap_p;
        let cap = match &self.last_caption {
            Some((p, c)) if p == req.prompt => c.clone(),
            _ => {
                let g = &mut self.gpus[self.enc_gpu];
                let out = g.ops.buffer(n_cap * cfg.cap_dim)?;
                let last = self.enc.n_layers() - 1;
                self.enc.run(&mut g.ops, &mut g.rec, &ids, n_cap, &mut |_, rec, li, x| {
                    if li == last {
                        rec.copy(fs(x, 0, n_cap * cfg.cap_dim), out.whole())?;
                    }
                    Ok(())
                })?;
                let c = g.ops.read(&mut g.rec, &out, 0, n_cap * cfg.cap_dim)?;
                g.ops.report("text encoder");
                self.last_caption = Some((req.prompt.to_owned(), c.clone()));
                c
            }
        };

        // RoPE table of the joint sequence [image | caption]: image tokens at
        // (n_cap_p + 1, row, column), image padding at 0, caption token i at (1 + i, 0, 0).
        let half = cfg.head_dim / 2;
        let mut ids3: Vec<[usize; 3]> = Vec::with_capacity(n);
        for y in 0..ph {
            for x in 0..pw {
                ids3.push([n_cap_p + 1, y, x]);
            }
        }
        ids3.resize(n_img_p, [0, 0, 0]);
        ids3.extend((0..n_cap_p).map(|i| [1 + i, 0, 0]));
        let mut tab = vec![0f32; 2 * n * half];
        for (t, id) in ids3.iter().enumerate() {
            let mut p = 0;
            for (a, &ad) in cfg.axes.iter().enumerate() {
                for i in 0..ad / 2 {
                    let freq = 1.0 / cfg.theta.powf(2.0 * i as f64 / ad as f64);
                    let ang = (id[a] as f64 * freq) as f32;
                    tab[t * half + p] = ang.cos();
                    tab[n * half + t * half + p] = ang.sin();
                    p += 1;
                }
            }
        }

        // Timestep work on the host: sigmas, embeddings, every block's norm weights per step.
        let sigmas = self.sched.sigmas(steps, n_img);
        let temb: Vec<Vec<f32>> = {
            let half_f = ADALN_DIM / 2;
            let freqs: Vec<Vec<f32>> = sigmas[..steps]
                .iter()
                .map(|&s| {
                    let t = (1.0 - s) * cfg.t_scale;
                    let mut e = vec![0f32; ADALN_DIM];
                    for i in 0..half_f {
                        let arg = t * (-(10000f32).ln() * i as f32 / half_f as f32).exp();
                        e[i] = arg.cos();
                        e[half_f + i] = arg.sin();
                    }
                    e
                })
                .collect();
            let mut h1 = host_gemv(&self.t1.0, &self.t1.1, &freqs)?;
            h1.iter_mut().for_each(|v| silu(v));
            host_gemv(&self.t2.0, &self.t2.1, &h1)?
        };
        // mods[step][block] = [an1 * (1 + s1) | an2 * tanh(g1) | fn1 * (1 + s2) | fn2 * tanh(g2)].
        let per_block: Vec<Vec<Vec<f32>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = self
                .mods
                .iter()
                .map(|m| {
                    let temb = &temb;
                    sc.spawn(move || -> Result<Vec<Vec<f32>>> {
                        let raw = host_gemv(&m.ada, &m.ada_bias, temb)?;
                        Ok(raw
                            .iter()
                            .map(|r| {
                                let mut v = Vec::with_capacity(4 * d);
                                for (i, nw) in m.norms.iter().enumerate() {
                                    let r = &r[i * d..(i + 1) * d];
                                    v.extend(nw.iter().zip(r).map(|(w, x)| if i % 2 == 0 { w * (1.0 + x) } else { w * x.tanh() }));
                                }
                                v
                            })
                            .collect())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("modulation thread panicked")).collect::<Result<Vec<_>>>()
        })?;
        let final_scale = {
            let mut c = temb.clone();
            c.iter_mut().for_each(|v| silu(v));
            host_gemv(&self.final_ada.0, &self.final_ada.1, &c)?
        };
        let encode_time = t0.elapsed().as_secs_f64();

        // Per-stage activations and tables.
        let t1 = Instant::now();
        let mut acts = Vec::new();
        for s in &self.stages {
            let g = &mut self.gpus[s.gpu];
            let a = Act::new(&g.ops, &cfg, n)?;
            g.ops.write(&mut g.rec, &a.rope, 0, &tab)?;
            acts.push(a);
        }
        // Front: caption embedding and the context refiners, once per image.
        let lat_buf;
        let capr;
        {
            let s = &self.stages[0];
            let f = s.front.as_ref().expect("first stage holds the embedders");
            let a = &acts[0];
            let g = &mut self.gpus[s.gpu];
            capr = g.ops.buffer(n_cap_p * d)?;
            lat_buf = g.ops.buffer(n_img * pd)?;
            let capin = g.ops.upload_f32(&mut g.rec, &cap)?;
            let (ops, rec) = (&g.ops, &mut g.rec);
            ops.begin(rec)?;
            let capn = fs(&a.att, 0, n_cap * cfg.cap_dim);
            ops.rms_norm(rec, capin.whole(), f.cap_norm.whole(), capn, n_cap, cfg.cap_dim, cfg.eps)?;
            ops.matmul(rec, &f.cap_emb, capn, fs(&capr, 0, n_cap * d), n_cap, d, 0, false)?;
            for i in n_cap..n_cap_p {
                rec.copy(f.cap_pad.whole(), fs(&capr, i * d, d))?;
            }
            let tab_cap = fs(&a.rope, n_img_p * half, (n - n_img_p) * half + n * half);
            for (r, b) in f.context.iter().enumerate() {
                block(ops, rec, &cfg, b, a, capr.whole(), n_cap_p, fs(&f.ctx_norms, r * 4 * d, 4 * d), tab_cap, n)?;
            }
            rec.submit_and_wait()?;
        }

        let mut lat = gaussian(req.seed, n_img * pd);
        for i in 0..steps {
            // Norm weights of every stage's blocks for this step.
            let mut b0 = 0;
            for (si, s) in self.stages.iter().enumerate() {
                let n_mod = if si == 0 { cfg.n_refiner } else { 0 } + s.layers.len();
                let mut v: Vec<f32> = per_block[b0..b0 + n_mod].iter().flat_map(|b| b[i].iter().copied()).collect();
                b0 += n_mod;
                if s.last.is_some() {
                    v.extend(&final_scale[i]);
                    v.extend(std::iter::repeat_n(0.0, d));
                }
                let g = &mut self.gpus[s.gpu];
                g.ops.write(&mut g.rec, &s.modv, 0, &v)?;
            }
            let mut vel = Vec::new();
            for (si, s) in self.stages.iter().enumerate() {
                let a = &acts[si];
                let g = &mut self.gpus[s.gpu];
                g.ops.set_stage(|| format!("denoising step {} on device {}", i + 1, g.index));
                if si == 0 {
                    g.ops.write(&mut g.rec, &lat_buf, 0, &lat)?;
                }
                let (ops, rec) = (&g.ops, &mut g.rec);
                ops.begin(rec)?;
                let mut slot = 0;
                if let Some(f) = &s.front {
                    // Image tokens: patch embedding, pad tokens, the noise refiners.
                    ops.matmul(rec, &f.x_emb, lat_buf.whole(), fs(&a.h, 0, n_img * d), n_img, d, 0, false)?;
                    for t in n_img..n_img_p {
                        rec.copy(f.x_pad.whole(), fs(&a.h, t * d, d))?;
                    }
                    let tab_img = fs(&a.rope, 0, n * half + n_img_p * half);
                    for b in &f.noise {
                        block(ops, rec, &cfg, b, a, fs(&a.h, 0, n_img_p * d), n_img_p, fs(&s.modv, slot * 4 * d, 4 * d), tab_img, n)?;
                        slot += 1;
                    }
                    rec.copy(fs(&capr, 0, n_cap_p * d), fs(&a.h, n_img_p * d, n_cap_p * d))?;
                }
                for b in &s.blocks {
                    block(ops, rec, &cfg, b, a, fs(&a.h, 0, n * d), n, fs(&s.modv, slot * 4 * d, 4 * d), a.rope.whole(), n)?;
                    slot += 1;
                }
                if let Some(lin) = &s.last {
                    // Final layer on the image tokens: LayerNorm * (1 + scale), projection.
                    ops.ln_mod(rec, fs(&a.h, 0, n_img * d), fs(&s.modv, slot * 4 * d, 2 * d), fs(&a.cur, 0, n_img * d), n_img, d, 0, d)?;
                    ops.matmul(rec, lin, fs(&a.cur, 0, n_img * d), fs(&a.att, 0, n_img * pd), n_img, pd, 0, false)?;
                }
                rec.submit_and_wait()?;
                if s.last.is_some() {
                    vel = g.ops.read(&mut g.rec, &a.att, 0, n_img * pd)?;
                } else {
                    // Hand the hidden state to the next device.
                    let hs = g.ops.read(&mut g.rec, &a.h, 0, n * d)?;
                    let next = &self.stages[si + 1];
                    let gn = &mut self.gpus[next.gpu];
                    gn.ops.write(&mut gn.rec, &acts[si + 1].h, 0, &hs)?;
                }
                self.gpus[s.gpu].ops.report(&format!("step {} on device {}", i + 1, self.gpus[s.gpu].index));
            }
            // Euler step: the model predicts -velocity.
            let dt = sigmas[i] - sigmas[i + 1];
            for (l, v) in lat.iter_mut().zip(&vel) {
                *l += dt * v;
            }
            progress(i + 1, steps);
        }
        drop(acts);
        let denoise_time = t1.elapsed().as_secs_f64();

        // Unpatchify (feature (py * 2 + px) * C + c → latent pixel (2y + py, 2x + px)), unscale, decode.
        let t2 = Instant::now();
        let (lh, lw) = (ps * ph, ps * pw);
        let lc = cfg.in_ch;
        let mut z = vec![0f32; lh * lw * lc];
        for y in 0..ph {
            for x in 0..pw {
                let tok = y * pw + x;
                for f in 0..pd {
                    let (py, px, c) = (f / (ps * lc), (f / lc) % ps, f % lc);
                    z[((ps * y + py) * lw + ps * x + px) * lc + c] = lat[tok * pd + f] / self.vae_scale + self.vae_shift;
                }
            }
        }
        let g = &mut self.gpus[self.vae_gpu];
        let rgb = self.vae.decode(&mut g.ops, &mut g.rec, &z, lh, lw)?;
        g.ops.report("vae decode");
        let decode_time = t2.elapsed().as_secs_f64();
        Ok(Image { width: w, height: h, rgb, encode_time, denoise_time, decode_time })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmas_match_diffusers() {
        // shift 3, static: 3s / (1 + 2s) of linspace(1, 1/steps).
        let s = Scheduler { shift: 3.0, dynamic: false }.sigmas(4, 4096);
        let want = [1.0, 0.75, 0.5, 0.25].map(|x: f64| 3.0 * x / (1.0 + 2.0 * x));
        assert_eq!(s.len(), 5);
        for (a, b) in s.iter().zip(want) {
            assert!((*a as f64 - b).abs() < 1e-6, "{s:?}");
        }
        assert_eq!(s[4], 0.0);
    }

    #[test]
    fn placement_fills_devices_in_order() {
        const GB: u64 = 1 << 30;
        // 4 GB encoder, 1 GB front, 30 layers of 0.2 GB, 0.5 GB VAE, 0.5 GB activations.
        let layers = vec![GB / 5; 30];
        // One big device holds everything.
        let p = place(&[(0, 24 * GB)], 4 * GB, GB, &layers, 1 << 20, GB / 2, GB / 2);
        assert_eq!(p, Plan { encoder: 0, encoder_resident: true, stages: vec![(0, 0..30)], vae: 0 });
        // Two 8 GB devices: encoder and the first layers on one, the rest and the VAE on the other.
        let p = place(&[(2, 8 * GB), (3, 8 * GB)], 4 * GB, GB, &layers, 1 << 20, GB / 2, GB / 2);
        assert_eq!(p.encoder, 2);
        assert_eq!(p.stages.len(), 2);
        assert_eq!(p.stages[0].0, 2);
        assert_eq!(p.stages[1], (3, p.stages[0].1.end..30));
        // 8 GB * 0.85 = 6.8 GB: 4 encoder + 0.5 activations + 1 front leaves 1.3 GB, 6 layers of 0.2.
        assert_eq!(p.stages[0].1, 0..6, "{p:?}");
        assert_eq!(p.vae, 3);
        assert!(p.encoder_resident);
        // Too small for everything: the encoder streams, the rest stays on the last device.
        let p = place(&[(0, 2 * GB)], 4 * GB, GB, &layers, 1 << 20, GB / 2, GB / 2);
        assert_eq!(p, Plan { encoder: 0, encoder_resident: false, stages: vec![(0, 0..30)], vae: 0 });
        // Room for the transformer but not the encoder: it streams on the emptiest device.
        let p = place(&[(4, 9 * GB), (5, 3 * GB)], 4 * GB, GB, &layers, 1 << 20, GB / 2, GB / 2);
        assert_eq!(p, Plan { encoder: 5, encoder_resident: false, stages: vec![(4, 0..30)], vae: 5 });
    }

    /// One transformer block (small width, f32 weights) on the GPU against
    /// f64 CPU math, over more tokens than one feed-forward chunk and with a
    /// RoPE table slice that doesn't start at row 0. Skipped without a device.
    #[test]
    fn block_matches_cpu() {
        let Ok(inst) = gpu::Instance::new(false) else { return };
        let Ok(infos) = inst.devices() else { return };
        let Some(info) = (match std::env::var("VKLLM_TEST_DEVICE") {
            Ok(i) => infos.iter().find(|d| d.index == i.parse::<usize>().unwrap()),
            Err(_) => infos.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()).or_else(|| infos.iter().find(|d| d.unsupported.is_none())),
        }) else {
            return;
        };
        let dev = Device::new(&inst, info).unwrap();
        let mut ops = Ops::new(&dev).unwrap();
        let mut rec = dev.recorder().unwrap();
        let (d, heads, hidden, rows, skip) = (256usize, 2usize, 384usize, FFN_CHUNK + 76, 40usize);
        let cfg = Config { dim: d, heads, head_dim: 128, hidden, n_layers: 1, n_refiner: 0, eps: 1e-5, in_ch: 16, patch: 2, cap_dim: d, axes: vec![32, 48, 48], theta: 256.0, t_scale: 1000.0 };
        let mut seed = 0x2545_f491u64;
        let mut rnd = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let hm = |m: usize, k: usize, v: &[f32]| HostMatrix { ty: gguf::GgmlType::F32, m, k, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let ws = 1.0 / (d as f32).sqrt();
        let (wq, wk, wv, wo) = (rnd(d * d, ws), rnd(d * d, ws), rnd(d * d, ws), rnd(d * d, ws));
        let w13 = rnd(2 * hidden * d, ws);
        let w2 = rnd(d * hidden, 1.0 / (hidden as f32).sqrt());
        let (nq, nk) = (rnd(128, 0.5).iter().map(|x| 1.0 + x).collect::<Vec<_>>(), rnd(128, 0.5).iter().map(|x| 1.0 + x).collect::<Vec<_>>());
        let norms: Vec<f32> = rnd(4 * d, 0.5).iter().map(|x| 1.0 + x).collect();
        let x0 = rnd(rows * d, 1.0);
        // RoPE table for skip + rows tokens; the block reads the rows from `skip` on.
        let n_tab = skip + rows;
        let half = 64;
        let mut tab = vec![0f32; 2 * n_tab * half];
        for t in 0..n_tab {
            for i in 0..half {
                let ang = (t as f32 * 0.37 + i as f32 * 0.11).sin() * 3.0;
                tab[t * half + i] = ang.cos();
                tab[n_tab * half + t * half + i] = ang.sin();
            }
        }
        let b = Block {
            q: ops.upload_mat(&mut rec, &hm(d, d, &wq), None).unwrap(),
            k: ops.upload_mat(&mut rec, &hm(d, d, &wk), None).unwrap(),
            v: ops.upload_mat(&mut rec, &hm(d, d, &wv), None).unwrap(),
            out: ops.upload_mat(&mut rec, &hm(d, d, &wo), None).unwrap(),
            w13: ops.upload_mat(&mut rec, &hm(2 * hidden, d, &w13), None).unwrap(),
            w2: ops.upload_mat(&mut rec, &hm(d, hidden, &w2), None).unwrap(),
            norm_q: ops.upload_f32(&mut rec, &nq).unwrap(),
            norm_k: ops.upload_f32(&mut rec, &nk).unwrap(),
        };
        let a = Act::new(&ops, &cfg, rows).unwrap();
        let tab_buf = ops.upload_f32(&mut rec, &tab).unwrap();
        let norm_buf = ops.upload_f32(&mut rec, &norms).unwrap();
        let xb = ops.upload_f32(&mut rec, &x0).unwrap();
        ops.begin(&mut rec).unwrap();
        let tab_slice = fs(&tab_buf, skip * half, n_tab * half + rows * half);
        block(&ops, &mut rec, &cfg, &b, &a, xb.whole(), rows, norm_buf.whole(), tab_slice, n_tab).unwrap();
        rec.submit_and_wait().unwrap();
        let got = ops.read(&mut rec, &xb, 0, rows * d).unwrap();

        // CPU reference in f64.
        let rms = |v: &[f64], w: &[f32]| -> Vec<f64> {
            let r = (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + 1e-5).sqrt();
            v.iter().zip(w).map(|(x, w)| x / r * *w as f64).collect()
        };
        let mv = |w: &[f32], m: usize, k: usize, x: &[f64]| -> Vec<f64> { (0..m).map(|r| (0..k).map(|c| w[r * k + c] as f64 * x[c]).sum()).collect() };
        let mut x: Vec<Vec<f64>> = (0..rows).map(|t| x0[t * d..(t + 1) * d].iter().map(|&v| v as f64).collect()).collect();
        let nw = |i: usize| &norms[i * d..(i + 1) * d];
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (t, xt) in x.iter().enumerate() {
            let cur = rms(xt, nw(0));
            let (mut q, mut k, v) = (mv(&wq, d, d, &cur), mv(&wk, d, d, &cur), mv(&wv, d, d, &cur));
            for (buf, nwt) in [(&mut q, &nq), (&mut k, &nk)] {
                for h in 0..heads {
                    let hv = rms(&buf[h * 128..(h + 1) * 128], nwt);
                    for i in 0..half {
                        let (c, s) = (tab[(skip + t) * half + i] as f64, tab[n_tab * half + (skip + t) * half + i] as f64);
                        let (x0, x1) = (hv[2 * i], hv[2 * i + 1]);
                        buf[h * 128 + 2 * i] = x0 * c - x1 * s;
                        buf[h * 128 + 2 * i + 1] = x1 * c + x0 * s;
                    }
                }
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        for t in 0..rows {
            let mut att = vec![0f64; d];
            for h in 0..heads {
                let sc: Vec<f64> = (0..rows).map(|j| (0..128).map(|i| qs[t][h * 128 + i] * ks[j][h * 128 + i]).sum::<f64>() / (128f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for i in 0..128 {
                    att[h * 128 + i] = (0..rows).map(|j| e[j] / z * vs[j][h * 128 + i]).sum();
                }
            }
            let o = mv(&wo, d, d, &att);
            let add = rms(&o, nw(1));
            x[t].iter_mut().zip(add).for_each(|(a, b)| *a += b);
            let cur = rms(&x[t], nw(2));
            let ff = mv(&w13, 2 * hidden, d, &cur);
            let hid: Vec<f64> = (0..hidden).map(|i| ff[i] / (1.0 + (-ff[i]).exp()) * ff[hidden + i]).collect();
            let y = mv(&w2, d, hidden, &hid);
            let add = rms(&y, nw(3));
            x[t].iter_mut().zip(add).for_each(|(a, b)| *a += b);
        }
        let want: Vec<f64> = x.concat();
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).map(|(g, w)| (*g as f64 - w).abs() / scale).fold(0f64, f64::max);
        eprintln!("z-image block, {rows} tokens: max error {worst:.2e} of the largest value");
        assert!(worst < 2e-3, "block differs from the CPU by {worst}");
    }
}
