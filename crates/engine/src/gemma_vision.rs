//! Gemma 3's and Gemma 4's image encoders: from an image to the embeddings
//! that take the place of its tokens in the text model's input. They follow
//! llama.cpp's `tools/mtmd` (`models/siglip.cpp`, `gemma4v.cpp`,
//! `gemma4uv.cpp`), which Ollama runs for these models.
//!
//! The encoder comes from a projector file (GGUF arch `clip`,
//! `clip.projector_type` `gemma3`, `gemma4v` or `gemma4uv`; Ollama's
//! `application/vnd.ollama.image.projector` layer). (Gemma 3 files from
//! before Ollama moved to llama.cpp held the encoder in the model file under
//! other names; those aren't read: pull the model again.)
//!
//! **Gemma 3** (SigLIP): the image is fitted into an 896×896 square keeping
//! its aspect ratio (bilinear, black bars; llama.cpp's fixed-size
//! preprocessor), normalized with mean and deviation 0.5 and cut into 14×14
//! patches (64×64). Each patch goes through the patch embedding (a
//! convolution with bias) plus its learned position embedding, then
//! `block_count` pre-norm layers: LayerNorm, attention over every patch (q, k
//! and v with bias, `1/√head_dim`), output projection, residual; LayerNorm,
//! an MLP with tanh-approximated GELU, residual. A final LayerNorm, then 4×4
//! average pooling to 16×16 tokens (row by row), an RMS norm times
//! `mm.soft_emb_norm` and `mm.input_projection` to the text model's width.
//!
//! **Gemma 4** (`gemma4v`, 26b and 31b): the image keeps its aspect ratio,
//! resized (bicubic, no padding) to sides that are multiples of 48 (a 16-pixel
//! patch times the 3×3 pooling) with 70 to 280 tokens (llama.cpp's defaults:
//! the HF processor's `max_soft_tokens`); pixels go to [−1, 1]. Patch
//! embedding without bias, plus two learned tables: one row by the patch's
//! column, one by its row. Layers with RMS norms: norm, q/k/v without bias,
//! per-head RMS norms of q and k (with weights) and of v (without), a 2-D
//! rotary embedding (base 100; NeoX pairs, the first half of each head turned
//! by the column, the second half by the row), attention with scale 1,
//! output projection, RMS norm, residual; norm, a GELU-gated MLP (tanh form),
//! RMS norm, residual. Then 3×3 average pooling times √width, the optional
//! `v.std_bias`/`v.std_scale` standardization, an RMS norm (no weight) and
//! `mm.input_projection`. The E2B/E4B encoder's linears are "clippable":
//! scalars `<name>.input_min/max` and `.output_min/max` beside a weight clamp
//! its input and its product (llama.cpp's `Gemma4ClippableLinear`); linears
//! that share an input (q, k and v; the MLP's gate and up) share its clamp,
//! which here is applied once in place. Here each head's query and key rows are stored
//! permuted so the NeoX pairs sit side by side, which leaves q·k as it is and
//! lets the adjacent-pair table rotation (`rope_tab`) do it.
//!
//! **Gemma 4 unified** (`gemma4uv`, 12b): no transformer. 48×48 patches
//! (pixels normalized as the file says), each LayerNorm'd (eps 1e-5), through
//! the patch embedding with bias, LayerNorm'd, plus the two position tables,
//! LayerNorm'd again, then an RMS norm (no weight) and `mm.input_projection`.
//!
//! In the text model the image's tokens attend to each other both ways (see
//! `model/images.rs`).

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile, TensorInfo};
use gpu::{Buffer, Device, Recorder};

use crate::image::ops::{ATTENTION_HEADS, FlashParams, Mat, Ops, fs};
use crate::image::tensors::HostMatrix;
use crate::kernels::{GluParams, Push, groups_1d};
use crate::vision_prep::{self, Filter, floats, tensor};

/// Tokens per MLP pass (bounds the hidden-state scratch).
const MLP_CHUNK: usize = 2048;

/// Which of the Gemma encoders a projector holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmaKind {
    /// Gemma 3's SigLIP encoder (`gemma3`).
    Gemma3,
    /// Gemma 4's encoder (`gemma4v`).
    Gemma4,
    /// Gemma 4's unified patch embedder (`gemma4uv`).
    Gemma4Unified,
}

/// The Gemma encoder a projector file holds, if any: the one its
/// `clip.projector_type` (or `clip.vision.projector_type`) names.
pub fn projector_kind(f: &GgufFile) -> Option<GemmaKind> {
    if f.architecture()? != "clip" {
        return None;
    }
    match f.get_str("clip.projector_type").or(f.get_str("clip.vision.projector_type"))? {
        "gemma3" => Some(GemmaKind::Gemma3),
        "gemma4v" => Some(GemmaKind::Gemma4),
        "gemma4uv" => Some(GemmaKind::Gemma4Unified),
        _ => None,
    }
}

/// Shapes and preprocessing settings of the encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmaVisionConfig {
    pub kind: GemmaKind,
    /// Side of a patch in pixels (14; 16; 48 for the unified embedder).
    pub patch_size: usize,
    /// Encoder width (1152).
    pub width: usize,
    /// Attention heads (16 of 72).
    pub n_head: usize,
    /// MLP width (4304).
    pub n_ff: usize,
    /// Encoder layers (27; none for the unified embedder).
    pub n_layer: usize,
    /// Norm epsilon (1e-6).
    pub eps: f32,
    /// Per-channel normalization.
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Gemma 3: side of the square input (896).
    pub image_size: usize,
    /// Side of the average pooling window (4; 3; 1).
    pub merge: usize,
    /// Gemma 4: fewest and most tokens an image becomes (70 and 280).
    pub min_tokens: usize,
    pub max_tokens: usize,
    /// Gemma 4: rotary base (100).
    pub rope_theta: f64,
    /// Width of the embeddings: the text model's embedding width.
    pub n_out: usize,
}

impl GemmaVisionConfig {
    /// Reads the encoder's shapes from a projector file; fails for files
    /// without a Gemma encoder.
    pub fn from_gguf(f: &GgufFile) -> Result<GemmaVisionConfig> {
        let kind = projector_kind(f).context("not a Gemma image projector")?;
        let prefix = "clip.vision";
        let get = |k: &str| f.get_u64(&format!("{prefix}.{k}")).map(|v| v as usize);
        let req = |k: &str| get(k).with_context(|| format!("missing {prefix}.{k}"));
        let three = |k: &str, d: f32| -> Result<[f32; 3]> {
            match f.get_array(&format!("{prefix}.{k}")).and_then(|a| a.as_f32_vec()) {
                Some(v) => {
                    ensure!(v.len() == 3, "{prefix}.{k} should hold 3 values");
                    Ok([v[0], v[1], v[2]])
                }
                None => Ok([d; 3]),
            }
        };
        let width = req("embedding_length")?;
        let proj = tensor(f, "mm.input_projection.weight")?;
        // Gemma 3 stores the projection transposed ([n_out][width] in ggml terms).
        let n_out = if proj.row_len() as usize == width { proj.n_rows() as usize } else { proj.row_len() as usize };
        let gemma4 = kind != GemmaKind::Gemma3;
        let default_norm = if gemma4 { 0.0 } else { 0.5 };
        let merge = f.get_u64(&format!("{prefix}.projector.scale_factor")).map_or(if gemma4 { 3 } else { 4 }, |v| v as usize);
        let mut patch_size = get("patch_size").unwrap_or(if gemma4 { 16 } else { 14 });
        let mut merge_eff = merge;
        if kind == GemmaKind::Gemma4Unified {
            // The patch embedding takes whole pooling cells.
            patch_size *= merge;
            merge_eff = 1;
        }
        let cfg = GemmaVisionConfig {
            kind,
            patch_size,
            width,
            n_head: get("attention.head_count").unwrap_or(16),
            n_ff: get("feed_forward_length").unwrap_or(0),
            n_layer: if kind == GemmaKind::Gemma4Unified { 0 } else { req("block_count")? },
            eps: f.get_f32(&format!("{prefix}.attention.layer_norm_epsilon")).filter(|&e| e > 0.0).unwrap_or(1e-6),
            mean: three("image_mean", default_norm)?,
            std: three("image_std", if gemma4 { 1.0 } else { 0.5 })?,
            image_size: get("image_size").unwrap_or(896),
            merge: merge_eff,
            min_tokens: 70,
            max_tokens: 280,
            rope_theta: 100.0,
            n_out,
        };
        if cfg.n_layer > 0 {
            ensure!(cfg.n_head > 0 && cfg.width % cfg.n_head == 0, "the encoder's {} heads don't divide its width {}", cfg.n_head, cfg.width);
            ensure!(ATTENTION_HEADS.contains(&cfg.head_dim()), "image encoder heads of {} are not supported", cfg.head_dim());
            ensure!(cfg.n_ff > 0, "missing {prefix}.feed_forward_length");
        }
        if kind == GemmaKind::Gemma3 {
            ensure!(cfg.image_size % (cfg.patch_size * cfg.merge) == 0, "image size {} doesn't split into pooled patches", cfg.image_size);
        }
        Ok(cfg)
    }

    /// Dimensions per attention head (72).
    pub fn head_dim(&self) -> usize {
        self.width / self.n_head.max(1)
    }

    /// Values per patch (3 · patch²).
    pub fn patch_k(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// [`GemmaVisionConfig::patch_k`] rounded up to a multiple of 8, as the
    /// patch embedding runs (see `vision_prep::pad_rows`).
    fn patch_kp(&self) -> usize {
        self.patch_k().next_multiple_of(8)
    }

    /// Pixels per side of a token's pooled cell.
    fn cell(&self) -> usize {
        self.patch_size * self.merge
    }

    /// Most patches an image becomes.
    pub fn max_patches(&self) -> usize {
        match self.kind {
            GemmaKind::Gemma3 => (self.image_size / self.patch_size).pow(2),
            _ => self.max_tokens * self.merge * self.merge,
        }
    }

    /// Most tokens an image becomes.
    pub fn max_tokens(&self) -> usize {
        self.max_patches() / (self.merge * self.merge)
    }

    /// The size an image of `w`×`h` pixels is resized to.
    pub fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        match self.kind {
            GemmaKind::Gemma3 => (self.image_size, self.image_size),
            _ => {
                let cell = self.cell() * self.cell();
                vision_prep::preserved_ratio(w, h, self.cell(), self.min_tokens * cell, self.max_tokens * cell)
            }
        }
    }
}

/// An image ready for the encoder.
#[derive(Debug, Clone)]
pub struct GemmaImage {
    /// Normalized pixels of each patch, row by row, `[patch][channel][y][x]`.
    pub patches: Vec<f32>,
    /// Patch grid: rows and columns.
    pub ph: usize,
    pub pw: usize,
    /// Pooling window side.
    merge: usize,
}

impl GemmaImage {
    /// Patches (`ph · pw`).
    pub fn n_patches(&self) -> usize {
        self.ph * self.pw
    }

    /// The token grid: columns and rows (`nx`, `ny`).
    pub fn grid(&self) -> (usize, usize) {
        (self.pw / self.merge, self.ph / self.merge)
    }

    /// Tokens: what the image takes in the prompt.
    pub fn n_tokens(&self) -> usize {
        let (nx, ny) = self.grid();
        nx * ny
    }
}

/// Decodes an image (PNG, JPEG or WebP) and prepares it for the encoder.
pub fn preprocess(bytes: &[u8], cfg: &GemmaVisionConfig) -> Result<GemmaImage> {
    let (rgb, w, h) = vision_prep::decode_rgb(bytes)?;
    Ok(prepare_rgb(&rgb, w, h, cfg))
}

/// [`preprocess`] for decoded RGB pixels (`[y][x][channel]`, `w`×`h`).
pub fn prepare_rgb(rgb: &[u8], w: usize, h: usize, cfg: &GemmaVisionConfig) -> GemmaImage {
    let (tw, th) = cfg.target_size(w, h);
    let px = match cfg.kind {
        GemmaKind::Gemma3 => vision_prep::letterbox(rgb, w, h, cfg.image_size, Filter::Bilinear, [0, 0, 0]),
        _ => vision_prep::resize(rgb, w, h, tw, th, Filter::Bicubic),
    };
    let mut norm = vision_prep::norm_tables(cfg.mean, cfg.std);
    if cfg.kind == GemmaKind::Gemma4 {
        // llama.cpp's gemma4v graph maps the normalized pixels to 2x − 1.
        norm.iter_mut().flatten().for_each(|v| *v = *v * 2.0 - 1.0);
    }
    let p = cfg.patch_size;
    GemmaImage { patches: vision_prep::patches(&px, tw, th, p, &norm), ph: th / p, pw: tw / p, merge: cfg.merge }
}

/// The clamps of a clippable linear (see the module docs): `[lo, hi]` of its
/// input and of its product, where the file has them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Clip {
    pub inp: Option<(f32, f32)>,
    pub out: Option<(f32, f32)>,
}

impl Clip {
    /// The clamps stored beside `<name>.weight` in `f`.
    pub(crate) fn read(f: &GgufFile, name: &str) -> Result<Clip> {
        let scalar = |suffix: &str| -> Result<Option<f32>> {
            let n = format!("{name}.{suffix}");
            if f.tensor(&n).is_none() {
                return Ok(None);
            }
            let v = floats(f, &n)?;
            ensure!(v.len() == 1, "{n} should hold one value");
            Ok(Some(v[0]))
        };
        let pair = |lo: &str, hi: &str| -> Result<Option<(f32, f32)>> {
            Ok(match (scalar(lo)?, scalar(hi)?) {
                (None, None) => None,
                (lo, hi) => Some((lo.unwrap_or(f32::MIN), hi.unwrap_or(f32::MAX))),
            })
        };
        Ok(Clip { inp: pair("input_min", "input_max")?, out: pair("output_min", "output_max")? })
    }

    /// Clamps `n` floats of `x` to the input range.
    pub(crate) fn input(&self, ops: &Ops, rec: &mut Recorder, x: gpu::BufferSlice, n: usize) -> Result<()> {
        match self.inp {
            Some((lo, hi)) => ops.clamp(rec, x, n, lo, hi),
            None => Ok(()),
        }
    }

    /// Clamps `n` floats of `y` to the output range.
    pub(crate) fn output(&self, ops: &Ops, rec: &mut Recorder, y: gpu::BufferSlice, n: usize) -> Result<()> {
        match self.out {
            Some((lo, hi)) => ops.clamp(rec, y, n, lo, hi),
            None => Ok(()),
        }
    }
}

/// Clamps of one encoder layer's linears.
#[derive(Default)]
struct Clips {
    q: Clip,
    k: Clip,
    v: Clip,
    out: Clip,
    gate: Clip,
    up: Clip,
    down: Clip,
}

/// One encoder layer.
struct Block {
    /// Gemma 3: LayerNorms as `[weight − 1 | bias]` (see `Ops::ln_mod_eps`);
    /// Gemma 4: RMS norm weights.
    ln1: Buffer,
    ln2: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    /// Gemma 4: per-head q and k norms (permuted as the rows), and the
    /// norms after attention and after the MLP.
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    post_attn: Option<Buffer>,
    post_ffn: Option<Buffer>,
    out: Mat,
    /// Gemma 4's MLP gate.
    gate: Option<Mat>,
    up: Mat,
    down: Mat,
    clips: Clips,
}

/// Activations, sized for the largest image.
struct Acts {
    /// Residual stream, normed copy, `[patch][width]`.
    x: Buffer,
    s: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    att: Buffer,
    t: Buffer,
    /// MLP hidden states of [`MLP_CHUNK`] patches (and Gemma 4's gate).
    hidden: Buffer,
    hidden2: Buffer,
    patches: Buffer,
    /// Gemma 4 unified: the LayerNorm'd patches.
    normed: Buffer,
    /// Rotary angles: cos for every patch, then sin.
    rope: Buffer,
    /// Pooled tokens and their embeddings.
    pooled: Buffer,
    out: Buffer,
}

/// A Gemma image encoder on one device.
pub struct GemmaVision {
    /// Shapes.
    pub cfg: GemmaVisionConfig,
    ops: Ops,
    rec: Recorder,
    patch: Mat,
    blocks: Vec<Block>,
    /// Gemma 3's final LayerNorm.
    post_ln: Option<Buffer>,
    /// Gemma 4 unified: the three patch LayerNorms.
    patch_norms: Vec<Buffer>,
    /// The RMS norm weight before the projection (ones for Gemma 4).
    soft_norm: Buffer,
    /// Ones, for RMS norms without a weight.
    ones: Buffer,
    proj: Mat,
    /// Added to the patch embedding's product (Gemma 3: patch bias plus the
    /// learned positions, `[patch][width]`; Gemma 4: the x and y tables).
    patch_bias: Vec<f32>,
    pos: Vec<f32>,
    /// Gemma 4: rows per position table.
    pos_rows: usize,
    /// Gemma 4: standardization of the pooled tokens.
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    act: Acts,
}

/// Device memory the encoder needs for the projector `f`: weights (in GPU
/// layout), activations for the largest image and upload staging.
pub fn gpu_bytes(f: &GgufFile) -> Result<u64> {
    let cfg = GemmaVisionConfig::from_gguf(f)?;
    let weights: u64 = f
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("v.blk.") || t.name.starts_with("mm.") || t.name.starts_with("v.post_") || t.name.starts_with("v.patch_norm"))
        .map(vision_prep::weight_bytes)
        .sum::<u64>()
        + (cfg.width * cfg.patch_kp() * 4) as u64
        + (cfg.n_out * cfg.width * 4) as u64;
    Ok(weights + act_floats(&cfg) as u64 * 4 + (64 << 20))
}

/// Floats of [`Acts`] for the largest image.
fn act_floats(c: &GemmaVisionConfig) -> usize {
    let (n, w) = (c.max_patches(), c.width);
    let normed = if c.kind == GemmaKind::Gemma4Unified { n * c.patch_k() } else { 0 };
    n * w * 7 + 2 * MLP_CHUNK.min(n) * c.n_ff + n * c.patch_kp() + normed + n * c.head_dim() + c.max_tokens() * (w + c.n_out)
}

/// Reorders each head's rows (`d` of them, `row_bytes` each) so that NeoX
/// pair (j, j + d/4) of each half lands on (2j, 2j + 1) of that half.
fn pair_halves(rows: &mut [u8], row_bytes: usize, d: usize) {
    let (half, quarter) = (d / 2, d / 4);
    for block in rows.chunks_exact_mut(d * row_bytes) {
        let old = block.to_vec();
        for h0 in [0, half] {
            for j in 0..quarter {
                let (a, b) = (h0 + j, h0 + j + quarter);
                let (na, nb) = (h0 + 2 * j, h0 + 2 * j + 1);
                block[na * row_bytes..(na + 1) * row_bytes].copy_from_slice(&old[a * row_bytes..(a + 1) * row_bytes]);
                block[nb * row_bytes..(nb + 1) * row_bytes].copy_from_slice(&old[b * row_bytes..(b + 1) * row_bytes]);
            }
        }
    }
}

impl GemmaVision {
    /// Uploads the encoder of the projector `f` to `dev`.
    pub fn load(dev: &Device, f: &GgufFile) -> Result<GemmaVision> {
        let cfg = GemmaVisionConfig::from_gguf(f)?;
        let mut ops = Ops::new(dev)?;
        let mut rec = dev.recorder()?;
        let (w, hd) = (cfg.width, cfg.head_dim());
        let gemma3 = cfg.kind == GemmaKind::Gemma3;
        let host = |t: &TensorInfo| -> Result<HostMatrix> {
            ensure!(crate::kernels::GPU_TYPES.contains(&t.ty), "tensor {} uses {}, which has no GPU kernel yet", t.name, t.ty.name());
            Ok(HostMatrix { ty: t.ty, m: t.n_rows() as usize, k: t.row_len() as usize, data: f.tensor_data(t).to_vec() })
        };
        let bias = |name: &str, m: usize| -> Result<Option<Vec<f32>>> {
            let b = format!("{name}.bias");
            if f.tensor(&b).is_none() {
                return Ok(None);
            }
            let v = floats(f, &b)?;
            ensure!(v.len() == m, "{b} should hold {m} values");
            Ok(Some(v))
        };
        // Gemma 4's clippable linears (see `Clip`): only in its layers. (The
        // audio encoder's, `a.*`, are its own.)
        let clamp = |t: &&TensorInfo| t.name.ends_with("_min") || t.name.ends_with("_max");
        if let Some(t) = f.tensors.iter().filter(|t| !t.name.starts_with("a.")).find(clamp) {
            ensure!(!gemma3 && t.name.starts_with("v.blk."), "clamped products outside the encoder's layers ({}) are not supported", t.name);
        }
        let mat = |ops: &mut Ops, rec: &mut Recorder, name: &str, m: usize, k: usize, permute: bool| -> Result<Mat> {
            let t = tensor(f, &format!("{name}.weight"))?;
            ensure!(t.n_rows() as usize == m && t.row_len() as usize == k, "{name}.weight has shape {:?}, expected [{k}, {m}]", t.dims);
            let mut hm = host(t)?;
            let b = bias(name, m)?;
            if permute {
                let rb = hm.data.len() / hm.m;
                pair_halves(&mut hm.data, rb, hd);
            }
            ops.upload_mat(rec, &hm, b.as_deref())
        };
        let vecf = |name: &str, n: usize| -> Result<Vec<f32>> {
            let v = floats(f, name)?;
            ensure!(v.len() == n, "{name} should hold {n} values");
            Ok(v)
        };
        // LayerNorm as `[weight − 1 | bias]`.
        let ln = |ops: &mut Ops, rec: &mut Recorder, name: &str, n: usize| -> Result<Buffer> {
            let mut m: Vec<f32> = vecf(&format!("{name}.weight"), n)?.iter().map(|v| v - 1.0).collect();
            m.extend(vecf(&format!("{name}.bias"), n)?);
            ops.upload_f32(rec, &m)
        };
        let rms = |ops: &mut Ops, rec: &mut Recorder, name: &str, n: usize, permute: bool| -> Result<Buffer> {
            let mut v = vecf(&format!("{name}.weight"), n)?;
            if permute {
                let mut b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                pair_halves(&mut b, 4, hd);
                v = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            }
            ops.upload_f32(rec, &v)
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = format!("v.blk.{l}");
            let rope = !gemma3;
            // llama.cpp tells `ffn_up` and `ffn_down` apart by shape (its Gemma 3
            // files swap them): the one taking `width` inputs is the first.
            let (up_name, down_name) = if tensor(f, &format!("{p}.ffn_up.weight"))?.row_len() as usize == w {
                (format!("{p}.ffn_up"), format!("{p}.ffn_down"))
            } else {
                (format!("{p}.ffn_down"), format!("{p}.ffn_up"))
            };
            let norm = |ops: &mut Ops, rec: &mut Recorder, name: &str| -> Result<Buffer> {
                if gemma3 { ln(ops, rec, name, w) } else { rms(ops, rec, name, w, false) }
            };
            let clips = Clips {
                q: Clip::read(f, &format!("{p}.attn_q"))?,
                k: Clip::read(f, &format!("{p}.attn_k"))?,
                v: Clip::read(f, &format!("{p}.attn_v"))?,
                out: Clip::read(f, &format!("{p}.attn_out"))?,
                gate: Clip::read(f, &format!("{p}.ffn_gate"))?,
                up: Clip::read(f, &up_name)?,
                down: Clip::read(f, &down_name)?,
            };
            ensure!(clips.q.inp == clips.k.inp && clips.q.inp == clips.v.inp, "{p}: q, k and v clamp their shared input differently");
            ensure!(clips.gate.inp == clips.up.inp, "{p}: the MLP's gate and up clamp their shared input differently");
            blocks.push(Block {
                ln1: norm(&mut ops, &mut rec, &format!("{p}.ln1"))?,
                ln2: norm(&mut ops, &mut rec, &format!("{p}.ln2"))?,
                q: mat(&mut ops, &mut rec, &format!("{p}.attn_q"), w, w, rope)?,
                k: mat(&mut ops, &mut rec, &format!("{p}.attn_k"), w, w, rope)?,
                v: mat(&mut ops, &mut rec, &format!("{p}.attn_v"), w, w, false)?,
                q_norm: if rope { Some(rms(&mut ops, &mut rec, &format!("{p}.attn_q_norm"), hd, true)?) } else { None },
                k_norm: if rope { Some(rms(&mut ops, &mut rec, &format!("{p}.attn_k_norm"), hd, true)?) } else { None },
                post_attn: if rope { Some(rms(&mut ops, &mut rec, &format!("{p}.attn_post_norm"), w, false)?) } else { None },
                post_ffn: if rope { Some(rms(&mut ops, &mut rec, &format!("{p}.ffn_post_norm"), w, false)?) } else { None },
                out: mat(&mut ops, &mut rec, &format!("{p}.attn_out"), w, w, false)?,
                gate: if rope { Some(mat(&mut ops, &mut rec, &format!("{p}.ffn_gate"), cfg.n_ff, w, false)?) } else { None },
                up: mat(&mut ops, &mut rec, &up_name, cfg.n_ff, w, false)?,
                down: mat(&mut ops, &mut rec, &down_name, w, cfg.n_ff, false)?,
                clips,
            });
        }
        // The patch embedding as an f32 matrix (`[width][channel][y][x]`).
        let k = cfg.patch_k();
        let kernel = floats(f, "v.patch_embd.weight")?;
        ensure!(kernel.len() == k * w, "v.patch_embd.weight has {} values, expected {}", kernel.len(), k * w);
        // Rows widened to a multiple of 8 (see `vision_prep::pad_rows`).
        let kp = k.next_multiple_of(8);
        let data: Vec<u8> = vision_prep::pad_rows(&kernel, k, kp).iter().flat_map(|v| v.to_le_bytes()).collect();
        let patch_bias = match bias("v.patch_embd", w)? {
            Some(b) => b,
            None => vec![0.0; w],
        };
        let has_bias = f.tensor("v.patch_embd.bias").is_some();
        // The unified embedder adds its bias on the device (before a norm).
        let patch = ops.upload_mat(
            &mut rec,
            &HostMatrix { ty: GgmlType::F32, m: w, k: kp, data },
            if cfg.kind == GemmaKind::Gemma4Unified && has_bias { Some(&patch_bias) } else { None },
        )?;
        let pos_t = tensor(f, "v.position_embd.weight")?;
        let pos = floats(f, "v.position_embd.weight")?;
        let pos_rows = match cfg.kind {
            GemmaKind::Gemma3 => {
                ensure!(pos.len() == cfg.max_patches() * w, "v.position_embd.weight has {} values, expected {}", pos.len(), cfg.max_patches() * w);
                cfg.max_patches()
            }
            _ => {
                ensure!(pos_t.dims.len() == 3 && pos_t.dims[0] as usize == w && pos_t.dims[2] == 2, "v.position_embd.weight has shape {:?}", pos_t.dims);
                pos_t.dims[1] as usize
            }
        };
        let post_ln = if gemma3 { Some(ln(&mut ops, &mut rec, "v.post_ln", w)?) } else { None };
        let patch_norms = if cfg.kind == GemmaKind::Gemma4Unified {
            vec![
                ln(&mut ops, &mut rec, "v.patch_norm.1", k)?,
                ln(&mut ops, &mut rec, "v.patch_norm.2", w)?,
                ln(&mut ops, &mut rec, "v.patch_norm.3", w)?,
            ]
        } else {
            Vec::new()
        };
        let ones = ops.upload_f32(&mut rec, &vec![1.0; w.max(hd)])?;
        let soft_norm = if gemma3 { ops.upload_f32(&mut rec, &vecf("mm.soft_emb_norm.weight", w)?)? } else { ops.upload_f32(&mut rec, &vec![1.0; w])? };
        let pt = tensor(f, "mm.input_projection.weight")?;
        let proj = if pt.row_len() as usize == w {
            ops.upload_mat(&mut rec, &host(pt)?, None)?
        } else {
            // Stored as [n_out][width] columns: transpose to rows of `width`.
            let v = floats(f, "mm.input_projection.weight")?;
            let n_out = cfg.n_out;
            ensure!(v.len() == n_out * w, "mm.input_projection.weight has {} values, expected {}", v.len(), n_out * w);
            let mut t = vec![0f32; v.len()];
            for i in 0..w {
                for o in 0..n_out {
                    t[o * w + i] = v[i * n_out + o];
                }
            }
            let data: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
            ops.upload_mat(&mut rec, &HostMatrix { ty: GgmlType::F32, m: n_out, k: w, data }, None)?
        };
        let opt_vec = |name: &str| -> Result<Option<Vec<f32>>> { if f.tensor(name).is_some() { Ok(Some(vecf(name, w)?)) } else { Ok(None) } };
        let (std_bias, std_scale) = (opt_vec("v.std_bias")?, opt_vec("v.std_scale")?);

        let (n, nw) = (cfg.max_patches(), cfg.max_patches() * w);
        let chunk = MLP_CHUNK.min(n);
        let act = Acts {
            x: ops.buffer(nw)?,
            s: ops.buffer(nw)?,
            q: ops.buffer(nw)?,
            k: ops.buffer(nw)?,
            v: ops.buffer(nw)?,
            att: ops.buffer(nw)?,
            t: ops.buffer(nw)?,
            hidden: ops.buffer((chunk * cfg.n_ff).max(1))?,
            hidden2: ops.buffer((chunk * cfg.n_ff).max(1))?,
            patches: ops.buffer(n * cfg.patch_kp())?,
            normed: ops.buffer(if cfg.kind == GemmaKind::Gemma4Unified { n * k } else { 1 })?,
            rope: ops.buffer((n * hd).max(1))?,
            pooled: ops.buffer(cfg.max_tokens() * w)?,
            out: ops.buffer(cfg.max_tokens() * cfg.n_out)?,
        };
        Ok(GemmaVision {
            cfg,
            ops,
            rec,
            patch,
            blocks,
            post_ln,
            patch_norms,
            soft_norm,
            ones,
            proj,
            patch_bias: if has_bias { patch_bias } else { vec![0.0; w] },
            pos,
            pos_rows,
            std_bias,
            std_scale,
            act,
        })
    }

    /// What the patch embedding's product is added to, per patch: Gemma 3's
    /// bias plus learned position, Gemma 4's column and row tables.
    fn embeddings(&self, img: &GemmaImage) -> Result<Vec<f32>> {
        let w = self.cfg.width;
        let n = img.n_patches();
        let mut e = vec![0f32; n * w];
        match self.cfg.kind {
            GemmaKind::Gemma3 => {
                for (i, dst) in e.chunks_exact_mut(w).enumerate() {
                    let p = &self.pos[i * w..(i + 1) * w];
                    for j in 0..w {
                        dst[j] = self.patch_bias[j] + p[j];
                    }
                }
            }
            _ => {
                ensure!(img.pw <= self.pos_rows && img.ph <= self.pos_rows, "the image has more patches per side than the position tables");
                let (tx, ty) = self.pos.split_at(self.pos_rows * w);
                for (i, dst) in e.chunks_exact_mut(w).enumerate() {
                    let (x, y) = (i % img.pw, i / img.pw);
                    let (a, b) = (&tx[x * w..(x + 1) * w], &ty[y * w..(y + 1) * w]);
                    for j in 0..w {
                        dst[j] = a[j] + b[j];
                    }
                }
            }
        }
        Ok(e)
    }

    /// Rotary angles of each patch, cos then sin, `head_dim / 2` pairs per
    /// patch: the first half turns by the patch's column, the second by its
    /// row (NeoX pairs within each half, base `rope_theta`; see the module docs).
    fn rope_table(&self, img: &GemmaImage) -> Vec<f32> {
        let d = self.cfg.head_dim();
        let (half, quarter) = (d / 2, d / 4);
        // ggml's NeoX rope over `half` dims: θⱼ = base^(−2j/half).
        let inv: Vec<f64> = (0..quarter).map(|j| self.cfg.rope_theta.powf(-2.0 * j as f64 / half as f64)).collect();
        let n = img.n_patches();
        let mut t = vec![0f32; 2 * n * half];
        for i in 0..n {
            let (x, y) = ((i % img.pw) as f64, (i / img.pw) as f64);
            for j in 0..half {
                let a = if j < quarter { (x * inv[j]) as f32 } else { (y * inv[j - quarter]) as f32 };
                t[i * half + j] = a.cos();
                t[(n + i) * half + j] = a.sin();
            }
        }
        t
    }

    /// Runs the encoder on `img` (prepared with this encoder's
    /// [`GemmaVisionConfig`]): `n_out` floats for each token, row by row.
    pub fn encode(&mut self, img: &GemmaImage) -> Result<Vec<f32>> {
        self.run(img, self.cfg.n_layer, true)
    }

    /// The patches' states (`width` floats each, row by row) after the first
    /// `n_blocks` encoder layers: a look inside the encoder, for comparing
    /// it with another implementation.
    pub fn states(&mut self, img: &GemmaImage, n_blocks: usize) -> Result<Vec<f32>> {
        ensure!(n_blocks <= self.cfg.n_layer, "the encoder has {} layers", self.cfg.n_layer);
        self.run(img, n_blocks, false)
    }

    fn run(&mut self, img: &GemmaImage, n_blocks: usize, finish: bool) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let (n, w, k) = (img.n_patches(), c.width, c.patch_k());
        ensure!(
            n > 0 && n <= c.max_patches() && img.ph % c.merge == 0 && img.pw % c.merge == 0 && img.patches.len() == n * k && img.merge == c.merge,
            "the image was prepared for another model"
        );
        let nw = n * w;
        let e = self.embeddings(img)?;
        let unified = c.kind == GemmaKind::Gemma4Unified;
        let tab = if c.kind == GemmaKind::Gemma4 { self.rope_table(img) } else { Vec::new() };
        {
            let GemmaVision { ops, rec, act, .. } = self;
            ops.write(rec, if unified { &act.t } else { &act.x }, 0, &e)?;
            ops.write(rec, &act.patches, 0, &vision_prep::pad_rows(&img.patches, k, c.patch_kp()))?;
            if !tab.is_empty() {
                ops.write(rec, &act.rope, 0, &tab)?;
            }
        }
        let GemmaVision { ops, rec, patch, blocks, post_ln, patch_norms, ones, act, .. } = self;
        ops.begin(rec)?;
        if unified {
            // norm(patch) → embedding + bias → norm, + positions → norm.
            let eps = 1e-5;
            ops.ln_mod_eps(rec, fs(&act.patches, 0, n * k), patch_norms[0].whole(), fs(&act.normed, 0, n * k), n, k, 0, k, eps)?;
            ops.matmul(rec, patch, fs(&act.normed, 0, n * k), fs(&act.s, 0, nw), n, w, 0, false)?;
            ops.ln_mod_eps(rec, fs(&act.s, 0, nw), patch_norms[1].whole(), fs(&act.x, 0, nw), n, w, 0, w, eps)?;
            ops.add(rec, fs(&act.x, 0, nw), fs(&act.t, 0, nw), nw)?;
            ops.ln_mod_eps(rec, fs(&act.x, 0, nw), patch_norms[2].whole(), fs(&act.s, 0, nw), n, w, 0, w, eps)?;
        } else {
            ops.matmul(rec, patch, fs(&act.patches, 0, n * c.patch_kp()), fs(&act.x, 0, nw), n, w, 0, true)?;
            for b in &blocks[..n_blocks] {
                run_block(ops, rec, &c, b, act, ones, n)?;
            }
        }
        // The encoder's output states: Gemma 3 after its final LayerNorm.
        let states = match post_ln {
            Some(ln) if finish => {
                ops.ln_mod_eps(rec, fs(&act.x, 0, nw), ln.whole(), fs(&act.s, 0, nw), n, w, 0, w, c.eps)?;
                &act.s
            }
            _ if unified => &act.s,
            _ => &act.x,
        };
        rec.submit_and_wait().context("running the image encoder")?;
        let st = ops.read(rec, states, 0, nw)?;
        if !finish {
            return Ok(st);
        }
        // Pooling on the host, then the projection.
        let (nx, ny) = img.grid();
        let mut pooled = if c.merge > 1 { vision_prep::avg_pool(&st, img.pw, img.ph, w, c.merge) } else { st };
        if c.kind == GemmaKind::Gemma4 {
            let s = (w as f32).sqrt();
            pooled.iter_mut().for_each(|v| *v *= s);
        }
        if let (Some(b), Some(sc)) = (&self.std_bias, &self.std_scale) {
            for row in pooled.chunks_exact_mut(w) {
                for j in 0..w {
                    row[j] = (row[j] - b[j]) * sc[j];
                }
            }
        }
        let m = nx * ny;
        let GemmaVision { ops, rec, soft_norm, proj, act, .. } = self;
        ops.write(rec, &act.pooled, 0, &pooled)?;
        ops.begin(rec)?;
        ops.rms_norm(rec, fs(&act.pooled, 0, m * w), soft_norm.whole(), fs(&act.x, 0, m * w), m, w, c.eps)?;
        ops.matmul(rec, proj, fs(&act.x, 0, m * w), fs(&act.out, 0, m * c.n_out), m, c.n_out, 0, false)?;
        rec.submit_and_wait().context("running the image encoder")?;
        ops.read(rec, &act.out, 0, m * c.n_out)
    }
}

/// One encoder layer over the `n` patches in `act.x`.
fn run_block(ops: &Ops, rec: &mut Recorder, c: &GemmaVisionConfig, b: &Block, act: &Acts, ones: &Buffer, n: usize) -> Result<()> {
    let (w, ff, hd) = (c.width, c.n_ff, c.head_dim());
    let nw = n * w;
    let gemma4 = c.kind != GemmaKind::Gemma3;
    let norm = |rec: &mut Recorder, x: &Buffer, wt: &Buffer, y: &Buffer| -> Result<()> {
        if gemma4 {
            ops.rms_norm(rec, fs(x, 0, nw), wt.whole(), fs(y, 0, nw), n, w, c.eps)
        } else {
            ops.ln_mod_eps(rec, fs(x, 0, nw), wt.whole(), fs(y, 0, nw), n, w, 0, w, c.eps)
        }
    };
    let cl = &b.clips;
    norm(rec, &act.x, &b.ln1, &act.s)?;
    cl.q.input(ops, rec, fs(&act.s, 0, nw), nw)?;
    ops.matmul(rec, &b.q, fs(&act.s, 0, nw), fs(&act.q, 0, nw), n, w, 0, false)?;
    ops.matmul(rec, &b.k, fs(&act.s, 0, nw), fs(&act.k, 0, nw), n, w, 0, false)?;
    ops.matmul(rec, &b.v, fs(&act.s, 0, nw), fs(&act.v, 0, nw), n, w, 0, false)?;
    cl.q.output(ops, rec, fs(&act.q, 0, nw), nw)?;
    cl.k.output(ops, rec, fs(&act.k, 0, nw), nw)?;
    cl.v.output(ops, rec, fs(&act.v, 0, nw), nw)?;
    let (q, k, v, scale) = if let (Some(qn), Some(kn)) = (&b.q_norm, &b.k_norm) {
        // Per-head norms of q and k (weighted) and v (not), then the 2-D rotary embedding.
        let rows = n * c.n_head;
        ops.rms_norm(rec, fs(&act.q, 0, nw), qn.whole(), fs(&act.t, 0, nw), rows, hd, c.eps)?;
        ops.rms_norm(rec, fs(&act.k, 0, nw), kn.whole(), fs(&act.s, 0, nw), rows, hd, c.eps)?;
        ops.rms_norm(rec, fs(&act.v, 0, nw), ones.whole(), fs(&act.att, 0, nw), rows, hd, c.eps)?;
        ops.rope(rec, fs(&act.t, 0, nw), fs(&act.rope, 0, n * hd), n, c.n_head, hd, w, 0, n)?;
        ops.rope(rec, fs(&act.s, 0, nw), fs(&act.rope, 0, n * hd), n, c.n_head, hd, w, 0, n)?;
        (&act.t, &act.s, &act.att, 1.0)
    } else {
        (&act.q, &act.k, &act.v, 1.0 / (hd as f32).sqrt())
    };
    let p = FlashParams {
        n_q: n as u32,
        n_kv: n as u32,
        n_head: c.n_head as u32,
        n_head_kv: c.n_head as u32,
        q_stride: w as u32,
        kv_stride: w as u32,
        o_stride: w as u32,
        causal: 0,
        valid: n as u32,
        scale,
        q0: 0,
        tile: 0,
        tile_valid: 0,
        tiles: 0,
    };
    // Attention output into a buffer the inputs don't use.
    let o = if gemma4 { &act.q } else { &act.att };
    ops.attention(rec, fs(q, 0, nw), fs(k, 0, nw), fs(v, 0, nw), fs(o, 0, nw), p, hd)?;
    match &b.post_attn {
        Some(pn) => {
            cl.out.input(ops, rec, fs(o, 0, nw), nw)?;
            ops.matmul(rec, &b.out, fs(o, 0, nw), fs(&act.k, 0, nw), n, w, 0, false)?;
            cl.out.output(ops, rec, fs(&act.k, 0, nw), nw)?;
            ops.rms_norm_add(rec, fs(&act.k, 0, nw), pn.whole(), fs(&act.x, 0, nw), n, w, c.eps)?;
        }
        None => ops.matmul(rec, &b.out, fs(o, 0, nw), fs(&act.x, 0, nw), n, w, 0, true)?,
    }
    norm(rec, &act.x, &b.ln2, &act.s)?;
    for t0 in (0..n).step_by(MLP_CHUNK) {
        let nt = MLP_CHUNK.min(n - t0);
        let hid = fs(&act.hidden, 0, nt * ff);
        let s = fs(&act.s, t0 * w, nt * w);
        match (&b.gate, &b.post_ffn) {
            (Some(gate), Some(pn)) => {
                cl.up.input(ops, rec, fs(&act.s, t0 * w, nt * w), nt * w)?;
                ops.matmul(rec, gate, s, hid, nt, ff, 0, false)?;
                ops.matmul(rec, &b.up, fs(&act.s, t0 * w, nt * w), fs(&act.hidden2, 0, nt * ff), nt, ff, 0, false)?;
                cl.gate.output(ops, rec, fs(&act.hidden, 0, nt * ff), nt * ff)?;
                cl.up.output(ops, rec, fs(&act.hidden2, 0, nt * ff), nt * ff)?;
                let gp = GluParams { n: (nt * ff) as u32, mode: 1, alpha: 0.0, limit: 0.0 };
                rec.dispatch(&ops.k.glu, &[fs(&act.hidden, 0, nt * ff), fs(&act.hidden2, 0, nt * ff)], gp.bytes(), groups_1d((nt * ff) as u64, 256))?;
                cl.down.input(ops, rec, fs(&act.hidden, 0, nt * ff), nt * ff)?;
                ops.matmul(rec, &b.down, fs(&act.hidden, 0, nt * ff), fs(&act.att, t0 * w, nt * w), nt, w, 0, false)?;
                cl.down.output(ops, rec, fs(&act.att, t0 * w, nt * w), nt * w)?;
                ops.rms_norm_add(rec, fs(&act.att, t0 * w, nt * w), pn.whole(), fs(&act.x, t0 * w, nt * w), nt, w, c.eps)?;
            }
            _ => {
                ops.matmul(rec, &b.up, s, hid, nt, ff, 0, false)?;
                ops.gelu_tanh(rec, fs(&act.hidden, 0, nt * ff), nt * ff)?;
                ops.matmul(rec, &b.down, fs(&act.hidden, 0, nt * ff), fs(&act.x, t0 * w, nt * w), nt, w, 0, true)?;
            }
        }
    }
    Ok(())
}

/// Fails unless `cfg`'s output fits a text model `n_embd` wide.
pub fn check_fits(cfg: &GemmaVisionConfig, n_embd: usize) -> Result<()> {
    if cfg.n_out != n_embd {
        bail!("the projector's embeddings ({} wide) don't fit the text model ({n_embd} wide)", cfg.n_out);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neox_pairs_side_by_side() {
        // A head of 8: halves [0..4) and [4..8), pairs (0,2), (1,3), (4,6), (5,7).
        let mut rows: Vec<u8> = (0..8).collect();
        pair_halves(&mut rows, 1, 8);
        assert_eq!(rows, vec![0, 2, 1, 3, 4, 6, 5, 7]);
    }
}
