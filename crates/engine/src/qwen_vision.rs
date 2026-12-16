//! Qwen 3.5 and 3.6's image encoder (Qwen3-VL's vision transformer and
//! patch merger): from an image to the embeddings that take the place of its
//! tokens in the text model's input.
//!
//! The encoder lives in a projector file of its own (GGUF arch `clip`,
//! `clip.projector_type` `qwen3vl_merger`; Ollama's
//! `application/vnd.ollama.image.projector` layer). It follows llama.cpp's
//! `tools/mtmd/models/qwen3vl.cpp` and Hugging Face's `Qwen3_5VisionModel`.
//!
//! **Preprocessing** (llama.cpp's `mtmd-image.cpp`, after transformers'
//! `smart_resize`): the image (alpha dropped, as llama.cpp's decoders do) is
//! resized without padding to sides that are multiples of 32 (a patch of 16
//! times the 2×2 merge), close to its own size and aspect ratio, with at
//! least [`QwenVisionConfig::min_pixels`] and at most
//! [`QwenVisionConfig::max_pixels`] pixels (8 and 4096 merged tokens of
//! 32×32 pixels). The resize is Pillow's
//! bicubic filter (a = −0.5, widened when shrinking, fixed-point weights,
//! horizontal pass then vertical through 8-bit pixels). Pixels are
//! normalized with mean and deviation 0.5 and cut into 16×16 patches, in
//! merge order: each 2×2 window's four patches (row by row) one after
//! another, windows row by row.
//!
//! **Encoder**: each patch's 3·16·16 values go through the patch embedding
//! (a 16×16 stride-16 convolution, as one matrix product; the file splits
//! its kernel over Qwen-VL's two video frames, which a still image sums),
//! plus its bias and the learned 48×48 position embedding resized to the
//! patch grid (bilinear, corners aligned). Then `block_count` pre-norm
//! layers: LayerNorm, attention over every patch of the image (one fused
//! q/k/v projection with bias, 2-D rotary embedding, `1/√head_dim`), output
//! projection, residual; LayerNorm, an MLP with tanh-approximated GELU,
//! residual. The rotary embedding turns the pairs (j, j + d/2) of each head
//! of `d` by the patch's row times θⱼ for j < d/4 and its column times
//! θⱼ₋d/₄ for the rest, θₖ = 10000^(−4k/d) (ggml's `GGML_ROPE_TYPE_VISION`
//! with sections of d/4). Here the query and key rows of each head are
//! stored permuted so those pairs sit side by side, which leaves q·k as it
//! is and lets the adjacent-pair table rotation (`rope_tab`) do it.
//!
//! **Merger**: a final LayerNorm (`v.post_ln`), then each window's four
//! patch states side by side (4 · width values) through `mm.0` (with bias),
//! tanh-approximated GELU and `mm.2` (with bias) to the text model's width:
//! one embedding per merged token, row by row over a grid of `ph/2 × pw/2`.
//! The GELU is llama.cpp's (which Ollama runs); Transformers' merger uses
//! the exact one (`nn.GELU()`). The two are at most 5e-4 apart, but summed
//! over 4608 mostly small hidden units that moves every token's embedding
//! by the same small offset: 1% of Qwen 4's (small) embeddings, 0.1% of
//! Qwen 3.6's.

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile, TensorInfo};
use gpu::{Buffer, Device, Recorder};

use crate::image::ops::{ATTENTION_HEADS, FlashParams, Mat, Ops, fs};
use crate::image::tensors::HostMatrix;

/// The only projector this module runs.
pub const PROJECTOR_TYPE: &str = "qwen3vl_merger";

/// Patches merged into one token per side (2×2).
const MERGE: usize = 2;

/// Rotary base of the encoder's 2-D rotary embedding.
const ROPE_BASE: f64 = 10000.0;

/// Tokens per MLP pass (bounds the hidden-state scratch).
const MLP_CHUNK: usize = 2048;

/// Shapes and preprocessing settings of the encoder (GGUF `clip.vision.*` keys).
#[derive(Debug, Clone, PartialEq)]
pub struct QwenVisionConfig {
    /// Side of a patch in pixels (16).
    pub patch_size: usize,
    /// Encoder width (1152; 768 for qwen3.5:0.8b).
    pub width: usize,
    /// Attention heads (16 of 72; 12 of 64).
    pub n_head: usize,
    /// MLP width (4304; 3072).
    pub n_ff: usize,
    /// Encoder layers (27; 12).
    pub n_layer: usize,
    /// LayerNorm epsilon (1e-6).
    pub eps: f32,
    /// Per-channel normalization.
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Side of the learned position-embedding grid (48).
    pub pos_side: usize,
    /// Width of the merged embeddings: the text model's embedding width.
    pub n_out: usize,
    /// Fewest and most pixels after resizing (8 and 4096 merged tokens of
    /// 32×32 pixels unless `clip.vision.image_min_pixels` /
    /// `image_max_pixels` say otherwise, as in llama.cpp).
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl QwenVisionConfig {
    /// Reads the encoder's shapes from a projector file; fails for other
    /// projectors or ones this code can't run.
    pub fn from_gguf(f: &GgufFile) -> Result<QwenVisionConfig> {
        ensure!(f.architecture() == Some("clip"), "not a projector file (architecture {:?})", f.architecture());
        let ty = f.get_str("clip.projector_type").unwrap_or("");
        ensure!(ty == PROJECTOR_TYPE, "projector type {ty:?} is not supported (only {PROJECTOR_TYPE})");
        let req = |k: &str| f.get_u64(&format!("clip.vision.{k}")).map(|v| v as usize).with_context(|| format!("missing clip.vision.{k}"));
        let three = |k: &str| -> Result<[f32; 3]> {
            let v = f.get_array(&format!("clip.vision.{k}")).and_then(|a| a.as_f32_vec()).with_context(|| format!("missing clip.vision.{k}"))?;
            ensure!(v.len() == 3, "clip.vision.{k} should hold 3 values");
            Ok([v[0], v[1], v[2]])
        };
        let merge = f.get_u64("clip.vision.spatial_merge_size").unwrap_or(MERGE as u64) as usize;
        ensure!(merge == MERGE, "spatial merge size {merge} is not supported (only {MERGE})");
        if let Some(ds) = f.get_array("clip.vision.is_deepstack_layers").and_then(|a| a.as_i64_vec()) {
            ensure!(ds.iter().all(|&d| d == 0), "projectors with deepstack layers are not supported");
        }
        ensure!(f.get_bool("clip.use_gelu").unwrap_or(true), "only GELU projectors are supported");
        let pos = tensor(f, "v.position_embd.weight")?;
        let n_pos = pos.n_rows() as usize;
        let pos_side = (n_pos as f64).sqrt().round() as usize;
        let mm2 = tensor(f, "mm.2.weight")?;
        let patch_size = req("patch_size")?;
        let align = patch_size * MERGE;
        let cfg = QwenVisionConfig {
            patch_size,
            width: req("embedding_length")?,
            n_head: req("attention.head_count")?,
            n_ff: req("feed_forward_length")?,
            n_layer: req("block_count")?,
            eps: f.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6),
            mean: three("image_mean")?,
            std: three("image_std")?,
            pos_side,
            n_out: mm2.n_rows() as usize,
            min_pixels: f.get_u64("clip.vision.image_min_pixels").map_or(8 * align * align, |v| v as usize),
            max_pixels: f.get_u64("clip.vision.image_max_pixels").map_or(4096 * align * align, |v| v as usize),
        };
        ensure!(pos_side * pos_side == n_pos && pos.row_len() as usize == cfg.width, "v.position_embd.weight has shape {:?}", pos.dims);
        ensure!(cfg.patch_size > 0 && cfg.n_layer > 0 && cfg.n_ff % 8 == 0, "unsupported vision shapes");
        ensure!(cfg.n_head > 0 && cfg.width % cfg.n_head == 0, "unsupported vision heads ({} of width {})", cfg.n_head, cfg.width);
        let hd = cfg.head_dim();
        ensure!(ATTENTION_HEADS.contains(&hd) && hd % 4 == 0, "no attention kernel for vision heads of {hd}");
        ensure!(cfg.min_pixels > 0 && cfg.min_pixels <= cfg.max_pixels, "bad image pixel limits {} and {}", cfg.min_pixels, cfg.max_pixels);
        ensure!(mm2.row_len() as usize == 4 * cfg.width, "mm.2.weight takes {} inputs, expected {}", mm2.row_len(), 4 * cfg.width);
        Ok(cfg)
    }

    /// Width of each attention head.
    pub fn head_dim(&self) -> usize {
        self.width / self.n_head
    }

    /// Values per patch (3 × 16 × 16).
    pub fn patch_k(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// Side of a merged token in pixels (32).
    pub fn align(&self) -> usize {
        self.patch_size * MERGE
    }

    /// The most patches an image can have (at [`QwenVisionConfig::max_pixels`]).
    pub fn max_patches(&self) -> usize {
        self.max_pixels / (self.patch_size * self.patch_size)
    }

    /// The most merged tokens an image can have (4096).
    pub fn max_tokens(&self) -> usize {
        self.max_patches() / (MERGE * MERGE)
    }

    /// The size (width, height) an image of `w`×`h` pixels is resized to:
    /// llama.cpp's `calc_size_preserved_ratio` with round-half-even (as
    /// Python's `round` in transformers' `smart_resize`), in `f32` as there.
    pub fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        let f = self.align() as f32;
        let a = self.align();
        let round = |x: f32| ((x / f).round_ties_even() as usize) * a;
        let floor = |x: f32| ((x / f).floor() as usize) * a;
        let ceil = |x: f32| ((x / f).ceil() as usize) * a;
        let (wf, hf) = (w as f32, h as f32);
        let mut w_bar = a.max(round(wf));
        let mut h_bar = a.max(round(hf));
        if h_bar * w_bar > self.max_pixels {
            let beta = (hf * wf / self.max_pixels as f32).sqrt();
            h_bar = a.max(floor(hf / beta));
            w_bar = a.max(floor(wf / beta));
        } else if h_bar * w_bar < self.min_pixels {
            let beta = (self.min_pixels as f32 / (hf * wf)).sqrt();
            h_bar = ceil(hf * beta);
            w_bar = ceil(wf * beta);
        }
        (w_bar, h_bar)
    }
}

/// An image ready for the encoder.
#[derive(Debug, Clone)]
pub struct QwenImage {
    /// Normalized pixels of each patch in merge order, `[patch][channel][y][x]`.
    pub patches: Vec<f32>,
    /// Patch grid: rows and columns (even).
    pub ph: usize,
    pub pw: usize,
}

impl QwenImage {
    /// Patches (`ph · pw`).
    pub fn n_patches(&self) -> usize {
        self.ph * self.pw
    }

    /// Merged tokens: what the image takes in the prompt.
    pub fn n_tokens(&self) -> usize {
        self.n_patches() / (MERGE * MERGE)
    }

    /// The merged-token grid: columns and rows (`nx`, `ny`), which give the
    /// tokens' M-RoPE positions in the text model.
    pub fn grid(&self) -> (usize, usize) {
        (self.pw / MERGE, self.ph / MERGE)
    }
}

/// Decodes an image (PNG, JPEG or WebP) and prepares it for the encoder.
pub fn preprocess(bytes: &[u8], cfg: &QwenVisionConfig) -> Result<QwenImage> {
    let img = ::image::load_from_memory(bytes).context("decoding the image (PNG, JPEG or WebP)")?;
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    ensure!(w > 0 && h > 0, "the image is empty");
    // Alpha is dropped, as llama.cpp's decoders (stb_image, wuffs) do.
    let rgb: Vec<u8> = rgba.as_raw().chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    Ok(prepare_rgb(&rgb, w, h, cfg))
}

/// [`preprocess`] for decoded RGB pixels (`[y][x][channel]`, `w`×`h`).
pub fn prepare_rgb(rgb: &[u8], w: usize, h: usize, cfg: &QwenVisionConfig) -> QwenImage {
    let (tw, th) = cfg.target_size(w, h);
    let px = resize_bicubic(rgb, w, h, tw, th);
    let p = cfg.patch_size;
    let (ph, pw) = (th / p, tw / p);
    let k = cfg.patch_k();
    let mut patches = vec![0f32; ph * pw * k];
    let norm: Vec<[f32; 256]> = (0..3)
        .map(|c| {
            let mut t = [0f32; 256];
            for (v, o) in t.iter_mut().enumerate() {
                *o = (v as f32 / 255.0 - cfg.mean[c]) / cfg.std[c];
            }
            t
        })
        .collect();
    for (i, (y0, x0)) in merge_order(ph, pw).enumerate() {
        let row = &mut patches[i * k..(i + 1) * k];
        for (c, nc) in norm.iter().enumerate() {
            for ky in 0..p {
                for kx in 0..p {
                    let (y, x) = (y0 * p + ky, x0 * p + kx);
                    row[(c * p + ky) * p + kx] = nc[px[(y * tw + x) * 3 + c] as usize];
                }
            }
        }
    }
    QwenImage { patches, ph, pw }
}

/// Patch coordinates (row, column) in merge order: 2×2 windows row by row,
/// each window's patches row by row.
fn merge_order(ph: usize, pw: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..ph / MERGE).flat_map(move |my| {
        (0..pw / MERGE).flat_map(move |mx| (0..MERGE).flat_map(move |dy| (0..MERGE).map(move |dx| (my * MERGE + dy, mx * MERGE + dx))))
    })
}

/// Pillow's bicubic resampling of 8-bit RGB (`src` `w`×`h` to `tw`×`th`),
/// as llama.cpp's `resize_pillow` ports it: per output pixel, filter weights
/// over the input pixels within the support (2, times the scale when
/// shrinking), normalized, rounded to 22 fractional bits; a horizontal
/// pass into 8-bit pixels, then a vertical one. A side that keeps its size
/// skips its pass.
pub fn resize_bicubic(src: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    const BITS: u32 = 22;
    // Bounds (first input pixel, count) and fixed-point weights per output pixel.
    let weights = |n_in: usize, n_out: usize| -> (Vec<(usize, usize)>, Vec<i32>, usize) {
        let scale = n_in as f64 / n_out as f64;
        let fscale = scale.max(1.0);
        let support = 2.0 * fscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let filter = |x: f64| -> f64 {
            let x = x.abs();
            let a = -0.5;
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        };
        let mut bounds = Vec::with_capacity(n_out);
        let mut k = vec![0i32; n_out * ksize];
        for xx in 0..n_out {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize - xmin;
            let mut ws: Vec<f64> = (0..xmax).map(|x| filter((x as f64 + xmin as f64 - center + 0.5) / fscale)).collect();
            let total: f64 = ws.iter().sum();
            if total != 0.0 {
                ws.iter_mut().for_each(|v| *v /= total);
            }
            for (x, v) in ws.iter().enumerate() {
                let r = v * (1u64 << BITS) as f64 + if *v < 0.0 { -0.5 } else { 0.5 };
                k[xx * ksize + x] = r as i32;
            }
            bounds.push((xmin, xmax));
        }
        (bounds, k, ksize)
    };
    let clip = |v: i32| (v >> BITS).clamp(0, 255) as u8;
    let mut cur = src.to_vec();
    let mut cw = w;
    if tw != w {
        let (b, k, ks) = weights(w, tw);
        let mut out = vec![0u8; tw * h * 3];
        for y in 0..h {
            let row = &cur[y * w * 3..(y + 1) * w * 3];
            for (xx, &(xmin, cnt)) in b.iter().enumerate() {
                let mut ss = [1i32 << (BITS - 1); 3];
                for x in 0..cnt {
                    let wt = k[xx * ks + x];
                    for c in 0..3 {
                        ss[c] += row[(xmin + x) * 3 + c] as i32 * wt;
                    }
                }
                for c in 0..3 {
                    out[(y * tw + xx) * 3 + c] = clip(ss[c]);
                }
            }
        }
        cur = out;
        cw = tw;
    }
    if th != h {
        let (b, k, ks) = weights(h, th);
        let re = cw * 3;
        let mut out = vec![0u8; re * th];
        let mut acc = vec![0i32; re];
        for (yy, &(ymin, cnt)) in b.iter().enumerate() {
            acc.fill(1 << (BITS - 1));
            for y in 0..cnt {
                let wt = k[yy * ks + y];
                for (a, &p) in acc.iter_mut().zip(&cur[(ymin + y) * re..(ymin + y + 1) * re]) {
                    *a += p as i32 * wt;
                }
            }
            for (o, &a) in out[yy * re..(yy + 1) * re].iter_mut().zip(&acc) {
                *o = clip(a);
            }
        }
        cur = out;
    }
    cur
}

/// One encoder layer.
struct Block {
    /// LayerNorms as `[weight − 1 | bias]` (see `Ops::ln_mod_eps`).
    ln1: Buffer,
    /// Queries, keys and values (`3 · width` rows, with bias; query and key
    /// rows permuted per head, see the module docs).
    qkv: Mat,
    out: Mat,
    ln2: Buffer,
    up: Mat,
    down: Mat,
}

/// Activations, sized for the largest image.
struct Acts {
    /// Residual stream and normed copy, `[patch][width]`.
    x: Buffer,
    s: Buffer,
    /// Fused projections, `[patch][q | k | v]`.
    qkv: Buffer,
    /// Attention output, then the merger's hidden states.
    att: Buffer,
    /// MLP hidden states of [`MLP_CHUNK`] patches.
    hidden: Buffer,
    /// The image's patches.
    patches: Buffer,
    /// Rotary angles: cos for every patch, then sin.
    rope: Buffer,
    /// Merged embeddings.
    out: Buffer,
}

/// Qwen 3.5/3.6's image encoder and merger on one device.
pub struct QwenVision {
    /// Shapes.
    pub cfg: QwenVisionConfig,
    ops: Ops,
    rec: Recorder,
    /// Patch embedding (`width` rows of [`QwenVisionConfig::patch_k`]): the
    /// two frames' kernels summed.
    patch: Mat,
    blocks: Vec<Block>,
    post_ln: Buffer,
    mm0: Mat,
    mm2: Mat,
    /// Patch bias and position-embedding grid (`[pos_side²][width]`), used on the host.
    patch_bias: Vec<f32>,
    pos: Vec<f32>,
    act: Acts,
}

fn tensor<'a>(f: &'a GgufFile, name: &str) -> Result<&'a TensorInfo> {
    f.tensor(name).with_context(|| format!("projector is missing tensor {name}"))
}

fn floats(f: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = tensor(f, name)?;
    let mut v = vec![0f32; t.n_elements() as usize];
    gguf::dequant::dequantize(t.ty, f.tensor_data(t), &mut v)?;
    Ok(v)
}

/// Device memory the encoder needs for the projector `f`: weights (in GPU
/// layout), activations for the largest image and upload staging.
pub fn gpu_bytes(f: &GgufFile) -> Result<u64> {
    let cfg = QwenVisionConfig::from_gguf(f)?;
    let weights: u64 = f
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("v.blk.") || t.name.starts_with("mm.") || t.name.starts_with("v.post_ln"))
        .map(|t| (crate::repack::gpu_bytes(t.ty, (t.n_bytes() / t.ty.block_bytes() as u64) as usize) as u64).max(t.n_bytes()).max(t.n_elements() * 4 * (t.dims.len() == 1) as u64))
        .sum::<u64>()
        + (cfg.width * cfg.patch_k() * 4) as u64;
    Ok(weights + act_floats(&cfg) as u64 * 4 + (64 << 20))
}

/// Floats of [`Acts`] for the largest image (and the staging of its
/// biggest upload, the position embeddings).
fn act_floats(c: &QwenVisionConfig) -> usize {
    let (n, w) = (c.max_patches(), c.width);
    n * w * 7 + MLP_CHUNK * c.n_ff + n * c.patch_k() + n * c.head_dim() + c.max_tokens() * c.n_out
}

/// Reorders the query and key rows of each head of `d` (the first `2 ·
/// width` of `rows`, `row_bytes` each) so that pair (j, j + d/2) lands on
/// (2j, 2j + 1).
fn interleave_qk(rows: &mut [u8], row_bytes: usize, width: usize, d: usize) {
    for head in 0..2 * width / d {
        let block = &mut rows[head * d * row_bytes..(head + 1) * d * row_bytes];
        let old = block.to_vec();
        for j in 0..d / 2 {
            block[2 * j * row_bytes..(2 * j + 1) * row_bytes].copy_from_slice(&old[j * row_bytes..(j + 1) * row_bytes]);
            block[(2 * j + 1) * row_bytes..(2 * j + 2) * row_bytes].copy_from_slice(&old[(j + d / 2) * row_bytes..(j + d / 2 + 1) * row_bytes]);
        }
    }
}

impl QwenVision {
    /// Uploads the encoder and merger of projector `f` to `dev`.
    pub fn load(dev: &Device, f: &GgufFile) -> Result<QwenVision> {
        let cfg = QwenVisionConfig::from_gguf(f)?;
        let mut ops = Ops::new(dev)?;
        let mut rec = dev.recorder()?;
        let (w, hd) = (cfg.width, cfg.head_dim());
        let host = |t: &TensorInfo| -> Result<HostMatrix> {
            ensure!(crate::kernels::GPU_TYPES.contains(&t.ty), "tensor {} uses {}, which has no GPU kernel yet", t.name, t.ty.name());
            Ok(HostMatrix { ty: t.ty, m: t.n_rows() as usize, k: t.row_len() as usize, data: f.tensor_data(t).to_vec() })
        };
        let mat = |ops: &mut Ops, rec: &mut Recorder, name: &str, m: usize, k: usize| -> Result<Mat> {
            let t = tensor(f, &format!("{name}.weight"))?;
            ensure!(t.n_rows() as usize == m && t.row_len() as usize == k, "{name}.weight has shape {:?}, expected [{k}, {m}]", t.dims);
            let bias = floats(f, &format!("{name}.bias"))?;
            ensure!(bias.len() == m, "{name}.bias should hold {m} values");
            ops.upload_mat(rec, &host(t)?, Some(&bias))
        };
        let ln = |ops: &mut Ops, rec: &mut Recorder, name: &str| -> Result<Buffer> {
            let mut m: Vec<f32> = floats(f, &format!("{name}.weight"))?.iter().map(|v| v - 1.0).collect();
            m.extend(floats(f, &format!("{name}.bias"))?);
            ensure!(m.len() == 2 * w, "{name} should hold {w} values");
            ops.upload_f32(rec, &m)
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = format!("v.blk.{l}");
            // Queries and keys with each head's rotated pairs side by side.
            let t = tensor(f, &format!("{p}.attn_qkv.weight"))?;
            ensure!(t.n_rows() as usize == 3 * w && t.row_len() as usize == w, "{p}.attn_qkv.weight has shape {:?}", t.dims);
            let mut m = host(t)?;
            let rb = m.data.len() / m.m;
            interleave_qk(&mut m.data, rb, w, hd);
            let mut bias = floats(f, &format!("{p}.attn_qkv.bias"))?;
            ensure!(bias.len() == 3 * w, "{p}.attn_qkv.bias should hold {} values", 3 * w);
            let mut bb: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
            interleave_qk(&mut bb, 4, w, hd);
            bias = bb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let qkv = ops.upload_mat(&mut rec, &m, Some(&bias))?;
            blocks.push(Block {
                ln1: ln(&mut ops, &mut rec, &format!("{p}.ln1"))?,
                qkv,
                out: mat(&mut ops, &mut rec, &format!("{p}.attn_out"), w, w)?,
                ln2: ln(&mut ops, &mut rec, &format!("{p}.ln2"))?,
                up: mat(&mut ops, &mut rec, &format!("{p}.ffn_up"), cfg.n_ff, w)?,
                down: mat(&mut ops, &mut rec, &format!("{p}.ffn_down"), w, cfg.n_ff)?,
            });
        }
        // The two frames' patch kernels, `[patch][patch][3][width]` in F32 or F16, summed.
        let k = cfg.patch_k();
        let mut kernel = floats(f, "v.patch_embd.weight")?;
        ensure!(kernel.len() == k * w, "v.patch_embd.weight has {} values, expected {}", kernel.len(), k * w);
        if f.tensor("v.patch_embd.weight.1").is_some() {
            let second = floats(f, "v.patch_embd.weight.1")?;
            ensure!(second.len() == kernel.len(), "v.patch_embd.weight.1 doesn't match v.patch_embd.weight");
            kernel.iter_mut().zip(&second).for_each(|(a, b)| *a += b);
        }
        let data: Vec<u8> = kernel.iter().flat_map(|v| v.to_le_bytes()).collect();
        let patch = ops.upload_mat(&mut rec, &HostMatrix { ty: GgmlType::F32, m: w, k, data }, None)?;
        let patch_bias = floats(f, "v.patch_embd.bias")?;
        ensure!(patch_bias.len() == w, "v.patch_embd.bias should hold {w} values");
        let pos = floats(f, "v.position_embd.weight")?;
        let post_ln = ln(&mut ops, &mut rec, "v.post_ln")?;
        let mm0 = mat(&mut ops, &mut rec, "mm.0", 4 * w, 4 * w)?;
        let mm2 = mat(&mut ops, &mut rec, "mm.2", cfg.n_out, 4 * w)?;

        let (n, nw) = (cfg.max_patches(), cfg.max_patches() * w);
        let act = Acts {
            x: ops.buffer(nw)?,
            s: ops.buffer(nw)?,
            qkv: ops.buffer(3 * nw)?,
            att: ops.buffer(nw)?,
            hidden: ops.buffer(MLP_CHUNK * cfg.n_ff)?,
            patches: ops.buffer(n * k)?,
            rope: ops.buffer(n * hd)?,
            out: ops.buffer(cfg.max_tokens() * cfg.n_out)?,
        };
        Ok(QwenVision { cfg, ops, rec, patch, blocks, post_ln, mm0, mm2, patch_bias, pos, act })
    }

    /// What the patch embedding's product is added to: per patch (in merge
    /// order) the patch bias and the position-embedding grid resized to the
    /// image's patch grid (ggml's bilinear `interpolate` with aligned
    /// corners, in `f32` as there).
    fn embeddings(&self, img: &QwenImage) -> Vec<f32> {
        let (w, side) = (self.cfg.width, self.cfg.pos_side);
        let (ph, pw) = (img.ph, img.pw);
        // Source coordinate of output index i along a side of n (from `side`).
        let coord = |i: usize, n: usize| -> (usize, usize, f32) {
            let sf = if n > 1 && side > 1 { (n - 1) as f32 / (side - 1) as f32 } else { n as f32 / side as f32 };
            let s = i as f32 / sf;
            let i0 = (s.floor() as usize).min(side - 1);
            let i1 = (i0 + 1).min(side - 1);
            (i0, i1, (s - i0 as f32).clamp(0.0, 1.0))
        };
        let mut e = vec![0f32; ph * pw * w];
        for (i, (y, x)) in merge_order(ph, pw).enumerate() {
            let (y0, y1, dy) = coord(y, ph);
            let (x0, x1, dx) = coord(x, pw);
            let row = |yy: usize, xx: usize| &self.pos[(yy * side + xx) * w..][..w];
            let (a, b, c, d) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
            let dst = &mut e[i * w..(i + 1) * w];
            for j in 0..w {
                dst[j] = self.patch_bias[j] + (a[j] * (1.0 - dx) * (1.0 - dy) + b[j] * dx * (1.0 - dy) + c[j] * (1.0 - dx) * dy + d[j] * dx * dy);
            }
        }
        e
    }

    /// Rotary angles of each patch (in merge order), cos then sin, `head_dim
    /// / 2` per patch: pairs below `head_dim / 4` turn by the patch's row,
    /// the others by its column (see the module docs).
    fn rope_table(&self, img: &QwenImage) -> Vec<f32> {
        let d = self.cfg.head_dim();
        let (half, quarter) = (d / 2, d / 4);
        let inv: Vec<f64> = (0..quarter).map(|k| ROPE_BASE.powf(-2.0 * k as f64 / half as f64)).collect();
        let n = img.n_patches();
        let mut t = vec![0f32; 2 * n * half];
        for (i, (y, x)) in merge_order(img.ph, img.pw).enumerate() {
            for j in 0..half {
                let a = if j < quarter { y as f64 * inv[j] } else { x as f64 * inv[j - quarter] };
                t[i * half + j] = a.cos() as f32;
                t[(n + i) * half + j] = a.sin() as f32;
            }
        }
        t
    }

    /// Runs the encoder and merger on `img` (prepared with this encoder's
    /// [`QwenVisionConfig`]): `n_out` floats for each merged token, row by row.
    pub fn encode(&mut self, img: &QwenImage) -> Result<Vec<f32>> {
        self.run(img, self.cfg.n_layer, true)
    }

    /// The patches' states (`width` floats each, in merge order) after the
    /// first `n_blocks` encoder layers: a look inside the encoder, for
    /// comparing it with another implementation.
    pub fn states(&mut self, img: &QwenImage, n_blocks: usize) -> Result<Vec<f32>> {
        ensure!(n_blocks <= self.cfg.n_layer, "the encoder has {} layers", self.cfg.n_layer);
        self.run(img, n_blocks, false)
    }

    fn run(&mut self, img: &QwenImage, n_blocks: usize, merge: bool) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let (n, w, k) = (img.n_patches(), c.width, c.patch_k());
        ensure!(
            n > 0 && n <= c.max_patches() && img.ph % MERGE == 0 && img.pw % MERGE == 0 && img.patches.len() == n * k,
            "the image was prepared for another model"
        );
        let nw = n * w;
        let e = self.embeddings(img);
        let tab = self.rope_table(img);
        let QwenVision { ops, rec, patch, blocks, post_ln, mm0, mm2, act, .. } = self;
        ops.write(rec, &act.x, 0, &e)?;
        ops.write(rec, &act.patches, 0, &img.patches)?;
        ops.write(rec, &act.rope, 0, &tab)?;
        ops.begin(rec)?;
        ops.matmul(rec, patch, fs(&act.patches, 0, n * k), fs(&act.x, 0, nw), n, w, 0, true)?;
        for b in &blocks[..n_blocks] {
            run_block(ops, rec, &c, b, act, n)?;
        }
        if !merge {
            rec.submit_and_wait().context("running the image encoder")?;
            return ops.read(rec, &act.x, 0, nw);
        }
        // Merger: four patches' normed states side by side per token.
        let m = n / (MERGE * MERGE);
        let w4 = MERGE * MERGE * w;
        ops.ln_mod_eps(rec, fs(&act.x, 0, nw), post_ln.whole(), fs(&act.s, 0, nw), n, w, 0, w, c.eps)?;
        ops.matmul(rec, mm0, fs(&act.s, 0, nw), fs(&act.att, 0, nw), m, w4, 0, false)?;
        ops.gelu_tanh(rec, fs(&act.att, 0, nw), nw)?;
        ops.matmul(rec, mm2, fs(&act.att, 0, nw), fs(&act.out, 0, m * c.n_out), m, c.n_out, 0, false)?;
        rec.submit_and_wait().context("running the image encoder")?;
        ops.read(rec, &act.out, 0, m * c.n_out)
    }
}

/// One encoder layer over the `n` patches in `act.x`.
fn run_block(ops: &Ops, rec: &mut Recorder, c: &QwenVisionConfig, b: &Block, act: &Acts, n: usize) -> Result<()> {
    let (w, ff, hd) = (c.width, c.n_ff, c.head_dim());
    let nw = n * w;
    ops.ln_mod_eps(rec, fs(&act.x, 0, nw), b.ln1.whole(), fs(&act.s, 0, nw), n, w, 0, w, c.eps)?;
    ops.matmul(rec, &b.qkv, fs(&act.s, 0, nw), fs(&act.qkv, 0, 3 * nw), n, 3 * w, 0, false)?;
    // Queries, then keys (rows of 3 · width).
    for off in [0, w] {
        ops.rope(rec, fs(&act.qkv, 0, 3 * nw), fs(&act.rope, 0, n * hd), n, c.n_head, hd, 3 * w, off, n)?;
    }
    let p = FlashParams {
        n_q: n as u32,
        n_kv: n as u32,
        n_head: c.n_head as u32,
        n_head_kv: c.n_head as u32,
        q_stride: (3 * w) as u32,
        kv_stride: (3 * w) as u32,
        o_stride: w as u32,
        causal: 0,
        valid: n as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        q0: 0,
        tile: 0,
        tile_valid: 0,
        tiles: 0,
    };
    let span = 3 * nw - 2 * w;
    ops.attention(rec, fs(&act.qkv, 0, span), fs(&act.qkv, w, span), fs(&act.qkv, 2 * w, span), fs(&act.att, 0, nw), p, hd)?;
    ops.matmul(rec, &b.out, fs(&act.att, 0, nw), fs(&act.x, 0, nw), n, w, 0, true)?;
    ops.ln_mod_eps(rec, fs(&act.x, 0, nw), b.ln2.whole(), fs(&act.s, 0, nw), n, w, 0, w, c.eps)?;
    for t0 in (0..n).step_by(MLP_CHUNK) {
        let nt = MLP_CHUNK.min(n - t0);
        let hid = fs(&act.hidden, 0, nt * ff);
        ops.matmul(rec, &b.up, fs(&act.s, t0 * w, nt * w), hid, nt, ff, 0, false)?;
        ops.gelu_tanh(rec, fs(&act.hidden, 0, nt * ff), nt * ff)?;
        ops.matmul(rec, &b.down, fs(&act.hidden, 0, nt * ff), fs(&act.x, t0 * w, nt * w), nt, w, 0, true)?;
    }
    Ok(())
}

/// Whether `f` is a projector this module runs.
pub fn is_projector(f: &GgufFile) -> bool {
    f.architecture() == Some("clip") && f.get_str("clip.projector_type") == Some(PROJECTOR_TYPE)
}

/// Fails unless `cfg`'s output fits a text model `n_embd` wide.
pub fn check_fits(cfg: &QwenVisionConfig, n_embd: usize) -> Result<()> {
    if cfg.n_out != n_embd {
        bail!("the projector's embeddings ({} wide) don't fit the text model ({n_embd} wide)", cfg.n_out);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> QwenVisionConfig {
        QwenVisionConfig {
            patch_size: 16,
            width: 64,
            n_head: 1,
            n_ff: 64,
            n_layer: 1,
            eps: 1e-6,
            mean: [0.5; 3],
            std: [0.5; 3],
            pos_side: 48,
            n_out: 64,
            min_pixels: 8 * 1024,
            max_pixels: 4096 * 1024,
        }
    }

    /// Target sizes by llama.cpp's `calc_size_preserved_ratio` (align 32,
    /// 8 to 4096 tokens, round half to even), worked out by hand.
    #[test]
    fn target_sizes_match_llama_cpp() {
        let c = cfg();
        // (w, h) → (w, h)
        let cases = [
            ((640, 480), (640, 480)),
            ((1024, 1024), (1024, 1024)),
            // 1080 / 32 = 33.75 → 34.
            ((1920, 1080), (1920, 1088)),
            // 1.5 rounds to 2 (64×64), too few pixels: ⌈48 · √(8192/2304) / 32⌉ = 3.
            ((48, 48), (96, 96)),
            ((16, 16), (96, 96)),
            // Too many pixels: β = √(4000 · 3000 / 4194304), ⌊3000/β/32⌋ = 55, ⌊4000/β/32⌋ = 73.
            ((4000, 3000), (2336, 1760)),
            ((100, 3000), (96, 3008)),
        ];
        for ((w, h), want) in cases {
            let got = c.target_size(w, h);
            assert_eq!(got, want, "{w}x{h}");
            assert!(got.0 * got.1 <= c.max_pixels && got.0 * got.1 >= c.min_pixels);
        }
    }

    #[test]
    fn merge_order_walks_windows() {
        let v: Vec<_> = merge_order(4, 4).collect();
        assert_eq!(&v[..8], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        assert_eq!(v[8], (2, 0));
        assert_eq!(v.len(), 16);
    }

    /// Resizing to the same size is a copy, and a flat image stays flat.
    #[test]
    fn bicubic_keeps_flat_images() {
        let src = vec![77u8; 50 * 30 * 3];
        assert_eq!(resize_bicubic(&src, 50, 30, 50, 30), src);
        let up = resize_bicubic(&src, 50, 30, 96, 64);
        assert!(up.iter().all(|&v| v == 77));
        let down = resize_bicubic(&src, 50, 30, 32, 32);
        assert!(down.iter().all(|&v| v == 77));
    }

    /// A dark-to-bright step shrunk by 2 and grown by 2: symmetric, with
    /// the cubic's overshoot clipped at the ends.
    #[test]
    fn bicubic_step_is_symmetric() {
        let row: Vec<u8> = [0u8, 0, 0, 0, 255, 255, 255, 255].iter().flat_map(|&v| [v, v, v]).collect();
        let down: Vec<u8> = resize_bicubic(&row, 8, 1, 4, 1).chunks(3).map(|p| p[0]).collect();
        assert_eq!(down[0], 0);
        assert_eq!(down[3], 255);
        assert_eq!(down[1] as u32 + down[2] as u32, 255, "{down:?}");
        assert!(down[1] > 0 && down[1] < 40, "{down:?}");
        let up: Vec<u8> = resize_bicubic(&row, 8, 1, 16, 1).chunks(3).map(|p| p[0]).collect();
        assert!(up.windows(2).all(|w| w[0] <= w[1]) && up[0] == 0 && up[15] == 255, "{up:?}");
        for i in 0..16 {
            assert!((up[i] as i32 + up[15 - i] as i32 - 255).abs() <= 1, "{up:?}");
        }
    }

    #[test]
    fn interleave_moves_pairs_together() {
        // Two heads of 4 for q and k (width 4, d 4): rows 0..8.
        let mut rows: Vec<u8> = (0..12u8).collect();
        interleave_qk(&mut rows, 1, 4, 4);
        assert_eq!(rows, vec![0, 2, 1, 3, 4, 6, 5, 7, 8, 9, 10, 11]);
    }
}
