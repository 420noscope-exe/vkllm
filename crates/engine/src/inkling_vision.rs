//! Inkling 2's image encoder (a vision transformer with a class token,
//! learned position embeddings and 2-D rotary embeddings) and its projector:
//! from an image to the embeddings that take the place of its tokens in the
//! text model's input.
//!
//! The encoder lives in a projector file of its own (GGUF arch `clip`,
//! `clip.projector_type` `inkling2v`; Ollama's
//! `application/vnd.ollama.image.projector` layer). It follows llama.cpp's
//! `tools/mtmd/models/inkling2v.cpp` and its `inkling2v` preprocessor in
//! `mtmd-image.cpp`.
//!
//! **Preprocessing**: the image (alpha dropped, as llama.cpp's decoders do)
//! keeps its size unless, with both sides rounded up to multiples of 40 (a
//! patch of 20 times the 2×2 merge), it holds more than
//! [`InklingVisionConfig::max_pixels`] (1024 merged tokens of 40×40 pixels,
//! llama.cpp's default for this projector): then it is resized keeping its
//! aspect ratio to sides that are multiples of 40 within that
//! (`calc_size_preserved_ratio`, Pillow's bicubic filter). Its sides are
//! then padded up to multiples of 40 at the right and bottom. Pixels `v`
//! become `(v − 255·mean) / (255·std)` (0.5 and 0.5: −1 to 1), the padding
//! a raw −1 put through the same (just under −1), as the reference does.
//! Then 20×20 patches.
//!
//! **Encoder**: each patch's 3·20·20 values go through the patch embedding
//! (a 20×20 stride-20 convolution without bias, as one matrix product) plus
//! the learned 32×32 position embedding resized to the patch grid (ggml's
//! bilinear `interpolate` with half-pixel centres, corners not aligned). A
//! class row (class embedding plus its position embedding) goes before the
//! patches, and every row through a LayerNorm (`v.pre_ln`). Then
//! `block_count` pre-norm layers: LayerNorm, attention over every row (q, k
//! and v with bias, `1/√head_dim`), output projection with bias, times the
//! layer scale `ls1`, residual; LayerNorm, an MLP with bias and exact (erf)
//! GELU, times `ls2`, residual. The rotary embedding turns the adjacent pairs
//! of each head of `d`: the first `d/4` pairs by the row's column plus one,
//! the others by its row plus one (the class row at 0 and 0), pair `j` of
//! either half at `10000^(−2j/(d/2))` per position (ggml's two `rope_ext`
//! over each half, `build_rope_2d`).
//!
//! **Projector**: the class row is dropped and each 2×2 window's four patch
//! states (row by row) go side by side through `mm.1`, exact GELU and
//! `mm.2` to the text model's width: one embedding per merged token, row by
//! row over a grid of `ph/2 × pw/2`. Here the patches run in that merge
//! order throughout (the encoder doesn't care where a row sits: its place
//! comes from its position embedding and rotary angles), so the merge needs
//! no shuffle.
//!
//! In the prompt an image is its run of embeddings alone, inside the
//! renderer's `<|content_image|>` frame (`<|message_user|><|content_image|>`
//! … `<|end_message|>`), as the model's own template lays it out (with the
//! `<|unused_200054|>` placeholder expanded) and Ollama's own runner does.

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile, TensorInfo};
use gpu::{Buffer, Device, Recorder};

use crate::image::ops::{ATTENTION_HEADS, FlashParams, Mat, Ops, fs};
use crate::image::tensors::HostMatrix;
use crate::vision_prep::{self, Filter, floats, tensor};

/// The only projector this module runs.
pub const PROJECTOR_TYPE: &str = "inkling2v";

/// Patches merged into one token per side (2×2).
const MERGE: usize = 2;

/// Rotary base of the encoder's 2-D rotary embedding.
const ROPE_BASE: f64 = 10000.0;

/// Rows per MLP pass (bounds the hidden-state scratch).
const MLP_CHUNK: usize = 2048;

/// Merged tokens an image may take at most: llama.cpp's default for this
/// projector (`set_default_max_tokens(32*32)`).
pub const MAX_TOKENS: usize = 1024;

/// Whether `f` is a projector this module runs (`clip.projector_type`, or
/// `clip.vision.projector_type` as the official files write it).
pub fn is_projector(f: &GgufFile) -> bool {
    f.architecture() == Some("clip")
        && f.get_str("clip.projector_type").or_else(|| f.get_str("clip.vision.projector_type")) == Some(PROJECTOR_TYPE)
}

/// Shapes and preprocessing settings of the encoder (GGUF `clip.vision.*` keys).
#[derive(Debug, Clone, PartialEq)]
pub struct InklingVisionConfig {
    /// Side of a patch in pixels (20).
    pub patch_size: usize,
    /// Encoder width (1024).
    pub width: usize,
    /// Attention heads (16 of 64).
    pub n_head: usize,
    /// MLP width (4096).
    pub n_ff: usize,
    /// Encoder layers (23).
    pub n_layer: usize,
    /// LayerNorm epsilon (1e-5).
    pub eps: f32,
    /// Per-channel pixel mean and standard deviation (pixels are scaled to
    /// 0…1, then `(x − mean) / std`; 0.5 and 0.5 give −1…1).
    pub mean: [f32; 3],
    /// See `mean`.
    pub std: [f32; 3],
    /// Side of the learned position-embedding grid (32).
    pub pos_side: usize,
    /// Projector hidden width (4096).
    pub n_mid: usize,
    /// Projector output width (the text model's, 2304).
    pub n_out: usize,
    /// Most pixels an image keeps before it is shrunk ([`MAX_TOKENS`] merged tokens).
    pub max_pixels: usize,
}

impl InklingVisionConfig {
    /// Reads the encoder's shapes from a projector file; fails for other
    /// projectors or ones this code can't run.
    pub fn from_gguf(f: &GgufFile) -> Result<InklingVisionConfig> {
        ensure!(is_projector(f), "not an Inkling 2 projector");
        let req = |k: &str| f.get_u64(&format!("clip.vision.{k}")).map(|v| v as usize).with_context(|| format!("missing clip.vision.{k}"));
        let three = |k: &str| -> Result<[f32; 3]> {
            let v = f.get_array(&format!("clip.vision.{k}")).and_then(|a| a.as_f32_vec()).with_context(|| format!("missing clip.vision.{k}"))?;
            ensure!(v.len() == 3, "clip.vision.{k} should hold 3 values");
            Ok([v[0], v[1], v[2]])
        };
        let merge = f.get_u64("clip.vision.spatial_merge_size").unwrap_or(MERGE as u64) as usize;
        ensure!(merge == MERGE, "spatial merge size {merge} is not supported (only {MERGE})");
        let pos = tensor(f, "v.position_embd.weight")?;
        let n_pos = pos.n_rows() as usize;
        let pos_side = (n_pos as f64).sqrt().round() as usize;
        let mm1 = tensor(f, "mm.1.weight")?;
        let mm2 = tensor(f, "mm.2.weight")?;
        let patch_size = req("patch_size")?;
        let width = req("embedding_length")?;
        let cfg = InklingVisionConfig {
            patch_size,
            width,
            n_head: req("attention.head_count")?,
            n_ff: req("feed_forward_length")?,
            n_layer: req("block_count")?,
            eps: f.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5),
            mean: three("image_mean")?,
            std: three("image_std")?,
            pos_side,
            n_mid: mm1.n_rows() as usize,
            n_out: mm2.n_rows() as usize,
            max_pixels: MAX_TOKENS * (patch_size * MERGE).pow(2),
        };
        ensure!(pos_side * pos_side == n_pos && pos.row_len() as usize == width, "v.position_embd.weight has shape {:?}", pos.dims);
        ensure!(cfg.patch_size > 0 && cfg.n_layer > 0 && cfg.n_ff % 8 == 0 && cfg.patch_k() % 8 == 0, "unsupported vision shapes");
        ensure!(cfg.n_head > 0 && width % cfg.n_head == 0, "unsupported vision heads ({} of width {width})", cfg.n_head);
        let hd = cfg.head_dim();
        ensure!(ATTENTION_HEADS.contains(&hd) && hd % 4 == 0, "no attention kernel for vision heads of {hd}");
        ensure!(mm1.row_len() as usize == MERGE * MERGE * width, "mm.1.weight takes {} inputs, expected {}", mm1.row_len(), MERGE * MERGE * width);
        ensure!(mm2.row_len() as usize == cfg.n_mid, "mm.2.weight takes {} inputs, expected {}", mm2.row_len(), cfg.n_mid);
        Ok(cfg)
    }

    /// Width of each attention head (64).
    pub fn head_dim(&self) -> usize {
        self.width / self.n_head
    }

    /// Values per patch (3 × 20 × 20).
    pub fn patch_k(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// Side of a merged token in pixels (40).
    pub fn align(&self) -> usize {
        self.patch_size * MERGE
    }

    /// The most patches an image can have (at [`InklingVisionConfig::max_pixels`]).
    pub fn max_patches(&self) -> usize {
        self.max_pixels / (self.patch_size * self.patch_size)
    }

    /// The size (width, height) an image of `w`×`h` pixels is resized to
    /// before padding: its own, unless padded to multiples of 40 it would
    /// hold more than [`InklingVisionConfig::max_pixels`]; then llama.cpp's
    /// `calc_size_preserved_ratio` (sides rounded to multiples of 40,
    /// shrunk by √(w·h / max) and rounded down if too many, and a long side
    /// cut back for very thin images).
    pub fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        let a = self.align();
        if w.next_multiple_of(a) * h.next_multiple_of(a) <= self.max_pixels {
            return (w, h);
        }
        let (mut tw, mut th) = vision_prep::preserved_ratio(w, h, a, a * a, self.max_pixels);
        // llama.cpp's limit_long_edge: the short side was raised to `a`.
        if tw * th > self.max_pixels {
            let (long, short) = if tw > th { (&mut tw, th) } else { (&mut th, tw) };
            *long = a.max(self.max_pixels / short / a * a);
        }
        (tw, th)
    }
}

/// An image ready for the encoder.
#[derive(Debug, Clone)]
pub struct InklingImage {
    /// Normalized pixels of each patch in merge order, `[patch][channel][y][x]`.
    pub patches: Vec<f32>,
    /// Patch grid rows (even).
    pub ph: usize,
    /// Patch grid columns (even).
    pub pw: usize,
}

impl InklingImage {
    /// Patches (`ph · pw`).
    pub fn n_patches(&self) -> usize {
        self.ph * self.pw
    }

    /// Merged tokens: what the image takes in the prompt.
    pub fn n_tokens(&self) -> usize {
        self.n_patches() / (MERGE * MERGE)
    }

    /// The merged-token grid: columns and rows.
    pub fn grid(&self) -> (usize, usize) {
        (self.pw / MERGE, self.ph / MERGE)
    }
}

/// Decodes an image (PNG, JPEG or WebP) and prepares it for the encoder.
pub fn preprocess(bytes: &[u8], cfg: &InklingVisionConfig) -> Result<InklingImage> {
    let (rgb, w, h) = vision_prep::decode_rgb(bytes)?;
    Ok(prepare_rgb(&rgb, w, h, cfg))
}

/// [`preprocess`] for decoded RGB pixels (`[y][x][channel]`, `w`×`h`).
pub fn prepare_rgb(rgb: &[u8], w: usize, h: usize, cfg: &InklingVisionConfig) -> InklingImage {
    let (tw, th) = cfg.target_size(w, h);
    let resized;
    let px = if (tw, th) == (w, h) {
        rgb
    } else {
        resized = vision_prep::resize(rgb, w, h, tw, th, Filter::Bicubic);
        &resized[..]
    };
    let a = cfg.align();
    let p = cfg.patch_size;
    let (ph, pw) = (th.next_multiple_of(a) / p, tw.next_multiple_of(a) / p);
    let k = cfg.patch_k();
    // As llama.cpp in f32: (v − 255·mean) / (255·std), padding a raw −1.
    let (mean, std) = (cfg.mean.map(|m| m * 255.0), cfg.std.map(|s| s * 255.0));
    let norm: Vec<[f32; 256]> = (0..3).map(|c| std::array::from_fn(|v| (v as f32 - mean[c]) / std[c])).collect();
    let pad: [f32; 3] = std::array::from_fn(|c| (-1.0 - mean[c]) / std[c]);
    let mut patches = vec![0f32; ph * pw * k];
    for (i, (y0, x0)) in merge_order(ph, pw).enumerate() {
        let row = &mut patches[i * k..(i + 1) * k];
        for c in 0..3 {
            for ky in 0..p {
                for kx in 0..p {
                    let (y, x) = (y0 * p + ky, x0 * p + kx);
                    row[(c * p + ky) * p + kx] = if y < th && x < tw { norm[c][px[(y * tw + x) * 3 + c] as usize] } else { pad[c] };
                }
            }
        }
    }
    InklingImage { patches, ph, pw }
}

/// Patch coordinates (row, column) in merge order: 2×2 windows row by row,
/// each window's patches row by row.
fn merge_order(ph: usize, pw: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..ph / MERGE).flat_map(move |my| {
        (0..pw / MERGE).flat_map(move |mx| (0..MERGE).flat_map(move |dy| (0..MERGE).map(move |dx| (my * MERGE + dy, mx * MERGE + dx))))
    })
}

/// One encoder layer.
struct Block {
    /// LayerNorms as `[weight − 1 | bias]` (see `Ops::ln_mod_eps`).
    ln1: Buffer,
    ln2: Buffer,
    /// Queries, keys and values (`3 · width` rows, with bias).
    qkv: Mat,
    out: Mat,
    /// Layer scales of the attention and MLP outputs.
    ls1: Buffer,
    ls2: Buffer,
    up: Mat,
    down: Mat,
}

/// Activations, sized for the largest image (its patches and the class row).
struct Acts {
    /// Residual stream and normed copy, `[row][width]`.
    x: Buffer,
    s: Buffer,
    /// Fused projections, `[row][q | k | v]`.
    qkv: Buffer,
    /// Attention output, then MLP output.
    att: Buffer,
    /// MLP hidden states of [`MLP_CHUNK`] rows.
    hidden: Buffer,
    /// The image's patches.
    patches: Buffer,
    /// Rotary angles: cos for every row, then sin.
    rope: Buffer,
    /// Projector hidden states and output.
    mid: Buffer,
    out: Buffer,
}

/// Inkling 2's image encoder and projector on one device.
pub struct InklingVision {
    /// Shapes.
    pub cfg: InklingVisionConfig,
    ops: Ops,
    rec: Recorder,
    /// Patch embedding (`width` rows of [`InklingVisionConfig::patch_k`]).
    patch: Mat,
    blocks: Vec<Block>,
    pre_ln: Buffer,
    mm1: Mat,
    mm2: Mat,
    /// The class row (class embedding plus its position embedding), the
    /// patch bias (zero if none) and the position-embedding grid
    /// (`[pos_side²][width]`), used on the host.
    class: Vec<f32>,
    patch_bias: Vec<f32>,
    pos: Vec<f32>,
    act: Acts,
}

/// Device memory the encoder needs for the projector `f`: weights (in GPU
/// layout), activations for the largest image and upload staging.
pub fn gpu_bytes(f: &GgufFile) -> Result<u64> {
    let cfg = InklingVisionConfig::from_gguf(f)?;
    let weights: u64 = f
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("v.blk.") || t.name.starts_with("mm.") || t.name.starts_with("v.pre_ln"))
        .map(vision_prep::weight_bytes)
        .sum::<u64>()
        + (cfg.width * cfg.patch_k() * 4) as u64;
    Ok(weights + act_floats(&cfg) as u64 * 4 + (64 << 20))
}

/// Floats of [`Acts`] for the largest image (and the staging of its
/// biggest upload, the embeddings).
fn act_floats(c: &InklingVisionConfig) -> usize {
    let (n, w) = (c.max_patches() + 1, c.width);
    let m = c.max_patches() / (MERGE * MERGE);
    n * w * 7 + MLP_CHUNK * c.n_ff + n * c.patch_k() + n * c.head_dim() + m * (c.n_mid + c.n_out)
}

/// Fails unless `cfg`'s output fits a text model `n_embd` wide.
pub fn check_fits(cfg: &InklingVisionConfig, n_embd: usize) -> Result<()> {
    if cfg.n_out != n_embd {
        bail!("the projector's embeddings ({} wide) don't fit the text model ({n_embd} wide)", cfg.n_out);
    }
    Ok(())
}

impl InklingVision {
    /// Uploads the encoder and projector of `f` to `dev`.
    pub fn load(dev: &Device, f: &GgufFile) -> Result<InklingVision> {
        let cfg = InklingVisionConfig::from_gguf(f)?;
        let mut ops = Ops::new(dev)?;
        let mut rec = dev.recorder()?;
        let w = cfg.width;
        let host = |t: &TensorInfo| -> Result<HostMatrix> {
            ensure!(crate::kernels::GPU_TYPES.contains(&t.ty), "tensor {} uses {}, which has no GPU kernel yet", t.name, t.ty.name());
            Ok(HostMatrix { ty: t.ty, m: t.n_rows() as usize, k: t.row_len() as usize, data: f.tensor_data(t).to_vec() })
        };
        let vec_of = |name: &str, n: usize| -> Result<Vec<f32>> {
            let v = floats(f, name)?;
            ensure!(v.len() == n, "{name} should hold {n} values");
            Ok(v)
        };
        let mat = |ops: &mut Ops, rec: &mut Recorder, name: &str, m: usize, k: usize, bias: bool| -> Result<Mat> {
            let t = tensor(f, &format!("{name}.weight"))?;
            ensure!(t.n_rows() as usize == m && t.row_len() as usize == k, "{name}.weight has shape {:?}, expected [{k}, {m}]", t.dims);
            let b = if bias || f.tensor(&format!("{name}.bias")).is_some() { Some(vec_of(&format!("{name}.bias"), m)?) } else { None };
            ops.upload_mat(rec, &host(t)?, b.as_deref())
        };
        let ln = |ops: &mut Ops, rec: &mut Recorder, name: &str| -> Result<Buffer> {
            let mut m: Vec<f32> = vec_of(&format!("{name}.weight"), w)?.iter().map(|v| v - 1.0).collect();
            m.extend(vec_of(&format!("{name}.bias"), w)?);
            ops.upload_f32(rec, &m)
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = format!("v.blk.{l}");
            // q, k and v stacked into one matrix of 3·width rows.
            let parts = ["attn_q", "attn_k", "attn_v"].map(|n| tensor(f, &format!("{p}.{n}.weight")));
            let mut data = Vec::new();
            let mut bias = Vec::with_capacity(3 * w);
            let mut ty = None;
            for (t, n) in parts.into_iter().zip(["attn_q", "attn_k", "attn_v"]) {
                let t = t?;
                ensure!(t.n_rows() as usize == w && t.row_len() as usize == w, "{p}.{n}.weight has shape {:?}", t.dims);
                ensure!(ty.is_none_or(|ty| ty == t.ty), "{p}: q, k and v weights of different types");
                ty = Some(t.ty);
                data.extend_from_slice(&host(t)?.data);
                bias.extend(vec_of(&format!("{p}.{n}.bias"), w)?);
            }
            let qkv = ops.upload_mat(&mut rec, &HostMatrix { ty: ty.unwrap(), m: 3 * w, k: w, data }, Some(&bias))?;
            let ls1 = vec_of(&format!("{p}.ls1.weight"), w)?;
            let ls2 = vec_of(&format!("{p}.ls2.weight"), w)?;
            blocks.push(Block {
                ln1: ln(&mut ops, &mut rec, &format!("{p}.ln1"))?,
                ln2: ln(&mut ops, &mut rec, &format!("{p}.ln2"))?,
                qkv,
                out: mat(&mut ops, &mut rec, &format!("{p}.attn_out"), w, w, true)?,
                ls1: ops.upload_f32(&mut rec, &ls1)?,
                ls2: ops.upload_f32(&mut rec, &ls2)?,
                up: mat(&mut ops, &mut rec, &format!("{p}.ffn_up"), cfg.n_ff, w, true)?,
                down: mat(&mut ops, &mut rec, &format!("{p}.ffn_down"), w, cfg.n_ff, true)?,
            });
        }
        // The patch kernel, `[out][channel][y][x]` (ggml dims [p, p, 3, width]).
        let k = cfg.patch_k();
        let kernel = vec_of("v.patch_embd.weight", k * w)?;
        let data: Vec<u8> = kernel.iter().flat_map(|v| v.to_le_bytes()).collect();
        let patch = ops.upload_mat(&mut rec, &HostMatrix { ty: GgmlType::F32, m: w, k, data }, None)?;
        let patch_bias = if f.tensor("v.patch_embd.bias").is_some() { vec_of("v.patch_embd.bias", w)? } else { vec![0.0; w] };
        let pos = floats(f, "v.position_embd.weight")?;
        let mut class = vec_of("v.class_embd", w)?;
        class.iter_mut().zip(vec_of("v.class_position_embd.weight", w)?).for_each(|(c, p)| *c += p);
        let pre_ln = ln(&mut ops, &mut rec, "v.pre_ln")?;
        let mm1 = mat(&mut ops, &mut rec, "mm.1", cfg.n_mid, MERGE * MERGE * w, false)?;
        let mm2 = mat(&mut ops, &mut rec, "mm.2", cfg.n_out, cfg.n_mid, false)?;

        let n = cfg.max_patches() + 1;
        let m = cfg.max_patches() / (MERGE * MERGE);
        let act = Acts {
            x: ops.buffer(n * w)?,
            s: ops.buffer(n * w)?,
            qkv: ops.buffer(3 * n * w)?,
            att: ops.buffer(n * w)?,
            hidden: ops.buffer(MLP_CHUNK * cfg.n_ff)?,
            patches: ops.buffer(cfg.max_patches() * k)?,
            rope: ops.buffer(n * cfg.head_dim())?,
            mid: ops.buffer(m * cfg.n_mid)?,
            out: ops.buffer(m * cfg.n_out)?,
        };
        Ok(InklingVision { cfg, ops, rec, patch, blocks, pre_ln, mm1, mm2, class, patch_bias, pos, act })
    }

    /// What the patch embedding's product is added to: the class row, then
    /// per patch (in merge order) the patch bias and the position-embedding
    /// grid resized to the image's patch grid (ggml's bilinear `interpolate`
    /// with half-pixel centres, in `f32` as there).
    fn embeddings(&self, img: &InklingImage) -> Vec<f32> {
        let (w, side) = (self.cfg.width, self.cfg.pos_side);
        let (ph, pw) = (img.ph, img.pw);
        // Source coordinate of output index i along a side of n (from `side`).
        let coord = |i: usize, n: usize| -> (usize, usize, f32) {
            let sf = n as f32 / side as f32;
            let s = (i as f32 + 0.5) / sf - 0.5;
            let f0 = s.floor() as i64;
            let i0 = f0.clamp(0, side as i64 - 1) as usize;
            let i1 = (f0 + 1).clamp(0, side as i64 - 1) as usize;
            (i0, i1, (s - i0 as f32).clamp(0.0, 1.0))
        };
        let mut e = vec![0f32; (ph * pw + 1) * w];
        e[..w].copy_from_slice(&self.class);
        for (i, (y, x)) in merge_order(ph, pw).enumerate() {
            let (y0, y1, dy) = coord(y, ph);
            let (x0, x1, dx) = coord(x, pw);
            let row = |yy: usize, xx: usize| &self.pos[(yy * side + xx) * w..][..w];
            let (a, b, c, d) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
            let dst = &mut e[(i + 1) * w..(i + 2) * w];
            for j in 0..w {
                dst[j] = self.patch_bias[j] + (a[j] * (1.0 - dx) * (1.0 - dy) + b[j] * dx * (1.0 - dy) + c[j] * (1.0 - dx) * dy + d[j] * dx * dy);
            }
        }
        e
    }

    /// Rotary angles of each row (the class row, then the patches in merge
    /// order), cos then sin, `head_dim / 2` per row: the first half of the
    /// pairs turn by the column plus one, the others by the row plus one
    /// (see the module docs).
    fn rope_table(&self, img: &InklingImage) -> Vec<f32> {
        let d = self.cfg.head_dim();
        let (half, quarter) = (d / 2, d / 4);
        let inv: Vec<f64> = (0..quarter).map(|k| ROPE_BASE.powf(-2.0 * k as f64 / half as f64)).collect();
        let n = img.n_patches() + 1;
        let mut t = vec![0f32; 2 * n * half];
        let rows = std::iter::once((0, 0)).chain(merge_order(img.ph, img.pw).map(|(y, x)| (y + 1, x + 1)));
        for (i, (y, x)) in rows.enumerate() {
            for j in 0..half {
                let a = if j < quarter { x as f64 * inv[j] } else { y as f64 * inv[j - quarter] };
                t[i * half + j] = a.cos() as f32;
                t[(n + i) * half + j] = a.sin() as f32;
            }
        }
        t
    }

    /// Runs the encoder and projector on `img` (prepared with this encoder's
    /// [`InklingVisionConfig`]): `n_out` floats for each merged token, row by row.
    pub fn encode(&mut self, img: &InklingImage) -> Result<Vec<f32>> {
        self.run(img, self.cfg.n_layer, true)
    }

    /// The rows' states (`width` floats each: the class row, then the
    /// patches row by row, as llama.cpp holds them) after the first
    /// `n_blocks` encoder layers: a look inside the encoder, for comparing it
    /// with another implementation.
    pub fn states(&mut self, img: &InklingImage, n_blocks: usize) -> Result<Vec<f32>> {
        ensure!(n_blocks <= self.cfg.n_layer, "the encoder has {} layers", self.cfg.n_layer);
        let w = self.cfg.width;
        let run = self.run(img, n_blocks, false)?;
        let mut out = run.clone();
        for (i, (y, x)) in merge_order(img.ph, img.pw).enumerate() {
            let r = 1 + y * img.pw + x;
            out[r * w..(r + 1) * w].copy_from_slice(&run[(i + 1) * w..(i + 2) * w]);
        }
        Ok(out)
    }

    fn run(&mut self, img: &InklingImage, n_blocks: usize, project: bool) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let (np, w, k) = (img.n_patches(), c.width, c.patch_k());
        ensure!(
            np > 0 && np <= c.max_patches() && img.ph % MERGE == 0 && img.pw % MERGE == 0 && img.patches.len() == np * k,
            "the image was prepared for another model"
        );
        let n = np + 1;
        let nw = n * w;
        let e = self.embeddings(img);
        let tab = self.rope_table(img);
        let InklingVision { ops, rec, patch, blocks, pre_ln, mm1, mm2, act, .. } = self;
        ops.write(rec, &act.s, 0, &e)?;
        ops.write(rec, &act.patches, 0, &img.patches)?;
        ops.write(rec, &act.rope, 0, &tab)?;
        ops.begin(rec)?;
        // Patch rows after the class row.
        ops.matmul(rec, patch, fs(&act.patches, 0, np * k), fs(&act.s, w, np * w), np, w, 0, true)?;
        ops.ln_mod_eps(rec, fs(&act.s, 0, nw), pre_ln.whole(), fs(&act.x, 0, nw), n, w, 0, w, c.eps)?;
        for b in &blocks[..n_blocks] {
            run_block(ops, rec, &c, b, act, n)?;
        }
        if !project {
            rec.submit_and_wait().context("running the image encoder")?;
            return ops.read(rec, &act.x, 0, nw);
        }
        // The patches without the class row, four side by side per token.
        let m = np / (MERGE * MERGE);
        let w4 = MERGE * MERGE * w;
        ops.matmul(rec, mm1, fs(&act.x, w, np * w), fs(&act.mid, 0, m * c.n_mid), m, c.n_mid, 0, false)?;
        ops.gelu(rec, fs(&act.mid, 0, m * c.n_mid), m * c.n_mid)?;
        ops.matmul(rec, mm2, fs(&act.mid, 0, m * c.n_mid), fs(&act.out, 0, m * c.n_out), m, c.n_out, 0, false)?;
        debug_assert_eq!(mm1.k, w4);
        rec.submit_and_wait().context("running the image encoder")?;
        ops.read(rec, &act.out, 0, m * c.n_out)
    }
}

/// One encoder layer over the `n` rows in `act.x`.
fn run_block(ops: &Ops, rec: &mut Recorder, c: &InklingVisionConfig, b: &Block, act: &Acts, n: usize) -> Result<()> {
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
    ops.matmul(rec, &b.out, fs(&act.att, 0, nw), fs(&act.s, 0, nw), n, w, 0, false)?;
    ops.gate_add(rec, fs(&act.x, 0, nw), fs(&act.s, 0, nw), b.ls1.whole(), n, w, w, 0, 0)?;
    ops.ln_mod_eps(rec, fs(&act.x, 0, nw), b.ln2.whole(), fs(&act.s, 0, nw), n, w, 0, w, c.eps)?;
    for t0 in (0..n).step_by(MLP_CHUNK) {
        let nt = MLP_CHUNK.min(n - t0);
        ops.matmul(rec, &b.up, fs(&act.s, t0 * w, nt * w), fs(&act.hidden, 0, nt * ff), nt, ff, 0, false)?;
        ops.gelu(rec, fs(&act.hidden, 0, nt * ff), nt * ff)?;
        ops.matmul(rec, &b.down, fs(&act.hidden, 0, nt * ff), fs(&act.att, t0 * w, nt * w), nt, w, 0, false)?;
        ops.gate_add(rec, fs(&act.x, t0 * w, nt * w), fs(&act.att, t0 * w, nt * w), b.ls2.whole(), nt, w, w, 0, 0)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> InklingVisionConfig {
        InklingVisionConfig {
            patch_size: 20,
            width: 64,
            n_head: 1,
            n_ff: 64,
            n_layer: 1,
            eps: 1e-5,
            mean: [0.5; 3],
            std: [0.5; 3],
            pos_side: 32,
            n_mid: 256,
            n_out: 64,
            max_pixels: MAX_TOKENS * 1600,
        }
    }

    #[test]
    fn sizes_follow_llama_cpp() {
        let c = cfg();
        // Small enough: kept, then padded.
        assert_eq!(c.target_size(640, 427), (640, 427));
        assert_eq!(c.target_size(1280, 1280), (1280, 1280));
        // 1000×2000 pads to 2 000 000 pixels, over 1 638 400: shrunk by √(2e6/1638400).
        assert_eq!(c.target_size(1000, 2000), (880, 1800));
        // A thin strip: the short side stays at 40, the long one is cut back.
        assert_eq!(c.target_size(20, 100_000), (40, 40960));
    }

    #[test]
    fn pads_with_minus_one_and_merges_in_windows() {
        let c = cfg();
        // 30×20 white pixels: a 40×40 canvas, 2×2 patches, one token.
        let img = prepare_rgb(&vec![255u8; 30 * 20 * 3], 30, 20, &c);
        assert_eq!((img.ph, img.pw, img.n_tokens()), (2, 2, 1));
        let k = c.patch_k();
        // Patch 0 (top left) is all image; patch 1 (top right) has 10 image columns.
        assert!(img.patches[..k].iter().all(|&v| v == 1.0));
        let pad = (-1.0 - 127.5) / 127.5;
        assert_eq!(img.patches[k], 1.0);
        assert_eq!(img.patches[k + 10], pad);
        // Patches 2 and 3 (bottom row) are padding only.
        assert!(img.patches[2 * k..].iter().all(|&v| v == pad));
    }
}
