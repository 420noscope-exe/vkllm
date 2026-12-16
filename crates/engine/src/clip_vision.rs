//! LLaVA's image encoder: a CLIP vision transformer and the two-layer MLP
//! projector (`clip.projector_type` `mlp`, Ollama's
//! `application/vnd.ollama.image.projector` layer for llava, bakllava and
//! llava-llama3), following llama.cpp's `tools/mtmd/models/llava.cpp`, which
//! Ollama runs for these models.
//!
//! The image is fitted into a square (336×336 for CLIP ViT-L/14-336) keeping
//! its aspect ratio (bicubic, padded with the CLIP mean color 122, 116, 104;
//! llama.cpp's fixed-size preprocessor), normalized with the file's mean and
//! deviation and cut into 14×14 patches (24×24). The patch embedding (a
//! convolution without bias) gives one row per patch; the class embedding is
//! appended after them, and row `i` gets the learned position embedding `i`.
//! (This is llama.cpp's order, which differs from CLIP's own, where the class
//! token comes first at position 0; Ollama's output follows llama.cpp.) A
//! LayerNorm, then the first `block_count − 1` pre-norm layers (the file
//! holds the layers up to the one LLaVA reads, the second to last): LayerNorm,
//! attention over all rows (q, k and v with bias, `1/√head_dim`), output
//! projection with bias, residual; LayerNorm, MLP with bias and quick GELU
//! (`x·σ(1.702x)`, or GELU if `clip.use_gelu`), residual. Rows 1 to 576 (the
//! patches after the first, then the class row) go through `mm.0`, GELU
//! (tanh form) and `mm.2` to the text model's width: 576 tokens, without
//! wrap tokens around them in the prompt.

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile, TensorInfo};
use gpu::{Buffer, Device, Recorder};

use crate::image::ops::{ATTENTION_HEADS, FlashParams, Mat, Ops, fs};
use crate::image::tensors::HostMatrix;
use crate::vision_prep::{self, Filter, floats, tensor};

/// Whether `f` is a LLaVA projector this module runs (a CLIP encoder with
/// the `mlp` projector).
pub fn is_projector(f: &GgufFile) -> bool {
    f.architecture() == Some("clip")
        && f.get_str("clip.projector_type") == Some("mlp")
        && f.tensor("mm.0.weight").is_some()
        && f.tensor("mm.2.weight").is_some()
        && f.tensor("mm.3.weight").is_none()
        && f.get_array("clip.vision.image_grid_pinpoints").is_none()
}

/// Shapes and preprocessing settings of the encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipVisionConfig {
    /// Side of the square input (336).
    pub image_size: usize,
    /// Side of a patch (14).
    pub patch_size: usize,
    /// Encoder width (1024).
    pub width: usize,
    /// Attention heads (16 of 64).
    pub n_head: usize,
    /// MLP width (4096).
    pub n_ff: usize,
    /// Layers run (the file's `block_count − 1`).
    pub n_layer: usize,
    /// LayerNorm epsilon (1e-5).
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// The encoder MLP's activation is GELU (tanh form), not quick GELU.
    pub use_gelu: bool,
    /// Projector hidden and output width (the text model's width).
    pub n_mid: usize,
    pub n_out: usize,
}

impl ClipVisionConfig {
    /// Reads the encoder's shapes from a projector file; fails for files
    /// [`is_projector`] doesn't take.
    pub fn from_gguf(f: &GgufFile) -> Result<ClipVisionConfig> {
        ensure!(is_projector(f), "not a LLaVA projector");
        let get = |k: &str| f.get_u64(&format!("clip.vision.{k}")).map(|v| v as usize).with_context(|| format!("missing clip.vision.{k}"));
        let three = |k: &str| -> Result<[f32; 3]> {
            let v = f.get_array(&format!("clip.vision.{k}")).and_then(|a| a.as_f32_vec()).with_context(|| format!("missing clip.vision.{k}"))?;
            ensure!(v.len() == 3, "clip.vision.{k} should hold 3 values");
            Ok([v[0], v[1], v[2]])
        };
        let blocks = get("block_count")?;
        ensure!(blocks >= 1, "the encoder has no layers");
        let mm0 = tensor(f, "mm.0.weight")?;
        let mm2 = tensor(f, "mm.2.weight")?;
        let cfg = ClipVisionConfig {
            image_size: get("image_size")?,
            patch_size: get("patch_size")?,
            width: get("embedding_length")?,
            n_head: get("attention.head_count")?,
            n_ff: get("feed_forward_length")?,
            n_layer: blocks - 1,
            eps: f.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5),
            mean: three("image_mean")?,
            std: three("image_std")?,
            use_gelu: f.get_bool("clip.use_gelu").unwrap_or(false),
            n_mid: mm0.n_rows() as usize,
            n_out: mm2.n_rows() as usize,
        };
        ensure!(cfg.n_head > 0 && cfg.width % cfg.n_head == 0, "the encoder's {} heads don't divide its width {}", cfg.n_head, cfg.width);
        ensure!(ATTENTION_HEADS.contains(&cfg.head_dim()), "image encoder heads of {} are not supported", cfg.head_dim());
        ensure!(cfg.patch_size > 0 && cfg.image_size % cfg.patch_size == 0, "image size {} doesn't split into patches", cfg.image_size);
        ensure!(mm0.row_len() as usize == cfg.width && mm2.row_len() as usize == cfg.n_mid, "the projector's shapes don't fit the encoder");
        Ok(cfg)
    }

    /// Dimensions per attention head (64).
    pub fn head_dim(&self) -> usize {
        self.width / self.n_head
    }

    /// Patches per side (24).
    pub fn side(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Patches, which are also the image's tokens (576).
    pub fn n_patches(&self) -> usize {
        self.side() * self.side()
    }

    /// Values per patch (3 · patch²).
    pub fn patch_k(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// [`ClipVisionConfig::patch_k`] rounded up to a multiple of 8, as the
    /// patch embedding runs (see `vision_prep::pad_rows`).
    fn patch_kp(&self) -> usize {
        self.patch_k().next_multiple_of(8)
    }
}

/// An image ready for the encoder: normalized pixels of each patch, row by
/// row, `[patch][channel][y][x]`.
#[derive(Debug, Clone)]
pub struct ClipImage {
    pub patches: Vec<f32>,
    side: usize,
}

impl ClipImage {
    /// The token grid: columns and rows.
    pub fn grid(&self) -> (usize, usize) {
        (self.side, self.side)
    }
}

/// Decodes an image (PNG, JPEG or WebP) and prepares it for the encoder.
pub fn preprocess(bytes: &[u8], cfg: &ClipVisionConfig) -> Result<ClipImage> {
    let (rgb, w, h) = vision_prep::decode_rgb(bytes)?;
    Ok(prepare_rgb(&rgb, w, h, cfg))
}

/// [`preprocess`] for decoded RGB pixels (`[y][x][channel]`, `w`×`h`).
pub fn prepare_rgb(rgb: &[u8], w: usize, h: usize, cfg: &ClipVisionConfig) -> ClipImage {
    let s = cfg.image_size;
    let px = vision_prep::letterbox(rgb, w, h, s, Filter::Bicubic, [122, 116, 104]);
    let norm = vision_prep::norm_tables(cfg.mean, cfg.std);
    ClipImage { patches: vision_prep::patches(&px, s, s, cfg.patch_size, &norm), side: cfg.side() }
}

/// One encoder layer: LayerNorms as `[weight − 1 | bias]` (see
/// `Ops::ln_mod_eps`).
struct Block {
    ln1: Buffer,
    ln2: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    up: Mat,
    down: Mat,
}

/// Activations for one image (`n_patches + 1` rows).
struct Acts {
    x: Buffer,
    s: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    att: Buffer,
    hidden: Buffer,
    patches: Buffer,
    mid: Buffer,
    out: Buffer,
}

/// LLaVA's image encoder on one device.
pub struct ClipVision {
    /// Shapes.
    pub cfg: ClipVisionConfig,
    ops: Ops,
    rec: Recorder,
    patch: Mat,
    /// What the patch embedding's product is added to: each row's position
    /// embedding (the class row's holding the class embedding too).
    pos: Vec<f32>,
    pre_ln: Buffer,
    blocks: Vec<Block>,
    mm0: Mat,
    mm2: Mat,
    act: Acts,
}

/// Device memory the encoder needs for the projector `f`.
pub fn gpu_bytes(f: &GgufFile) -> Result<u64> {
    let c = ClipVisionConfig::from_gguf(f)?;
    let weights: u64 = f
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("mm.") || t.name.starts_with("v.blk.") || t.name.starts_with("v.pre_ln"))
        .map(vision_prep::weight_bytes)
        .sum::<u64>()
        + (c.width * c.patch_kp() * 4) as u64;
    let n = c.n_patches() + 1;
    let acts = n * c.width * 6 + n * c.n_ff + n * c.patch_kp() + n * (c.n_mid + c.n_out);
    Ok(weights + acts as u64 * 4 + (64 << 20))
}

/// Fails unless `cfg`'s output fits a text model `n_embd` wide.
pub fn check_fits(cfg: &ClipVisionConfig, n_embd: usize) -> Result<()> {
    if cfg.n_out != n_embd {
        bail!("the projector's embeddings ({} wide) don't fit the text model ({n_embd} wide)", cfg.n_out);
    }
    Ok(())
}

impl ClipVision {
    /// Uploads the encoder and projector of `f` to `dev`.
    pub fn load(dev: &Device, f: &GgufFile) -> Result<ClipVision> {
        let cfg = ClipVisionConfig::from_gguf(f)?;
        let mut ops = Ops::new(dev)?;
        let mut rec = dev.recorder()?;
        let w = cfg.width;
        let host = |t: &TensorInfo| -> Result<HostMatrix> {
            ensure!(crate::kernels::GPU_TYPES.contains(&t.ty), "tensor {} uses {}, which has no GPU kernel yet", t.name, t.ty.name());
            Ok(HostMatrix { ty: t.ty, m: t.n_rows() as usize, k: t.row_len() as usize, data: f.tensor_data(t).to_vec() })
        };
        let mat = |ops: &mut Ops, rec: &mut Recorder, name: &str, m: usize, k: usize| -> Result<Mat> {
            let t = tensor(f, &format!("{name}.weight"))?;
            ensure!(t.n_rows() as usize == m && t.row_len() as usize == k, "{name}.weight has shape {:?}, expected [{k}, {m}]", t.dims);
            let b = floats(f, &format!("{name}.bias"))?;
            ensure!(b.len() == m, "{name}.bias should hold {m} values");
            ops.upload_mat(rec, &host(t)?, Some(&b))
        };
        let ln = |ops: &mut Ops, rec: &mut Recorder, name: &str| -> Result<Buffer> {
            let wt = floats(f, &format!("{name}.weight"))?;
            let b = floats(f, &format!("{name}.bias"))?;
            ensure!(wt.len() == w && b.len() == w, "{name} should hold {w} values");
            let mut m: Vec<f32> = wt.iter().map(|v| v - 1.0).collect();
            m.extend(b);
            ops.upload_f32(rec, &m)
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = format!("v.blk.{l}");
            // llama.cpp: LLaVA files swap `ffn_up` and `ffn_down`; the one
            // taking `width` inputs is the first.
            let (up, down) = if tensor(f, &format!("{p}.ffn_up.weight"))?.row_len() as usize == w {
                (format!("{p}.ffn_up"), format!("{p}.ffn_down"))
            } else {
                (format!("{p}.ffn_down"), format!("{p}.ffn_up"))
            };
            blocks.push(Block {
                ln1: ln(&mut ops, &mut rec, &format!("{p}.ln1"))?,
                ln2: ln(&mut ops, &mut rec, &format!("{p}.ln2"))?,
                q: mat(&mut ops, &mut rec, &format!("{p}.attn_q"), w, w)?,
                k: mat(&mut ops, &mut rec, &format!("{p}.attn_k"), w, w)?,
                v: mat(&mut ops, &mut rec, &format!("{p}.attn_v"), w, w)?,
                out: mat(&mut ops, &mut rec, &format!("{p}.attn_out"), w, w)?,
                up: mat(&mut ops, &mut rec, &up, cfg.n_ff, w)?,
                down: mat(&mut ops, &mut rec, &down, w, cfg.n_ff)?,
            });
        }
        let k = cfg.patch_k();
        let kernel = floats(f, "v.patch_embd.weight")?;
        ensure!(kernel.len() == k * w, "v.patch_embd.weight has {} values, expected {}", kernel.len(), k * w);
        // Rows widened to a multiple of 8 (see `vision_prep::pad_rows`).
        let kp = k.next_multiple_of(8);
        let data: Vec<u8> = vision_prep::pad_rows(&kernel, k, kp).iter().flat_map(|v| v.to_le_bytes()).collect();
        let patch = ops.upload_mat(&mut rec, &HostMatrix { ty: GgmlType::F32, m: w, k: kp, data }, None)?;
        let n = cfg.n_patches() + 1;
        let mut pos = floats(f, "v.position_embd.weight")?;
        ensure!(pos.len() == n * w, "v.position_embd.weight has {} values, expected {}", pos.len(), n * w);
        if f.tensor("v.patch_embd.bias").is_some() {
            let b = floats(f, "v.patch_embd.bias")?;
            ensure!(b.len() == w, "v.patch_embd.bias should hold {w} values");
            for row in pos[..(n - 1) * w].chunks_exact_mut(w) {
                row.iter_mut().zip(&b).for_each(|(p, b)| *p += b);
            }
        }
        let class = floats(f, "v.class_embd")?;
        ensure!(class.len() == w, "v.class_embd should hold {w} values");
        pos[(n - 1) * w..].iter_mut().zip(&class).for_each(|(p, c)| *p += c);
        let pre_ln = ln(&mut ops, &mut rec, "v.pre_ln")?;
        let mm0 = mat(&mut ops, &mut rec, "mm.0", cfg.n_mid, w)?;
        let mm2 = mat(&mut ops, &mut rec, "mm.2", cfg.n_out, cfg.n_mid)?;
        let nw = n * w;
        let act = Acts {
            x: ops.buffer(nw)?,
            s: ops.buffer(nw)?,
            q: ops.buffer(nw)?,
            k: ops.buffer(nw)?,
            v: ops.buffer(nw)?,
            att: ops.buffer(nw)?,
            hidden: ops.buffer(n * cfg.n_ff)?,
            patches: ops.buffer(n * cfg.patch_kp())?,
            mid: ops.buffer(n * cfg.n_mid)?,
            out: ops.buffer(n * cfg.n_out)?,
        };
        Ok(ClipVision { cfg, ops, rec, patch, pos, pre_ln, blocks, mm0, mm2, act })
    }

    /// Runs the encoder and projector on `img`: `n_out` floats for each of
    /// its tokens, row by row.
    pub fn encode(&mut self, img: &ClipImage) -> Result<Vec<f32>> {
        self.run(img, self.cfg.n_layer, true)
    }

    /// The rows' states (`width` floats each; the patches, then the class
    /// row) after the first `n_blocks` layers: a look inside the encoder.
    pub fn states(&mut self, img: &ClipImage, n_blocks: usize) -> Result<Vec<f32>> {
        ensure!(n_blocks <= self.cfg.n_layer, "the encoder runs {} layers", self.cfg.n_layer);
        self.run(img, n_blocks, false)
    }

    fn run(&mut self, img: &ClipImage, n_blocks: usize, finish: bool) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let (np, w, k, hd) = (c.n_patches(), c.width, c.patch_k(), c.head_dim());
        ensure!(img.side == c.side() && img.patches.len() == np * k, "the image was prepared for another model");
        let n = np + 1;
        let nw = n * w;
        let ClipVision { ops, rec, patch, pos, pre_ln, blocks, mm0, mm2, act, .. } = self;
        ops.write(rec, &act.s, 0, pos)?;
        ops.write(rec, &act.patches, 0, &vision_prep::pad_rows(&img.patches, k, c.patch_kp()))?;
        ops.begin(rec)?;
        // Patch rows; the class row is its embedding alone.
        ops.matmul(rec, patch, fs(&act.patches, 0, np * c.patch_kp()), fs(&act.s, 0, np * w), np, w, 0, true)?;
        ops.ln_mod_eps(rec, fs(&act.s, 0, nw), pre_ln.whole(), fs(&act.x, 0, nw), n, w, 0, w, c.eps)?;
        for b in &blocks[..n_blocks] {
            ops.ln_mod_eps(rec, fs(&act.x, 0, nw), b.ln1.whole(), fs(&act.s, 0, nw), n, w, 0, w, c.eps)?;
            ops.matmul(rec, &b.q, fs(&act.s, 0, nw), fs(&act.q, 0, nw), n, w, 0, false)?;
            ops.matmul(rec, &b.k, fs(&act.s, 0, nw), fs(&act.k, 0, nw), n, w, 0, false)?;
            ops.matmul(rec, &b.v, fs(&act.s, 0, nw), fs(&act.v, 0, nw), n, w, 0, false)?;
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
                scale: 1.0 / (hd as f32).sqrt(),
                q0: 0,
                tile: 0,
                tile_valid: 0,
                tiles: 0,
            };
            ops.attention(rec, fs(&act.q, 0, nw), fs(&act.k, 0, nw), fs(&act.v, 0, nw), fs(&act.att, 0, nw), p, hd)?;
            ops.matmul(rec, &b.out, fs(&act.att, 0, nw), fs(&act.x, 0, nw), n, w, 0, true)?;
            ops.ln_mod_eps(rec, fs(&act.x, 0, nw), b.ln2.whole(), fs(&act.s, 0, nw), n, w, 0, w, c.eps)?;
            ops.matmul(rec, &b.up, fs(&act.s, 0, nw), fs(&act.hidden, 0, n * c.n_ff), n, c.n_ff, 0, false)?;
            if c.use_gelu {
                ops.gelu_tanh(rec, fs(&act.hidden, 0, n * c.n_ff), n * c.n_ff)?;
            } else {
                ops.gelu_quick(rec, fs(&act.hidden, 0, n * c.n_ff), n * c.n_ff)?;
            }
            ops.matmul(rec, &b.down, fs(&act.hidden, 0, n * c.n_ff), fs(&act.x, 0, nw), n, w, 0, true)?;
        }
        if !finish {
            rec.submit_and_wait().context("running the image encoder")?;
            return ops.read(rec, &act.x, 0, nw);
        }
        // Rows 1..n: the patches after the first, then the class row.
        let m = np;
        ops.matmul(rec, mm0, fs(&act.x, w, m * w), fs(&act.mid, 0, m * c.n_mid), m, c.n_mid, 0, false)?;
        ops.gelu_tanh(rec, fs(&act.mid, 0, m * c.n_mid), m * c.n_mid)?;
        ops.matmul(rec, mm2, fs(&act.mid, 0, m * c.n_mid), fs(&act.out, 0, m * c.n_out), m, c.n_out, 0, false)?;
        rec.submit_and_wait().context("running the image encoder")?;
        ops.read(rec, &act.out, 0, m * c.n_out)
    }
}
