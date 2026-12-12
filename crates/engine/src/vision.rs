//! Llama 3.2 Vision (`mllama`): from an image to the states its text model's
//! cross-attention layers attend to.
//!
//! Preprocessing follows Hugging Face's `MllamaImageProcessor`: the image
//! (transparency over white) is resized without distortion to fit the best
//! canvas of up to `max_tiles` tiles of 560×560 (bilinear, antialiased),
//! padded with black at the bottom and right, normalized with CLIP's mean
//! and deviation and cut into tiles, row by row.
//!
//! The encoder follows `MllamaVisionModel`. Each tile becomes 1600 patch
//! embeddings (a 14×14 convolution as one matrix product) after a class
//! token; the aspect ratio's pre-tile embedding (gated) joins the patches,
//! and the position embedding (weighted by 1 − tanh of its gate) and the
//! aspect ratio's per-tile position embedding (by tanh of its gate) every
//! token. After a LayerNorm each tile is padded to 1608 tokens, and all
//! `max_tiles` tiles (missing ones too, from zero pixels) run through 32
//! local layers (LayerNorm, attention with 16 heads of 80, exact-GELU MLP),
//! a LayerNorm, the post-tile embedding, and 8 global layers whose
//! attention and MLP outputs are scaled by tanh of their gates. (Ollama's
//! files store these gates already through tanh, the position embedding's
//! as 1 − tanh, so they are used as stored.) Padding
//! tokens (a tile's last 7, and whole missing tiles) are seen as keys by
//! real tokens, but only see real tokens themselves. The projector maps
//! each real token's final state next to the inputs of local layers 3, 7,
//! 15, 23 and 30 (7680 values) to the text model's width; only the image's
//! own tiles (1601 tokens each, padding dropped) go on to the text model.

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile, TensorInfo};
use gpu::{Buffer, Device, Recorder};

use crate::image::ops::{FlashParams, Mat, Ops, fs};
use crate::image::tensors::HostMatrix;

/// CLIP's per-channel normalization.
const MEAN: [f32; 3] = [0.481_454_7, 0.457_827_5, 0.408_210_7];
const STD: [f32; 3] = [0.268_629_5, 0.261_302_6, 0.275_777_1];

/// Shapes of the image encoder (GGUF `mllama.vision.*` keys).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    /// Side of a tile in pixels (560).
    pub image_size: usize,
    /// Side of a patch in pixels (14).
    pub patch_size: usize,
    /// Most tiles per image (4).
    pub max_tiles: usize,
    /// Encoder width (1280).
    pub width: usize,
    /// Attention heads (16, of 80 dimensions).
    pub n_head: usize,
    /// Feed-forward width (5120).
    pub n_ff: usize,
    /// Local (ungated) layers (32).
    pub n_local: usize,
    /// Global (gated) layers after them (8).
    pub n_global: usize,
    /// LayerNorm epsilon.
    pub eps: f32,
    /// Local layers whose inputs join the final state in the projector's input.
    pub intermediate: Vec<usize>,
    /// Width of the projected states: the text model's embedding width (4096).
    pub n_out: usize,
}

impl VisionConfig {
    /// Reads the encoder's shapes; fails if the file has no image encoder or
    /// one this code can't run.
    pub fn from_gguf(f: &GgufFile) -> Result<VisionConfig> {
        let arch = f.architecture().unwrap_or("mllama");
        let key = |k: &str| format!("{arch}.vision.{k}");
        let req = |k: &str| f.get_u64(&key(k)).map(|v| v as usize).with_context(|| format!("missing {}", key(k)));
        let intermediate: Vec<usize> = f
            .get_array(&key("intermediate_layers_indices"))
            .and_then(|a| a.as_i64_vec())
            .with_context(|| format!("missing {}", key("intermediate_layers_indices")))?
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let mm = f.tensor("mm.0.weight").context("model is missing tensor mm.0.weight")?;
        let cfg = VisionConfig {
            image_size: req("image_size")?,
            patch_size: req("patch_size")?,
            max_tiles: req("max_num_tiles")?,
            width: req("embedding_length")?,
            n_head: req("attention.head_count")?,
            n_ff: req("feed_forward_length")?,
            n_local: req("block_count")?,
            n_global: req("global.block_count")?,
            eps: f.get_f32(&key("attention.layer_norm_epsilon")).unwrap_or(1e-5),
            intermediate,
            n_out: mm.n_rows() as usize,
        };
        ensure!(cfg.patch_size > 0 && cfg.image_size % cfg.patch_size == 0, "unsupported vision image size {} (patches of {})", cfg.image_size, cfg.patch_size);
        ensure!((1..=16).contains(&cfg.max_tiles), "unsupported vision tile count {}", cfg.max_tiles);
        ensure!(cfg.n_head > 0 && cfg.width % cfg.n_head == 0, "unsupported vision heads ({} of width {})", cfg.n_head, cfg.width);
        ensure!(matches!(cfg.head_dim(), 80 | 128), "no attention kernel for vision heads of {}", cfg.head_dim());
        ensure!(cfg.intermediate.iter().all(|&l| l < cfg.n_local), "bad {}", key("intermediate_layers_indices"));
        ensure!(
            mm.row_len() as usize == cfg.width * (1 + cfg.intermediate.len()),
            "mm.0.weight takes {} inputs, expected {}",
            mm.row_len(),
            cfg.width * (1 + cfg.intermediate.len())
        );
        Ok(cfg)
    }

    /// Width of each attention head.
    pub fn head_dim(&self) -> usize {
        self.width / self.n_head
    }

    /// Patches per tile (1600).
    pub fn patches(&self) -> usize {
        (self.image_size / self.patch_size).pow(2)
    }

    /// Tokens per tile: the class token and the patches (1601).
    pub fn tile_tokens(&self) -> usize {
        self.patches() + 1
    }

    /// Tokens per tile with padding to a multiple of 8 (1608).
    pub fn tile_stride(&self) -> usize {
        self.tile_tokens().next_multiple_of(8)
    }

    /// Tokens the encoder runs: every tile, padded (6432).
    pub fn tokens(&self) -> usize {
        self.max_tiles * self.tile_stride()
    }

    /// Values per patch (3 × 14 × 14) rounded up to the matrix kernels' multiple of 8.
    pub fn patch_k(&self) -> usize {
        (3 * self.patch_size * self.patch_size).next_multiple_of(8)
    }

    /// The most image tokens the text model sees for one image (6404).
    pub fn max_image_tokens(&self) -> usize {
        self.max_tiles * self.tile_tokens()
    }
}

/// Tile arrangements (rows, columns) of at most `max_tiles` tiles, in the
/// order of the model's aspect-ratio tables (whose ids count from 1).
pub fn aspect_ratios(max_tiles: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for a in 1..=max_tiles {
        for b in 1..=max_tiles {
            if a * b <= max_tiles {
                v.push((a, b));
            }
        }
    }
    v
}

/// The canvas (height, width) an `h`×`w` image is fitted into: the
/// arrangement needing the smallest upscale, else the smallest downscale,
/// and of those the smallest (`get_optimal_tiled_canvas`).
pub fn optimal_canvas(h: usize, w: usize, max_tiles: usize, tile: usize) -> (usize, usize) {
    let arr = aspect_ratios(max_tiles);
    let scales: Vec<f64> = arr
        .iter()
        .map(|&(th, tw)| {
            let sh = (th * tile) as f64 / h as f64;
            let sw = (tw * tile) as f64 / w as f64;
            if sw > sh { sh } else { sw }
        })
        .collect();
    let up = scales.iter().copied().filter(|&s| s >= 1.0).reduce(f64::min);
    let sel = up.unwrap_or_else(|| scales.iter().copied().filter(|&s| s < 1.0).fold(f64::MIN, f64::max));
    let mut best: Option<(usize, (usize, usize))> = None;
    for (&(th, tw), &s) in arr.iter().zip(&scales) {
        let area = th * tw;
        if s == sel && best.is_none_or(|b| area < b.0) {
            best = Some((area, (th * tile, tw * tile)));
        }
    }
    best.expect("at least one arrangement").1
}

/// The size (height, width) an `h`×`w` image is resized to inside a canvas:
/// each side clamped between one tile and the canvas, keeping the aspect
/// ratio by the limiting side (`get_image_size_fit_to_canvas`).
pub fn fit_to_canvas(h: usize, w: usize, canvas_h: usize, canvas_w: usize, tile: usize) -> (usize, usize) {
    let tw = w.clamp(tile, canvas_w);
    let th = h.clamp(tile, canvas_h);
    let sh = th as f64 / h as f64;
    let sw = tw as f64 / w as f64;
    if sw < sh {
        (((h as f64 * sw).floor() as usize).max(1).min(th), tw)
    } else {
        (th, ((w as f64 * sh).floor() as usize).max(1).min(tw))
    }
}

/// An image ready for the encoder.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    /// Normalized pixels of each tile, `[tile][channel][y][x]`, tiles row by row.
    pub tiles: Vec<f32>,
    /// Tiles the image covers.
    pub n_tiles: usize,
    /// Its arrangement's id in the aspect-ratio tables (from 1, see [`aspect_ratios`]).
    pub ar_id: usize,
}

/// Decodes an image (PNG, JPEG or WebP) and prepares it for the encoder.
pub fn preprocess(bytes: &[u8], cfg: &VisionConfig) -> Result<PreparedImage> {
    let img = ::image::load_from_memory(bytes).context("decoding the image (PNG, JPEG or WebP)")?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    ensure!(w > 0 && h > 0, "the image is empty");
    // Transparent pixels over white, as transformers' convert_to_rgb does.
    let rgb = ::image::RgbImage::from_fn(w, h, |x, y| {
        let p = rgba.get_pixel(x, y).0;
        let a = p[3] as u32;
        let over = |v: u8| ((v as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
        ::image::Rgb([over(p[0]), over(p[1]), over(p[2])])
    });
    Ok(prepare_rgb(&rgb, cfg))
}

/// [`preprocess`] for decoded RGB pixels.
pub fn prepare_rgb(rgb: &::image::RgbImage, cfg: &VisionConfig) -> PreparedImage {
    let tile = cfg.image_size;
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (ch, cw) = optimal_canvas(h, w, cfg.max_tiles, tile);
    let (nh, nw) = fit_to_canvas(h, w, ch, cw, tile);
    let resized;
    let img = if (nh, nw) == (h, w) {
        rgb
    } else {
        resized = ::image::imageops::resize(rgb, nw as u32, nh as u32, ::image::imageops::FilterType::Triangle);
        &resized
    };
    let (rows, cols) = (ch / tile, cw / tile);
    let n_tiles = rows * cols;
    let ar_id = aspect_ratios(cfg.max_tiles).iter().position(|&a| a == (rows, cols)).expect("canvas from the table") + 1;
    let mut tiles = vec![0f32; n_tiles * 3 * tile * tile];
    for ty in 0..rows {
        for tx in 0..cols {
            let t = ty * cols + tx;
            for y in 0..tile {
                let py = ty * tile + y;
                for x in 0..tile {
                    let px = tx * tile + x;
                    // Black padding below and right of the image.
                    let p = if py < nh && px < nw { img.get_pixel(px as u32, py as u32).0 } else { [0; 3] };
                    for c in 0..3 {
                        tiles[((t * 3 + c) * tile + y) * tile + x] = (p[c] as f32 / 255.0 - MEAN[c]) / STD[c];
                    }
                }
            }
        }
    }
    PreparedImage { tiles, n_tiles, ar_id }
}

/// One encoder layer.
struct Block {
    /// LayerNorms as `[weight − 1 | bias]` (see `Ops::ln_mod_eps`).
    ln1: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    ln2: Buffer,
    /// MLP in (with bias, then exact GELU) and out (with bias).
    up: Mat,
    down: Mat,
    /// Global layers: the attention and MLP gates (tanh, as stored).
    gates: Option<(f32, f32)>,
}

/// Activations for one image, sized for `max_tiles` tiles.
struct Acts {
    /// Residual stream and normed copies, `[token][width]` (they swap roles
    /// for the global layers).
    x: Buffer,
    y: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    att: Buffer,
    /// MLP hidden states of one tile.
    hidden: Buffer,
    /// Unfolded patches of the image's tiles.
    patches: Buffer,
    /// Post-tile embeddings of the image's aspect ratio, gated.
    post: Buffer,
    /// `width` ones, for adding a vector to every row.
    ones: Buffer,
    /// Inputs of the intermediate layers.
    saved: Vec<Buffer>,
    /// Projected states of the image's tokens.
    out: Buffer,
}

/// Llama 3.2 Vision's image encoder and projector on one device.
pub struct MllamaVision {
    /// Shapes.
    pub cfg: VisionConfig,
    ops: Ops,
    rec: Recorder,
    /// Patch embedding: `width` rows of [`VisionConfig::patch_k`].
    patch: Mat,
    pre_ln: Buffer,
    post_ln: Buffer,
    local: Vec<Block>,
    global: Vec<Block>,
    /// The projector split by input: the final state's columns (with the
    /// bias), then each intermediate layer's.
    proj: Vec<Mat>,
    /// Class embedding.
    class: Vec<f32>,
    /// Position embedding times its gate (1 − tanh), `[tile token][width]`.
    pos: Vec<f32>,
    /// The per-tile position embedding's gate (tanh).
    gate_tile: f32,
    /// Pre- and post-tile embeddings times their gates, `[aspect ratio][tile][width]`.
    pre_tile: Vec<f32>,
    post_tile: Vec<f32>,
    act: Acts,
}

/// Tensors whose names start with these go to the GPU.
const GPU_PREFIXES: [&str; 4] = ["v.blk.", "v.global.blk.", "v.patch_embd.", "mm."];

/// Whether the file holds a Llama 3.2 Vision image encoder (as Ollama's
/// `llama3.2-vision` files do, beside the text model).
pub fn has_encoder(f: &GgufFile) -> bool {
    f.get_str("general.architecture") == Some("mllama") && f.tensor("v.patch_embd.weight").is_some()
}

/// Device memory the encoder needs: weights (in GPU layout), activations and
/// upload staging. 0 if the file has no image encoder.
pub fn gpu_bytes(f: &GgufFile) -> Result<u64> {
    if !has_encoder(f) {
        return Ok(0);
    }
    let cfg = VisionConfig::from_gguf(f)?;
    let weights: u64 = f
        .tensors
        .iter()
        .filter(|t| GPU_PREFIXES.iter().any(|p| t.name.starts_with(p)))
        .map(|t| (crate::repack::gpu_bytes(t.ty, (t.n_bytes() / t.ty.block_bytes() as u64) as usize) as u64).max(t.n_bytes()).max(t.n_elements() * 4 * (t.dims.len() == 1) as u64))
        .sum();
    let nw = (cfg.tokens() * cfg.width) as u64;
    let floats = (6 + cfg.intermediate.len() as u64) * nw
        + (cfg.tile_stride() * cfg.n_ff) as u64
        + (cfg.max_tiles * cfg.patches() * cfg.patch_k()) as u64
        + (cfg.max_image_tokens() * cfg.n_out) as u64;
    Ok(weights + floats * 4 + (64 << 20))
}

fn tensor<'a>(f: &'a GgufFile, name: &str) -> Result<&'a TensorInfo> {
    f.tensor(name).with_context(|| format!("model is missing tensor {name}"))
}

fn floats(f: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = tensor(f, name)?;
    let mut v = vec![0f32; t.n_elements() as usize];
    gguf::dequant::dequantize(t.ty, f.tensor_data(t), &mut v)?;
    Ok(v)
}

/// A one-value gate tensor. Ollama's converter stores the encoder's gates
/// already through tanh (and the position embedding's as 1 − tanh), the
/// factors themselves, unlike the text model's cross-attention gates.
fn gate(f: &GgufFile, name: &str) -> Result<f32> {
    let v = floats(f, name)?;
    ensure!(v.len() == 1, "{name} should hold one value");
    Ok(v[0])
}

fn host_matrix(f: &GgufFile, t: &TensorInfo) -> HostMatrix {
    HostMatrix { ty: t.ty, m: t.n_rows() as usize, k: t.row_len() as usize, data: f.tensor_data(t).to_vec() }
}

/// Bytes per element of a float format.
fn float_bytes(t: &TensorInfo) -> Result<usize> {
    Ok(match t.ty {
        GgmlType::F16 | GgmlType::BF16 => 2,
        GgmlType::F32 => 4,
        ty => bail!("{} is {}, expected a float format", t.name, ty.name()),
    })
}

impl MllamaVision {
    /// Uploads the encoder and projector of `f` to `dev`.
    pub fn load(dev: &Device, f: &GgufFile) -> Result<MllamaVision> {
        let cfg = VisionConfig::from_gguf(f)?;
        let mut ops = Ops::new(dev)?;
        let mut rec = dev.recorder()?;
        let w = cfg.width;
        let mat = |ops: &mut Ops, rec: &mut Recorder, name: &str| -> Result<Mat> {
            let t = tensor(f, &format!("{name}.weight"))?;
            ensure!(crate::kernels::GPU_TYPES.contains(&t.ty), "tensor {} uses {}, which has no GPU kernel yet", t.name, t.ty.name());
            let bias_name = format!("{name}.bias");
            let bias = if f.tensor(&bias_name).is_some() { Some(floats(f, &bias_name)?) } else { None };
            ops.upload_mat(rec, &host_matrix(f, t), bias.as_deref())
        };
        let ln = |ops: &mut Ops, rec: &mut Recorder, name: &str| -> Result<Buffer> {
            let mut m: Vec<f32> = floats(f, &format!("{name}.weight"))?.iter().map(|v| v - 1.0).collect();
            m.extend(floats(f, &format!("{name}.bias"))?);
            ensure!(m.len() == 2 * w, "{name} should hold {w} values");
            ops.upload_f32(rec, &m)
        };
        let block = |ops: &mut Ops, rec: &mut Recorder, p: &str, gated: bool| -> Result<Block> {
            Ok(Block {
                ln1: ln(ops, rec, &format!("{p}.attn_norm"))?,
                q: mat(ops, rec, &format!("{p}.attn_q"))?,
                k: mat(ops, rec, &format!("{p}.attn_k"))?,
                v: mat(ops, rec, &format!("{p}.attn_v"))?,
                o: mat(ops, rec, &format!("{p}.attn_output"))?,
                ln2: ln(ops, rec, &format!("{p}.ffn_norm"))?,
                up: mat(ops, rec, &format!("{p}.ffn_up"))?,
                down: mat(ops, rec, &format!("{p}.ffn_down"))?,
                gates: if gated { Some((gate(f, &format!("{p}.attn_gate"))?, gate(f, &format!("{p}.ffn_gate"))?)) } else { None },
            })
        };

        // Patch embedding [patch][patch][3][width]: one row of 3·p·p values
        // per output, padded to the matrix kernels' multiple of 8.
        let pt = tensor(f, "v.patch_embd.weight")?;
        let es = float_bytes(pt)?;
        let (kk, pk) = (3 * cfg.patch_size * cfg.patch_size, cfg.patch_k());
        ensure!(pt.n_elements() as usize == kk * w, "v.patch_embd.weight has {} values, expected {}", pt.n_elements(), kk * w);
        let src = f.tensor_data(pt);
        let mut data = vec![0u8; w * pk * es];
        for o in 0..w {
            data[o * pk * es..][..kk * es].copy_from_slice(&src[o * kk * es..][..kk * es]);
        }
        let patch = ops.upload_mat(&mut rec, &HostMatrix { ty: pt.ty, m: w, k: pk, data }, None)?;

        let pre_ln = ln(&mut ops, &mut rec, "v.pre_ln")?;
        let post_ln = ln(&mut ops, &mut rec, "v.post_ln")?;
        let local = (0..cfg.n_local).map(|l| block(&mut ops, &mut rec, &format!("v.blk.{l}"), false)).collect::<Result<Vec<_>>>()?;
        let global = (0..cfg.n_global).map(|l| block(&mut ops, &mut rec, &format!("v.global.blk.{l}"), true)).collect::<Result<Vec<_>>>()?;

        // The projector's inputs are the final state, then each width
        // dimension's intermediate states side by side (d · L + l): split
        // its columns into one matrix per source.
        let mm = tensor(f, "mm.0.weight")?;
        let es = float_bytes(mm)?;
        let (n_in, n_out, n_int) = (mm.row_len() as usize, cfg.n_out, cfg.intermediate.len());
        let src = f.tensor_data(mm);
        let columns = |col: &dyn Fn(usize) -> usize| -> HostMatrix {
            let mut data = vec![0u8; n_out * w * es];
            for r in 0..n_out {
                for d in 0..w {
                    data[(r * w + d) * es..][..es].copy_from_slice(&src[(r * n_in + col(d)) * es..][..es]);
                }
            }
            HostMatrix { ty: mm.ty, m: n_out, k: w, data }
        };
        let bias = floats(f, "mm.0.bias")?;
        ensure!(bias.len() == n_out, "mm.0.bias should hold {n_out} values");
        let mut proj = vec![ops.upload_mat(&mut rec, &columns(&|d| d), Some(&bias))?];
        for l in 0..n_int {
            proj.push(ops.upload_mat(&mut rec, &columns(&|d| w + d * n_int + l), None)?);
        }

        // Embedding tables used on the host.
        let (tt, nt) = (cfg.tile_tokens(), cfg.max_tiles);
        let class = floats(f, "v.class_embd")?;
        ensure!(class.len() == w, "v.class_embd should hold {w} values");
        // One gate weighs both position embeddings: 1 − tanh(g) and tanh(g).
        let g_pos = gate(f, "v.position_embd.gate")?;
        let gate_tile = gate(f, "v.tile_position_embd.gate")?;
        ensure!((g_pos + gate_tile - 1.0).abs() < 1e-3, "v.position_embd.gate and v.tile_position_embd.gate should add up to 1 (gates stored through tanh)");
        let pos: Vec<f32> = floats(f, "v.position_embd.weight")?.iter().map(|v| v * g_pos).collect();
        ensure!(pos.len() == tt * w, "v.position_embd.weight should hold {} values", tt * w);
        let tile_t = tensor(f, "v.tile_position_embd.weight")?;
        let n_ar = aspect_ratios(nt).len() + 1;
        ensure!(
            tile_t.row_len() as usize == nt * tt * w && tile_t.n_rows() as usize >= n_ar,
            "v.tile_position_embd.weight has shape {:?}, expected [{}, {n_ar}]",
            tile_t.dims,
            nt * tt * w
        );
        let tile_table = |name: &str| -> Result<Vec<f32>> {
            let g = gate(f, &format!("{name}.gate"))?;
            let v: Vec<f32> = floats(f, &format!("{name}.weight"))?.iter().map(|v| v * g).collect();
            ensure!(v.len() >= n_ar * nt * w, "{name}.weight should hold {n_ar} rows of {}", nt * w);
            Ok(v)
        };
        let pre_tile = tile_table("v.pre_tile_position_embd")?;
        let post_tile = tile_table("v.post_tile_position_embd")?;

        let nw = cfg.tokens() * w;
        let buf = |n: usize| ops.buffer(n);
        let act = Acts {
            x: buf(nw)?,
            y: buf(nw)?,
            q: buf(nw)?,
            k: buf(nw)?,
            v: buf(nw)?,
            att: buf(nw)?,
            hidden: buf(cfg.tile_stride() * cfg.n_ff)?,
            patches: buf(nt * cfg.patches() * pk)?,
            post: buf(nt * w)?,
            saved: (0..n_int).map(|_| buf(nw)).collect::<Result<_>>()?,
            out: buf(cfg.max_image_tokens() * n_out)?,
            ones: ops.upload_f32(&mut rec, &vec![1.0; w])?,
        };
        Ok(MllamaVision { cfg, ops, rec, patch, pre_ln, post_ln, local, global, proj, class, pos, gate_tile, pre_tile, post_tile, act })
    }

    /// Embeddings added to the patch embeddings: per tile, the class token
    /// and the gated pre-tile embedding of the patches, plus the weighted
    /// position and per-tile position embeddings; padding rows 0.
    fn embeddings(&self, f: &GgufFile, ar: usize) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (w, tp, tt, nt) = (c.width, c.tile_stride(), c.tile_tokens(), c.max_tiles);
        let ti = tensor(f, "v.tile_position_embd.weight")?;
        let rb = ti.row_bytes() as usize;
        let mut tile = vec![0f32; nt * tt * w];
        gguf::dequant::dequantize(ti.ty, &f.tensor_data(ti)[ar * rb..(ar + 1) * rb], &mut tile)?;
        let pre = &self.pre_tile[ar * nt * w..(ar + 1) * nt * w];
        let mut e = vec![0f32; nt * tp * w];
        for t in 0..nt {
            for j in 0..tt {
                let dst = &mut e[(t * tp + j) * w..][..w];
                let (tl, pos) = (&tile[(t * tt + j) * w..][..w], &self.pos[j * w..][..w]);
                let base = if j == 0 { &self.class[..] } else { &pre[t * w..][..w] };
                for d in 0..w {
                    dst[d] = base[d] + pos[d] + self.gate_tile * tl[d];
                }
            }
        }
        Ok(e)
    }

    /// The image's patches as matrix rows: `[tile][patch][channel · p · p + y · p + x]`.
    fn unfold(&self, img: &PreparedImage) -> Vec<f32> {
        let c = &self.cfg;
        let (s, p, pk) = (c.image_size, c.patch_size, c.patch_k());
        let g = s / p;
        let np = g * g;
        let mut out = vec![0f32; img.n_tiles * np * pk];
        for t in 0..img.n_tiles {
            let tile = &img.tiles[t * 3 * s * s..(t + 1) * 3 * s * s];
            for py in 0..g {
                for px in 0..g {
                    let row = &mut out[(t * np + py * g + px) * pk..][..pk];
                    for ch in 0..3 {
                        for ky in 0..p {
                            let src = &tile[(ch * s + py * p + ky) * s + px * p..][..p];
                            row[(ch * p + ky) * p..][..p].copy_from_slice(src);
                        }
                    }
                }
            }
        }
        out
    }

    /// Runs the encoder and projector on `img` (prepared with this model's
    /// [`VisionConfig`]): `n_out` floats for each of its tokens, tile after
    /// tile, 1601 per tile (class token first).
    pub fn encode(&mut self, f: &GgufFile, img: &PreparedImage) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let (w, tp, tt, nt, np, pk) = (c.width, c.tile_stride(), c.tile_tokens(), c.max_tiles, c.patches(), c.patch_k());
        ensure!(
            (1..=nt).contains(&img.n_tiles) && (1..=aspect_ratios(nt).len()).contains(&img.ar_id) && img.tiles.len() == img.n_tiles * 3 * c.image_size * c.image_size,
            "the image was prepared for another model"
        );
        let n = nt * tp;
        let nw = n * w;
        let e = self.embeddings(f, img.ar_id)?;
        let patches = self.unfold(img);
        let post = self.post_tile[img.ar_id * nt * w..(img.ar_id + 1) * nt * w].to_vec();
        let MllamaVision { ops, rec, patch, pre_ln, post_ln, local, global, proj, act, .. } = self;
        ops.write(rec, &act.y, 0, &e)?;
        ops.write(rec, &act.patches, 0, &patches)?;
        ops.write(rec, &act.post, 0, &post)?;
        ops.begin(rec)?;
        // Patch embeddings on top of the other embeddings (missing tiles' pixels are 0).
        for t in 0..img.n_tiles {
            ops.matmul(rec, patch, fs(&act.patches, t * np * pk, np * pk), fs(&act.y, (t * tp + 1) * w, np * w), np, w, 0, true)?;
        }
        ops.ln_mod_eps(rec, fs(&act.y, 0, nw), pre_ln.whole(), fs(&act.x, 0, nw), n, w, 0, w, c.eps)?;
        for t in 0..nt {
            rec.fill(fs(&act.x, (t * tp + tt) * w, (tp - tt) * w), 0)?;
        }
        for (l, b) in local.iter().enumerate() {
            for i in (0..c.intermediate.len()).filter(|&i| c.intermediate[i] == l) {
                rec.copy(fs(&act.x, 0, nw), fs(&act.saved[i], 0, nw))?;
            }
            run_block(ops, rec, &c, b, &act.x, &act.y, act, img.n_tiles)?;
        }
        ops.ln_mod_eps(rec, fs(&act.x, 0, nw), post_ln.whole(), fs(&act.y, 0, nw), n, w, 0, w, c.eps)?;
        for t in 0..nt {
            ops.gate_add(rec, fs(&act.y, t * tp * w, tp * w), fs(&act.ones, 0, w), fs(&act.post, 0, nt * w), tp, w, 0, 0, t * w)?;
        }
        for b in global.iter() {
            run_block(ops, rec, &c, b, &act.y, &act.x, act, img.n_tiles)?;
        }
        // Projector over the image's own tokens.
        let d = c.n_out;
        for t in 0..img.n_tiles {
            let out = || fs(&act.out, t * tt * d, tt * d);
            ops.matmul(rec, &proj[0], fs(&act.y, t * tp * w, tt * w), out(), tt, d, 0, false)?;
            for (i, m) in proj[1..].iter().enumerate() {
                ops.matmul(rec, m, fs(&act.saved[i], t * tp * w, tt * w), out(), tt, d, 0, true)?;
            }
        }
        rec.submit_and_wait().context("running the image encoder")?;
        ops.read(rec, &act.out, 0, img.n_tiles * tt * d)
    }
}

/// One encoder layer on residual stream `h`, with `s` as scratch for its
/// normed input; global layers gate their attention and MLP outputs.
#[allow(clippy::too_many_arguments)]
fn run_block(ops: &Ops, rec: &mut Recorder, c: &VisionConfig, b: &Block, h: &Buffer, s: &Buffer, act: &Acts, tiles: usize) -> Result<()> {
    let (w, tp, ff) = (c.width, c.tile_stride(), c.n_ff);
    let n = c.tokens();
    let nw = n * w;
    ops.ln_mod_eps(rec, fs(h, 0, nw), b.ln1.whole(), fs(s, 0, nw), n, w, 0, w, c.eps)?;
    ops.matmul(rec, &b.q, fs(s, 0, nw), fs(&act.q, 0, nw), n, w, 0, false)?;
    ops.matmul(rec, &b.k, fs(s, 0, nw), fs(&act.k, 0, nw), n, w, 0, false)?;
    ops.matmul(rec, &b.v, fs(s, 0, nw), fs(&act.v, 0, nw), n, w, 0, false)?;
    let hd = c.head_dim();
    let p = FlashParams {
        n_q: n as u32,
        n_kv: n as u32,
        n_head: c.n_head as u32,
        n_head_kv: c.n_head as u32,
        q_stride: w as u32,
        kv_stride: w as u32,
        o_stride: w as u32,
        causal: 2,
        valid: n as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        q0: 0,
        tile: tp as u32,
        tile_valid: c.tile_tokens() as u32,
        tiles: tiles as u32,
    };
    ops.attention(rec, fs(&act.q, 0, nw), fs(&act.k, 0, nw), fs(&act.v, 0, nw), fs(&act.att, 0, nw), p, hd)?;
    match b.gates {
        None => ops.matmul(rec, &b.o, fs(&act.att, 0, nw), fs(h, 0, nw), n, w, 0, true)?,
        Some((ga, _)) => {
            ops.matmul(rec, &b.o, fs(&act.att, 0, nw), fs(s, 0, nw), n, w, 0, false)?;
            ops.axpy(rec, fs(h, 0, nw), fs(s, 0, nw), nw, ga)?;
        }
    }
    ops.ln_mod_eps(rec, fs(h, 0, nw), b.ln2.whole(), fs(s, 0, nw), n, w, 0, w, c.eps)?;
    // The MLP one tile at a time.
    let tw = tp * w;
    let hid = || fs(&act.hidden, 0, tp * ff);
    for t in 0..n / tp {
        ops.matmul(rec, &b.up, fs(s, t * tw, tw), hid(), tp, ff, 0, false)?;
        ops.gelu(rec, hid(), tp * ff)?;
        match b.gates {
            None => ops.matmul(rec, &b.down, hid(), fs(h, t * tw, tw), tp, w, 0, true)?,
            Some((_, gf)) => {
                ops.matmul(rec, &b.down, hid(), fs(&act.att, t * tw, tw), tp, w, 0, false)?;
                ops.axpy(rec, fs(h, t * tw, tw), fs(&act.att, t * tw, tw), tw, gf)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_ratio_table_matches_the_processor() {
        assert_eq!(aspect_ratios(4), vec![(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (3, 1), (4, 1)]);
    }

    /// Canvases and sizes as transformers' MllamaImageProcessor picks them.
    #[test]
    fn canvas_and_fit_match_the_processor() {
        // (h, w) → canvas (h, w), resized (h, w)
        let cases = [
            ((560, 560), (560, 560), (560, 560)),
            ((100, 100), (560, 560), (560, 560)),
            ((480, 640), (560, 1120), (480, 640)),
            ((1080, 1920), (1120, 1120), (630, 1120)),
            ((1000, 800), (1120, 1120), (1000, 800)),
            ((300, 2000), (560, 2240), (300, 2000)),
            ((4000, 3000), (1120, 1120), (1120, 840)),
            ((2000, 500), (2240, 560), (2000, 500)),
            ((1, 5000), (560, 2240), (1, 2240)),
            ((700, 1300), (1120, 1120), (603, 1120)),
        ];
        for ((h, w), canvas, fit) in cases {
            let c = optimal_canvas(h, w, 4, 560);
            assert_eq!(c, canvas, "canvas for {h}x{w}");
            assert_eq!(fit_to_canvas(h, w, c.0, c.1, 560), fit, "fit for {h}x{w}");
        }
    }
}
