//! Pieces the image encoders share ([`crate::qwen_vision`],
//! [`crate::gemma_vision`], [`crate::clip_vision`]): decoding, resizing as
//! llama.cpp's `mtmd-image.cpp` does (a port of Pillow's resampling), the
//! sizes its preprocessors pick, and reading a projector's tensors.

use anyhow::{Context, Result, ensure};
use gguf::{GgufFile, TensorInfo};

/// Resampling filter of [`resize`] (llama.cpp's `RESIZE_ALGO_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    /// Triangle filter, support 1.
    Bilinear,
    /// Cubic convolution with a = −0.5 (Pillow's), support 2.
    Bicubic,
}

/// Decodes an image (PNG, JPEG or WebP) to 8-bit RGB (`[y][x][channel]`)
/// and its size. Alpha is dropped, as llama.cpp's decoders (stb_image,
/// wuffs) do.
pub fn decode_rgb(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    let img = ::image::load_from_memory(bytes).context("decoding the image (PNG, JPEG or WebP)")?;
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    ensure!(w > 0 && h > 0, "the image is empty");
    Ok((rgba.as_raw().chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(), w, h))
}

/// Pillow's resampling of 8-bit RGB (`src` `w`×`h` to `tw`×`th`), as
/// llama.cpp's `resize_pillow` ports it: per output pixel, filter weights
/// over the input pixels within the support (times the scale when
/// shrinking), normalized, rounded to 22 fractional bits; a horizontal pass
/// into 8-bit pixels, then a vertical one. A side that keeps its size skips
/// its pass.
pub fn resize(src: &[u8], w: usize, h: usize, tw: usize, th: usize, filter: Filter) -> Vec<u8> {
    const BITS: u32 = 22;
    let support0 = match filter {
        Filter::Bilinear => 1.0,
        Filter::Bicubic => 2.0,
    };
    let kernel = move |x: f64| -> f64 {
        let x = x.abs();
        match filter {
            Filter::Bilinear => {
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Filter::Bicubic => {
                let a = -0.5;
                if x < 1.0 {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            }
        }
    };
    // Bounds (first input pixel, count) and fixed-point weights per output pixel.
    let weights = |n_in: usize, n_out: usize| -> (Vec<(usize, usize)>, Vec<i32>, usize) {
        let scale = n_in as f64 / n_out as f64;
        let fscale = scale.max(1.0);
        let support = support0 * fscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = Vec::with_capacity(n_out);
        let mut k = vec![0i32; n_out * ksize];
        for xx in 0..n_out {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize - xmin;
            let mut ws: Vec<f64> = (0..xmax).map(|x| kernel((x as f64 + xmin as f64 - center + 0.5) / fscale)).collect();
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

/// Fits an image into a `side`×`side` square keeping its aspect ratio and
/// pads the rest with `pad` (llama.cpp's fixed-size preprocessor with its
/// default `PAD_CEIL`): scaled by the smaller of the two side ratios, sides
/// rounded up (at most `side`), resized with `filter` and centred (offsets
/// rounded down). A square image is only resized.
pub fn letterbox(rgb: &[u8], w: usize, h: usize, side: usize, filter: Filter, pad: [u8; 3]) -> Vec<u8> {
    if w == side && h == side {
        return rgb.to_vec();
    }
    let scale = (side as f32 / w as f32).min(side as f32 / h as f32);
    let nw = ((w as f32 * scale).ceil() as usize).min(side);
    let nh = ((h as f32 * scale).ceil() as usize).min(side);
    let small = resize(rgb, w, h, nw, nh, filter);
    let mut out: Vec<u8> = std::iter::repeat_n(pad, side * side).flatten().collect();
    let (ox, oy) = ((side - nw) / 2, (side - nh) / 2);
    for y in 0..nh {
        let dst = ((oy + y) * side + ox) * 3;
        out[dst..dst + nw * 3].copy_from_slice(&small[y * nw * 3..(y + 1) * nw * 3]);
    }
    out
}

/// The size an image of `w`×`h` is resized to keeping its aspect ratio
/// (llama.cpp's `calc_size_preserved_ratio`, transformers' `smart_resize`):
/// sides rounded to multiples of `align`; if that is more than `max_pixels`,
/// both shrink by √(w·h / max_pixels) and round down, if less than
/// `min_pixels`, they grow by √(min_pixels / (w·h)) and round up.
pub fn preserved_ratio(w: usize, h: usize, align: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let a = align as f32;
    let round = |x: f32| ((x / a).round() as usize) * align;
    let ceil = |x: f32| ((x / a).ceil() as usize) * align;
    let floor = |x: f32| ((x / a).floor() as usize) * align;
    let (wf, hf) = (w as f32, h as f32);
    let mut wb = align.max(round(wf));
    let mut hb = align.max(round(hf));
    if max_pixels > 0 && hb * wb > max_pixels {
        let beta = (hf * wf / max_pixels as f32).sqrt();
        hb = align.max(floor(hf / beta));
        wb = align.max(floor(wf / beta));
    } else if min_pixels > 0 && hb * wb < min_pixels {
        let beta = (min_pixels as f32 / (hf * wf)).sqrt();
        hb = ceil(hf * beta);
        wb = ceil(wf * beta);
    }
    (wb, hb)
}

/// Normalized pixels: `(v / 255 − mean[c]) / std[c]`, as a lookup per channel.
pub fn norm_tables(mean: [f32; 3], std: [f32; 3]) -> [[f32; 256]; 3] {
    let mut t = [[0f32; 256]; 3];
    for (c, tc) in t.iter_mut().enumerate() {
        for (v, o) in tc.iter_mut().enumerate() {
            *o = (v as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    t
}

/// Cuts normalized pixels (`w`×`h`, 8-bit RGB through `norm`) into `p`×`p`
/// patches row by row, each `[channel][y][x]`: the layout of a patch
/// embedding's kernel (`[out][channel][p][p]`, ggml dims `[p, p, 3, out]`).
pub fn patches(rgb: &[u8], w: usize, h: usize, p: usize, norm: &[[f32; 256]; 3]) -> Vec<f32> {
    let (ph, pw) = (h / p, w / p);
    let k = 3 * p * p;
    let mut out = vec![0f32; ph * pw * k];
    for py in 0..ph {
        for px in 0..pw {
            let row = &mut out[(py * pw + px) * k..][..k];
            for (c, nc) in norm.iter().enumerate() {
                for ky in 0..p {
                    for kx in 0..p {
                        let (y, x) = (py * p + ky, px * p + kx);
                        row[(c * p + ky) * p + kx] = nc[rgb[(y * w + x) * 3 + c] as usize];
                    }
                }
            }
        }
    }
    out
}

/// Rows of `k` floats widened to `kp` with zeros: the float matrix kernels
/// read weights in blocks of 8 along a row, so a patch embedding over
/// 3·14·14 = 588 values runs as one over 592.
pub fn pad_rows(x: &[f32], k: usize, kp: usize) -> Vec<f32> {
    if k == kp {
        return x.to_vec();
    }
    let mut out = vec![0f32; x.len() / k * kp];
    for (d, s) in out.chunks_exact_mut(kp).zip(x.chunks_exact(k)) {
        d[..k].copy_from_slice(s);
    }
    out
}

/// Averages `k`×`k` windows of a `[row][col][width]` grid (`ny`×`nx`, both
/// multiples of `k`), row by row: ggml's `pool_2d` (average, stride `k`) as
/// llama.cpp's Gemma encoders use it.
pub fn avg_pool(x: &[f32], nx: usize, ny: usize, width: usize, k: usize) -> Vec<f32> {
    let (ox, oy) = (nx / k, ny / k);
    let mut out = vec![0f32; ox * oy * width];
    let area = (k * k) as f32;
    for y in 0..oy {
        for c in 0..ox {
            let dst = &mut out[(y * ox + c) * width..][..width];
            for dy in 0..k {
                for dx in 0..k {
                    let s = &x[((y * k + dy) * nx + c * k + dx) * width..][..width];
                    dst.iter_mut().zip(s).for_each(|(d, v)| *d += v);
                }
            }
            dst.iter_mut().for_each(|d| *d /= area);
        }
    }
    out
}

/// A projector tensor, or an error naming it.
pub fn tensor<'a>(f: &'a GgufFile, name: &str) -> Result<&'a TensorInfo> {
    f.tensor(name).with_context(|| format!("projector is missing tensor {name}"))
}

/// A projector tensor as f32 values.
pub fn floats(f: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = tensor(f, name)?;
    let mut v = vec![0f32; t.n_elements() as usize];
    gguf::dequant::dequantize(t.ty, f.tensor_data(t), &mut v)?;
    Ok(v)
}

/// Device bytes of tensor `t` uploaded as a weight (GPU layout, or f32 for vectors).
pub fn weight_bytes(t: &TensorInfo) -> u64 {
    (crate::repack::gpu_bytes(t.ty, (t.n_bytes() / t.ty.block_bytes() as u64) as usize) as u64)
        .max(t.n_bytes())
        .max(t.n_elements() * 4 * (t.dims.len() == 1) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_llama_cpp() {
        // Gemma 4: 48-pixel cells, 70 to 280 tokens.
        let cell = 48 * 48;
        assert_eq!(preserved_ratio(640, 427, 48, 70 * cell, 280 * cell), (624, 432));
        assert_eq!(preserved_ratio(1920, 1088, 48, 70 * cell, 280 * cell), (1056, 576));
        assert_eq!(preserved_ratio(100, 50, 48, 70 * cell, 280 * cell), (576, 288));
    }

    #[test]
    fn letterbox_centres() {
        let rgb = vec![200u8; 4 * 2 * 3];
        let out = letterbox(&rgb, 4, 2, 4, Filter::Bilinear, [1, 2, 3]);
        assert_eq!(&out[..3], &[1, 2, 3]);
        assert_eq!(&out[4 * 3..4 * 3 + 3], &[200, 200, 200]);
        assert_eq!(&out[3 * 4 * 3..3 * 4 * 3 + 3], &[1, 2, 3]);
    }

    #[test]
    fn pool_averages_windows() {
        let x: Vec<f32> = (0..16).map(|v| v as f32).collect();
        assert_eq!(avg_pool(&x, 4, 4, 1, 2), vec![2.5, 4.5, 10.5, 12.5]);
    }
}
