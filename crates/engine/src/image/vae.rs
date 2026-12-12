//! The decoder half of diffusers' `AutoencoderKL` (also the FLUX.1 and
//! FLUX.2 VAEs): latents → RGB through a mid block (two resnets around one
//! self-attention) and up blocks of resnets with 2x nearest-neighbour
//! upsampling convolutions. All weights f32, activations channels-last.
//! Large images are decoded in overlapping tiles blended like diffusers'
//! tiled decoding, so memory does not grow with the image.

use anyhow::{Context, Result, ensure};
use gguf::GgmlType;
use gpu::{Buffer, Recorder};

use super::ops::{Mat, Ops, fs};
use super::tensors::{HostMatrix, ModelFiles};

/// Tile size and overlap, in latent pixels (8 image pixels each).
const VAE_TILE: usize = 64;
const VAE_OVERLAP: usize = 16;

struct Resnet {
    norm1: Buffer,
    conv1: Mat,
    norm2: Buffer,
    conv2: Mat,
    shortcut: Option<Mat>,
    cin: usize,
    cout: usize,
}

struct VaeAttn {
    norm: Buffer,
    q: Mat,
    k: Mat,
    /// f32 `[c][c]`, read as the input of a product that yields Vᵀ; its bias
    /// is folded into `out`'s (attention rows sum to 1).
    v: Mat,
    out: Mat,
}

/// A loaded VAE decoder (`vae/decoder.*` and, if the model has one,
/// `vae/post_quant_conv`). Decode with [`Decoder::decode`].
pub struct Decoder {
    /// Latent channels it takes.
    pub latent_ch: usize,
    post_quant: Option<Mat>,
    conv_in: Mat,
    mid: (Resnet, VaeAttn, Resnet),
    /// (resnets, upsampler) per up block.
    up: Vec<(Vec<Resnet>, Option<Mat>)>,
    norm_out: Buffer,
    conv_out: Mat,
    top_ch: usize,
}

/// A convolution weight `[cout][cin][kh][kw]` as f32 `[cout][tap][cin]`, with bias.
fn conv(ops: &mut Ops, rec: &mut Recorder, files: &ModelFiles, name: &str) -> Result<Mat> {
    let t = files.tensor(&format!("{name}.weight"))?;
    ensure!(t.shape.len() == 4, "{name}: expected a 4-D convolution weight, got {:?}", t.shape);
    let (co, ci, kh, kw) = (t.shape[0], t.shape[1], t.shape[2], t.shape[3]);
    let src = t.to_f32()?;
    let taps = kh * kw;
    let mut w = vec![0f32; co * taps * ci];
    for o in 0..co {
        for i in 0..ci {
            for tap in 0..taps {
                w[(o * taps + tap) * ci + i] = src[(o * ci + i) * taps + tap];
            }
        }
    }
    let bias = files.f32(&format!("{name}.bias"))?;
    let hm = HostMatrix { ty: GgmlType::F32, m: co, k: taps * ci, data: w.iter().flat_map(|v| v.to_le_bytes()).collect() };
    ops.upload_mat(rec, &hm, Some(&bias))
}

/// The single-head attention weights (f32), with V's bias folded into the output's.
fn attn(ops: &mut Ops, rec: &mut Recorder, files: &ModelFiles, p: &str) -> Result<VaeAttn> {
    let f32m = |name: &str| -> Result<(HostMatrix, Vec<f32>)> {
        let t = files.tensor(&format!("{p}.{name}.weight"))?;
        let (m, k) = (t.shape[0], t.shape[1]);
        let w = t.to_f32()?;
        let b = files.f32(&format!("{p}.{name}.bias"))?;
        Ok((HostMatrix { ty: GgmlType::F32, m, k, data: w.iter().flat_map(|v| v.to_le_bytes()).collect() }, b))
    };
    let (q, qb) = f32m("to_q")?;
    let (k, kb) = f32m("to_k")?;
    let (v, vb) = f32m("to_v")?;
    let (o, mut ob) = f32m("to_out.0")?;
    let ow = o.to_f32()?;
    for (r, b) in ob.iter_mut().enumerate() {
        *b += (0..o.k).map(|c| ow[r * o.k + c] * vb[c]).sum::<f32>();
    }
    Ok(VaeAttn {
        norm: gn(ops, rec, files, &format!("{p}.group_norm"))?,
        q: ops.upload_mat(rec, &q, Some(&qb))?,
        k: ops.upload_mat(rec, &k, Some(&kb))?,
        v: ops.upload_mat(rec, &v, None)?,
        out: ops.upload_mat(rec, &o, Some(&ob))?,
    })
}

/// GroupNorm gamma and beta as one buffer `[gamma | beta]`.
fn gn(ops: &mut Ops, rec: &mut Recorder, files: &ModelFiles, name: &str) -> Result<Buffer> {
    let mut v = files.f32(&format!("{name}.weight"))?;
    v.extend(files.f32(&format!("{name}.bias"))?);
    ops.upload_f32(rec, &v)
}

/// Bytes the decoder's weights take on the GPU (all f32), for placement decisions.
pub fn weight_bytes(files: &ModelFiles) -> u64 {
    files.files.keys().filter(|n| n.starts_with("vae/decoder.") || n.starts_with("vae/post_quant_conv")).filter_map(|n| files.tensor(n).ok()).map(|t| t.numel() as u64 * 4).sum()
}

/// Scratch the decoder needs for one tile, in bytes (the largest of a tile's
/// activations three times, plus attention scores), for placement decisions.
pub fn scratch_bytes(files: &ModelFiles) -> u64 {
    let ch = files.json("vae/config.json").ok().and_then(|c| c["block_out_channels"].as_array().and_then(|a| a.first()).and_then(|v| v.as_u64())).unwrap_or(128);
    let px = (VAE_TILE * 8 * VAE_TILE * 8) as u64;
    3 * px * ch * 4 + (16 << 20) * 4
}

impl Decoder {
    /// Loads the decoder from `vae/` (config `vae/config.json`). With
    /// `post_quant`, `vae/post_quant_conv` runs first.
    pub fn load(ops: &mut Ops, rec: &mut Recorder, files: &ModelFiles, post_quant: bool) -> Result<Decoder> {
        let vc = files.json("vae/config.json")?;
        let u = |k: &str| vc[k].as_u64().map(|x| x as usize).with_context(|| format!("VAE config has no {k}"));
        let latent_ch = u("latent_channels")?;
        let chans: Vec<usize> = vc["block_out_channels"].as_array().context("no block_out_channels")?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
        let per_block = u("layers_per_block")? + 1;
        let resnet = |ops: &mut Ops, rec: &mut Recorder, p: &str, cin: usize, cout: usize| -> Result<Resnet> {
            Ok(Resnet {
                norm1: gn(ops, rec, files, &format!("{p}.norm1"))?,
                conv1: conv(ops, rec, files, &format!("{p}.conv1"))?,
                norm2: gn(ops, rec, files, &format!("{p}.norm2"))?,
                conv2: conv(ops, rec, files, &format!("{p}.conv2"))?,
                shortcut: if cin != cout { Some(conv(ops, rec, files, &format!("{p}.conv_shortcut"))?) } else { None },
                cin,
                cout,
            })
        };
        let top = *chans.last().context("no VAE channels")?;
        let mid = (
            resnet(ops, rec, "vae/decoder.mid_block.resnets.0", top, top)?,
            attn(ops, rec, files, "vae/decoder.mid_block.attentions.0")?,
            resnet(ops, rec, "vae/decoder.mid_block.resnets.1", top, top)?,
        );
        let mut up = Vec::new();
        let rev: Vec<usize> = chans.iter().rev().copied().collect();
        let mut cin = top;
        for (i, &cout) in rev.iter().enumerate() {
            let mut rs = Vec::new();
            for j in 0..per_block {
                rs.push(resnet(ops, rec, &format!("vae/decoder.up_blocks.{i}.resnets.{j}"), if j == 0 { cin } else { cout }, cout)?);
            }
            let upsampler = if i + 1 < rev.len() { Some(conv(ops, rec, files, &format!("vae/decoder.up_blocks.{i}.upsamplers.0.conv"))?) } else { None };
            up.push((rs, upsampler));
            cin = cout;
        }
        Ok(Decoder {
            latent_ch,
            post_quant: if post_quant { Some(conv(ops, rec, files, "vae/post_quant_conv")?) } else { None },
            conv_in: conv(ops, rec, files, "vae/decoder.conv_in")?,
            mid,
            up,
            norm_out: gn(ops, rec, files, "vae/decoder.conv_norm_out")?,
            conv_out: conv(ops, rec, files, "vae/decoder.conv_out")?,
            top_ch: top,
        })
    }

    /// Decodes channels-last latents `[lh][lw][latent_ch]` (already unscaled)
    /// to RGB bytes, row-major, `8 * lh` by `8 * lw` pixels.
    pub fn decode(&self, ops: &mut Ops, rec: &mut Recorder, z: &[f32], lh: usize, lw: usize) -> Result<Vec<u8>> {
        let rgb = if lh <= VAE_TILE && lw <= VAE_TILE { self.decode_tile(ops, rec, z, lh, lw, "vae")? } else { self.decode_tiled(ops, rec, z, lh, lw)? };
        Ok(rgb.iter().map(|v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8).collect())
    }

    /// Decodes overlapping tiles of VAE_TILE latents (blending the overlaps
    /// linearly, as diffusers does), so memory does not grow with the image.
    fn decode_tiled(&self, ops: &mut Ops, rec: &mut Recorder, z: &[f32], lh: usize, lw: usize) -> Result<Vec<f32>> {
        let lc = self.latent_ch;
        let stride = VAE_TILE - VAE_OVERLAP;
        let blend = VAE_OVERLAP * 8;
        let keep = stride * 8;
        let (h, w) = (lh * 8, lw * 8);
        // (tile, height, width) per tile row and column.
        let mut rows: Vec<Vec<(Vec<f32>, usize, usize)>> = Vec::new();
        for i in (0..lh).step_by(stride) {
            let mut row = Vec::new();
            for j in (0..lw).step_by(stride) {
                let (th, tw) = ((i + VAE_TILE).min(lh) - i, (j + VAE_TILE).min(lw) - j);
                let mut tile = Vec::with_capacity(th * tw * lc);
                for y in i..i + th {
                    tile.extend_from_slice(&z[(y * lw + j) * lc..(y * lw + j + tw) * lc]);
                }
                let out = self.decode_tile(ops, rec, &tile, th, tw, &format!("vae tile {th}x{tw} at ({i}, {j})"))?;
                row.push((out, th * 8, tw * 8));
            }
            rows.push(row);
        }
        for i in 0..rows.len() {
            for j in 0..rows[i].len() {
                if i > 0 {
                    let (above, cur) = (rows[i - 1][j].clone(), &mut rows[i][j]);
                    let e = blend.min(above.1).min(cur.1);
                    for y in 0..e {
                        let t = y as f32 / e as f32;
                        for x in 0..cur.2.min(above.2) * 3 {
                            let a = above.0[(above.1 - e + y) * above.2 * 3 + x];
                            let b = &mut cur.0[y * cur.2 * 3 + x];
                            *b = a * (1.0 - t) + *b * t;
                        }
                    }
                }
                if j > 0 {
                    let left = rows[i][j - 1].clone();
                    let cur = &mut rows[i][j];
                    let e = blend.min(left.2).min(cur.2);
                    for y in 0..cur.1.min(left.1) {
                        for x in 0..e {
                            let t = x as f32 / e as f32;
                            for c in 0..3 {
                                let a = left.0[(y * left.2 + left.2 - e + x) * 3 + c];
                                let b = &mut cur.0[(y * cur.2 + x) * 3 + c];
                                *b = a * (1.0 - t) + *b * t;
                            }
                        }
                    }
                }
            }
        }
        // Each tile keeps its first `keep` rows and columns (the last ones all of theirs).
        let mut out = vec![0f32; h * w * 3];
        let mut y0 = 0;
        for (i, row) in rows.iter().enumerate() {
            let rh = if i + 1 == rows.len() { row[0].1 } else { keep };
            let mut x0 = 0;
            for (j, t) in row.iter().enumerate() {
                let cw = if j + 1 == row.len() { t.2 } else { keep };
                for y in 0..rh.min(h - y0) {
                    for x in 0..cw.min(w - x0) {
                        for c in 0..3 {
                            out[((y0 + y) * w + x0 + x) * 3 + c] = t.0[(y * t.2 + x) * 3 + c];
                        }
                    }
                }
                x0 += cw;
            }
            y0 += rh;
        }
        Ok(out)
    }

    /// Decodes channels-last latents `[lh][lw][latent_ch]` to RGB in [-1, 1].
    fn decode_tile(&self, ops: &mut Ops, rec: &mut Recorder, z: &[f32], lh: usize, lw: usize, name: &str) -> Result<Vec<f32>> {
        let lc = self.latent_ch;
        // Largest activation: the widest channel count at each resolution.
        let mut max = lh * lw * self.top_ch;
        let (mut hh, mut ww) = (lh, lw);
        for (rs, ups) in &self.up {
            for r in rs {
                max = max.max(hh * ww * r.cin.max(r.cout));
            }
            if ups.is_some() {
                hh *= 2;
                ww *= 2;
                max = max.max(hh * ww * rs.last().map_or(0, |r| r.cout));
            }
        }
        let (fh, fw) = (hh, ww);
        let zin = ops.upload_f32(rec, z)?;
        let bufs = [ops.buffer(max)?, ops.buffer(max)?, ops.buffer(max)?];
        let stats = ops.buffer(64)?;
        // Attention scores for a chunk of query rows (at most 16M floats).
        let att_hw = lh * lw;
        let scores_rows = ((16usize << 20) / att_hw).max(1);
        let scores = ops.buffer(scores_rows.min(att_hw) * att_hw)?;
        let part = ops.buffer(32 * (fh * fw).div_ceil(4096))?;
        let ops = &*ops;
        let mut cur = 0usize;
        let (mut hh, mut ww) = (lh, lw);
        ops.begin(rec)?;
        ops.stage(rec, || format!("{name}: input convolutions"))?;
        match &self.post_quant {
            Some(pq) => {
                ops.conv(rec, pq, zin.whole(), bufs[1].whole(), lh, lw, lc, 1, false)?;
                ops.conv(rec, &self.conv_in, bufs[1].whole(), bufs[0].whole(), lh, lw, lc, 3, false)?;
            }
            None => ops.conv(rec, &self.conv_in, zin.whole(), bufs[0].whole(), lh, lw, lc, 3, false)?,
        }
        let resnet = |rec: &mut Recorder, r: &Resnet, cur: &mut usize, hh: usize, ww: usize| -> Result<()> {
            ops.stage(rec, || format!("{name}: resnet {}->{} channels at {hh}x{ww}", r.cin, r.cout))?;
            let hw = hh * ww;
            let (a, b, c) = (*cur, (*cur + 1) % 3, (*cur + 2) % 3);
            rec.copy(fs(&bufs[a], 0, hw * r.cin), fs(&bufs[b], 0, hw * r.cin))?;
            ops.group_norm(rec, &bufs[b], &r.norm1, &stats, &part, hw, r.cin, 32, true)?;
            ops.conv(rec, &r.conv1, bufs[b].whole(), bufs[c].whole(), hh, ww, r.cin, 3, false)?;
            ops.group_norm(rec, &bufs[c], &r.norm2, &stats, &part, hw, r.cout, 32, true)?;
            ops.conv(rec, &r.conv2, bufs[c].whole(), bufs[b].whole(), hh, ww, r.cout, 3, false)?;
            match &r.shortcut {
                Some(sc) => {
                    ops.conv(rec, sc, bufs[a].whole(), bufs[c].whole(), hh, ww, r.cin, 1, false)?;
                    ops.add(rec, fs(&bufs[c], 0, hw * r.cout), fs(&bufs[b], 0, hw * r.cout), hw * r.cout)?;
                    *cur = c;
                }
                None => ops.add(rec, fs(&bufs[a], 0, hw * r.cout), fs(&bufs[b], 0, hw * r.cout), hw * r.cout)?,
            }
            Ok(())
        };
        resnet(rec, &self.mid.0, &mut cur, hh, ww)?;
        {
            // Self-attention over all latent pixels (one head of top_ch).
            ops.stage(rec, || format!("{name}: attention at {hh}x{ww}"))?;
            let at = &self.mid.1;
            let (hw, c) = (hh * ww, self.top_ch);
            let (a, b, s) = (cur, (cur + 1) % 3, (cur + 2) % 3);
            rec.copy(fs(&bufs[a], 0, hw * c), fs(&bufs[b], 0, hw * c))?;
            ops.group_norm(rec, &bufs[b], &at.norm, &stats, &part, hw, c, 32, false)?;
            // Q, K and Vᵀ in the third buffer; scores in chunks of queries.
            ensure!(3 * hw * c <= max, "VAE attention scratch does not fit");
            let xn = fs(&bufs[b], 0, hw * c);
            let q = fs(&bufs[s], 0, hw * c);
            let k = fs(&bufs[s], hw * c, hw * c);
            let vt = fs(&bufs[s], 2 * hw * c, hw * c);
            ops.matmul(rec, &at.q, xn, q, hw, c, 0, false)?;
            ops.matmul(rec, &at.k, xn, k, hw, c, 0, false)?;
            // Vᵀ[d][p] = Wv[d] · x[p]: the activations act as the weight matrix.
            ops.matmul_raw(rec, GgmlType::F32, xn, hw, c, None, at.v.buf.whole(), vt, c, hw, 0, false)?;
            let nq = scores_rows.min(hw);
            let mut q0 = 0;
            while q0 < hw {
                let rows = nq.min(hw - q0);
                let sc = fs(&scores, 0, rows * hw);
                ops.matmul_raw(rec, GgmlType::F32, k, hw, c, None, q.sub((q0 * c * 4) as u64, (rows * c * 4) as u64), sc, rows, hw, 0, false)?;
                ops.softmax_rows(rec, sc, rows, hw, 1.0 / (c as f32).sqrt())?;
                ops.matmul_raw(rec, GgmlType::F32, vt, c, hw, None, sc, fs(&bufs[b], q0 * c, rows * c), rows, c, 0, false)?;
                q0 += rows;
            }
            ops.matmul(rec, &at.out, fs(&bufs[b], 0, hw * c), fs(&bufs[a], 0, hw * c), hw, c, 0, true)?;
        }
        resnet(rec, &self.mid.2, &mut cur, hh, ww)?;
        for (rs, ups) in &self.up {
            for r in rs {
                resnet(rec, r, &mut cur, hh, ww)?;
            }
            if let Some(u) = ups {
                let c = rs.last().map_or(0, |r| r.cout);
                let nx = (cur + 1) % 3;
                ops.stage(rec, || format!("{name}: upsample from {hh}x{ww}"))?;
                ops.conv(rec, u, bufs[cur].whole(), bufs[nx].whole(), hh, ww, c, 3, true)?;
                cur = nx;
                hh *= 2;
                ww *= 2;
            }
        }
        let c = self.up.last().and_then(|(rs, _)| rs.last()).map_or(0, |r| r.cout);
        ops.stage(rec, || format!("{name}: output convolution"))?;
        ops.group_norm(rec, &bufs[cur], &self.norm_out, &stats, &part, hh * ww, c, 32, true)?;
        let nx = (cur + 1) % 3;
        ops.conv(rec, &self.conv_out, bufs[cur].whole(), bufs[nx].whole(), hh, ww, c, 3, false)?;
        ops.stage(rec, || format!("{name}: readback"))?;
        rec.submit_and_wait()?;
        ops.read(rec, &bufs[nx], 0, hh * ww * 3)
    }
}
