//! A straightforward CPU forward pass in f32, used only by tests to check the
//! GPU results. It dequantizes weight rows on the fly and favours clarity
//! over speed (rows are spread over threads so tests stay reasonably quick).

use anyhow::{Context, Result};
use gguf::{GgufFile, TensorInfo};

use crate::arch::HParams;

struct Ref<'a> {
    f: &'a GgufFile,
    hp: &'a HParams,
}

impl Ref<'_> {
    fn t(&self, name: &str) -> Result<&TensorInfo> {
        self.f.tensor(name).with_context(|| format!("missing {name}"))
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        let mut out = vec![0f32; t.n_elements() as usize];
        gguf::dequant::dequantize(t.ty, self.f.tensor_data(t), &mut out)?;
        Ok(out)
    }

    fn opt_vec(&self, name: &str) -> Result<Option<Vec<f32>>> {
        if self.f.tensor(name).is_some() { self.vec(name).map(Some) } else { Ok(None) }
    }

    /// `y[t][r] = W[r] · x[t]`
    fn matmul(&self, name: &str, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let t = self.t(name)?;
        self.matmul_rows(name, 0, t.n_rows() as usize, x)
    }

    /// Like `matmul`, over rows row0..row0+m only (one expert of a 3-D tensor).
    fn matmul_rows(&self, name: &str, row0: usize, m: usize, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let t = self.t(name)?;
        let k = t.row_len() as usize;
        let rb0 = t.row_bytes() as usize;
        let data = &self.f.tensor_data(t)[row0 * rb0..(row0 + m) * rb0];
        let rb = t.row_bytes() as usize;
        let mut out = vec![vec![0f32; m]; x.len()];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = m.div_ceil(threads);
        let cols: Vec<Vec<(usize, Vec<f32>)>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|i| {
                    s.spawn(move || {
                        let mut row = vec![0f32; k];
                        let mut res = Vec::new();
                        for r in i * per..((i + 1) * per).min(m) {
                            gguf::dequant::dequantize(t.ty, &data[r * rb..(r + 1) * rb], &mut row).unwrap();
                            let dots = x.iter().map(|xt| dot(&row, xt)).collect();
                            res.push((r, dots));
                        }
                        res
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for part in cols {
            for (r, dots) in part {
                for (t, v) in dots.into_iter().enumerate() {
                    out[t][r] = v;
                }
            }
        }
        Ok(out)
    }

    fn rms(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let s = 1.0 / (ss + self.hp.rms_eps).sqrt();
        x.iter().zip(w).map(|(v, w)| v * s * w).collect()
    }

    fn rope(&self, v: &mut [f32], heads: usize, hd: usize, n_rot: usize, pos: usize, table: &(Vec<f32>, f32)) {
        let hp = self.hp;
        let half = n_rot / 2;
        for h in 0..heads {
            let base = h * hd;
            for i in 0..half {
                let theta = pos as f64 * table.0[i] as f64;
                let (s, c) = theta.sin_cos();
                let (s, c) = (s * table.1 as f64, c * table.1 as f64);
                let (i0, i1) = if hp.rope_mode == 1 { (base + i, base + i + half) } else { (base + 2 * i, base + 2 * i + 1) };
                let (x0, x1) = (v[i0] as f64, v[i1] as f64);
                v[i0] = (x0 * c - x1 * s) as f32;
                v[i1] = (x0 * s + x1 * c) as f32;
            }
        }
    }
}

/// `a · b` with eight running sums (which the compiler vectorizes).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Logits of the last token after running all `tokens` from position 0.
pub fn last_logits(f: &GgufFile, hp: &HParams, tokens: &[u32]) -> Result<Vec<f32>> {
    last_logits_with_image(f, hp, tokens, None)
}

/// [`last_logits`] for Llama 3.2 Vision with an image: `image` is the
/// encoder's states ([`vision_states`], `n_embd` values per image token)
/// and the position of the image token, from which on the tokens see the
/// image. Before it, and with no image, cross-attention layers pass the
/// tokens through unchanged (as in Meta's reference implementation).
pub fn last_logits_with_image(f: &GgufFile, hp: &HParams, tokens: &[u32], image: Option<(&[f32], usize)>) -> Result<Vec<f32>> {
    last_logits_with_images(f, hp, tokens, image.as_slice())
}

/// Which images each of `n` tokens sees, given the positions of the image
/// tokens (in order): Meta's `create_vision_mask` (transformers'
/// `get_cross_attention_token_mask`), image i from its token up to the next
/// image token, the last up to the end, and image tokens in a row up to
/// where the last of them ends.
pub fn cross_image_mask(tags: &[usize], n: usize) -> Vec<Vec<usize>> {
    let mut spans: Vec<[usize; 2]> = tags.windows(2).map(|w| [w[0], w[1]]).collect();
    if let Some(&last) = tags.last() {
        spans.push([last, n]);
    }
    let mut last_end = spans.last().map_or(n, |s| s[1]);
    for s in spans.iter_mut().rev() {
        if s[0] + 1 == s[1] {
            s[1] = last_end;
        }
        last_end = s[1];
    }
    (0..n).map(|t| (0..spans.len()).filter(|&i| spans[i][0] <= t && t < spans[i][1]).collect()).collect()
}

/// [`last_logits`] for Llama 3.2 Vision with several images: each is the
/// encoder's states and the position of its image token, and the tokens see
/// them as [`cross_image_mask`] says. A token that sees several attends to
/// all of their tokens at once; one that sees none passes the
/// cross-attention layers unchanged.
pub fn last_logits_with_images(f: &GgufFile, hp: &HParams, tokens: &[u32], images: &[(&[f32], usize)]) -> Result<Vec<f32>> {
    if hp.arch == crate::arch::Arch::NemotronH {
        return hybrid_last_logits(f, hp, tokens);
    }
    let r = Ref { f, hp };
    let (e, nh) = (hp.n_embd, hp.n_head);
    let embd = r.t("token_embd.weight")?;
    let rb = embd.row_bytes() as usize;
    let mut x: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| {
            let mut row = vec![0f32; e];
            gguf::dequant::dequantize(embd.ty, &f.tensor_data(embd)[t as usize * rb..(t as usize + 1) * rb], &mut row).unwrap();
            row.iter_mut().for_each(|v| *v *= hp.embd_scale);
            row
        })
        .collect();
    let ff = r.opt_vec("rope_freqs.weight")?;
    let n = tokens.len();
    for l in 0..hp.n_layer {
        if hp.is_cross(l) {
            if !images.is_empty() {
                let tags: Vec<usize> = images.iter().map(|i| i.1).collect();
                let states: Vec<&[f32]> = images.iter().map(|i| i.0).collect();
                cross_layer(&r, l, &mut x, &states, &cross_image_mask(&tags, n))?;
            }
            continue;
        }
        let p = |s: &str| format!("blk.{l}.{s}");
        let a = hp.attn(l);
        let (hd, nkv) = (a.head_dim, a.n_head_kv);
        let table = hp.layer_rope_table(l, ff.as_deref());
        let an = r.vec(&p("attn_norm.weight"))?;
        let cur: Vec<Vec<f32>> = x.iter().map(|v| r.rms(v, &an)).collect();
        let mut q = r.matmul(&p("attn_q.weight"), &cur)?;
        let mut k = r.matmul(&p("attn_k.weight"), &cur)?;
        // Gemma 4 global layers: the values are the raw key projection.
        let mut v = if a.v_from_k { k.clone() } else { r.matmul(&p("attn_v.weight"), &cur)? };
        for (out, b) in [(&mut q, "attn_q.bias"), (&mut k, "attn_k.bias"), (&mut v, "attn_v.bias")] {
            if let Some(bias) = r.opt_vec(&p(b))? {
                for row in out.iter_mut() {
                    row.iter_mut().zip(&bias).for_each(|(a, b)| *a += b);
                }
            }
        }
        if let Some(qn) = r.opt_vec(&p("attn_q_norm.weight"))? {
            for row in q.iter_mut() {
                for h in 0..nh {
                    let normed = r.rms(&row[h * hd..(h + 1) * hd], &qn);
                    row[h * hd..(h + 1) * hd].copy_from_slice(&normed);
                }
            }
        }
        if let Some(kn) = r.opt_vec(&p("attn_k_norm.weight"))? {
            for row in k.iter_mut() {
                for h in 0..nkv {
                    let normed = r.rms(&row[h * hd..(h + 1) * hd], &kn);
                    row[h * hd..(h + 1) * hd].copy_from_slice(&normed);
                }
            }
        }
        if hp.v_norm {
            let ones = vec![1f32; hd];
            for row in v.iter_mut() {
                for h in 0..nkv {
                    let normed = r.rms(&row[h * hd..(h + 1) * hd], &ones);
                    row[h * hd..(h + 1) * hd].copy_from_slice(&normed);
                }
            }
        }
        for t in 0..n {
            r.rope(&mut q[t], nh, hd, a.n_rot, t, &table);
            r.rope(&mut k[t], nkv, hd, a.n_rot, t, &table);
        }
        let scale = hp.attn_scale.map_or(1.0 / (hd as f64).sqrt(), |s| s as f64);
        let window = hp.layer_window(l);
        let sinks = match r.opt_vec(&p("attn_sinks.weight"))? {
            Some(v) => Some(v),
            None => r.opt_vec(&p("attn_sinks"))?,
        };
        // Causal attention. Keys and values are rounded to f16 like the GPU cache.
        let h16 = |v: f32| half::f16::from_f32(v).to_f32();
        let mut att = vec![vec![0f32; nh * hd]; n];
        for t in 0..n {
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let qv = &q[t][h * hd..(h + 1) * hd];
                let lo = if window > 0 { (t + 1).saturating_sub(window) } else { 0 };
                let mut s: Vec<f64> = (lo..=t)
                    .map(|p| {
                        let kk = &k[p][kvh * hd..(kvh + 1) * hd];
                        qv.iter().zip(kk).map(|(a, b)| *a as f64 * h16(*b) as f64).sum::<f64>() * scale
                    })
                    .collect();
                let sink = sinks.as_ref().map(|sk| sk[h] as f64);
                let m = s.iter().cloned().chain(sink).fold(f64::MIN, f64::max);
                let mut sum: f64 = s.iter_mut().map(|v| { *v = (*v - m).exp(); *v }).sum();
                if let Some(sk) = sink {
                    sum += (sk - m).exp();
                }
                for d in 0..hd {
                    att[t][h * hd + d] = (lo..=t).map(|p| s[p - lo] / sum * h16(v[p][kvh * hd + d]) as f64).sum::<f64>() as f32;
                }
            }
        }
        let wo = if r.f.tensor(&p("attn_output.weight")).is_some() { "attn_output" } else { "attn_out" };
        let mut o = r.matmul(&p(&format!("{wo}.weight")), &att)?;
        let bo = r.opt_vec(&p(&format!("{wo}.bias")))?;
        let post_attn = if hp.sandwich_norms { Some(r.vec(&p("post_attention_norm.weight"))?) } else { None };
        for t in 0..n {
            if let Some(bo) = &bo {
                o[t].iter_mut().zip(bo).for_each(|(a, b)| *a += b);
            }
            if let Some(pn) = &post_attn {
                o[t] = r.rms(&o[t], pn);
            }
            x[t].iter_mut().zip(&o[t]).for_each(|(a, b)| *a += b);
        }
        let fnw = match r.opt_vec(&p("ffn_norm.weight"))? {
            Some(w) => w,
            None => r.vec(&p("post_attention_norm.weight"))?,
        };
        let cur: Vec<Vec<f32>> = x.iter().map(|v| r.rms(v, &fnw)).collect();
        let act = |g: f32, u: f32| -> f32 {
            match hp.activation {
                crate::arch::Activation::SwiGlu => g / (1.0 + (-g).exp()) * u,
                crate::arch::Activation::GeGlu => 0.5 * g * (1.0 + (0.7978845608f32 * (g + 0.044715 * g * g * g)).tanh()) * u,
                crate::arch::Activation::SwiGluOai { alpha, limit } => {
                    let x = g.min(limit);
                    x / (1.0 + (-alpha * x).exp()) * (u.clamp(-limit, limit) + 1.0)
                }
                crate::arch::Activation::ReluSqr => g.max(0.0).powi(2),
            }
        };
        if hp.n_expert == 0 {
            let g = r.matmul(&p("ffn_gate.weight"), &cur)?;
            let u = r.matmul(&p("ffn_up.weight"), &cur)?;
            let hcur: Vec<Vec<f32>> = g.iter().zip(&u).map(|(g, u)| g.iter().zip(u).map(|(g, u)| act(*g, *u)).collect()).collect();
            let mut d = r.matmul(&p("ffn_down.weight"), &hcur)?;
            let post_ffn = if hp.sandwich_norms { Some(r.vec(&p("post_ffw_norm.weight"))?) } else { None };
            for t in 0..n {
                if let Some(pn) = &post_ffn {
                    d[t] = r.rms(&d[t], pn);
                }
                x[t].iter_mut().zip(&d[t]).for_each(|(a, b)| *a += b);
            }
        } else {
            let mut logits = r.matmul(&p("ffn_gate_inp.weight"), &cur)?;
            if let Some(b) = r.opt_vec(&p("ffn_gate_inp.bias"))? {
                logits.iter_mut().for_each(|l| l.iter_mut().zip(&b).for_each(|(a, b)| *a += b));
            }
            // Route every token, then run each expert once over all its tokens.
            let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); hp.n_expert];
            for t in 0..n {
                let lg = &logits[t];
                let mut order: Vec<usize> = (0..hp.n_expert).collect();
                order.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap().then(a.cmp(&b)));
                let top = &order[..hp.n_expert_used];
                let mx = lg.iter().cloned().fold(f32::MIN, f32::max);
                let mut w: Vec<f32> = top.iter().map(|&e| (lg[e] - mx).exp()).collect();
                let denom: f32 = match hp.gating {
                    crate::arch::Gating::TopKSoftmax | crate::arch::Gating::SoftmaxTopK { norm: true } => w.iter().sum(),
                    crate::arch::Gating::SoftmaxTopK { norm: false } => lg.iter().map(|&v| (v - mx).exp()).sum(),
                    crate::arch::Gating::Sigmoid { .. } => unreachable!("Nemotron-H goes through hybrid_last_logits"),
                };
                w.iter_mut().for_each(|v| *v /= denom);
                for (&e, &we) in top.iter().zip(&w) {
                    routed[e].push((t, we));
                }
            }
            let bias = |name: &str, e: usize| -> Result<Option<Vec<f32>>> {
                Ok(r.opt_vec(&p(name))?.map(|b| b[e * (b.len() / hp.n_expert)..(e + 1) * (b.len() / hp.n_expert)].to_vec()))
            };
            let (ff, emb) = (hp.n_ff_exp, hp.n_embd);
            for (e, list) in routed.iter().enumerate() {
                if list.is_empty() {
                    continue;
                }
                let xs: Vec<Vec<f32>> = list.iter().map(|&(t, _)| cur[t].clone()).collect();
                let g = r.matmul_rows(&p("ffn_gate_exps.weight"), e * ff, ff, &xs)?;
                let u = r.matmul_rows(&p("ffn_up_exps.weight"), e * ff, ff, &xs)?;
                let (gb, ub, db) = (bias("ffn_gate_exps.bias", e)?, bias("ffn_up_exps.bias", e)?, bias("ffn_down_exps.bias", e)?);
                let hs: Vec<Vec<f32>> = (0..list.len())
                    .map(|j| (0..ff).map(|i| act(g[j][i] + gb.as_ref().map_or(0.0, |b| b[i]), u[j][i] + ub.as_ref().map_or(0.0, |b| b[i]))).collect())
                    .collect();
                let d = r.matmul_rows(&p("ffn_down_exps.weight"), e * emb, emb, &hs)?;
                for (j, &(t, we)) in list.iter().enumerate() {
                    for i in 0..emb {
                        x[t][i] += we * (d[j][i] + db.as_ref().map_or(0.0, |b| b[i]));
                    }
                }
            }
        }
        if let Some(s) = r.opt_vec(&p("layer_output_scale.weight"))? {
            x.iter_mut().for_each(|row| row.iter_mut().for_each(|v| *v *= s[0]));
        }
    }
    let on = r.vec("output_norm.weight")?;
    let last = r.rms(&x[n - 1], &on);
    let out = if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
    let mut logits = r.matmul(out, &[last])?.pop().unwrap();
    if hp.logit_softcap > 0.0 {
        let c = hp.logit_softcap;
        logits.iter_mut().for_each(|v| *v = c * (*v / c).tanh());
    }
    Ok(logits)
}

/// Llama 3.2 Vision cross-attention layer `l` on the rows `x` that see the
/// image (Meta's `CrossAttentionTransformerBlock`):
/// `x += tanh(attn_gate) · Wo · attention(q_norm(Wq · rms(x)), k_norm(Wk · s), Wv · s)`,
/// then `x += tanh(mlp_gate) · down(silu(gate · rms(x)) · up · rms(x))`.
/// Keys and values are rounded to f16 like the GPU cache.
fn cross_layer(r: &Ref, l: usize, x: &mut [Vec<f32>], images: &[&[f32]], sees: &[Vec<usize>]) -> Result<()> {
    let hp = r.hp;
    let p = |s: &str| format!("blk.{l}.{s}");
    let (e, nh) = (hp.n_embd, hp.n_head);
    let a = hp.attn(l);
    let (hd, nkv) = (a.head_dim, a.n_head_kv);
    let gate = |name: &str| -> Result<f64> { Ok((r.vec(&p(name))?[0] as f64).tanh()) };
    let (g_attn, g_mlp) = (gate("cross_attn_attn_gate")?, gate("cross_attn_mlp_gate")?);
    let h16 = |v: f32| half::f16::from_f32(v).to_f32();
    let (qn, kn) = (r.vec(&p("cross_attn_q_norm.weight"))?, r.vec(&p("cross_attn_k_norm.weight"))?);
    // Each image's keys and values, `[token][kv head][dim]`.
    let mut kv = Vec::new();
    for states in images {
        let n_img = states.len() / e;
        let mut k = gemm_tensor(r.f, r.t(&p("cross_attn_k_proj.weight"))?, states, n_img)?;
        let v = gemm_tensor(r.f, r.t(&p("cross_attn_v_proj.weight"))?, states, n_img)?;
        for row in k.chunks_mut(hd) {
            let normed = r.rms(row, &kn);
            row.copy_from_slice(&normed);
        }
        kv.push((k.iter().map(|&a| h16(a)).collect::<Vec<f32>>(), v.iter().map(|&a| h16(a)).collect::<Vec<f32>>(), n_img));
    }

    // Only the rows that see an image.
    let rows: Vec<usize> = (0..x.len()).filter(|&t| !sees[t].is_empty()).collect();
    let an = r.vec(&p("attn_norm.weight"))?;
    let cur: Vec<Vec<f32>> = rows.iter().map(|&t| r.rms(&x[t], &an)).collect();
    let mut q = r.matmul(&p("cross_attn_q_proj.weight"), &cur)?;
    let scale = 1.0 / (hd as f64).sqrt();
    let mut att = vec![vec![0f32; nh * hd]; rows.len()];
    for (i, qt) in q.iter_mut().enumerate() {
        let seen: Vec<&(Vec<f32>, Vec<f32>, usize)> = sees[rows[i]].iter().map(|&j| &kv[j]).collect();
        for h in 0..nh {
            let normed = r.rms(&qt[h * hd..(h + 1) * hd], &qn);
            let kvh = h / (nh / nkv);
            let s: Vec<f64> = seen
                .iter()
                .flat_map(|(k, _, n_img)| (0..*n_img).map(move |j| (k, j)))
                .map(|(k, j)| normed.iter().zip(&k[(j * nkv + kvh) * hd..][..hd]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale)
                .collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
            let sum: f64 = w.iter().sum();
            for d in 0..hd {
                let vals = seen.iter().flat_map(|(_, v, n_img)| (0..*n_img).map(move |j| v[(j * nkv + kvh) * hd + d] as f64));
                att[i][h * hd + d] = (w.iter().zip(vals).map(|(w, v)| w * v).sum::<f64>() / sum) as f32;
            }
        }
    }
    let o = r.matmul(&p("cross_attn_o_proj.weight"), &att)?;
    for (&t, o) in rows.iter().zip(&o) {
        x[t].iter_mut().zip(o).for_each(|(a, b)| *a += (g_attn * *b as f64) as f32);
    }
    let fnw = r.vec(&p("ffn_norm.weight"))?;
    let cur: Vec<Vec<f32>> = rows.iter().map(|&t| r.rms(&x[t], &fnw)).collect();
    let g = r.matmul(&p("ffn_gate.weight"), &cur)?;
    let u = r.matmul(&p("ffn_up.weight"), &cur)?;
    let hcur: Vec<Vec<f32>> = g.iter().zip(&u).map(|(g, u)| g.iter().zip(u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect()).collect();
    let d = r.matmul(&p("ffn_down.weight"), &hcur)?;
    for (&t, d) in rows.iter().zip(&d) {
        x[t].iter_mut().zip(d).for_each(|(a, b)| *a += (g_mlp * *b as f64) as f32);
    }
    Ok(())
}

/// The whole of a tensor in f32, with its rows and row length.
fn dequant_all(f: &GgufFile, t: &TensorInfo) -> Result<(Vec<f32>, usize, usize)> {
    let mut w = vec![0f32; t.n_elements() as usize];
    gguf::dequant::dequantize(t.ty, f.tensor_data(t), &mut w)?;
    Ok((w, t.n_rows() as usize, t.row_len() as usize))
}

/// `y[i][r] = W[r] · x[i]` for `n` rows `x` of `k` values; `W` is `m` rows of
/// `k`. Blocks of rows of `x` are spread over threads, so `W` is read once
/// per block.
fn gemm(w: &[f32], m: usize, k: usize, x: &[f32], n: usize) -> Vec<f32> {
    const BLOCK: usize = 16;
    assert!(w.len() == m * k && x.len() == n * k);
    let mut y = vec![0f32; n * m];
    let work = std::sync::Mutex::new(y.chunks_mut(BLOCK * m).enumerate());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let Some((b, out)) = work.lock().unwrap().next() else { break };
                    let rows = out.len() / m;
                    let xs = &x[b * BLOCK * k..][..rows * k];
                    for (r, wr) in w.chunks_exact(k).enumerate() {
                        for (i, xi) in xs.chunks_exact(k).enumerate() {
                            out[i * m + r] = dot(wr, xi);
                        }
                    }
                }
            });
        }
    });
    y
}

/// [`gemm`] with a weight tensor of the file.
fn gemm_tensor(f: &GgufFile, t: &TensorInfo, x: &[f32], n: usize) -> Result<Vec<f32>> {
    let (w, m, k) = dequant_all(f, t)?;
    Ok(gemm(&w, m, k, x, n))
}

/// erf with an absolute error under 2e-7 (Abramowitz and Stegun 7.1.26).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    x.signum() * (1.0 - poly * (-x * x).exp())
}

/// LayerNorm of each `w`-wide row of `x`.
fn layer_norm(x: &[f32], w: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (row, o) in x.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / w as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / w as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for d in 0..w {
            o[d] = ((row[d] as f64 - mean) * inv) as f32 * weight[d] + bias[d];
        }
    }
    out
}

/// Attention of every token to every token, heads of `hd` side by side in
/// rows of `w`, except that padding tokens (`real` false) don't see each
/// other (transformers' `_prepare_aspect_ratio_attention_mask`).
fn masked_attention(q: &[f32], k: &[f32], v: &[f32], w: usize, hd: usize, real: &[bool]) -> Vec<f32> {
    let n = real.len();
    let nh = w / hd;
    let head = |m: &[f32], h: usize| -> Vec<f32> { (0..n).flat_map(|i| m[i * w + h * hd..][..hd].iter().copied()).collect() };
    let mut out = vec![0f32; n * w];
    let scale = 1.0 / (hd as f32).sqrt();
    for h in 0..nh {
        let (qh, kh, vh) = (head(q, h), head(k, h), head(v, h));
        let mut oh = vec![0f32; n * hd];
        let work = std::sync::Mutex::new(oh.chunks_mut(hd).enumerate());
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut p = vec![0f32; n];
                    loop {
                        let Some((i, o)) = work.lock().unwrap().next() else { break };
                        let qi = &qh[i * hd..][..hd];
                        let mut mx = f32::MIN;
                        for j in 0..n {
                            p[j] = if real[i] || real[j] { dot(qi, &kh[j * hd..][..hd]) * scale } else { f32::MIN };
                            mx = mx.max(p[j]);
                        }
                        let mut sum = 0f64;
                        for pj in p.iter_mut() {
                            *pj = if *pj == f32::MIN { 0.0 } else { (*pj - mx).exp() };
                            sum += *pj as f64;
                        }
                        let mut acc = vec![0f64; hd];
                        for j in (0..n).filter(|&j| p[j] != 0.0) {
                            for (a, &b) in acc.iter_mut().zip(&vh[j * hd..][..hd]) {
                                *a += p[j] as f64 * b as f64;
                            }
                        }
                        for d in 0..hd {
                            o[d] = (acc[d] / sum) as f32;
                        }
                    }
                });
            }
        });
        for i in 0..n {
            out[i * w + h * hd..][..hd].copy_from_slice(&oh[i * hd..][..hd]);
        }
    }
    out
}

/// Llama 3.2 Vision's image encoder and projector on the CPU, written from
/// transformers' `MllamaVisionModel` and `multi_modal_projector` (with all
/// `max_tiles` tiles, missing ones from zero pixels, and its padding mask):
/// `n_out` values for each token of the image's tiles (1601 per tile, class
/// token first), as [`crate::vision::MllamaVision::encode`] gives them.
/// The encoder's gates are used as stored: Ollama's files hold them through
/// tanh already (1 − tanh for the position embedding's).
pub fn vision_states(f: &GgufFile, img: &crate::vision::PreparedImage) -> Result<Vec<f32>> {
    let cfg = crate::vision::VisionConfig::from_gguf(f)?;
    let (w, s, ps, nt) = (cfg.width, cfg.image_size, cfg.patch_size, cfg.max_tiles);
    let g = s / ps;
    let (np, tt) = (g * g, g * g + 1);
    let tp = tt + (8 - tt % 8) % 8;
    let n = nt * tp;
    let t = |name: &str| f.tensor(name).with_context(|| format!("missing {name}"));
    let vec = |name: &str| -> Result<Vec<f32>> { Ok(dequant_all(f, t(name)?)?.0) };
    let scalar = |name: &str| -> Result<f32> { Ok(vec(name)?[0]) };

    // Patch embedding: a convolution with stride = kernel, as one product.
    let kk = 3 * ps * ps;
    let mut patches = vec![0f32; nt * np * kk];
    for tile in 0..img.n_tiles {
        for py in 0..g {
            for px in 0..g {
                let row = &mut patches[(tile * np + py * g + px) * kk..][..kk];
                for c in 0..3 {
                    for ky in 0..ps {
                        for kx in 0..ps {
                            row[(c * ps + ky) * ps + kx] = img.tiles[((tile * 3 + c) * s + py * ps + ky) * s + px * ps + kx];
                        }
                    }
                }
            }
        }
    }
    let pe = gemm(&vec("v.patch_embd.weight")?, w, kk, &patches, nt * np);

    // Pre-tile embedding (patches), class token, position and tile-position embeddings.
    let ar = img.ar_id;
    let (pre, pre_g) = (vec("v.pre_tile_position_embd.weight")?, scalar("v.pre_tile_position_embd.gate")?);
    let (post, post_g) = (vec("v.post_tile_position_embd.weight")?, scalar("v.post_tile_position_embd.gate")?);
    let (pos, pos_g) = (vec("v.position_embd.weight")?, scalar("v.position_embd.gate")?);
    let tile_t = t("v.tile_position_embd.weight")?;
    let rb = tile_t.row_bytes() as usize;
    let mut tile_pos = vec![0f32; tile_t.row_len() as usize];
    gguf::dequant::dequantize(tile_t.ty, &f.tensor_data(tile_t)[ar * rb..(ar + 1) * rb], &mut tile_pos)?;
    let tile_g = scalar("v.tile_position_embd.gate")?;
    let class = vec("v.class_embd")?;
    let mut emb = vec![0f32; nt * tt * w];
    for tile in 0..nt {
        for j in 0..tt {
            for d in 0..w {
                let base = if j == 0 { class[d] } else { pe[(tile * np + j - 1) * w + d] + pre_g * pre[(ar * nt + tile) * w + d] };
                emb[(tile * tt + j) * w + d] = base + pos_g * pos[j * w + d] + tile_g * tile_pos[(tile * tt + j) * w + d];
            }
        }
    }
    let emb = layer_norm(&emb, w, &vec("v.pre_ln.weight")?, &vec("v.pre_ln.bias")?, cfg.eps);
    // Each tile padded with zero rows to a multiple of 8.
    let mut h = vec![0f32; n * w];
    for tile in 0..nt {
        h[tile * tp * w..][..tt * w].copy_from_slice(&emb[tile * tt * w..][..tt * w]);
    }
    let real: Vec<bool> = (0..n).map(|i| i / tp < img.n_tiles && i % tp < tt).collect();

    let layer = |h: &mut Vec<f32>, p: &str, gated: bool| -> Result<()> {
        let pv = |name: &str| vec(&format!("{p}.{name}"));
        let mm = |name: &str, x: &[f32], rows: usize| gemm_tensor(f, t(&format!("{p}.{name}"))?, x, rows);
        let (ga, gf) = if gated { (scalar(&format!("{p}.attn_gate"))?, scalar(&format!("{p}.ffn_gate"))?) } else { (1.0, 1.0) };
        let x = layer_norm(h, w, &pv("attn_norm.weight")?, &pv("attn_norm.bias")?, cfg.eps);
        let (q, k, v) = (mm("attn_q.weight", &x, n)?, mm("attn_k.weight", &x, n)?, mm("attn_v.weight", &x, n)?);
        let att = masked_attention(&q, &k, &v, w, cfg.head_dim(), &real);
        let o = mm("attn_output.weight", &att, n)?;
        h.iter_mut().zip(&o).for_each(|(a, b)| *a += ga * b);
        let x = layer_norm(h, w, &pv("ffn_norm.weight")?, &pv("ffn_norm.bias")?, cfg.eps);
        let mut u = mm("ffn_up.weight", &x, n)?;
        let ub = pv("ffn_up.bias")?;
        for row in u.chunks_exact_mut(cfg.n_ff) {
            for (a, b) in row.iter_mut().zip(&ub) {
                let z = (*a + b) as f64;
                *a = (0.5 * z * (1.0 + erf(z / std::f64::consts::SQRT_2))) as f32;
            }
        }
        let d = mm("ffn_down.weight", &u, n)?;
        let db = pv("ffn_down.bias")?;
        for (row, drow) in h.chunks_exact_mut(w).zip(d.chunks_exact(w)) {
            for i in 0..w {
                row[i] += gf * (drow[i] + db[i]);
            }
        }
        Ok(())
    };
    // Local layers, keeping the inputs of the intermediate ones.
    let mut saved = vec![Vec::new(); cfg.intermediate.len()];
    for l in 0..cfg.n_local {
        for (i, _) in cfg.intermediate.iter().enumerate().filter(|&(_, &j)| j == l) {
            saved[i] = h.clone();
        }
        layer(&mut h, &format!("v.blk.{l}"), false)?;
    }
    let mut h = layer_norm(&h, w, &vec("v.post_ln.weight")?, &vec("v.post_ln.bias")?, cfg.eps);
    for (i, row) in h.chunks_exact_mut(w).enumerate() {
        let tile = i / tp;
        row.iter_mut().zip(&post[(ar * nt + tile) * w..][..w]).for_each(|(a, b)| *a += post_g * b);
    }
    for l in 0..cfg.n_global {
        layer(&mut h, &format!("v.global.blk.{l}"), true)?;
    }

    // Projector input per real token: the final state, then for each
    // dimension its intermediate states side by side.
    let ni = cfg.intermediate.len();
    let k_in = w * (1 + ni);
    let n_tok = img.n_tiles * tt;
    let mut inp = vec![0f32; n_tok * k_in];
    for tile in 0..img.n_tiles {
        for j in 0..tt {
            let src = tile * tp + j;
            let row = &mut inp[(tile * tt + j) * k_in..][..k_in];
            row[..w].copy_from_slice(&h[src * w..][..w]);
            for d in 0..w {
                for (l, sv) in saved.iter().enumerate() {
                    row[w + d * ni + l] = sv[src * w + d];
                }
            }
        }
    }
    let mut out = gemm_tensor(f, t("mm.0.weight")?, &inp, n_tok)?;
    let bias = vec("mm.0.bias")?;
    for row in out.chunks_exact_mut(cfg.n_out) {
        row.iter_mut().zip(&bias).for_each(|(a, b)| *a += b);
    }
    Ok(out)
}

/// [`last_logits`] for Nemotron-H: each block is `x += mixer(rms(x) · attn_norm)`
/// with a Mamba2 mixer, attention without positional encoding, a ReLU² MLP,
/// or ReLU² experts with sigmoid routing beside a shared expert (see
/// `model/hybrid.rs`). Keys and values are rounded to f16 like the GPU cache;
/// the Mamba2 state stays f32 as on the GPU.
fn hybrid_last_logits(f: &GgufFile, hp: &HParams, tokens: &[u32]) -> Result<Vec<f32>> {
    let r = Ref { f, hp };
    let h = hybrid_hidden(&r, tokens)?;
    Ok(r.matmul(output_name(f), &[h[tokens.len() - 1].clone()])?.pop().unwrap())
}

fn output_name(f: &GgufFile) -> &'static str {
    if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" }
}

fn embed_rows(r: &Ref, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    let embd = r.t("token_embd.weight")?;
    let rb = embd.row_bytes() as usize;
    tokens
        .iter()
        .map(|&t| {
            let mut row = vec![0f32; r.hp.n_embd];
            gguf::dequant::dequantize(embd.ty, &r.f.tensor_data(embd)[t as usize * rb..(t as usize + 1) * rb], &mut row)?;
            Ok(row)
        })
        .collect()
}

/// Nemotron-H's trunk over `tokens` from position 0: every row's final-normed hidden state.
fn hybrid_hidden(r: &Ref, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    use crate::arch::LayerKind;
    let hp = r.hp;
    let mut x = embed_rows(r, tokens)?;
    for l in 0..hp.n_layer {
        let block = match hp.kinds[l] {
            LayerKind::Mamba => Block::Mamba,
            LayerKind::Attention => Block::Attention { n_kv: hp.attn(l).n_head_kv, hd: hp.attn(l).head_dim },
            LayerKind::Ffn if r.f.tensor(&format!("blk.{l}.ffn_gate_inp.weight")).is_some() => Block::Moe,
            LayerKind::Ffn => Block::Mlp,
            LayerKind::Transformer | LayerKind::CrossAttention | LayerKind::DeltaNet => anyhow::bail!("layer {l} is not a Nemotron-H block"),
        };
        hybrid_block(r, l, block, "attn_norm.weight", &mut x)?;
    }
    let on = r.vec("output_norm.weight")?;
    Ok(x.iter().map(|row| r.rms(row, &on)).collect())
}

/// What a Nemotron-H block (or sub-block of the multi-token prediction head) computes.
#[derive(Clone, Copy)]
enum Block {
    Mamba,
    Attention { n_kv: usize, hd: usize },
    Moe,
    Mlp,
}

/// `x += mixer(rms(x) · norm)` for block `l` over all rows of `x` (from position 0).
fn hybrid_block(r: &Ref, l: usize, block: Block, norm: &str, x: &mut [Vec<f32>]) -> Result<()> {
    use crate::arch::Gating;
    let (f, hp) = (r.f, r.hp);
    let n = x.len();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let relu2 = |v: f32| v.max(0.0).powi(2);
    let add_rows = |x: &mut [Vec<f32>], o: &[Vec<f32>]| {
        for (xr, or) in x.iter_mut().zip(o) {
            xr.iter_mut().zip(or).for_each(|(a, b)| *a += b);
        }
    };
    let add_bias = |rows: &mut [Vec<f32>], b: &Option<Vec<f32>>| {
        if let Some(b) = b {
            rows.iter_mut().for_each(|row| row.iter_mut().zip(b).for_each(|(a, c)| *a += c));
        }
    };
    let p = |s: &str| format!("blk.{l}.{s}");
    let an = r.vec(&p(norm))?;
    let cur: Vec<Vec<f32>> = x.iter().map(|v| r.rms(v, &an)).collect();
    match block {
        Block::Mamba => {
            let s = hp.ssm.context("no ssm shapes")?;
            let (d_inner, ns, g_n, hd) = (s.d_inner, s.d_state, s.n_group, s.head_dim());
            let ch = s.conv_channels();
            let zx = r.matmul(&p("ssm_in.weight"), &cur)?;
            let w = r.vec(&p("ssm_conv1d.weight"))?;
            let b = r.opt_vec(&p("ssm_conv1d.bias"))?;
            // Causal depthwise convolution over x, B, C (zeros before the first token), bias, SiLU.
            let xbc: Vec<Vec<f32>> = (0..n)
                .map(|t| {
                    (0..ch)
                        .map(|c| {
                            let mut acc = b.as_ref().map_or(0.0, |b| b[c]);
                            for k in 0..s.d_conv {
                                if let Some(src) = (t + k).checked_sub(s.d_conv - 1) {
                                    acc += w[c * s.d_conv + k] * zx[src][d_inner + c];
                                }
                            }
                            silu(acc)
                        })
                        .collect()
                })
                .collect();
            let (dt_b, a, d, nw) = (r.vec(&p("ssm_dt.bias"))?, r.vec(&p("ssm_a"))?, r.vec(&p("ssm_d"))?, r.vec(&p("ssm_norm.weight"))?);
            let dt_off = 2 * d_inner + 2 * g_n * ns;
            let mut state = vec![0f32; d_inner * ns];
            let mut y = vec![vec![0f32; d_inner]; n];
            for t in 0..n {
                for h in 0..s.n_head {
                    let raw = zx[t][dt_off + h] + dt_b[h];
                    let dt = if raw <= 20.0 { (1.0 + raw.exp()).ln() } else { raw };
                    let da = (dt * a[h]).exp();
                    let g = h / (s.n_head / g_n);
                    let bb = &xbc[t][d_inner + g * ns..d_inner + (g + 1) * ns];
                    let cc = &xbc[t][d_inner + g_n * ns + g * ns..d_inner + g_n * ns + (g + 1) * ns];
                    for pp in 0..hd {
                        let ri = h * hd + pp;
                        let xv = xbc[t][ri];
                        let st = &mut state[ri * ns..(ri + 1) * ns];
                        let mut acc = 0f32;
                        for k in 0..ns {
                            st[k] = st[k] * da + bb[k] * xv * dt;
                            acc += st[k] * cc[k];
                        }
                        y[t][ri] = acc + d[h] * xv;
                    }
                }
            }
            // Gate with silu(z), RMS norm per group, weight.
            let gl = d_inner / g_n;
            for t in 0..n {
                for (i, v) in y[t].iter_mut().enumerate() {
                    *v *= silu(zx[t][i]);
                }
                for g in 0..g_n {
                    let normed = r.rms(&y[t][g * gl..(g + 1) * gl], &nw[g * gl..(g + 1) * gl]);
                    y[t][g * gl..(g + 1) * gl].copy_from_slice(&normed);
                }
            }
            let o = r.matmul(&p("ssm_out.weight"), &y)?;
            add_rows(x, &o);
        }
        Block::Attention { n_kv: nkv, hd } => {
            let nh = hp.n_head;
            let mut q = r.matmul(&p("attn_q.weight"), &cur)?;
            let mut k = r.matmul(&p("attn_k.weight"), &cur)?;
            let mut v = r.matmul(&p("attn_v.weight"), &cur)?;
            add_bias(&mut q, &r.opt_vec(&p("attn_q.bias"))?);
            add_bias(&mut k, &r.opt_vec(&p("attn_k.bias"))?);
            add_bias(&mut v, &r.opt_vec(&p("attn_v.bias"))?);
            let scale = hp.attn_scale.map_or(1.0 / (hd as f64).sqrt(), |s| s as f64);
            let h16 = |v: f32| half::f16::from_f32(v).to_f32();
            let mut att = vec![vec![0f32; nh * hd]; n];
            for t in 0..n {
                for h in 0..nh {
                    let kvh = h / (nh / nkv);
                    let qv = &q[t][h * hd..(h + 1) * hd];
                    let mut sc: Vec<f64> = (0..=t)
                        .map(|j| qv.iter().zip(&k[j][kvh * hd..(kvh + 1) * hd]).map(|(a, b)| *a as f64 * h16(*b) as f64).sum::<f64>() * scale)
                        .collect();
                    let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let sum: f64 = sc.iter_mut().map(|v| { *v = (*v - m).exp(); *v }).sum();
                    for dd in 0..hd {
                        att[t][h * hd + dd] = (0..=t).map(|j| sc[j] / sum * h16(v[j][kvh * hd + dd]) as f64).sum::<f64>() as f32;
                    }
                }
            }
            let mut o = r.matmul(&p("attn_output.weight"), &att)?;
            add_bias(&mut o, &r.opt_vec(&p("attn_output.bias"))?);
            add_rows(x, &o);
        }
        Block::Moe => {
            let Gating::Sigmoid { norm, scale } = hp.gating else { anyhow::bail!("Nemotron-H experts need sigmoid gating") };
            let logits = r.matmul(&p("ffn_gate_inp.weight"), &cur)?;
            let bias = match r.opt_vec(&p("exp_probs_b.bias"))? {
                Some(b) => b,
                None => r.vec(&p("exp_probs_b"))?,
            };
            let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); hp.n_expert];
            for t in 0..n {
                let probs: Vec<f32> = logits[t].iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut order: Vec<usize> = (0..hp.n_expert).collect();
                let sel = |i: usize| probs[i] + bias[i];
                order.sort_by(|&a, &b| sel(b).partial_cmp(&sel(a)).unwrap().then(a.cmp(&b)));
                let top = &order[..hp.n_expert_used];
                let sum: f32 = top.iter().map(|&i| probs[i]).sum();
                let f = if norm { scale / sum.max(6.103515625e-5) } else { scale };
                for &i in top {
                    routed[i].push((t, probs[i] * f));
                }
            }
            let (ff, emb) = (hp.n_ff_exp, hp.n_embd);
            for (ex, list) in routed.iter().enumerate() {
                if list.is_empty() {
                    continue;
                }
                let xs: Vec<Vec<f32>> = list.iter().map(|&(t, _)| cur[t].clone()).collect();
                let u = r.matmul_rows(&p("ffn_up_exps.weight"), ex * ff, ff, &xs)?;
                let hs: Vec<Vec<f32>> = u.iter().map(|row| row.iter().map(|&v| relu2(v)).collect()).collect();
                let dn = r.matmul_rows(&p("ffn_down_exps.weight"), ex * emb, emb, &hs)?;
                for (j, &(t, we)) in list.iter().enumerate() {
                    x[t].iter_mut().zip(&dn[j]).for_each(|(a, b)| *a += we * b);
                }
            }
            let u = r.matmul(&p("ffn_up_shexp.weight"), &cur)?;
            let hs: Vec<Vec<f32>> = u.iter().map(|row| row.iter().map(|&v| relu2(v)).collect()).collect();
            let o = r.matmul(&p("ffn_down_shexp.weight"), &hs)?;
            add_rows(x, &o);
        }
        Block::Mlp => {
            let mut u = r.matmul(&p("ffn_up.weight"), &cur)?;
            add_bias(&mut u, &r.opt_vec(&p("ffn_up.bias"))?);
            let hs: Vec<Vec<f32>> = u.iter().map(|row| row.iter().map(|&v| relu2(v)).collect()).collect();
            let mut o = r.matmul(&p("ffn_down.weight"), &hs)?;
            add_bias(&mut o, &r.opt_vec(&p("ffn_down.bias"))?);
            add_rows(x, &o);
        }
    }
    let _ = f;
    Ok(())
}

/// Nemotron-H's multi-token prediction head (see `model/mtp.rs`) on the
/// CPU: runs `tokens` through the trunk, then the head over the pairs of
/// each position's hidden state and the next token, plus the last state
/// with `next`, and drafts `steps` tokens greedily (each further step pairs
/// the head's own output state with its last draft). Returns the drafts and
/// the first step's logits.
pub fn nextn_drafts(f: &GgufFile, hp: &HParams, tokens: &[u32], next: u32, steps: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    anyhow::ensure!(hp.n_nextn == 1, "the model has no multi-token prediction head");
    let r = Ref { f, hp };
    let l = hp.n_layer;
    let p = |s: &str| format!("blk.{l}.{s}");
    let h = hybrid_hidden(&r, tokens)?;
    let (enorm, hnorm, head_norm) = (r.vec(&p("nextn.enorm.weight"))?, r.vec(&p("nextn.hnorm.weight"))?, r.vec(&p("nextn.shared_head_norm.weight"))?);
    // (hidden state, token) pairs: position p's state with token p + 1.
    let mut pairs: Vec<(Vec<f32>, u32)> = (0..tokens.len() - 1).map(|i| (h[i].clone(), tokens[i + 1])).collect();
    pairs.push((h[tokens.len() - 1].clone(), next));
    let mut drafts = Vec::new();
    let mut first = None;
    for _ in 0..steps {
        // The attention is causal, so rerunning every pair gives the same earlier rows.
        let toks: Vec<u32> = pairs.iter().map(|p| p.1).collect();
        let e = embed_rows(&r, &toks)?;
        let cat: Vec<Vec<f32>> = pairs.iter().zip(&e).map(|((hh, _), ee)| [r.rms(ee, &enorm), r.rms(hh, &hnorm)].concat()).collect();
        let mut x = r.matmul(&p("nextn.eh_proj.weight"), &cat)?;
        hybrid_block(&r, l, Block::Attention { n_kv: hp.nextn_head_kv, hd: hp.head_dim }, "attn_norm.weight", &mut x)?;
        hybrid_block(&r, l, Block::Moe, "post_attention_norm.weight", &mut x)?;
        let last = x.last().unwrap();
        let hn = layer_norm(last, hp.n_embd, &head_norm, &vec![0.0; hp.n_embd], hp.norm_eps);
        let logits = r.matmul(output_name(f), std::slice::from_ref(&hn))?.pop().unwrap();
        let tok = logits.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
        first.get_or_insert(logits);
        drafts.push(tok);
        pairs.push((hn, tok));
    }
    Ok((drafts, first.unwrap_or_default()))
}

#[cfg(test)]
mod tests {
    use super::cross_image_mask;

    #[test]
    fn vision_mask_follows_meta() {
        let none: Vec<usize> = Vec::new();
        assert_eq!(cross_image_mask(&[3], 6), [none.clone(), none.clone(), none.clone(), vec![0], vec![0], vec![0]]);
        // Each image up to the next image token.
        let m = cross_image_mask(&[2, 6], 9);
        assert_eq!(m[1], none);
        assert!((2..6).all(|t| m[t] == [0]) && (6..9).all(|t| m[t] == [1]));
        // Image tokens in a row: the text after them sees all of them.
        let m = cross_image_mask(&[1, 2, 5], 8);
        assert_eq!(m[0], none);
        assert_eq!(m[1], [0]);
        assert!((2..5).all(|t| m[t] == [0, 1]) && (5..8).all(|t| m[t] == [2]));
        assert_eq!(cross_image_mask(&[2, 3], 6)[5], [0, 1]);
    }
}
