//! FLUX.2 \[klein\]: text-to-image with a Qwen3 text encoder, a rectified-flow
//! transformer (double- then single-stream blocks) and the FLUX.2 VAE
//! decoder, following diffusers' `Flux2KleinPipeline`.
//!
//! Everything runs on one device. Activations are f32, channels-last; the
//! transformer and text encoder weights are 4-bit (Q4_1, converted from MLX's
//! affine format on load), the rest BF16 or f32.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::{Buffer, Device, Recorder};

use super::ops::{FlashParams, Mat, Ops, fs};
use super::qwen3::TextEncoder;
use super::tensors::ModelFiles;
use super::vae::Decoder;
use super::{Image, ImageRequest, gaussian};
use crate::tokenizer::Tokenizer;

/// Text tokens the prompt is padded to (the transformer sees all of them).
const TXT_LEN: usize = 512;
/// Text encoder layers whose outputs (`hidden_states[9]`, `[18]`, `[27]`) make the prompt embedding.
const TXT_LAYERS: [usize; 3] = [8, 17, 26];

struct DoubleBlock {
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    add_q: Mat,
    add_k: Mat,
    add_v: Mat,
    add_out: Mat,
    norm_q: Buffer,
    norm_k: Buffer,
    norm_added_q: Buffer,
    norm_added_k: Buffer,
    ff_in: Mat,
    ff_out: Mat,
    ffc_in: Mat,
    ffc_out: Mat,
}

struct SingleBlock {
    q: Mat,
    k: Mat,
    v: Mat,
    mlp: Mat,
    out: Mat,
    norm_q: Buffer,
    norm_k: Buffer,
}

struct Transformer {
    dim: usize,
    heads: usize,
    head_dim: usize,
    mlp: usize,
    in_ch: usize,
    axes: Vec<usize>,
    theta: f64,
    t_lin1: Mat,
    t_lin2: Mat,
    mod_img: Mat,
    mod_txt: Mat,
    mod_single: Mat,
    norm_out: Mat,
    x_emb: Mat,
    /// context_embedder split by input columns, one per text encoder layer output.
    ctx_emb: Vec<Mat>,
    double: Vec<DoubleBlock>,
    single: Vec<SingleBlock>,
    proj_out: Mat,
}

/// The VAE decoder with FLUX.2's latent batch norm (applied in reverse).
struct Vae {
    bn_mean: Vec<f32>,
    bn_std: Vec<f32>,
    dec: Decoder,
}

/// A loaded FLUX.2 \[klein\] pipeline on one device: the Qwen3 text encoder,
/// the rectified-flow transformer (4-bit weights as Q4_1) and the VAE decoder
/// (f32). Load with [`Flux2::load`], then call [`Flux2::generate`].
pub struct Flux2 {
    ops: Ops,
    rec: Recorder,
    tok: Tokenizer,
    enc: TextEncoder,
    tf: Transformer,
    vae: Vae,
    shift: SchedulerShift,
}

/// The scheduler's resolution-dependent shift (diffusers'
/// `compute_empirical_mu` with exponential time shifting).
#[derive(Clone, Copy)]
struct SchedulerShift;

impl Flux2 {
    /// Loads the model from its files on `dev`.
    pub fn load(dev: &Device, files: &ModelFiles) -> Result<Flux2> {
        let t0 = Instant::now();
        let mut ops = Ops::new(dev)?;
        let mut rec = dev.recorder()?;
        let tok_json = files.json("tokenizer/tokenizer.json")?;
        let tok = Tokenizer::from_hf_json(&tok_json, "qwen2")?;

        // Text encoder (Qwen3), only as deep as the last layer we read out.
        let enc = TextEncoder::load(&mut ops, &mut rec, files, TXT_LAYERS[2] + 1)?;
        let dim = enc.dim;
        let u = |v: &serde_json::Value, k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("config has no {k}"));

        // Transformer.
        let tc = files.json("transformer/config.json")?;
        let heads = u(&tc, "num_attention_heads")?;
        let thd = u(&tc, "attention_head_dim")?;
        let tdim = heads * thd;
        let mlp_ratio = tc["mlp_ratio"].as_f64().unwrap_or(3.0);
        let mlp = (tdim as f64 * mlp_ratio) as usize;
        let in_ch = u(&tc, "in_channels")?;
        let axes: Vec<usize> = tc["axes_dims_rope"].as_array().context("no axes_dims_rope")?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
        ensure!(axes.iter().sum::<usize>() == thd, "RoPE axes don't cover the head");
        let joint = u(&tc, "joint_attention_dim")?;
        ensure!(joint == 3 * dim, "joint_attention_dim {joint} is not 3 text encoder layers of {dim}");
        let tp = |s: &str| format!("transformer/{s}");
        let ctx_full = files.linear(&tp("context_embedder"))?;
        let ctx_emb = (0..3).map(|i| ops.upload_mat(&mut rec, &ctx_full.cols(i * dim, (i + 1) * dim), None)).collect::<Result<Vec<_>>>()?;
        drop(ctx_full);
        let mut double = Vec::new();
        for b in 0..u(&tc, "num_layers")? {
            let p = |s: &str| format!("transformer/transformer_blocks.{b}.{s}");
            double.push(DoubleBlock {
                q: ops.load_mat(&mut rec, files, &p("attn.to_q"))?,
                k: ops.load_mat(&mut rec, files, &p("attn.to_k"))?,
                v: ops.load_mat(&mut rec, files, &p("attn.to_v"))?,
                out: ops.load_mat(&mut rec, files, &p("attn.to_out.0"))?,
                add_q: ops.load_mat(&mut rec, files, &p("attn.add_q_proj"))?,
                add_k: ops.load_mat(&mut rec, files, &p("attn.add_k_proj"))?,
                add_v: ops.load_mat(&mut rec, files, &p("attn.add_v_proj"))?,
                add_out: ops.load_mat(&mut rec, files, &p("attn.to_add_out"))?,
                norm_q: ops.norm_vec(&mut rec, files, &p("attn.norm_q.weight"))?,
                norm_k: ops.norm_vec(&mut rec, files, &p("attn.norm_k.weight"))?,
                norm_added_q: ops.norm_vec(&mut rec, files, &p("attn.norm_added_q.weight"))?,
                norm_added_k: ops.norm_vec(&mut rec, files, &p("attn.norm_added_k.weight"))?,
                ff_in: ops.load_mat(&mut rec, files, &p("ff.linear_in"))?,
                ff_out: ops.load_mat(&mut rec, files, &p("ff.linear_out"))?,
                ffc_in: ops.load_mat(&mut rec, files, &p("ff_context.linear_in"))?,
                ffc_out: ops.load_mat(&mut rec, files, &p("ff_context.linear_out"))?,
            });
        }
        let mut single = Vec::new();
        for b in 0..u(&tc, "num_single_layers")? {
            let p = |s: &str| format!("transformer/single_transformer_blocks.{b}.{s}");
            let fused = files.linear(&p("attn.to_qkv_mlp_proj"))?;
            ensure!(fused.m == 3 * tdim + 2 * mlp, "unexpected fused projection size {}", fused.m);
            let mut up = |r0, r1| ops.upload_mat(&mut rec, &fused.rows(r0, r1), None);
            let (q, k, v, m) = (up(0, tdim)?, up(tdim, 2 * tdim)?, up(2 * tdim, 3 * tdim)?, up(3 * tdim, fused.m)?);
            single.push(SingleBlock {
                q,
                k,
                v,
                mlp: m,
                out: ops.load_mat(&mut rec, files, &p("attn.to_out"))?,
                norm_q: ops.norm_vec(&mut rec, files, &p("attn.norm_q.weight"))?,
                norm_k: ops.norm_vec(&mut rec, files, &p("attn.norm_k.weight"))?,
            });
        }
        let tf = Transformer {
            dim: tdim,
            heads,
            head_dim: thd,
            mlp,
            in_ch,
            axes,
            theta: tc["rope_theta"].as_f64().unwrap_or(2000.0),
            t_lin1: ops.load_mat(&mut rec, files, &tp("time_guidance_embed.timestep_embedder.linear_1"))?,
            t_lin2: ops.load_mat(&mut rec, files, &tp("time_guidance_embed.timestep_embedder.linear_2"))?,
            mod_img: ops.load_mat(&mut rec, files, &tp("double_stream_modulation_img.linear"))?,
            mod_txt: ops.load_mat(&mut rec, files, &tp("double_stream_modulation_txt.linear"))?,
            mod_single: ops.load_mat(&mut rec, files, &tp("single_stream_modulation.linear"))?,
            norm_out: ops.load_mat(&mut rec, files, &tp("norm_out.linear"))?,
            x_emb: ops.load_mat(&mut rec, files, &tp("x_embedder"))?,
            ctx_emb,
            double,
            single,
            proj_out: ops.load_mat(&mut rec, files, &tp("proj_out"))?,
        };

        // VAE decoder, after FLUX.2's latent batch norm.
        let vc = files.json("vae/config.json")?;
        let bn_eps = vc["batch_norm_eps"].as_f64().unwrap_or(1e-4) as f32;
        let bn_mean = files.f32("vae/bn.running_mean")?;
        let bn_std: Vec<f32> = files.f32("vae/bn.running_var")?.iter().map(|v| (v + bn_eps).sqrt()).collect();
        ensure!(bn_mean.len() == in_ch && bn_std.len() == in_ch, "VAE batch norm doesn't match the transformer's channels");
        let vae = Vae { bn_mean, bn_std, dec: Decoder::load(&mut ops, &mut rec, files, true)? };
        ensure!(vae.dec.latent_ch * 4 == tf.in_ch, "VAE latents ({}) don't match the transformer input ({})", vae.dec.latent_ch, tf.in_ch);
        if std::env::var_os("VKLLM_VERBOSE").is_some() {
            runlog::note!("flux2 loaded in {:.1}s", t0.elapsed().as_secs_f64());
        }
        Ok(Flux2 { ops, rec, tok, enc, tf, vae, shift: SchedulerShift })
    }

    /// Generates an image. `progress(step, steps)` is called after each denoising step.
    pub fn generate(&mut self, req: &ImageRequest, progress: &mut dyn FnMut(usize, usize)) -> Result<Image> {
        ensure!(req.width >= 64 && req.height >= 64 && req.width <= 2048 && req.height <= 2048, "image size must be 64..2048 pixels");
        // Latent patches are 16 x 16 pixels.
        let (w, h) = ((req.width + 8) / 16 * 16, (req.height + 8) / 16 * 16);
        let steps = req.steps.clamp(1, 100);
        let (pw, ph) = (w / 16, h / 16);
        let n_img = pw * ph;

        let t0 = Instant::now();
        let ctx = self.encode(req.prompt)?;
        let encode_time = t0.elapsed().as_secs_f64();
        self.ops.report("text encoder");

        let t1 = Instant::now();
        let sigmas = self.shift.sigmas(steps, n_img);
        let mut x = gaussian(req.seed, n_img * self.tf.in_ch);
        let latents = self.ops.upload_f32(&mut self.rec, &x)?;
        let rope = self.rope_table(pw, ph)?;
        let mut act = Activations::new(&self.ops, &self.tf, n_img)?;
        for i in 0..steps {
            self.ops.set_stage(|| format!("denoising step {}", i + 1));
            self.denoise_step(&ctx, &latents, &rope, &mut act, n_img, sigmas[i], sigmas[i + 1])?;
            self.ops.report(&format!("step {}", i + 1));
            progress(i + 1, steps);
        }
        self.ops.set_stage(|| "reading the latents".into());
        x = self.ops.read(&mut self.rec, &latents, 0, n_img * self.tf.in_ch)?;
        drop(act);
        let denoise_time = t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let rgb = self.decode(&x, pw, ph)?;
        let decode_time = t2.elapsed().as_secs_f64();
        self.ops.report("vae decode");
        Ok(Image { width: w, height: h, rgb, encode_time, denoise_time, decode_time })
    }

    /// Prompt → context tokens `[TXT_LEN][dim]` (the context embedder applied
    /// to the stacked text encoder layer outputs).
    fn encode(&mut self, prompt: &str) -> Result<Buffer> {
        let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let mut ids = self.tok.encode(&text, false, true);
        ids.truncate(TXT_LEN);
        let valid = ids.len();
        let pad = self.tok.token_id("<|endoftext|>").context("tokenizer has no <|endoftext|>")?;
        ids.resize(TXT_LEN, pad);

        let tdim = self.tf.dim;
        let ctx = self.ops.buffer(TXT_LEN * tdim)?;
        let ctx_emb = &self.tf.ctx_emb;
        self.enc.run(&mut self.ops, &mut self.rec, &ids, valid, &mut |ops, rec, li, x| {
            if let Some(j) = TXT_LAYERS.iter().position(|&t| t == li) {
                ops.matmul(rec, &ctx_emb[j], x.whole(), ctx.whole(), TXT_LEN, tdim, 0, j > 0)?;
            }
            Ok(())
        })?;
        Ok(ctx)
    }

    /// cos/sin table for the joint sequence: text tokens at (0, 0, 0, i),
    /// then image patches at (0, y, x, 0).
    fn rope_table(&mut self, pw: usize, ph: usize) -> Result<Buffer> {
        let half = self.tf.head_dim / 2;
        let n = TXT_LEN + pw * ph;
        let mut ids: Vec<[usize; 4]> = (0..TXT_LEN).map(|i| [0, 0, 0, i]).collect();
        for y in 0..ph {
            for x in 0..pw {
                ids.push([0, y, x, 0]);
            }
        }
        let mut tab = vec![0f32; 2 * n * half];
        for (t, id) in ids.iter().enumerate() {
            let mut p = 0;
            for (a, &ad) in self.tf.axes.iter().enumerate() {
                for i in 0..ad / 2 {
                    let freq = 1.0 / self.tf.theta.powf(2.0 * i as f64 / ad as f64);
                    let ang = id[a] as f64 * freq;
                    tab[t * half + p] = ang.cos() as f32;
                    tab[n * half + t * half + p] = ang.sin() as f32;
                    p += 1;
                }
            }
        }
        self.ops.upload_f32(&mut self.rec, &tab)
    }

    /// One Euler step of the flow: latents += (sigma_next - sigma) * v(latents, sigma).
    #[allow(clippy::too_many_arguments)]
    fn denoise_step(&mut self, ctx: &Buffer, latents: &Buffer, rope: &Buffer, a: &mut Activations, n_img: usize, sigma: f32, sigma_next: f32) -> Result<()> {
        let tf = &self.tf;
        let rec = &mut self.rec;
        let (d, nt, ni) = (tf.dim, TXT_LEN, n_img);
        let n = nt + ni;
        let hd = tf.head_dim;

        // Timestep embedding (sinusoidal, cos first) → MLP → SiLU, then all modulations.
        let t = sigma * 1000.0;
        let half = tf.t_lin1.k / 2;
        let mut temb = vec![0f32; 2 * half];
        for i in 0..half {
            let f = (-(10000f64.ln()) * i as f64 / half as f64).exp();
            let arg = t as f64 * f;
            temb[i] = arg.cos() as f32;
            temb[half + i] = arg.sin() as f32;
        }
        let tbuf = self.ops.upload_f32(rec, &temb)?;
        let ops = &self.ops;
        ops.begin(rec)?;
        ops.matmul(rec, &tf.t_lin1, tbuf.whole(), a.temb1.whole(), 1, tf.t_lin1.m, 0, false)?;
        ops.silu(rec, a.temb1.whole(), tf.t_lin1.m)?;
        ops.matmul(rec, &tf.t_lin2, a.temb1.whole(), a.temb2.whole(), 1, d, 0, false)?;
        ops.silu(rec, a.temb2.whole(), d)?;
        let (mi, mt, ms, mo) = (0, 6 * d, 12 * d, 15 * d);
        ops.matmul(rec, &tf.mod_img, a.temb2.whole(), fs(&a.modv, mi, 6 * d), 1, 6 * d, 0, false)?;
        ops.matmul(rec, &tf.mod_txt, a.temb2.whole(), fs(&a.modv, mt, 6 * d), 1, 6 * d, 0, false)?;
        ops.matmul(rec, &tf.mod_single, a.temb2.whole(), fs(&a.modv, ms, 3 * d), 1, 3 * d, 0, false)?;
        ops.matmul(rec, &tf.norm_out, a.temb2.whole(), fs(&a.modv, mo, 2 * d), 1, 2 * d, 0, false)?;
        let m = a.modv.whole();

        // Streams: text from the prompt context, image from the latents.
        rec.copy(fs(ctx, 0, nt * d), fs(&a.h, 0, nt * d))?;
        ops.matmul(rec, &tf.x_emb, latents.whole(), fs(&a.h, nt * d, ni * d), ni, d, 0, false)?;
        let txt = fs(&a.h, 0, nt * d);
        let img = fs(&a.h, nt * d, ni * d);

        let flash = |rec: &mut Recorder, o: gpu::BufferSlice, o_stride: usize| -> Result<()> {
            let p = FlashParams {
                n_q: n as u32,
                n_kv: n as u32,
                n_head: tf.heads as u32,
                n_head_kv: tf.heads as u32,
                q_stride: d as u32,
                kv_stride: d as u32,
                o_stride: o_stride as u32,
                causal: 0,
                valid: n as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                q0: 0,
                ..Default::default()
            };
            ops.attention(rec, a.q.whole(), a.k.whole(), a.v.whole(), o, p, hd)
        };
        let qk_norm_rope = |rec: &mut Recorder, nq_txt: &Buffer, nk_txt: &Buffer, nq_img: &Buffer, nk_img: &Buffer| -> Result<()> {
            for (buf, wt, wi) in [(&a.q, nq_txt, nq_img), (&a.k, nk_txt, nk_img)] {
                ops.rms_norm(rec, fs(buf, 0, nt * d), wt.whole(), fs(buf, 0, nt * d), nt * tf.heads, hd, 1e-6)?;
                ops.rms_norm(rec, fs(buf, nt * d, ni * d), wi.whole(), fs(buf, nt * d, ni * d), ni * tf.heads, hd, 1e-6)?;
                ops.rope(rec, buf.whole(), rope.whole(), n, tf.heads, hd, d, 0, n)?;
            }
            Ok(())
        };

        for b in &tf.double {
            // Attention over both streams.
            ops.ln_mod(rec, img, m, fs(&a.cur, nt * d, ni * d), ni, d, mi + d, mi)?;
            ops.ln_mod(rec, txt, m, fs(&a.cur, 0, nt * d), nt, d, mt + d, mt)?;
            let ct = fs(&a.cur, 0, nt * d);
            let ci = fs(&a.cur, nt * d, ni * d);
            ops.matmul(rec, &b.add_q, ct, fs(&a.q, 0, nt * d), nt, d, 0, false)?;
            ops.matmul(rec, &b.add_k, ct, fs(&a.k, 0, nt * d), nt, d, 0, false)?;
            ops.matmul(rec, &b.add_v, ct, fs(&a.v, 0, nt * d), nt, d, 0, false)?;
            ops.matmul(rec, &b.q, ci, fs(&a.q, nt * d, ni * d), ni, d, 0, false)?;
            ops.matmul(rec, &b.k, ci, fs(&a.k, nt * d, ni * d), ni, d, 0, false)?;
            ops.matmul(rec, &b.v, ci, fs(&a.v, nt * d, ni * d), ni, d, 0, false)?;
            qk_norm_rope(rec, &b.norm_added_q, &b.norm_added_k, &b.norm_q, &b.norm_k)?;
            flash(rec, a.o.whole(), d)?;
            ops.matmul(rec, &b.add_out, fs(&a.o, 0, nt * d), fs(&a.tmp, 0, nt * d), nt, d, 0, false)?;
            ops.matmul(rec, &b.out, fs(&a.o, nt * d, ni * d), fs(&a.tmp, nt * d, ni * d), ni, d, 0, false)?;
            ops.gate_add(rec, img, fs(&a.tmp, nt * d, ni * d), m, ni, d, d, 0, mi + 2 * d)?;
            ops.gate_add(rec, txt, fs(&a.tmp, 0, nt * d), m, nt, d, d, 0, mt + 2 * d)?;
            // Feed-forward, per stream.
            for (x, rows, row0, base, w_in, w_out) in [(img, ni, nt, mi, &b.ff_in, &b.ff_out), (txt, nt, 0, mt, &b.ffc_in, &b.ffc_out)] {
                let cur = fs(&a.cur, row0 * d, rows * d);
                ops.ln_mod(rec, x, m, cur, rows, d, base + 4 * d, base + 3 * d)?;
                ops.matmul(rec, w_in, cur, fs(&a.ff, 0, rows * 2 * tf.mlp), rows, 2 * tf.mlp, 0, false)?;
                ops.swiglu(rec, fs(&a.ff, 0, rows * 2 * tf.mlp), fs(&a.cat, 0, rows * tf.mlp), rows, tf.mlp, 2 * tf.mlp, tf.mlp, 0)?;
                ops.matmul(rec, w_out, fs(&a.cat, 0, rows * tf.mlp), fs(&a.tmp, row0 * d, rows * d), rows, d, 0, false)?;
                ops.gate_add(rec, x, fs(&a.tmp, row0 * d, rows * d), m, rows, d, d, 0, base + 5 * d)?;
            }
        }

        let hs = fs(&a.h, 0, n * d);
        for b in &tf.single {
            let cur = fs(&a.cur, 0, n * d);
            ops.ln_mod(rec, hs, m, cur, n, d, ms + d, ms)?;
            ops.matmul(rec, &b.q, cur, a.q.whole(), n, d, 0, false)?;
            ops.matmul(rec, &b.k, cur, a.k.whole(), n, d, 0, false)?;
            ops.matmul(rec, &b.v, cur, a.v.whole(), n, d, 0, false)?;
            ops.matmul(rec, &b.mlp, cur, a.ff.whole(), n, 2 * tf.mlp, 0, false)?;
            qk_norm_rope(rec, &b.norm_q, &b.norm_k, &b.norm_q, &b.norm_k)?;
            // [attention | SwiGLU(mlp)] side by side, then one output projection.
            let w = d + tf.mlp;
            flash(rec, a.cat.whole(), w)?;
            ops.swiglu(rec, a.ff.whole(), a.cat.whole(), n, tf.mlp, 2 * tf.mlp, w, d)?;
            ops.matmul(rec, &b.out, a.cat.whole(), a.tmp.whole(), n, d, 0, false)?;
            ops.gate_add(rec, hs, a.tmp.whole(), m, n, d, d, 0, ms + 2 * d)?;
        }

        // Output: adaLN (scale, then shift), projection, Euler step.
        ops.ln_mod(rec, img, m, fs(&a.cur, 0, ni * d), ni, d, mo, mo + d)?;
        ops.matmul(rec, &tf.proj_out, fs(&a.cur, 0, ni * d), a.vel.whole(), ni, tf.in_ch, 0, false)?;
        ops.axpy(rec, latents.whole(), a.vel.whole(), ni * tf.in_ch, sigma_next - sigma)?;
        rec.submit_and_wait()
    }

    /// Latent patches `[ph * pw][128]` → RGB pixels.
    fn decode(&mut self, x: &[f32], pw: usize, ph: usize) -> Result<Vec<u8>> {
        let vae = &self.vae;
        let c4 = self.tf.in_ch;
        let lc = vae.dec.latent_ch;
        // Undo the batch norm, then unpatchify (channel c*4 + dy*2 + dx → pixel (2y+dy, 2x+dx)), channels-last.
        let (lh, lw) = (2 * ph, 2 * pw);
        let mut z = vec![0f32; lh * lw * lc];
        for y in 0..ph {
            for xx in 0..pw {
                let tok = y * pw + xx;
                for c in 0..c4 {
                    let v = x[tok * c4 + c] * vae.bn_std[c] + vae.bn_mean[c];
                    let (ch, dy, dx) = (c / 4, (c / 2) % 2, c % 2);
                    z[((2 * y + dy) * lw + 2 * xx + dx) * lc + ch] = v;
                }
            }
        }
        vae.dec.decode(&mut self.ops, &mut self.rec, &z, lh, lw)
    }
}

/// Activations of one denoising step for `n_img` image tokens.
struct Activations {
    temb1: Buffer,
    temb2: Buffer,
    modv: Buffer,
    h: Buffer,
    cur: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    o: Buffer,
    tmp: Buffer,
    ff: Buffer,
    cat: Buffer,
    vel: Buffer,
}

impl Activations {
    fn new(ops: &Ops, tf: &Transformer, n_img: usize) -> Result<Activations> {
        let n = TXT_LEN + n_img;
        let d = tf.dim;
        Ok(Activations {
            temb1: ops.buffer(tf.t_lin1.m)?,
            temb2: ops.buffer(d)?,
            modv: ops.buffer(17 * d)?,
            h: ops.buffer(n * d)?,
            cur: ops.buffer(n * d)?,
            q: ops.buffer(n * d)?,
            k: ops.buffer(n * d)?,
            v: ops.buffer(n * d)?,
            o: ops.buffer(n * d)?,
            tmp: ops.buffer(n * d)?,
            ff: ops.buffer(n * 2 * tf.mlp)?,
            cat: ops.buffer(n * (d + tf.mlp))?,
            vel: ops.buffer(n_img * tf.in_ch)?,
        })
    }
}

impl SchedulerShift {
    /// Sigmas from 1 to 1/steps, shifted for `seq_len` image tokens, then 0.
    fn sigmas(self, steps: usize, seq_len: usize) -> Vec<f32> {
        let (a1, b1) = (8.73809524e-05, 1.89833333);
        let (a2, b2) = (0.00016927, 0.45666666);
        let s = seq_len as f64;
        let mu = if seq_len > 4300 {
            a2 * s + b2
        } else {
            let m200 = a2 * s + b2;
            let m10 = a1 * s + b1;
            let a = (m200 - m10) / 190.0;
            let b = m200 - 200.0 * a;
            a * steps as f64 + b
        };
        let mut out: Vec<f32> = (0..steps)
            .map(|i| {
                let t = if steps == 1 { 1.0 } else { 1.0 - i as f64 / (steps - 1) as f64 * (1.0 - 1.0 / steps as f64) };
                (mu.exp() / (mu.exp() + (1.0 / t - 1.0))) as f32
            })
            .collect();
        out.push(0.0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmas_match_diffusers() {
        // 4 steps at 1024x1024 (4096 tokens): mu from the empirical fit.
        let s = SchedulerShift.sigmas(4, 4096);
        assert_eq!(s.len(), 5);
        assert!((s[0] - 1.0).abs() < 1e-6);
        assert_eq!(s[4], 0.0);
        assert!(s.windows(2).all(|w| w[0] > w[1]));
    }
}
