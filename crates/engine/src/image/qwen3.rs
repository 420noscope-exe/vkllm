//! The Qwen3 text encoder image pipelines use to turn a prompt into
//! conditioning features: the decoder-only LLM run once over the prompt
//! (causal attention, no KV cache), with the hidden states of chosen layers
//! handed to the caller. FLUX.2 \[klein\] reads layers 9, 18 and 27,
//! Z-Image the second to last.

use anyhow::{Context, Result, ensure};
use gpu::{Buffer, Recorder};

use super::ops::{FlashParams, Mat, Ops};
use super::tensors::{ModelFiles, TensorFile};
use crate::kernels::{GluParams, Push, RopeParams, groups_1d};

/// One decoder layer's weights.
struct Layer {
    attn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    ffn_norm: Buffer,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// A Qwen3 text encoder on one device, loaded only as deep as its deepest
/// read-out layer. The token embedding table stays memory-mapped on the host
/// (rows are looked up there and uploaded). A streaming encoder
/// ([`TextEncoder::load_streaming`]) keeps no layers: each run uploads one
/// layer at a time, runs it and frees it, so it needs one layer of memory
/// instead of all of them, at the cost of reading the weights again.
pub struct TextEncoder {
    embed: TensorFile,
    /// Hidden size.
    pub dim: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    ffn: usize,
    eps: f32,
    layers: Vec<Layer>,
    rope_inv: Buffer,
    /// Streaming: the model's files and how many layers to run.
    stream: Option<(ModelFiles, usize)>,
}

/// Bytes the weights of `n_layers` layers of the encoder in `files` take on
/// the GPU (see [`ModelFiles::linear_bytes`]), for placement decisions.
pub fn weight_bytes(files: &ModelFiles, n_layers: usize) -> Result<u64> {
    let mut total = 0;
    for l in 0..n_layers {
        for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
            total += files.linear_bytes(&format!("text_encoder/model.layers.{l}.{m}"))?;
        }
    }
    Ok(total)
}

fn load_layer(ops: &mut Ops, rec: &mut Recorder, files: &ModelFiles, l: usize) -> Result<Layer> {
    let p = |s: &str| format!("text_encoder/model.layers.{l}.{s}");
    Ok(Layer {
        attn_norm: ops.norm_vec(rec, files, &p("input_layernorm.weight"))?,
        q: ops.load_mat(rec, files, &p("self_attn.q_proj"))?,
        k: ops.load_mat(rec, files, &p("self_attn.k_proj"))?,
        v: ops.load_mat(rec, files, &p("self_attn.v_proj"))?,
        o: ops.load_mat(rec, files, &p("self_attn.o_proj"))?,
        q_norm: ops.norm_vec(rec, files, &p("self_attn.q_norm.weight"))?,
        k_norm: ops.norm_vec(rec, files, &p("self_attn.k_norm.weight"))?,
        ffn_norm: ops.norm_vec(rec, files, &p("post_attention_layernorm.weight"))?,
        gate: ops.load_mat(rec, files, &p("mlp.gate_proj"))?,
        up: ops.load_mat(rec, files, &p("mlp.up_proj"))?,
        down: ops.load_mat(rec, files, &p("mlp.down_proj"))?,
    })
}

impl TextEncoder {
    /// Loads layers `0..n_layers` of `text_encoder/` (config from
    /// `text_encoder/config.json`) onto the device of `ops`.
    pub fn load(ops: &mut Ops, rec: &mut Recorder, files: &ModelFiles, n_layers: usize) -> Result<TextEncoder> {
        let mut enc = Self::load_streaming(ops, rec, files, n_layers)?;
        enc.stream = None;
        for l in 0..n_layers {
            enc.layers.push(load_layer(ops, rec, files, l)?);
        }
        Ok(enc)
    }

    /// Like [`TextEncoder::load`], but keeps no layers: [`TextEncoder::run`]
    /// streams them from `files`.
    pub fn load_streaming(ops: &mut Ops, rec: &mut Recorder, files: &ModelFiles, n_layers: usize) -> Result<TextEncoder> {
        let ec = files.json("text_encoder/config.json")?;
        let u = |k: &str| ec[k].as_u64().map(|x| x as usize).with_context(|| format!("text encoder config has no {k}"));
        let dim = u("hidden_size")?;
        let n_head = u("num_attention_heads")?;
        let n_head_kv = u("num_key_value_heads")?;
        let head_dim = ec["head_dim"].as_u64().map_or(dim / n_head, |v| v as usize);
        let ffn = u("intermediate_size")?;
        let eps = ec["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let theta = ec["rope_theta"].as_f64().unwrap_or(1e6);
        ensure!(n_layers <= u("num_hidden_layers")?, "the text encoder has fewer than {n_layers} layers");
        let inv: Vec<f32> = (0..head_dim / 2).map(|i| theta.powf(-2.0 * i as f64 / head_dim as f64) as f32).collect();
        let enc = TextEncoder {
            embed: files.tensor("text_encoder/model.embed_tokens.weight")?,
            dim,
            n_head,
            n_head_kv,
            head_dim,
            ffn,
            eps,
            layers: Vec::new(),
            rope_inv: ops.upload_f32(rec, &inv)?,
            stream: Some((files.clone(), n_layers)),
        };
        ensure!(enc.embed.dtype == "BF16" && enc.embed.shape.get(1) == Some(&dim), "unexpected text embedding table");
        Ok(enc)
    }

    /// Layers it runs.
    pub fn n_layers(&self) -> usize {
        self.stream.as_ref().map_or(self.layers.len(), |s| s.1)
    }

    /// Runs the encoder over `ids` (the first `valid` are the prompt, the
    /// rest padding they never attend to) and calls `out(rec, layer, hidden)`
    /// after each layer with the hidden state `[ids.len()][dim]` (the
    /// residual stream, before any final norm), while the work is still being
    /// recorded; the caller records what it needs from it. Waits for the GPU
    /// at the end.
    pub fn run(
        &self,
        ops: &mut Ops,
        rec: &mut Recorder,
        ids: &[u32],
        valid: usize,
        out: &mut dyn FnMut(&Ops, &mut Recorder, usize, &Buffer) -> Result<()>,
    ) -> Result<()> {
        let (d, n) = (self.dim, ids.len());
        let (qd, kd) = (self.n_head * self.head_dim, self.n_head_kv * self.head_dim);
        // Embedding rows (BF16) on the host.
        let table = self.embed.bytes();
        let mut x0 = Vec::with_capacity(n * d);
        for &t in ids {
            let row = table.get(t as usize * d * 2..(t as usize + 1) * d * 2).context("token id outside the embedding table")?;
            x0.extend(row.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()));
        }
        let x = ops.upload_f32(rec, &x0)?;
        let cur = ops.buffer(n * d)?;
        let q = ops.buffer(n * qd)?;
        let k = ops.buffer(n * kd)?;
        let v = ops.buffer(n * kd)?;
        let att = ops.buffer(n * qd)?;
        let gate = ops.buffer(n * self.ffn)?;
        let up = ops.buffer(n * self.ffn)?;

        ops.begin(rec)?;
        for li in 0..self.n_layers() {
            // Streaming: this layer's weights, uploaded now and freed after it ran.
            let streamed = match &self.stream {
                Some((files, _)) => {
                    rec.submit_and_wait()?;
                    let l = load_layer(ops, rec, files, li)?;
                    ops.begin(rec)?;
                    Some(l)
                }
                None => None,
            };
            let l = streamed.as_ref().unwrap_or_else(|| &self.layers[li]);
            let ops = &*ops;
            ops.rms_norm(rec, x.whole(), l.attn_norm.whole(), cur.whole(), n, d, self.eps)?;
            ops.matmul(rec, &l.q, cur.whole(), q.whole(), n, qd, 0, false)?;
            ops.matmul(rec, &l.k, cur.whole(), k.whole(), n, kd, 0, false)?;
            ops.matmul(rec, &l.v, cur.whole(), v.whole(), n, kd, 0, false)?;
            ops.rms_norm(rec, q.whole(), l.q_norm.whole(), q.whole(), n * self.n_head, self.head_dim, self.eps)?;
            ops.rms_norm(rec, k.whole(), l.k_norm.whole(), k.whole(), n * self.n_head_kv, self.head_dim, self.eps)?;
            for (buf, heads) in [(&q, self.n_head), (&k, self.n_head_kv)] {
                let p = RopeParams {
                    n_tok: n as u32,
                    n_heads: heads as u32,
                    head_dim: self.head_dim as u32,
                    n_rot: self.head_dim as u32,
                    pos0: 0,
                    mode: 1,
                    mscale: 1.0,
                };
                rec.dispatch(&ops.k.rope, &[buf.whole(), self.rope_inv.whole()], p.bytes(), groups_1d((n * heads * self.head_dim / 2) as u64, 256))?;
            }
            let p = FlashParams {
                n_q: n as u32,
                n_kv: n as u32,
                n_head: self.n_head as u32,
                n_head_kv: self.n_head_kv as u32,
                q_stride: qd as u32,
                kv_stride: kd as u32,
                o_stride: qd as u32,
                causal: 1,
                valid: valid as u32,
                scale: 1.0 / (self.head_dim as f32).sqrt(),
                q0: 0,
                ..Default::default()
            };
            ops.attention(rec, q.whole(), k.whole(), v.whole(), att.whole(), p, self.head_dim)?;
            ops.matmul(rec, &l.o, att.whole(), x.whole(), n, d, 0, true)?;
            ops.rms_norm(rec, x.whole(), l.ffn_norm.whole(), cur.whole(), n, d, self.eps)?;
            ops.matmul(rec, &l.gate, cur.whole(), gate.whole(), n, self.ffn, 0, false)?;
            ops.matmul(rec, &l.up, cur.whole(), up.whole(), n, self.ffn, 0, false)?;
            let gp = GluParams { n: (n * self.ffn) as u32, mode: 0, alpha: 0.0, limit: 0.0 };
            rec.dispatch(&ops.k.glu, &[gate.whole(), up.whole()], gp.bytes(), groups_1d((n * self.ffn) as u64, 256))?;
            ops.matmul(rec, &l.down, gate.whole(), x.whole(), n, d, 0, true)?;
            out(ops, rec, li, &x)?;
            if streamed.is_some() {
                rec.submit_and_wait()?;
                ops.begin(rec)?;
            }
        }
        rec.submit_and_wait()
    }
}
