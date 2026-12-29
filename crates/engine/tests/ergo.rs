//! Amazon Ergo on a tiny random model, against a CPU reference written out
//! below: global and sliding-window layers, residual scales, the dense first
//! layer, sigmoid routing with a selection bias, a norm per expert, the
//! shared expert, 2-bit experts and 16-bit weights, in both of the
//! conversions in use, with the experts in VRAM and streamed from disk (the
//! latter also with the core weights converted to 8-bit). Then blocks of a
//! tiny random DSpark draft model.
//!
//! Needs a Vulkan device (`VKLLM_TEST_DEVICES=1,2` picks some).
//! `VKLLM_ERGO_KEEP=<folder>` keeps the model files (and one with all weights
//! as F32, `tiny-ergo-f32.gguf`), the tokens (`ids.txt`)
//! and the reference logits (`logits.bin`, one row per token) there, and the
//! draft model with its blocks (`drafts.txt`: tokens before, first token,
//! rows: drafts, confidences), to check the reference against another engine.

use std::path::{Path, PathBuf};

use engine::{LoadOptions, Model};
use engine::model::{CoreWeights, StreamMode, StreamOptions};
use gguf::GgmlType;

const EMBD: usize = 256;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 64;
const FF: usize = 512;
const FF_SHARED: usize = 320;
const FF_EXP: usize = 256;
const EXPERTS: usize = 40;
const USED: usize = 4;
const LAYERS: usize = 8;
const WINDOW: usize = 12;
const VOCAB: usize = 320;
const EPS: f32 = 1e-12;
const SCALE: f32 = 2.828427;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Roughly normal, with standard deviation 1.
    fn normal(&mut self) -> f32 {
        (0..12).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32).sum::<f32>() - 6.0
    }
}

struct T {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

impl T {
    /// The weights as the engine should read them.
    fn values(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.dims.iter().product::<u64>() as usize];
        gguf::dequant::dequantize(self.ty, &self.data, &mut v).unwrap();
        v
    }
}

/// Random weights of about `std` in `ty`'s file format.
fn random(rng: &mut Rng, name: &str, dims: &[usize], ty: GgmlType, mean: f32, std: f32) -> T {
    let n: usize = dims.iter().product();
    let h = |v: f32| half::f16::from_f32(v).to_bits().to_le_bytes();
    let mut data = Vec::new();
    match ty {
        GgmlType::F32 => (0..n).for_each(|_| data.extend((mean + std * rng.normal()).to_le_bytes())),
        GgmlType::BF16 => (0..n).for_each(|_| data.extend(half::bf16::from_f32(mean + std * rng.normal()).to_bits().to_le_bytes())),
        GgmlType::IQ2_XXS => {
            for _ in 0..n / 256 {
                data.extend(h(std * 0.012 * (1.0 + 0.2 * rng.normal())));
                (0..8).for_each(|_| data.extend(rng.next().to_le_bytes()));
            }
        }
        GgmlType::Q2_K => {
            for _ in 0..n / 256 {
                (0..10).for_each(|_| data.extend(rng.next().to_le_bytes()));
                data.extend(h(std * 0.12));
                data.extend(h(std * 0.18));
            }
        }
        _ => unreachable!(),
    }
    T { name: name.into(), dims: dims.iter().map(|&d| d as u64).collect(), ty, data }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The model with llama.cpp's tensor names. The second list has the
/// residual gates and the norms before they were merged.
fn weights(seed: u64) -> (Vec<T>, Vec<T>) {
    let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15));
    let r = &mut rng;
    let w = |n: usize| 1.0 / (n as f32).sqrt();
    let (f, b) = (GgmlType::F32, GgmlType::BF16);
    let mut t = vec![
        random(r, "token_embd.weight", &[EMBD, VOCAB], f, 0.0, 1.0),
        random(r, "output_norm.weight", &[EMBD], f, 4.0, 0.5),
        random(r, "output.weight", &[EMBD, VOCAB], b, 0.0, w(EMBD)),
    ];
    let mut raw = Vec::new();
    for l in 0..LAYERS {
        let p = |n: &str| format!("blk.{l}.{n}.weight");
        t.push(random(r, &p("attn_norm"), &[EMBD], f, 1.2, 0.4));
        t.push(random(r, &p("attn_qkv"), &[EMBD, (HEADS + 2 * KV) * HD], b, 0.0, w(EMBD)));
        t.push(random(r, &p("attn_output"), &[HEADS * HD, EMBD], b, 0.0, w(EMBD)));
        t.push(random(r, &p("attn_q_norm"), &[HD], f, 1.6, 0.3));
        t.push(random(r, &p("attn_k_norm"), &[HD], f, 1.6, 0.3));
        t.push(random(r, &p("ffn_norm"), &[EMBD], f, 1.2, 0.4));
        for (norm, scale) in [("post_attention_norm", "attn_resid_scale"), ("post_ffw_norm", "ffn_resid_scale")] {
            let n = random(r, &p(norm), &[EMBD], f, 1.0, 0.5);
            let g = random(r, &p(scale), &[EMBD], f, -0.5, 1.5);
            let (nv, gv) = (n.values(), g.values());
            let bytes = |v: Vec<f32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let merged = nv.iter().zip(&gv).map(|(n, g)| n * sigmoid(*g)).collect();
            let resid = gv.iter().map(|&g| ((1.0 + sigmoid(g)) * sigmoid(-g)).sqrt()).collect();
            t.push(T { data: bytes(merged), dims: n.dims.clone(), name: n.name.clone(), ..n });
            t.push(T { data: bytes(resid), dims: g.dims.clone(), name: g.name.clone(), ..g });
            raw.push(T { data: bytes(nv), dims: vec![EMBD as u64], name: p(norm), ty: f });
            raw.push(T { data: bytes(gv), dims: vec![EMBD as u64], name: p(scale), ty: f });
        }
        if l == 0 {
            t.push(random(r, &p("ffn_up"), &[EMBD, FF], b, 0.0, w(EMBD)));
            t.push(random(r, &p("ffn_down"), &[FF, EMBD], b, 0.0, w(FF)));
            continue;
        }
        t.push(random(r, &p("ffn_gate_inp"), &[EMBD, EXPERTS], b, 0.0, w(EMBD)));
        t.push(random(r, &format!("blk.{l}.exp_probs_b.bias"), &[EXPERTS], f, 0.0, 0.4));
        t.push(random(r, &p("ffn_up_exps"), &[EMBD, FF_EXP, EXPERTS], GgmlType::IQ2_XXS, 0.0, w(EMBD) * 3.0));
        t.push(random(r, &p("ffn_down_exps"), &[FF_EXP, EMBD, EXPERTS], GgmlType::Q2_K, 0.0, w(FF_EXP)));
        t.push(random(r, &p("ffn_post_exp_norm"), &[EMBD, EXPERTS], f, 0.9, 0.5));
        t.push(random(r, &p("ffn_up_shexp"), &[EMBD, FF_SHARED], b, 0.0, w(EMBD)));
        t.push(random(r, &p("ffn_down_shexp"), &[FF_SHARED, EMBD], b, 0.0, w(FF_SHARED)));
        t.push(random(r, &p("ffn_post_shexp_norm"), &[EMBD], f, 1.3, 0.5));
    }
    (t, raw)
}

/// Metadata values of the kinds the files need.
enum V {
    U(u32),
    F(f32),
    B(bool),
    S(&'static str),
    Strings(Vec<String>),
    Floats(Vec<f32>),
    Ints(Vec<i32>),
    Bools(Vec<bool>),
}

fn write_gguf(path: &Path, meta: &[(&str, V)], tensors: &[&T]) {
    let mut o: Vec<u8> = b"GGUF".to_vec();
    let s = |o: &mut Vec<u8>, v: &str| {
        o.extend((v.len() as u64).to_le_bytes());
        o.extend(v.as_bytes());
    };
    o.extend(3u32.to_le_bytes());
    o.extend((tensors.len() as u64).to_le_bytes());
    o.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        s(&mut o, k);
        let arr = |o: &mut Vec<u8>, ty: u32, n: usize| {
            o.extend(9u32.to_le_bytes());
            o.extend(ty.to_le_bytes());
            o.extend((n as u64).to_le_bytes());
        };
        match v {
            V::U(x) => o.extend([4u32.to_le_bytes(), x.to_le_bytes()].concat()),
            V::F(x) => o.extend([6u32.to_le_bytes(), x.to_le_bytes()].concat()),
            V::B(x) => {
                o.extend(7u32.to_le_bytes());
                o.push(*x as u8);
            }
            V::S(x) => {
                o.extend(8u32.to_le_bytes());
                s(&mut o, x);
            }
            V::Strings(x) => {
                arr(&mut o, 8, x.len());
                x.iter().for_each(|x| s(&mut o, x));
            }
            V::Floats(x) => {
                arr(&mut o, 6, x.len());
                x.iter().for_each(|x| o.extend(x.to_le_bytes()));
            }
            V::Ints(x) => {
                arr(&mut o, 5, x.len());
                x.iter().for_each(|x| o.extend(x.to_le_bytes()));
            }
            V::Bools(x) => {
                arr(&mut o, 7, x.len());
                x.iter().for_each(|&x| o.push(x as u8));
            }
        }
    }
    let mut at = 0u64;
    for t in tensors {
        s(&mut o, &t.name);
        o.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| o.extend(d.to_le_bytes()));
        let ty: u32 = match t.ty {
            GgmlType::F32 => 0,
            GgmlType::Q8_0 => 8,
            GgmlType::Q2_K => 10,
            GgmlType::IQ2_XXS => 16,
            GgmlType::BF16 => 30,
            _ => unreachable!(),
        };
        o.extend(ty.to_le_bytes());
        o.extend(at.to_le_bytes());
        at = (at + t.data.len() as u64).next_multiple_of(32);
    }
    for t in tensors {
        o.resize(o.len().next_multiple_of(32), 0);
        o.extend(&t.data);
    }
    std::fs::write(path, o).unwrap();
}

/// The metadata both conversions share, and a SentencePiece vocabulary of
/// single bytes for llama.cpp's.
fn meta(llama_cpp: bool) -> Vec<(&'static str, V)> {
    let mut m = vec![
        ("general.architecture", V::S("ergo")),
        ("ergo.block_count", V::U(LAYERS as u32)),
        ("ergo.context_length", V::U(4096)),
        ("ergo.embedding_length", V::U(EMBD as u32)),
        ("ergo.feed_forward_length", V::U(FF as u32)),
        ("ergo.leading_dense_block_count", V::U(1)),
        ("ergo.expert_count", V::U(EXPERTS as u32)),
        ("ergo.expert_used_count", V::U(USED as u32)),
        ("ergo.expert_feed_forward_length", V::U(FF_EXP as u32)),
        ("ergo.expert_shared_feed_forward_length", V::U(FF_SHARED as u32)),
        ("ergo.expert_weights_scale", V::F(SCALE)),
        ("ergo.attention.head_count", V::U(HEADS as u32)),
        ("ergo.attention.head_count_kv", V::U(KV as u32)),
        ("ergo.attention.key_length", V::U(HD as u32)),
        ("ergo.attention.value_length", V::U(HD as u32)),
        ("ergo.attention.layer_norm_rms_epsilon", V::F(EPS)),
        ("ergo.attention.sliding_window", V::U(WINDOW as u32)),
        ("ergo.rope.freq_base", V::F(1e6)),
    ];
    let bytes = (0..256).map(|b| format!("<0x{b:02X}>"));
    let names: Vec<String> = ["<unk>", "<s>", "</s>"].iter().map(|s| s.to_string()).chain(bytes).chain((259..VOCAB).map(|i| format!("w{i}"))).collect();
    let types = (0..VOCAB).map(|i| if i == 0 { 2 } else if i < 3 { 3 } else if i < 259 { 6 } else { 1 }).collect();
    m.push(("tokenizer.ggml.model", V::S("llama")));
    m.push(("tokenizer.ggml.scores", V::Floats((0..VOCAB).map(|i| -(i as f32)).collect())));
    m.push(("tokenizer.ggml.tokens", V::Strings(names)));
    m.push(("tokenizer.ggml.token_type", V::Ints(types)));
    m.push(("tokenizer.ggml.bos_token_id", V::U(1)));
    m.push(("tokenizer.ggml.eos_token_id", V::U(2)));
    m.push(("tokenizer.ggml.unknown_token_id", V::U(0)));
    if llama_cpp {
        m.push(("ergo.expert_gating_func", V::U(2)));
        m.push(("ergo.expert_weights_norm", V::B(true)));
        m.push(("ergo.attention.sliding_window_pattern", V::Bools((0..LAYERS).map(|l| (l + 1) % 4 != 0).collect())));
    } else {
        m.push(("ergo.attention.global_period", V::U(4)));
    }
    m
}

/// `[rows]` = weights `[rows][k]` times `x[k]`.
fn mul(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + EPS).sqrt();
    x.iter().zip(w).map(|(x, w)| x * s * w).collect()
}

fn relu2(x: Vec<f32>) -> Vec<f32> {
    x.into_iter().map(|v| v.max(0.0).powi(2)).collect()
}

/// The logits after every token, the closest call among the experts picked
/// (how much better the last one was than the best one left out), and the
/// states going into every layer (`[layer][token]`).
fn reference(t: &[T], ids: &[u32]) -> (Vec<Vec<f32>>, f32, Vec<Vec<Vec<f32>>>) {
    let mut margin = f32::INFINITY;
    let mut inputs = Vec::new();
    let get = |n: &str| t.iter().find(|t| t.name == n).unwrap_or_else(|| panic!("{n}")).values();
    let embd = get("token_embd.weight");
    let mut x: Vec<Vec<f32>> = ids.iter().map(|&i| embd[i as usize * EMBD..][..EMBD].to_vec()).collect();
    for l in 0..LAYERS {
        inputs.push(x.clone());
        let g = |n: &str| get(&format!("blk.{l}.{n}.weight"));
        let global = (l + 1) % 4 == 0;
        let (norm, qkv, out, qn, kn) = (g("attn_norm"), g("attn_qkv"), g("attn_output"), g("attn_q_norm"), g("attn_k_norm"));
        let rope = |v: &mut [f32], pos: usize| {
            for i in 0..HD / 2 {
                let (s, c) = (pos as f64 * 1e6f64.powf(-2.0 * i as f64 / HD as f64)).sin_cos();
                let (a, b) = (v[2 * i] as f64, v[2 * i + 1] as f64);
                (v[2 * i], v[2 * i + 1]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
            }
        };
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (pos, x) in x.iter().enumerate() {
            let p = mul(&qkv, &rms(x, &norm));
            let heads = |v: &[f32], w: &[f32]| -> Vec<Vec<f32>> {
                v.chunks_exact(HD)
                    .map(|h| {
                        let mut h = rms(h, w);
                        if !global {
                            rope(&mut h, pos);
                        }
                        h
                    })
                    .collect()
            };
            q.push(heads(&p[..HEADS * HD], &qn));
            k.push(heads(&p[HEADS * HD..(HEADS + KV) * HD], &kn));
            v.push(p[(HEADS + KV) * HD..].to_vec());
        }
        let (pn, rs) = (g("post_attention_norm"), g("attn_resid_scale"));
        let first = |t: usize| if global { 0 } else { (t + 1).saturating_sub(WINDOW) };
        let h: Vec<Vec<f32>> = (0..ids.len())
            .map(|t| {
                let mut att = Vec::new();
                for h in 0..HEADS {
                    let kv = h * KV / HEADS;
                    let s: Vec<f32> = (first(t)..=t).map(|u| q[t][h].iter().zip(&k[u][kv]).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt()).collect();
                    let top = s.iter().cloned().fold(f32::MIN, f32::max);
                    let e: Vec<f32> = s.iter().map(|s| (s - top).exp()).collect();
                    let sum: f32 = e.iter().sum();
                    att.extend((0..HD).map(|d| (first(t)..=t).zip(&e).map(|(u, e)| e / sum * v[u][kv * HD + d]).sum::<f32>()));
                }
                rms(&mul(&out, &att), &pn).iter().zip(&x[t]).zip(&rs).map(|((a, x), s)| a + x * s).collect()
            })
            .collect();
        let (norm, pn, rs) = (g("ffn_norm"), g("post_ffw_norm"), g("ffn_resid_scale"));
        let dense = (l == 0).then(|| (g("ffn_up"), g("ffn_down")));
        let moe = (l > 0).then(|| {
            let bias = get(&format!("blk.{l}.exp_probs_b.bias"));
            (g("ffn_gate_inp"), bias, g("ffn_up_exps"), g("ffn_down_exps"), g("ffn_post_exp_norm"), g("ffn_up_shexp"), g("ffn_down_shexp"), g("ffn_post_shexp_norm"))
        });
        for (x, h) in x.iter_mut().zip(&h) {
            let c = rms(h, &norm);
            let y = if let Some((up, down)) = &dense {
                mul(down, &relu2(mul(up, &c)))
            } else {
                let (gate, bias, up, down, en, ups, downs, sn) = moe.as_ref().unwrap();
                let p: Vec<f32> = mul(gate, &c).into_iter().map(sigmoid).collect();
                let mut order: Vec<usize> = (0..EXPERTS).collect();
                order.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])));
                margin = margin.min(p[order[USED - 1]] + bias[order[USED - 1]] - p[order[USED]] - bias[order[USED]]);
                let sum: f32 = order[..USED].iter().map(|&e| p[e]).sum();
                let mut y = rms(&mul(downs, &relu2(mul(ups, &c))), sn);
                for &e in &order[..USED] {
                    let n = EMBD * FF_EXP;
                    let o = rms(&mul(&down[e * n..][..n], &relu2(mul(&up[e * n..][..n], &c))), &en[e * EMBD..][..EMBD]);
                    y.iter_mut().zip(&o).for_each(|(y, o)| *y += o * p[e] / sum * SCALE);
                }
                y
            };
            *x = rms(&y, &pn).iter().zip(h).zip(&rs).map(|((a, x), s)| a + x * s).collect();
        }
    }
    let (norm, out) = (get("output_norm.weight"), get("output.weight"));
    (x.iter().map(|x| mul(&out, &rms(x, &norm))).collect(), margin, inputs)
}

/// The layers whose input the tiny draft model reads, on both devices when
/// there are two.
const TAPS: [usize; 3] = [1, 3, 6];
const DRAFT_LAYERS: usize = 2;
const DRAFT_FF: usize = 384;
/// The first draft layer's window; the second sees everything.
const DRAFT_WINDOW: usize = 24;
const BLOCK: usize = 5;
const RANK: usize = 32;
const MASK: u32 = 4;

/// A random DSpark draft model for [`weights`], in the types of Ergo's.
fn draft_weights(seed: u64) -> Vec<T> {
    let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15));
    let r = &mut rng;
    let w = |n: usize| 1.0 / (n as f32).sqrt();
    let f = GgmlType::F32;
    let q8 = |r: &mut Rng, name: &str, dims: &[usize], std: f32| {
        let t = random(r, name, dims, GgmlType::F32, 0.0, std);
        T { data: gguf::quant::to_q8_0(t.ty, &t.data).unwrap(), ty: GgmlType::Q8_0, ..t }
    };
    let mut t = vec![
        q8(r, "fc.weight", &[TAPS.len() * EMBD, EMBD], w(EMBD)),
        random(r, "enc.output_norm.weight", &[EMBD], f, 1.0, 0.4),
        random(r, "output_norm.weight", &[EMBD], f, 4.0, 0.5),
        q8(r, "markov_w1.weight", &[RANK, VOCAB], 1.0),
        q8(r, "markov_w2.weight", &[RANK, VOCAB], 0.5),
        random(r, "conf_proj.weight", &[EMBD + RANK, 1], GgmlType::BF16, 0.0, 0.02),
        random(r, "conf_proj.bias", &[1], f, 0.5, 0.0),
    ];
    for l in 0..DRAFT_LAYERS {
        let p = |n: &str| format!("blk.{l}.{n}.weight");
        t.push(random(r, &p("attn_norm"), &[EMBD], f, 1.2, 0.4));
        t.push(q8(r, &p("attn_q"), &[EMBD, HEADS * HD], w(EMBD)));
        t.push(q8(r, &p("attn_k"), &[EMBD, KV * HD], w(EMBD)));
        // The last layer's values are beyond what an f16 holds, as they are
        // in the real one.
        let large = if l + 1 == DRAFT_LAYERS { 65536.0 } else { 1.0 };
        t.push(q8(r, &p("attn_v"), &[EMBD, KV * HD], w(EMBD) * large));
        t.push(q8(r, &p("attn_output"), &[HEADS * HD, EMBD], w(EMBD) / large.sqrt()));
        t.push(random(r, &p("attn_q_norm"), &[HD], f, 1.6, 0.3));
        t.push(random(r, &p("attn_k_norm"), &[HD], f, 1.6, 0.3));
        t.push(random(r, &p("ffn_norm"), &[EMBD], f, 1.2, 0.4));
        t.push(q8(r, &p("ffn_gate"), &[EMBD, DRAFT_FF], w(EMBD)));
        t.push(q8(r, &p("ffn_up"), &[EMBD, DRAFT_FF], w(EMBD)));
        t.push(q8(r, &p("ffn_down"), &[DRAFT_FF, EMBD], w(DRAFT_FF)));
    }
    t
}

fn draft_meta() -> Vec<(&'static str, V)> {
    let mut m: Vec<(&'static str, V)> = meta(true).into_iter().filter(|(k, _)| k.starts_with("tokenizer.")).collect();
    m.extend([
        ("general.architecture", V::S("dflash")),
        ("dflash.block_count", V::U(DRAFT_LAYERS as u32)),
        ("dflash.context_length", V::U(4096)),
        ("dflash.embedding_length", V::U(EMBD as u32)),
        ("dflash.feed_forward_length", V::U(DRAFT_FF as u32)),
        ("dflash.attention.head_count", V::U(HEADS as u32)),
        ("dflash.attention.head_count_kv", V::U(KV as u32)),
        ("dflash.attention.key_length", V::U(HD as u32)),
        ("dflash.attention.value_length", V::U(HD as u32)),
        ("dflash.attention.layer_norm_rms_epsilon", V::F(EPS)),
        ("dflash.attention.sliding_window", V::U(DRAFT_WINDOW as u32)),
        ("dflash.attention.sliding_window_pattern", V::Bools((0..DRAFT_LAYERS).map(|l| l == 0).collect())),
        ("dflash.rope.freq_base", V::F(1e6)),
        ("dflash.block_size", V::U(BLOCK as u32)),
        ("dflash.target_layers", V::Ints(TAPS.iter().map(|&t| t as i32).collect())),
        ("dflash.sample_from_anchor", V::B(true)),
        ("dflash.has_confidence_head", V::B(true)),
        ("tokenizer.ggml.mask_token_id", V::U(MASK)),
    ]);
    m
}

/// A block of the draft model after the first `pos0` tokens, whose layer
/// inputs are in `inputs`: every row's logits before the Markov head's bias,
/// the drafts, their confidence, and how close the closest pick was.
fn draft_reference(d: &[T], main: &[T], inputs: &[Vec<Vec<f32>>], pos0: usize, tok: u32, rows: usize) -> (Vec<Vec<f32>>, Vec<u32>, Vec<f32>, f32) {
    let get = |n: &str| d.iter().find(|t| t.name == n).unwrap_or_else(|| panic!("{n}")).values();
    let of_main = |n: &str| main.iter().find(|t| t.name == n).unwrap().values();
    // NeoX rotation: the halves of a head form the pairs.
    let rope = |v: &mut [f32], pos: usize| {
        for i in 0..HD / 2 {
            let (s, c) = (pos as f64 * 1e6f64.powf(-2.0 * i as f64 / HD as f64)).sin_cos();
            let (a, b) = (v[i] as f64, v[i + HD / 2] as f64);
            (v[i], v[i + HD / 2]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
        }
    };
    let heads = |v: &[f32], w: &[f32], pos: usize| -> Vec<Vec<f32>> {
        v.chunks_exact(HD)
            .map(|h| {
                let mut h = rms(h, w);
                rope(&mut h, pos);
                h
            })
            .collect()
    };
    let (fc, fc_norm) = (get("fc.weight"), get("enc.output_norm.weight"));
    let ctx: Vec<Vec<f32>> = (0..pos0)
        .map(|t| {
            let features: Vec<f32> = TAPS.iter().flat_map(|&l| inputs[l][t].clone()).collect();
            rms(&mul(&fc, &features), &fc_norm)
        })
        .collect();
    let embd = of_main("token_embd.weight");
    let row = |t: u32| embd[t as usize * EMBD..][..EMBD].to_vec();
    let mut x: Vec<Vec<f32>> = (0..rows).map(|i| row(if i == 0 { tok } else { MASK })).collect();
    for l in 0..DRAFT_LAYERS {
        let g = |n: &str| get(&format!("blk.{l}.{n}.weight"));
        let (norm, wq, wk, wv, wo, qn, kn) = (g("attn_norm"), g("attn_q"), g("attn_k"), g("attn_v"), g("attn_output"), g("attn_q_norm"), g("attn_k_norm"));
        let normed: Vec<Vec<f32>> = x.iter().map(|x| rms(x, &norm)).collect();
        // Keys and values of the context, then of the block.
        let (k, v): (Vec<_>, Vec<_>) = ctx.iter().chain(&normed).enumerate().map(|(pos, h)| (heads(&mul(&wk, h), &kn, pos), mul(&wv, h))).unzip();
        let (fnorm, gate, up, down) = (g("ffn_norm"), g("ffn_gate"), g("ffn_up"), g("ffn_down"));
        for (i, x) in x.iter_mut().enumerate() {
            let pos = pos0 + i;
            let q = heads(&mul(&wq, &normed[i]), &qn, pos);
            let first = if l == 0 { (pos + 1).saturating_sub(DRAFT_WINDOW) } else { 0 };
            let mut att = Vec::new();
            for (h, q) in q.iter().enumerate() {
                let kv = h * KV / HEADS;
                let s: Vec<f32> = k[first..].iter().map(|k| q.iter().zip(&k[kv]).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt()).collect();
                let top = s.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = s.iter().map(|s| (s - top).exp()).collect();
                let sum: f32 = e.iter().sum();
                att.extend((0..HD).map(|d| v[first..].iter().zip(&e).map(|(v, e)| e / sum * v[kv * HD + d]).sum::<f32>()));
            }
            x.iter_mut().zip(mul(&wo, &att)).for_each(|(x, a)| *x += a);
            let h = rms(x, &fnorm);
            let glu: Vec<f32> = mul(&gate, &h).iter().zip(mul(&up, &h)).map(|(g, u)| g * sigmoid(*g) * u).collect();
            x.iter_mut().zip(mul(&down, &glu)).for_each(|(x, a)| *x += a);
        }
    }
    let (norm, out) = (get("output_norm.weight"), of_main("output.weight"));
    let (w1, w2, conf, bias) = (get("markov_w1.weight"), get("markov_w2.weight"), get("conf_proj.weight"), get("conf_proj.bias")[0]);
    let (mut logits, mut drafts, mut confs, mut margin) = (Vec::new(), Vec::new(), Vec::new(), f32::INFINITY);
    let mut prev = tok;
    for x in &x {
        let h = rms(x, &norm);
        let base = mul(&out, &h);
        let m = &w1[prev as usize * RANK..][..RANK];
        let biased: Vec<f32> = base.iter().zip(mul(&w2, m)).map(|(a, b)| a + b).collect();
        let mut order: Vec<usize> = (0..VOCAB).collect();
        order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]));
        margin = margin.min(biased[order[0]] - biased[order[1]]);
        confs.push(sigmoid(conf.iter().zip(h.iter().chain(m)).map(|(a, b)| a * b).sum::<f32>() + bias));
        prev = order[0] as u32;
        drafts.push(prev);
        logits.push(base);
    }
    (logits, drafts, confs, margin)
}

/// Writes the model as both converters would: (llama.cpp's, antirez's).
fn write_models(dir: &Path, t: &[T], raw: &[T]) -> [PathBuf; 2] {
    let a = dir.join("tiny-ergo-llama-cpp.gguf");
    write_gguf(&a, &meta(true), &t.iter().collect::<Vec<_>>());
    let renamed: Vec<T> = t
        .iter()
        .map(|t| {
            let s = raw.iter().find(|r| r.name == t.name).unwrap_or(t);
            let name = [
                ("post_attention_norm", "post_attn_norm"),
                ("post_ffw_norm", "post_ffn_norm"),
                ("attn_resid_scale", "attn_residual"),
                ("ffn_resid_scale", "ffn_residual"),
                ("exp_probs_b.bias", "exp_probs_b.weight"),
                ("ffn_post_exp_norm", "ffn_exp_norm"),
                ("ffn_post_shexp_norm", "ffn_shexp_norm"),
            ]
            .iter()
            .fold(s.name.clone(), |n, (from, to)| n.replace(from, to));
            T { name, dims: s.dims.clone(), ty: s.ty, data: s.data.clone() }
        })
        .collect();
    let b = dir.join("tiny-ergo-antirez.gguf");
    write_gguf(&b, &meta(false), &renamed.iter().collect::<Vec<_>>());
    [a, b]
}

fn check(what: &str, got: &[f32], want: &[f32]) -> f32 {
    let span = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let diff = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff < 0.005 * span, "{what}: off by {diff} of {span}");
    diff / span
}

#[test]
fn tiny_ergo_matches_reference() {
    let kept = std::env::var_os("VKLLM_ERGO_KEEP").map(PathBuf::from);
    let dir = kept.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("vkllm-ergo-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let ids: Vec<u32> = (0..70u32).map(|i| (i * 7919 + 13) % (VOCAB as u32 - 3) + 3).collect();
    // A model without close calls, which rounding could decide otherwise.
    let (t, raw, want, inputs) = (1..100)
        .find_map(|seed| {
            let (t, raw) = weights(seed);
            let (want, margin, inputs) = reference(&t, &ids);
            (margin > 2e-4).then_some((t, raw, want, inputs))
        })
        .expect("a seed without close calls");
    let files = write_models(&dir, &t, &raw);
    if kept.is_some() {
        // The same weights as F32, for engines that round activations to match
        // the weights' type.
        let float: Vec<T> = t.iter().map(|t| T { name: t.name.clone(), dims: t.dims.clone(), ty: GgmlType::F32, data: t.values().iter().flat_map(|v| v.to_le_bytes()).collect() }).collect();
        write_gguf(&dir.join("tiny-ergo-f32.gguf"), &meta(true), &float.iter().collect::<Vec<_>>());
        std::fs::write(dir.join("ids.txt"), ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")).unwrap();
        std::fs::write(dir.join("logits.bin"), want.concat().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    let inst = engine::gpu::Instance::new(std::env::var_os("VKLLM_VALIDATION").is_some()).unwrap();
    let devices: Vec<usize> = std::env::var("VKLLM_TEST_DEVICES").map_or(Vec::new(), |v| v.split(',').map(|d| d.parse().unwrap()).collect());
    for path in &files {
        for mode in [StreamMode::Off, StreamMode::On] {
            let what = format!("{} streaming {mode:?}", path.file_name().unwrap().to_string_lossy());
            // Room for few experts, so that they come and go.
            let stream = StreamOptions { mode, vram: Some(3 << 20), ram: Some(4 << 20), core: CoreWeights::File, ..Default::default() };
            let mut m = Model::load(&inst, path, &LoadOptions { n_ctx: 128, n_batch: 32, devices: devices.clone(), stream, ..Default::default() }).unwrap();
            let mut worst = 0f32;
            // In batches, then one by one after a prefix (past the window).
            for (i, part) in ids.chunks(32).enumerate() {
                let got = m.eval(part).unwrap().to_vec();
                worst = worst.max(check(&format!("{what}, batch {i}"), &got, &want[i * 32 + part.len() - 1]));
            }
            m.truncate(0);
            m.eval(&ids[..20]).unwrap();
            for (i, &id) in ids.iter().enumerate().skip(20) {
                let got = m.eval(&[id]).unwrap().to_vec();
                worst = worst.max(check(&format!("{what}, token {i}"), &got, &want[i]));
            }
            // At once: with streamed experts, layer by layer in pieces of 32.
            for cut in [ids.len() - 2, 33] {
                m.truncate(0);
                let got = m.eval(&ids[..cut]).unwrap().to_vec();
                worst = worst.max(check(&format!("{what}, {cut} tokens at once"), &got, &want[cut - 1]));
                let got = m.eval(&ids[cut..cut + 1]).unwrap().to_vec();
                worst = worst.max(check(&format!("{what}, the token after {cut} at once"), &got, &want[cut]));
            }
            eprintln!("{what}: worst difference {:.4}% of the range; {:?}", worst * 100.0, m.stream_stats());
        }
    }
    // A drive that stops delivering (here: a file cut short) is an error, not
    // a crash, and the model goes on once it is back.
    let failing = dir.join("tiny-ergo-failing.gguf");
    std::fs::copy(&files[0], &failing).unwrap();
    let stream = StreamOptions { mode: StreamMode::On, vram: Some(3 << 20), ram: Some(0), core: CoreWeights::File, ..Default::default() };
    let mut m = Model::load(&inst, &failing, &LoadOptions { n_ctx: 128, n_batch: 32, devices: devices.clone(), stream, ..Default::default() }).unwrap();
    m.eval(&ids[..32]).unwrap();
    let whole = std::fs::read(&failing).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&failing).unwrap();
    file.set_len(whole.len() as u64 / 8).unwrap();
    // (The failed batch leaves an empty cache. Then a prompt longer than a batch.)
    for part in [&ids[32..64], &ids[..64]] {
        let e = format!("{:#}", m.eval(part).unwrap_err());
        assert!(m.cached().is_empty());
        assert!(e.contains("tiny-ergo-failing.gguf"), "the error doesn't name the file: {e}");
    }
    file.set_len(whole.len() as u64).unwrap();
    std::fs::write(&failing, &whole).unwrap();
    let got = m.eval(&ids[..64]).unwrap().to_vec();
    check("after a failed read", &got, &want[63]);
    drop(m);
    std::fs::remove_file(&failing).unwrap();
    // The draft model, after the first 40 tokens, after 60, and after going
    // back to 50, with blocks of other lengths.
    let blocks = [(40, 41, BLOCK), (60, 65, 3), (50, 50, BLOCK)];
    let (d, drafts) = (1..100)
        .find_map(|seed| {
            let d = draft_weights(seed);
            let r: Vec<_> = blocks.iter().map(|&(pos0, tok, rows)| draft_reference(&d, &t, &inputs, pos0, ids[tok], rows)).collect();
            r.iter().all(|r| r.3 > 0.02).then_some((d, r))
        })
        .expect("a draft model without close calls");
    let draft = dir.join("tiny-ergo-dspark.gguf");
    write_gguf(&draft, &draft_meta(), &d.iter().collect::<Vec<_>>());
    if kept.is_some() {
        let lines = blocks.iter().zip(&drafts).map(|(b, d)| format!("{} {} {}: {:?} {:?}\n", b.0, ids[b.1], b.2, d.1, d.2));
        std::fs::write(dir.join("drafts.txt"), lines.collect::<String>()).unwrap();
    }
    for mode in [StreamMode::Off, StreamMode::On] {
        let stream = StreamOptions { mode, vram: Some(3 << 20), ram: Some(4 << 20), core: CoreWeights::File, ..Default::default() };
        let opts = LoadOptions { n_ctx: 128, n_batch: 32, devices: devices.clone(), stream, draft: Some(draft.clone()), ..Default::default() };
        let mut m = Model::load(&inst, &files[0], &opts).unwrap();
        m.load_draft(&draft).unwrap();
        assert_eq!(m.max_draft(), BLOCK);
        let mut worst = 0f32;
        for (&(pos0, tok, rows), (base, tokens, confs, _)) in blocks.iter().zip(&drafts) {
            let at = m.truncate(pos0);
            ids[at..pos0].chunks(32).for_each(|part| {
                m.eval(part).unwrap();
            });
            let what = format!("draft block at {pos0}, streaming {mode:?}");
            assert_eq!(&m.draft_block(ids[tok], rows).unwrap(), tokens, "{what}");
            let got = m.draft_block_logits().unwrap();
            for (got, want) in got.chunks_exact(VOCAB).zip(base) {
                worst = worst.max(check(&what, got, want));
            }
            for (got, want) in m.draft_confidence().iter().zip(confs) {
                assert!((got - want).abs() < 0.003, "{what}: confidence {got}, expected {want}");
            }
            assert_eq!(m.draft_confidence().len(), rows);
        }
        // Rows verified with drafts give the logits plain decoding would.
        m.truncate(40);
        let rows = m.verify_rows(&ids[40..40 + BLOCK + 1], 1).unwrap();
        for (i, r) in rows.iter().enumerate() {
            let best = (0..VOCAB).max_by(|&a, &b| want[40 + i][a].total_cmp(&want[40 + i][b])).unwrap();
            assert_eq!(r[0].0 as usize, best, "verified row {i}, streaming {mode:?}");
        }
        eprintln!("draft model, streaming {mode:?}: worst difference {:.4}% of the range", worst * 100.0);
    }
    // 8-bit core weights, converted while loading, against a file that has
    // them (on one device, so that nothing else differs).
    let one = devices.first().copied().or_else(|| inst.devices().unwrap().iter().find(|d| d.unsupported.is_none()).map(|d| d.index)).unwrap();
    let q8: Vec<T> = t
        .iter()
        .map(|t| {
            let core = t.ty == GgmlType::BF16 && !t.name.contains("ffn_gate_inp");
            let (ty, data) = if core { (GgmlType::Q8_0, gguf::quant::to_q8_0(t.ty, &t.data).unwrap()) } else { (t.ty, t.data.clone()) };
            T { name: t.name.clone(), dims: t.dims.clone(), ty, data }
        })
        .collect();
    let q8_file = dir.join("tiny-ergo-q8.gguf");
    write_gguf(&q8_file, &meta(true), &q8.iter().collect::<Vec<_>>());
    let rows: Vec<Vec<f32>> = [(&q8_file, StreamMode::Off), (&files[0], StreamMode::On)]
        .into_iter()
        .map(|(path, mode)| {
            let stream = StreamOptions { mode, core: CoreWeights::Q8, ..Default::default() };
            let mut m = Model::load(&inst, path, &LoadOptions { n_ctx: 128, n_batch: 32, devices: vec![one], stream, ..Default::default() }).unwrap();
            ids.chunks(32).flat_map(|part| m.eval(part).unwrap().to_vec()).collect()
        })
        .collect();
    assert!(rows[0] == rows[1], "8-bit core weights converted while loading give other logits than the same weights from a file");
    if kept.is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}
