//! Checks Inkling 2's kernels (`InklingKernels`: depth mixing, loop
//! controllers, short convolutions with a history ring, query/key/value
//! caps and cache stores, the softmax with relative-position bias and sinks,
//! SITU and the output gate) and its draft model's (`SparkKernels`: the
//! feature mix, the BF16 row gather and the Markov head's step) against CPU
//! references on random data, written from llama.cpp's `inkling2` and
//! `dspark` graphs. Needs a Vulkan device:
//! `VKLLM_TEST_DEVICE=<index>` picks one (default: the first usable GPU, else
//! any usable device).

use std::sync::Arc;

use engine::kernels::*;
use gpu::{Buffer, Device, Instance, MemoryKind};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

fn device() -> Device {
    let inst: Arc<Instance> = Instance::new(std::env::var_os("VKLLM_VALIDATION").is_some()).unwrap();
    let devs = inst.devices().unwrap();
    let pick = match std::env::var("VKLLM_TEST_DEVICE") {
        Ok(i) => devs.iter().find(|d| d.index == i.parse::<usize>().unwrap()),
        Err(_) => devs.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()).or_else(|| devs.iter().find(|d| d.unsupported.is_none())),
    };
    let info = pick.expect("no usable Vulkan device");
    eprintln!("testing on {} ({})", info.name, info.driver);
    Device::new(&inst, info).unwrap()
}

fn buf(dev: &Device, v: &[f32]) -> Buffer {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut b = dev.create_buffer(bytes.len().max(16) as u64, MemoryKind::Host).unwrap();
    b.write(0, &bytes).unwrap();
    b
}

fn buf_u32(dev: &Device, v: &[u32]) -> Buffer {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut b = dev.create_buffer(bytes.len().max(16) as u64, MemoryKind::Host).unwrap();
    b.write(0, &bytes).unwrap();
    b
}

fn read(b: &Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    b.read_f32(0, &mut out).unwrap();
    out
}

/// Runs one dispatch and waits for it.
fn run(dev: &Device, k: &gpu::Kernel, bufs: &[&Buffer], push: &[u8], groups: [u32; 3]) {
    let mut rec = dev.recorder().unwrap();
    rec.begin().unwrap();
    let slices: Vec<_> = bufs.iter().map(|b| b.whole()).collect();
    rec.dispatch(k, &slices, push, groups).unwrap();
    rec.submit_and_wait().unwrap();
}

/// Every value within `tol` of the reference, relative to the larger of
/// its magnitude and `floor`.
fn check(name: &str, got: &[f32], want: &[f64], floor: f64, tol: f64) {
    let size: Vec<f64> = want.iter().map(|w| w.abs()).collect();
    check_sized(name, got, want, &size, floor, tol);
}

/// Every value within `tol` of the reference, relative to the larger of
/// its `size` and `floor`, for results whose error isn't in proportion to
/// themselves. Two things do that. Terms that cancel leave their rounding
/// errors behind, however small the sum. And Vulkan lets a driver's tanh be
/// as inexact as sinh / cosh made from exp (3 + 2|x| ULP each), an error of
/// up to 8e-6 at |x| = 15 that doesn't shrink with the result near 0. Mesa
/// makes it from exponentials: with RADV it is up to 1.9e-7 off, with
/// NVIDIA's driver up to 1.0e-7.
fn check_sized(name: &str, got: &[f32], want: &[f64], size: &[f64], floor: f64, tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    assert_eq!(size.len(), want.len(), "{name}: length");
    let mut worst = 0f64;
    for (i, ((&g, &w), &s)) in got.iter().zip(want).zip(size).enumerate() {
        assert!(g.is_finite(), "{name}: element {i} is not finite");
        let err = (g as f64 - w).abs() / s.max(floor);
        worst = worst.max(err);
        assert!(err < tol, "{name}: element {i}: got {g} want {w} (rel err {err:.3e})");
    }
    eprintln!("  {name:<34} ok (max rel err {worst:.2e})");
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `x` RMS-normed (no weight).
fn rms(x: &[f32], eps: f64) -> Vec<f64> {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&v| v as f64 * inv).collect()
}

/// `x` scaled to an L2 norm of at most `t` (llama.cpp's `clip`).
fn cap(x: &[f64], t: f64) -> Vec<f64> {
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    x.iter().map(|v| v * t / norm.max(t)).collect()
}

/// An IEEE half's value.
fn half_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

#[test]
fn depth_mix() {
    let dev = device();
    let k = InklingKernels::new(&dev).unwrap();
    let mut rng = Rng(0x1ec0_0001);
    let (n, ns, nq, n_tok) = (300usize, 5usize, 3usize, 4usize);
    let (t0, rows) = (1usize, 3usize);
    // Stream-major states [s][t][n], of different sizes.
    let x: Vec<f32> = (0..ns).flat_map(|s| rng.vec(n_tok * n, 0.5 + s as f32)).collect();
    let q = rng.vec(nq * n, 1.0);
    let (xb, qb) = (buf(&dev, &x), buf(&dev, &q));
    let ob = buf(&dev, &vec![0.0; nq * rows * n]);
    let p = InkMixParams { n: n as u32, ns: ns as u32, nq: nq as u32, slot: (n_tok * n) as u32, t0: t0 as u32, rows: rows as u32 };
    run(&dev, &k.mix, &[&xb, &qb, &ob], p.bytes(), [rows as u32, 1, 1]);
    let mut want = vec![0f64; nq * rows * n];
    for r in 0..rows {
        let t = t0 + r;
        let states: Vec<Vec<f64>> = (0..ns).map(|s| rms(&x[(s * n_tok + t) * n..][..n], 1e-6)).collect();
        for qi in 0..nq {
            let scores: Vec<f64> = states.iter().map(|st| st.iter().zip(&q[qi * n..(qi + 1) * n]).map(|(a, &b)| a * b as f64).sum::<f64>() / (n as f64).sqrt()).collect();
            let m = scores.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let sum: f64 = e.iter().sum();
            for c in 0..n {
                want[(qi * rows + r) * n + c] = (0..ns).map(|s| e[s] / sum * states[s][c]).sum();
            }
        }
    }
    check("ink_mix", &read(&ob, nq * rows * n), &want, 1e-2, 1e-4);
}

#[test]
fn loop_controller() {
    let dev = device();
    let k = InklingKernels::new(&dev).unwrap();
    let mut rng = Rng(0x1ec0_0002);
    let (n, n_tok) = (300usize, 3usize);
    let a = rng.vec(n_tok * n, 2.0);
    let b = rng.vec(n_tok * n, 0.3);
    let (ab, bb) = (buf(&dev, &a), buf(&dev, &b));
    let yb = buf(&dev, &vec![0.0; 2 * n_tok * n]);
    let p = InkCatNormParams { n: n as u32, n_tok: n_tok as u32 };
    run(&dev, &k.cat_norm, &[&ab, &bb, &yb], p.bytes(), [n_tok as u32, 1, 2]);
    let mut want = Vec::new();
    for t in 0..n_tok {
        want.extend(rms(&a[t * n..(t + 1) * n], 1e-6));
        want.extend(rms(&b[t * n..(t + 1) * n], 1e-6));
    }
    check("ink_cat_norm", &read(&yb, 2 * n_tok * n), &want, 1e-2, 1e-5);

    // The gated mix, with gate logits large enough to saturate tanh.
    let g = rng.vec(n_tok * n, 30.0);
    let f = rng.vec(n_tok * n, 3.0);
    let (gb, fb) = (buf(&dev, &g), buf(&dev, &f));
    let ob = buf(&dev, &vec![0.0; n_tok * n]);
    let p = InkEwParams { n: (n_tok * n) as u32 };
    run(&dev, &k.ctrl, &[&ab, &bb, &gb, &fb, &ob], p.bytes(), groups_1d((n_tok * n) as u64, 256));
    // The three terms can nearly cancel, so an error counts relative to the
    // largest of them: relative to the result, even f32 math on the CPU
    // misses 1e-5 about 60 times in a million.
    let terms: Vec<[f64; 3]> = (0..n_tok * n).map(|i| {
        let x = a[i] as f64;
        [x, -(f[i] as f64).tanh() * x, (g[i] as f64).tanh() * b[i] as f64]
    }).collect();
    let want: Vec<f64> = terms.iter().map(|t| t.iter().sum()).collect();
    let size: Vec<f64> = terms.iter().map(|t| t.iter().fold(0.0, |m, v| v.abs().max(m))).collect();
    check_sized("ink_ctrl", &read(&ob, n_tok * n), &want, &size, 1e-2, 1e-5);
}

#[test]
fn short_convolution() {
    let dev = device();
    let k = InklingKernels::new(&dev).unwrap();
    let mut rng = Rng(0x1ec0_0003);
    let (taps, head_ch, n_heads) = (4usize, 8usize, 3usize);
    let ch = head_ch * n_heads;
    // A history row wider than the channels, at an offset; a ring of 6
    // positions, so later batches wrap around it.
    let (ring, stride, c_off) = (6usize, ch + 10, 7usize);
    let total = 15usize;
    let x = rng.vec(total * ch, 1.0);
    let w = rng.vec(ch * taps, 0.5);
    let dyn_taps = rng.vec(total * n_heads * taps, 0.5);
    for dynamic in [false, true] {
        let hist = buf(&dev, &vec![0.0; ring * stride]);
        let wb = buf(&dev, &w);
        let mut got = Vec::new();
        let mut pos0 = 0;
        for n_tok in [3usize, 1, 5, 6] {
            let xb = buf(&dev, &x[pos0 * ch..(pos0 + n_tok) * ch]);
            let tb = buf(&dev, &dyn_taps[pos0 * n_heads * taps..(pos0 + n_tok) * n_heads * taps]);
            // `add`: the output starts at 1, which the result adds to.
            let ob = buf(&dev, &vec![1.0; n_tok * ch]);
            let p = InkConvParams {
                n_tok: n_tok as u32,
                ch: ch as u32,
                pos0: pos0 as u32,
                ring: ring as u32,
                stride: stride as u32,
                c_off: c_off as u32,
                taps: taps as u32,
                head_ch: if dynamic { head_ch as u32 } else { 0 },
                add: 1,
                scale: 0.25,
            };
            run(&dev, &k.conv, &[&xb, &wb, &tb, &hist, &ob], p.bytes(), groups_1d(ch as u64, 64));
            got.extend(read(&ob, n_tok * ch));
            pos0 += n_tok;
        }
        let xv = |p: isize, c: usize| if p < 0 { 0.0 } else { x[p as usize * ch + c] as f64 };
        let mut want = Vec::new();
        for p in 0..total {
            for c in 0..ch {
                let mut acc: f64 = (0..taps).map(|i| w[c * taps + i] as f64 * xv(p as isize - (taps - 1 - i) as isize, c)).sum();
                if dynamic {
                    let h = c / head_ch;
                    acc += (0..taps).map(|lag| dyn_taps[(p * n_heads + h) * taps + lag] as f64 * xv(p as isize - lag as isize, c)).sum::<f64>();
                }
                want.push(1.0 + (xv(p as isize, c) + acc) * 0.25);
            }
        }
        check(if dynamic { "ink_conv (dynamic taps)" } else { "ink_conv" }, &got, &want, 1e-2, 1e-5);
    }
}

#[test]
fn caps_norms_and_stores() {
    let dev = device();
    let k = InklingKernels::new(&dev).unwrap();
    let mut rng = Rng(0x1ec0_0004);
    let (n_tok, n_head, n_kv, hd, n_rel) = (3usize, 4usize, 2usize, 96usize, 16usize);
    let (pos0, ctx) = (9000usize, 7usize);
    let (qk_clip, rel_clip, eps, floor, alpha) = (6.0f32, 2.0f32, 1e-6f32, 8192.0f32, 0.1f32);
    for full in [false, true] {
        // Some heads under the cap, some over it.
        let q = rng.vec(n_tok * n_head * hd, 1.0);
        let kk = rng.vec(n_tok * n_kv * hd, 1.2);
        let v = rng.vec(n_tok * n_kv * hd, 3.0);
        let qc = rng.vec(n_head * hd, 1.0);
        let r = rng.vec(n_tok * n_head * n_rel, 1.0);
        let rc = rng.vec(n_head * n_rel, 1.0);
        let (qb, kb, vb, qcb, rb, rcb) = (buf(&dev, &q), buf(&dev, &kk), buf(&dev, &v), buf(&dev, &qc), buf(&dev, &r), buf(&dev, &rc));
        let kc = buf(&dev, &vec![0.0; n_kv * ctx * hd / 2]);
        let vc = buf(&dev, &vec![0.0; n_kv * ctx * hd / 2]);
        let p = InkQkvParams {
            n_tok: n_tok as u32,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            n_rel: n_rel as u32,
            pos0: pos0 as u32,
            ctx: ctx as u32,
            full: full as u32,
            qk_clip,
            rel_clip,
            eps,
            log_floor: floor,
            log_alpha: alpha,
        };
        run(&dev, &k.qkv, &[&qb, &kb, &vb, &kc, &vc, &qcb, &rb, &rcb], p.bytes(), [(n_tok * (n_head + 2 * n_kv)) as u32, 1, 1]);
        let (mut wq, mut wr, mut wk, mut wv, mut gk, mut gv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for t in 0..n_tok {
            let tau = if full { 1.0 + alpha as f64 * (((pos0 + t) as f64 + 1.0) / floor as f64).max(1.0).ln() } else { 1.0 };
            for h in 0..n_head {
                let row: Vec<f64> = (0..hd).map(|d| q[(t * n_head + h) * hd + d] as f64 * qc[h * hd + d] as f64).collect();
                wq.extend(cap(&row, qk_clip as f64).iter().map(|v| v * tau));
                let row: Vec<f64> = (0..n_rel).map(|i| r[(t * n_head + h) * n_rel + i] as f64 * rc[h * n_rel + i] as f64).collect();
                wr.extend(cap(&row, rel_clip as f64).iter().map(|v| v * tau));
            }
            let slot = (pos0 + t) % ctx;
            for h in 0..n_kv {
                let row: Vec<f64> = kk[(t * n_kv + h) * hd..][..hd].iter().map(|&v| v as f64).collect();
                wk.extend(cap(&row, qk_clip as f64));
                wv.extend(rms(&v[(t * n_kv + h) * hd..][..hd], eps as f64));
                for (cache, out) in [(&kc, &mut gk), (&vc, &mut gv)] {
                    let raw = read(cache, n_kv * ctx * hd / 2);
                    for w in &raw[(h * ctx + slot) * hd / 2..][..hd / 2] {
                        let b = w.to_bits();
                        out.push(half_to_f32(b as u16));
                        out.push(half_to_f32((b >> 16) as u16));
                    }
                }
            }
        }
        let tag = if full { " (full)" } else { "" };
        check(&format!("ink_qkv queries{tag}"), &read(&qb, q.len()), &wq, 1e-2, 1e-5);
        check(&format!("ink_qkv relative features{tag}"), &read(&rb, r.len()), &wr, 1e-2, 1e-5);
        // Rounded to the nearest f16: at most 2^-11 off (cut off, 2^-10).
        check(&format!("ink_qkv keys (f16){tag}"), &gk, &wk, 1e-1, 5e-4);
        check(&format!("ink_qkv values (f16){tag}"), &gv, &wv, 1e-1, 5e-4);
    }
}

#[test]
fn softmax_with_bias_and_sinks() {
    let dev = device();
    let k = InklingKernels::new(&dev).unwrap();
    let mut rng = Rng(0x1ec0_0005);
    let (n_head, n_rel) = (3usize, 16usize);
    // A chunk of 4 tokens (the batch's tokens 2..6) at positions 40..44.
    let (t0, nt, pos0) = (2usize, 4usize, 40usize);
    let kv_len = pos0 + nt;
    for (window, extent) in [(0usize, 30usize), (16, 20), (16, 64)] {
        let s = rng.vec(nt * n_head * kv_len, 4.0);
        let r = rng.vec((t0 + nt) * n_head * n_rel, 1.0);
        let rbias = rng.vec(extent * n_rel, 1.0);
        let sink = rng.vec((t0 + nt) * n_head, 3.0);
        let (sb, rb, bb, kb) = (buf(&dev, &s), buf(&dev, &r), buf(&dev, &rbias), buf(&dev, &sink));
        let p = InkSoftmaxParams {
            n_head: n_head as u32,
            pos0: pos0 as u32,
            kv_len: kv_len as u32,
            window: window as u32,
            n_rel: n_rel as u32,
            extent: extent as u32,
            t0: t0 as u32,
        };
        run(&dev, &k.softmax, &[&sb, &rb, &bb, &kb], p.bytes(), [n_head as u32, nt as u32, 1]);
        let got_all = read(&sb, s.len());
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for t in 0..nt {
            let pos = pos0 + t;
            let lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
            for h in 0..n_head {
                let base = (t * n_head + h) * kv_len;
                let logits: Vec<f64> = (lo..=pos).map(|p| {
                    let d = pos - p;
                    let b: f64 = if d < extent { (0..n_rel).map(|i| rbias[d * n_rel + i] as f64 * r[((t0 + t) * n_head + h) * n_rel + i] as f64).sum() } else { 0.0 };
                    s[base + p] as f64 + b
                }).collect();
                let sk = sink[(t0 + t) * n_head + h] as f64;
                let m = logits.iter().cloned().fold(sk, f64::max);
                let den: f64 = logits.iter().map(|l| (l - m).exp()).sum::<f64>() + (sk - m).exp();
                want.extend(logits.iter().map(|l| (l - m).exp() / den));
                got.extend(&got_all[base + lo..=base + pos]);
            }
        }
        check(&format!("ink_softmax (window {window}, extent {extent})"), &got, &want, 1e-3, 1e-4);
    }
}

#[test]
fn situ_and_gate() {
    let dev = device();
    let k = InklingKernels::new(&dev).unwrap();
    let mut rng = Rng(0x1ec0_0006);
    let (pairs, ff, n_expert) = (5usize, 70usize, 6usize);
    let (beta, lb) = (4.0f32, 25.0f32);
    let up = rng.vec(pairs * 2 * ff, 40.0);
    let ids: Vec<u32> = (0..pairs).map(|p| (p * 5 % n_expert) as u32).collect();
    let scale = rng.vec(n_expert, 2.0);
    for scaled in [false, true] {
        let (ub, ib, sb) = (buf(&dev, &up), buf_u32(&dev, &ids), buf(&dev, &scale));
        let gb = buf(&dev, &vec![0.0; pairs * ff]);
        let p = InkSituParams { pairs: pairs as u32, ff: ff as u32, beta, lb, scaled: scaled as u32 };
        run(&dev, &k.situ, &[&ub, &gb, &ib, &sb], p.bytes(), groups_1d((pairs * ff) as u64, 256));
        // A tanh near 0 is less exact than its size suggests, so an error
        // counts relative to what the product would be with that tanh at 1.
        let (mut want, mut size) = (Vec::new(), Vec::new());
        for i in 0..pairs * ff {
            let (p, j) = (i / ff, i % ff);
            let sc = if scaled { scale[ids[p] as usize] as f64 } else { 1.0 };
            let g = up[p * 2 * ff + j] as f64 * sc;
            let u = up[p * 2 * ff + ff + j] as f64 * sc;
            let (tg, tu) = ((g / beta as f64).tanh(), (u / lb as f64).tanh());
            let most = beta as f64 * lb as f64 * sigmoid(g);
            want.push(most * tg * tu);
            size.push(most * tg.abs().max(tu.abs()));
        }
        check_sized(if scaled { "ink_situ (scaled)" } else { "ink_situ" }, &read(&gb, pairs * ff), &want, &size, 1e-2, 1e-5);
    }

    let n = 1000usize;
    let x = rng.vec(n, 2.0);
    let g = rng.vec(n, 20.0);
    let (xb, gb) = (buf(&dev, &x), buf(&dev, &g));
    let p = InkEwParams { n: n as u32 };
    run(&dev, &k.gate, &[&xb, &gb], p.bytes(), groups_1d(n as u64, 256));
    let want: Vec<f64> = x.iter().zip(&g).map(|(&x, &g)| x as f64 * sigmoid(g as f64)).collect();
    check("ink_gate", &read(&xb, n), &want, 1e-2, 1e-5);
}

#[test]
fn draft_feature_mix() {
    let dev = device();
    let k = SparkKernels::new(&dev).unwrap();
    let mut rng = Rng(77);
    // 4 feature slots of 6 tokens, 300 wide (past one workgroup's 256);
    // rows 2..5 into plain rows, then into a ring of 4 at position 9.
    let (n, ns, toks) = (300usize, 4usize, 6usize);
    let x = rng.vec(ns * toks * n, 2.0);
    let w = rng.vec(ns, 1.0);
    let nw = rng.vec(n, 1.5);
    let (xb, wb, nb) = (buf(&dev, &x), buf(&dev, &w), buf(&dev, &nw));
    let mixed = |t: usize| -> Vec<f32> { (0..n).map(|c| (0..ns).map(|s| w[s] * x[s * toks * n + t * n + c]).sum()).collect() };
    for ring in [0usize, 4] {
        let rows = 3usize;
        let ob = buf(&dev, &vec![0.0; 4.max(rows) * n]);
        let p = SparkMixParams { n: n as u32, ns: ns as u32, slot: (toks * n) as u32, t0: 2, rows: rows as u32, ring: ring as u32, pos0: 9, eps: 1e-6 };
        run(&dev, &k.mix, &[&xb, &wb, &nb, &ob], p.bytes(), [rows as u32, 1, 1]);
        let got = read(&ob, 4.max(rows) * n);
        let mut want = vec![0f64; 4.max(rows) * n];
        for r in 0..rows {
            let t = 2 + r;
            let o = if ring > 0 { (9 + t) % ring } else { r };
            for (c, v) in rms(&mixed(t), 1e-6).iter().enumerate() {
                want[o * n + c] = v * nw[c] as f64;
            }
        }
        check(&format!("spark_mix ring={ring}"), &got, &want, 1e-2, 1e-5);
    }
}

#[test]
fn draft_markov_step() {
    let dev = device();
    let k = SparkKernels::new(&dev).unwrap();
    let mut rng = Rng(78);
    // gather: row IDX[1] of a 5-row BF16 table, 10 wide, at float 3.
    let (rows, n) = (5usize, 10usize);
    let bits: Vec<u16> = (0..rows * n).map(|_| (rng.f().to_bits() >> 16) as u16).collect();
    let words: Vec<u32> = bits.chunks(2).map(|p| p[0] as u32 | (p[1] as u32) << 16).collect();
    let (ib, wb) = (buf_u32(&dev, &[0, 3]), buf_u32(&dev, &words));
    let db = buf(&dev, &vec![0.0; 3 + n]);
    let p = SparkGatherParams { n: n as u32, idx_off: 1, dst_off: 3 };
    run(&dev, &k.gather, &[&ib, &wb, &db], p.bytes(), groups_1d(n as u64, 256));
    let want: Vec<f64> = (0..3).map(|_| 0.0).chain((0..n).map(|c| f32::from_bits((bits[3 * n + c] as u32) << 16) as f64)).collect();
    check("spark_gather", &read(&db, 3 + n), &want, 1e-6, 1e-7);

    // gate: the recurrent state at s_off 2, with inputs past tanh's clamp.
    let n = 300usize;
    let mut c = rng.vec(3 * n, 4.0);
    c[n] = 40.0;
    c[2 * n + 1] = -40.0;
    let s0 = rng.vec(2 + n, 1.0);
    let (cb, sb, mb) = (buf(&dev, &c), buf(&dev, &s0), buf(&dev, &vec![0.0; n]));
    let p = SparkGateParams { n: n as u32, s_off: 2 };
    run(&dev, &k.gate, &[&cb, &sb, &mb], p.bytes(), groups_1d(n as u64, 256));
    let mut want_s: Vec<f64> = s0.iter().map(|&v| v as f64).collect();
    let mut want_m = vec![0f64; n];
    for i in 0..n {
        let (g, cand) = (sigmoid(c[i] as f64), (c[n + i] as f64).tanh());
        want_s[2 + i] = cand + g * (s0[2 + i] as f64 - cand);
        want_m[i] = (c[2 * n + i] as f64).tanh();
    }
    check("spark_gate state", &read(&sb, 2 + n), &want_s, 1e-2, 1e-5);
    check("spark_gate output", &read(&mb, n), &want_m, 1e-2, 1e-5);
}
