//! Checks Qwen 4's kernels (`Qwen4Kernels`: hyper-connection mixing, Gated
//! DeltaNet, also Qwen 3.5's, Engram, QSA block selection) and Qwen 3.5's
//! gated shared expert (`shexp_add`) and M-RoPE rope-and-store
//! (`qk_rope_store_mrope`) against CPU references on random data. Needs a Vulkan device: `VKLLM_TEST_DEVICE=<index>` picks one
//! (default: the first usable GPU, else any usable device).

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
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut worst = 0f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{name}: element {i} is not finite");
        let err = (g as f64 - w).abs() / w.abs().max(floor);
        worst = worst.max(err);
        assert!(err < tol, "{name}: element {i}: got {g} want {w} (rel err {err:.3e})");
    }
    eprintln!("  {name:<34} ok (max rel err {worst:.2e})");
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// The Gated DeltaNet recurrence state of one model layer on the CPU,
/// `[value head][value index j][key index i]`.
struct GdnRef {
    n_k: usize,
    n_v: usize,
    hd: usize,
    s: Vec<f64>,
}

impl GdnRef {
    /// Runs tokens through `gdn_prep` and `gdn_scan`'s math: `x` rows of
    /// q, k, v (raw convolution output), `ba` rows of [beta logit | alpha];
    /// returns the prepared x and ba and the recurrence output.
    fn run(&mut self, x: &[f32], ba: &[f32], dt: &[f32], a: &[f32], eps: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (n_k, n_v, hd) = (self.n_k, self.n_v, self.hd);
        let stride = 2 * n_k * hd + n_v * hd;
        let n_tok = x.len() / stride;
        let mut xp: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let mut bap: Vec<f64> = ba.iter().map(|&v| v as f64).collect();
        let mut y = vec![0f64; n_tok * n_v * hd];
        for t in 0..n_tok {
            let row = &mut xp[t * stride..(t + 1) * stride];
            for h in 0..2 * n_k {
                let v = &mut row[h * hd..(h + 1) * hd];
                let s = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + eps).sqrt();
                v.iter_mut().for_each(|x| *x *= s);
            }
            let b = &mut bap[t * 2 * n_v..(t + 1) * 2 * n_v];
            for h in 0..n_v {
                b[h] = sigmoid(b[h]);
                let al = b[n_v + h] + dt[h] as f64;
                let sp = if al > 20.0 { al } else { (1.0 + al.exp()).ln() };
                b[n_v + h] = sp * a[h] as f64;
            }
            for h in 0..n_v {
                let kh = h % n_k;
                let q = &row[kh * hd..(kh + 1) * hd];
                let k = &row[(n_k + kh) * hd..(n_k + kh + 1) * hd];
                let v = &row[(2 * n_k + h) * hd..(2 * n_k + h + 1) * hd];
                let (beta, decay) = (b[h], b[n_v + h].exp());
                let st = &mut self.s[h * hd * hd..(h + 1) * hd * hd];
                st.iter_mut().for_each(|s| *s *= decay);
                for j in 0..hd {
                    let sk: f64 = (0..hd).map(|i| st[j * hd + i] * k[i]).sum();
                    let delta = (v[j] - sk) * beta;
                    for i in 0..hd {
                        st[j * hd + i] += k[i] * delta;
                    }
                    y[(t * n_v + h) * hd + j] = (0..hd).map(|i| st[j * hd + i] * q[i]).sum::<f64>() / (hd as f64).sqrt();
                }
            }
        }
        (xp, bap, y)
    }
}

#[test]
fn gated_delta_net() {
    let dev = device();
    let k = Qwen4Kernels::new(&dev).unwrap();
    let mut rng = Rng(0x5eed_0001);
    let eps = 1e-6f32;
    for (n_k, n_v, hd) in [(2usize, 4usize, 128usize), (1, 3, 64)] {
        let stride = 2 * n_k * hd + n_v * hd;
        let dt = rng.vec(n_v, 1.0);
        // A = -exp(A_log): negative.
        let a: Vec<f32> = (0..n_v).map(|_| -(rng.f() * 2.0).exp()).collect();
        let w: Vec<f32> = (0..hd).map(|_| 1.0 + rng.f() * 0.5).collect();
        let (dtb, ab, wb) = (buf(&dev, &dt), buf(&dev, &a), buf(&dev, &w));
        let state = buf(&dev, &vec![0f32; n_v * hd * hd]);
        let mut cpu = GdnRef { n_k, n_v, hd, s: vec![0.0; n_v * hd * hd] };
        // Two calls, so the state carries over.
        for (call, n_tok) in [37usize, 20].into_iter().enumerate() {
            let x = rng.vec(n_tok * stride, 2.0);
            let ba = rng.vec(n_tok * 2 * n_v, 3.0);
            // z rows sit after the q/k/v rows in the projection output.
            let zs = stride + n_v * hd;
            let qkvz: Vec<f32> = (0..n_tok).flat_map(|t| x[t * stride..(t + 1) * stride].iter().copied().chain(rng.vec(n_v * hd, 3.0))).collect();
            let z: Vec<f32> = (0..n_tok).flat_map(|t| qkvz[t * zs + stride..(t + 1) * zs].to_vec()).collect();
            let (want_x, want_ba, want_y) = cpu.run(&x, &ba, &dt, &a, eps as f64);

            let (xb, bab, qkvzb) = (buf(&dev, &x), buf(&dev, &ba), buf(&dev, &qkvz));
            let yb = buf(&dev, &vec![0f32; n_tok * n_v * hd]);
            let pp = GdnPrepParams { n_tok: n_tok as u32, n_k: n_k as u32, hd: hd as u32, x_stride: stride as u32, n_v: n_v as u32, eps };
            run(&dev, &k.gdn_prep, &[&xb, &bab, &dtb, &ab], pp.bytes(), [2 * n_k as u32 + 1, n_tok as u32, 1]);
            let tag = format!("hd {hd} call {call}");
            check(&format!("gdn_prep q/k l2 norm ({tag})"), &read(&xb, x.len()), &want_x, 1e-2, 1e-4);
            check(&format!("gdn_prep beta/decay ({tag})"), &read(&bab, ba.len()), &want_ba, 1e-2, 1e-4);
            // Fewer workgroups than state rows: the kernel strides over them.
            let sp = GdnScanParams { n_tok: n_tok as u32, n_v: n_v as u32, n_k: n_k as u32, hd: hd as u32, x_stride: stride as u32, scale: 1.0 / (hd as f32).sqrt(), snap: 0 };
            run(&dev, &k.gdn_scan, &[&xb, &bab, &state, &yb], sp.bytes(), [3, 1, 1]);
            let ymax = want_y.iter().fold(0f64, |m, v| m.max(v.abs()));
            check(&format!("gdn_scan output ({tag})"), &read(&yb, want_y.len()), &want_y, ymax * 1e-2, 1e-3);
            let smax = cpu.s.iter().fold(0f64, |m, v| m.max(v.abs()));
            check(&format!("gdn_scan state ({tag})"), &read(&state, cpu.s.len()), &cpu.s, smax * 1e-2, 1e-3);
            // Norm against the GPU's own recurrence output, so only the norm
            // is checked: gated by sigmoid(z) (Qwen 4), then by silu(z)
            // (Qwen 3.5) on a copy.
            let y_gpu = read(&yb, want_y.len());
            let yb2 = buf(&dev, &y_gpu);
            for (mode, yb) in [(0u32, &yb), (1, &yb2)] {
                let np = GdnNormParams { n_tok: n_tok as u32, n_head: n_v as u32, hd: hd as u32, z_stride: zs as u32, z_off: stride as u32, eps, silu: mode };
                run(&dev, &k.gdn_norm, &[yb, &qkvzb, &wb], np.bytes(), [n_v as u32, n_tok as u32, 1]);
                let mut want_n = vec![0f64; y_gpu.len()];
                for t in 0..n_tok {
                    for h in 0..n_v {
                        let base = (t * n_v + h) * hd;
                        let ms = y_gpu[base..base + hd].iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hd as f64;
                        for j in 0..hd {
                            let zj = z[t * n_v * hd + h * hd + j] as f64;
                            let gate = if mode == 1 { silu(zj) } else { sigmoid(zj) };
                            want_n[base + j] = y_gpu[base + j] as f64 / (ms + eps as f64).sqrt() * w[j] as f64 * gate;
                        }
                    }
                }
                check(&format!("gdn_norm silu={mode} ({tag})"), &read(yb, want_n.len()), &want_n, 1e-2, 1e-4);
            }
        }
    }
}

/// Qwen 3.5's gated shared expert: `X += sigmoid(G[t * g_stride + g_off]) * Y`.
#[test]
fn shared_expert_gate() {
    let dev = device();
    let k = Kernels::new(&dev).unwrap();
    let mut rng = Rng(0x5eed_0005);
    let (n_tok, n, g_stride, g_off) = (7usize, 300usize, 3usize, 1usize);
    let x = rng.vec(n_tok * n, 2.0);
    let y = rng.vec(n_tok * n, 2.0);
    let g = rng.vec(n_tok * g_stride, 4.0);
    let (xb, yb, gb) = (buf(&dev, &x), buf(&dev, &y), buf(&dev, &g));
    let p = ShexpAddParams { n_tok: n_tok as u32, n: n as u32, g_stride: g_stride as u32, g_off: g_off as u32 };
    run(&dev, &k.shexp_add, &[&xb, &yb, &gb], p.bytes(), groups_1d((n_tok * n) as u64, 256));
    let want: Vec<f64> = (0..n_tok * n).map(|i| x[i] as f64 + sigmoid(g[i / n * g_stride + g_off] as f64) * y[i] as f64).collect();
    check("shexp_add", &read(&xb, want.len()), &want, 1e-2, 1e-5);
}

/// Qwen 3.5/3.6's interleaved M-RoPE (ggml's `ggml_mrope_cache_init` with
/// `is_imrope`, NeoX pairs over the first `n_rot` of each head): queries
/// rotated in place and keys into the f16 cache at slots `pos0..`, each pair
/// turned by the position component its sector picks.
#[test]
fn mrope_rope_store() {
    let dev = device();
    let k = Qwen4Kernels::new(&dev).unwrap();
    let mut rng = Rng(0x5eed_0006);
    let (n_tok, n_head, n_kv, hd, n_rot, pos0, ctx) = (5usize, 4usize, 2usize, 256usize, 64usize, 3usize, 16usize);
    let sec = [11u32, 11, 10, 0];
    let base = 1e7f64;
    let q = rng.vec(n_tok * n_head * hd, 1.0);
    let kk = rng.vec(n_tok * n_kv * hd, 1.0);
    let v = rng.vec(n_tok * n_kv * hd, 1.0);
    // Temporal, height, width, extra: all different, as image tokens' are.
    let pos: Vec<[u32; 4]> = (0..n_tok as u32).map(|t| [40 + t, 50 + 3 * t, 70 + 7 * t, 9]).collect();
    let inv: Vec<f32> = (0..n_rot / 2).map(|i| base.powf(-2.0 * i as f64 / n_rot as f64) as f32).collect();
    let (qb, kb, vb, ib) = (buf(&dev, &q), buf(&dev, &kk), buf(&dev, &v), buf(&dev, &inv));
    let kc = buf(&dev, &vec![0f32; n_kv * ctx * hd / 2]);
    let vc = buf(&dev, &vec![0f32; n_kv * ctx * hd / 2]);
    let ones = buf(&dev, &vec![1f32; hd]);
    let pb = {
        let bytes: Vec<u8> = pos.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        let mut b = dev.create_buffer(bytes.len() as u64, MemoryKind::Host).unwrap();
        b.write(0, &bytes).unwrap();
        b
    };
    let p = QkRopeMropeParams {
        n_tok: n_tok as u32,
        n_head: n_head as u32,
        n_kv: n_kv as u32,
        head_dim: hd as u32,
        n_rot: n_rot as u32,
        pos0: pos0 as u32,
        mode: 1,
        mscale: 1.0,
        ctx: ctx as u32,
        norm: 0,
        eps: 1e-6,
        vnorm: 0,
        sec0: sec[0],
        sec1: sec[1],
        sec2: sec[2],
        sec3: sec[3],
    };
    let wgs = (n_tok * (n_head + n_kv)) as u32;
    run(&dev, &k.qk_rope_mrope, &[&qb, &kb, &vb, &kc, &vc, &ib, &ones, &ones, &pb], p.bytes(), [wgs, 1, 1]);
    // ggml: sector = pair % (sum of sections), then h, w, t or e by sector % 3.
    let component = |i: usize| -> usize {
        let s = (i % sec.iter().sum::<u32>() as usize) as u32;
        if s % 3 == 1 && s < 3 * sec[1] {
            1
        } else if s % 3 == 2 && s < 3 * sec[2] {
            2
        } else if s % 3 == 0 && s < 3 * sec[0] {
            0
        } else {
            3
        }
    };
    let rotate = |x: &[f32], t: usize| -> Vec<f64> {
        let mut out: Vec<f64> = x.iter().map(|&a| a as f64).collect();
        for i in 0..n_rot / 2 {
            let theta = pos[t][component(i)] as f64 * base.powf(-2.0 * i as f64 / n_rot as f64);
            let (x0, x1) = (x[i] as f64, x[i + n_rot / 2] as f64);
            out[i] = x0 * theta.cos() - x1 * theta.sin();
            out[i + n_rot / 2] = x0 * theta.sin() + x1 * theta.cos();
        }
        out
    };
    let want_q: Vec<f64> = (0..n_tok * n_head).flat_map(|r| rotate(&q[r * hd..(r + 1) * hd], r / n_head)).collect();
    check("qk_rope_store_mrope queries", &read(&qb, want_q.len()), &want_q, 1e-2, 2e-3);
    // Keys: f16 pairs at head h, slot pos0 + t.
    let raw = read(&kc, n_kv * ctx * hd / 2);
    let mut got_k = Vec::new();
    let mut want_k = Vec::new();
    for t in 0..n_tok {
        for h in 0..n_kv {
            want_k.extend(rotate(&kk[(t * n_kv + h) * hd..(t * n_kv + h + 1) * hd], t));
            let row = &raw[(h * ctx + pos0 + t) * hd / 2..][..hd / 2];
            for w in row {
                let b = w.to_bits();
                got_k.push(half_to_f32(b as u16));
                got_k.push(half_to_f32((b >> 16) as u16));
            }
        }
    }
    // Rounded to the nearest f16: at most 2^-11 off (cut off, 2^-10), plus the rotation's error.
    check("qk_rope_store_mrope keys (f16)", &got_k, &want_k, 1e-1, 7e-4);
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
fn hyper_connections() {
    let dev = device();
    let k = Qwen4Kernels::new(&dev).unwrap();
    let mut rng = Rng(0x5eed_0002);
    let (n_tok, hc, n, lr) = (5usize, 4usize, 300usize, 40usize);
    let eps = 1e-6f32;

    // hc_norm: every stream normed with its own weight row, from an offset.
    let off = 2 * hc * n;
    let x = rng.vec(off + n_tok * hc * n, 3.0);
    let w = rng.vec(hc * n, 1.5);
    let (xb, wb, yb) = (buf(&dev, &x), buf(&dev, &w), buf(&dev, &vec![0f32; n_tok * hc * n]));
    let p = HcNormParams { n: n as u32, rows: (n_tok * hc) as u32, x_off: off as u32, period: hc as u32, eps };
    run(&dev, &k.hc_norm, &[&xb, &wb, &yb], p.bytes(), [(n_tok * hc) as u32, 1, 1]);
    let mut want = vec![0f64; n_tok * hc * n];
    for r in 0..n_tok * hc {
        let row = &x[off + r * n..off + (r + 1) * n];
        let s = 1.0 / (row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / n as f64 + eps as f64).sqrt();
        for c in 0..n {
            want[r * n + c] = row[c] as f64 * s * w[(r % hc) * n + c] as f64;
        }
    }
    check("hc_norm", &read(&yb, want.len()), &want, 1e-2, 1e-4);

    // hc_split: the low-rank part of the down projection, over 1/hc, SiLU.
    let ds = lr + hc;
    let d = rng.vec(n_tok * ds, 8.0);
    let (db, lob) = (buf(&dev, &d), buf(&dev, &vec![0f32; n_tok * lr]));
    let inv = 1.0 / hc as f32;
    let p = HcSplitParams { n_tok: n_tok as u32, lr: lr as u32, d_stride: ds as u32, inv };
    run(&dev, &k.hc_split, &[&db, &lob], p.bytes(), groups_1d((n_tok * lr) as u64, 256));
    let want: Vec<f64> = (0..n_tok * lr).map(|i| silu(d[(i / lr) * ds + i % lr] as f64 * inv as f64)).collect();
    check("hc_split", &read(&lob, want.len()), &want, 1e-2, 1e-5);

    // hc_pre: the streams' gated mean.
    let xn = rng.vec(n_tok * hc * n, 3.0);
    let g = rng.vec(n_tok * hc * n, 5.0);
    let (xnb, gb, ob) = (buf(&dev, &xn), buf(&dev, &g), buf(&dev, &vec![0f32; n_tok * n]));
    let p = HcPreParams { n_tok: n_tok as u32, n: n as u32, hc: hc as u32, inv };
    run(&dev, &k.hc_pre, &[&xnb, &gb, &ob], p.bytes(), groups_1d((n_tok * n) as u64, 256));
    let want: Vec<f64> = (0..n_tok * n)
        .map(|i| {
            let (t, c) = (i / n, i % n);
            (0..hc).map(|s| xn[(t * hc + s) * n + c] as f64 * sigmoid(g[(t * hc + s) * n + c] as f64)).sum::<f64>() / hc as f64
        })
        .collect();
    check("hc_pre", &read(&ob, want.len()), &want, 1e-2, 1e-5);

    // hc_post, with and without the shared expert.
    for shared in [false, true] {
        let x = rng.vec(n_tok * hc * n, 2.0);
        let b = rng.vec(n_tok * n, 2.0);
        let sh = rng.vec(n_tok * n, 2.0);
        let sg = rng.vec(n_tok, 3.0);
        let (xb, bb, shb, sgb) = (buf(&dev, &x), buf(&dev, &b), buf(&dev, &sh), buf(&dev, &sg));
        let p = HcPostParams { n_tok: n_tok as u32, n: n as u32, hc: hc as u32, d_stride: ds as u32, d_off: lr as u32, inv, has_shared: shared as u32 };
        run(&dev, &k.hc_post, &[&xb, &bb, &db, &shb, &sgb], p.bytes(), groups_1d((n_tok * n) as u64, 256));
        let mut want: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        for t in 0..n_tok {
            for c in 0..n {
                let mut o = b[t * n + c] as f64;
                if shared {
                    o += sh[t * n + c] as f64 * sigmoid(sg[t] as f64);
                }
                for s in 0..hc {
                    want[(t * hc + s) * n + c] += o * 2.0 * sigmoid(d[t * ds + lr + s] as f64 * inv as f64);
                }
            }
        }
        check(&format!("hc_post (shared expert {shared})"), &read(&xb, want.len()), &want, 1e-2, 1e-4);
    }

    // attn_gate: queries out of [query | gate] head rows, then the gating.
    let (n_head, hd) = (3usize, 32usize);
    let qg = rng.vec(n_tok * n_head * 2 * hd, 4.0);
    let (qgb, ab) = (buf(&dev, &qg), buf(&dev, &vec![0f32; n_tok * n_head * hd]));
    let p = AttnGateParams { n_tok: n_tok as u32, n_head: n_head as u32, hd: hd as u32, mode: 0 };
    run(&dev, &k.attn_gate, &[&ab, &qgb], p.bytes(), groups_1d((n_tok * n_head * hd) as u64, 256));
    let q: Vec<f64> = (0..n_tok * n_head * hd).map(|i| qg[(i / hd) * 2 * hd + i % hd] as f64).collect();
    check("attn_gate queries", &read(&ab, q.len()), &q, 1e-2, 1e-7);
    let p = AttnGateParams { mode: 1, ..p };
    run(&dev, &k.attn_gate, &[&ab, &qgb], p.bytes(), groups_1d((n_tok * n_head * hd) as u64, 256));
    let want: Vec<f64> = (0..q.len()).map(|i| q[i] * sigmoid(qg[(i / hd) * 2 * hd + hd + i % hd] as f64)).collect();
    check("attn_gate gating", &read(&ab, want.len()), &want, 1e-2, 1e-5);
}

#[test]
fn engram() {
    let dev = device();
    let k = Qwen4Kernels::new(&dev).unwrap();
    let mut rng = Rng(0x5eed_0003);
    let (hc, n) = (4usize, 300usize);
    let eps = 1e-6f32;

    // ple_gate: per stream, sigmoid(signed sqrt of the normed key · normed stream / sqrt(n)) on the value.
    let n_tok = 6;
    let key = rng.vec(n_tok * hc * n, 2.0);
    let res = rng.vec(n_tok * hc * n, 2.0);
    let val = rng.vec(n_tok * n, 2.0);
    let wk = rng.vec(hc * n, 1.5);
    let wq = rng.vec(hc * n, 1.5);
    let bufs = [buf(&dev, &key), buf(&dev, &res), buf(&dev, &val), buf(&dev, &wk), buf(&dev, &wq), buf(&dev, &vec![0f32; n_tok * hc * n])];
    let p = PleGateParams { n_tok: n_tok as u32, n: n as u32, hc: hc as u32, eps };
    run(&dev, &k.ple_gate, &bufs.iter().collect::<Vec<_>>(), p.bytes(), [hc as u32, n_tok as u32, 1]);
    let mut want = vec![0f64; n_tok * hc * n];
    for t in 0..n_tok {
        for s in 0..hc {
            let row = (t * hc + s) * n;
            let rms = |v: &[f32]| 1.0 / (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / n as f64 + eps as f64).sqrt();
            let (sk, sr) = (rms(&key[row..row + n]), rms(&res[row..row + n]));
            let dot: f64 = (0..n).map(|c| key[row + c] as f64 * sk * wk[s * n + c] as f64 * res[row + c] as f64 * sr * wq[s * n + c] as f64).sum::<f64>() / (n as f64).sqrt();
            let gate = sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt());
            for c in 0..n {
                want[row + c] = val[t * n + c] as f64 * gate;
            }
        }
    }
    check("ple_gate", &read(&bufs[5], want.len()), &want, 1e-2, 1e-4);

    // ple_conv: a dilated causal convolution with SiLU plus the gated values,
    // added to the streams, over two calls so the history carries over.
    let (ch, k_len, dil) = (hc * n, 4usize, 3usize);
    let hist = (k_len - 1) * dil;
    let w = rng.vec(ch * k_len, 0.8);
    let (wb, sb) = (buf(&dev, &w), buf(&dev, &vec![0f32; ch * hist]));
    let mut seen: Vec<Vec<f32>> = vec![Vec::new(); ch];
    for (call, n_tok) in [11usize, 5].into_iter().enumerate() {
        let nrm = rng.vec(n_tok * ch, 2.0);
        let g = rng.vec(n_tok * ch, 2.0);
        let x = rng.vec(n_tok * ch, 2.0);
        let (nb, gb, xb) = (buf(&dev, &nrm), buf(&dev, &g), buf(&dev, &x));
        let p = PleConvParams { n_tok: n_tok as u32, ch: ch as u32, k_len: k_len as u32, dil: dil as u32 };
        run(&dev, &k.ple_conv, &[&nb, &wb, &sb, &gb, &xb], p.bytes(), groups_1d(ch as u64, 256));
        let mut want = vec![0f64; n_tok * ch];
        for c in 0..ch {
            for t in 0..n_tok {
                seen[c].push(nrm[t * ch + c]);
                let now = seen[c].len() - 1;
                let acc: f64 = (0..k_len)
                    .map(|kk| {
                        let back = (k_len - 1 - kk) * dil;
                        if now >= back { w[c * k_len + kk] as f64 * seen[c][now - back] as f64 } else { 0.0 }
                    })
                    .sum();
                want[t * ch + c] = x[t * ch + c] as f64 + g[t * ch + c] as f64 + silu(acc);
            }
        }
        check(&format!("ple_conv (call {call})"), &read(&xb, want.len()), &want, 1e-2, 1e-4);
    }
}

#[test]
fn qsa_block_selection() {
    let dev = device();
    let k = Qwen4Kernels::new(&dev).unwrap();
    let mut rng = Rng(0x5eed_0004);
    let (dim, block, n_rot, n_head) = (128usize, 4usize, 64usize, 4usize);
    let eps = 1e-6f32;
    let inv: Vec<f32> = (0..n_rot / 2).map(|i| 1e7f64.powf(-2.0 * i as f64 / n_rot as f64) as f32).collect();
    let kw: Vec<f32> = (0..dim).map(|_| 1.0 + rng.f() * 0.5).collect();
    let (invb, kwb) = (buf(&dev, &inv), buf(&dev, &kw));

    // qsa_pool over three calls of uneven lengths, so blocks straddle calls
    // and the raw-key ring carries the earlier members.
    let n_ctx = 64;
    let n_blocks_max = n_ctx / block + 1;
    let pool = buf(&dev, &vec![0f32; n_blocks_max * dim]);
    let ring = buf(&dev, &vec![0f32; block * dim]);
    let mut keys: Vec<f32> = Vec::new();
    let mut pos0 = 0usize;
    for n_tok in [6usize, 1, 9] {
        let kr = rng.vec(n_tok * dim, 2.0);
        keys.extend_from_slice(&kr);
        let krb = buf(&dev, &kr);
        let (b0, b1) = (pos0 / block, (pos0 + n_tok) / block);
        let mut p = QsaPoolParams { b0: b0 as u32, n_tok: n_tok as u32, pos0: pos0 as u32, dim: dim as u32, n_rot: n_rot as u32, block: block as u32, eps, mode: 0 };
        let bufs = [&krb, &ring, &kwb, &invb, &pool];
        if b1 > b0 {
            run(&dev, &k.qsa_pool, &bufs, p.bytes(), [(b1 - b0) as u32, 1, 1]);
        }
        p.mode = 1;
        run(&dev, &k.qsa_pool, &bufs, p.bytes(), [1, 1, 1]);
        pos0 += n_tok;
    }
    let n_blocks = pos0 / block;
    let mut want = vec![0f64; n_blocks * dim];
    for b in 0..n_blocks {
        let mean: Vec<f64> = (0..dim).map(|i| (0..block).map(|m| keys[(b * block + m) * dim + i] as f64).sum::<f64>() / block as f64).collect();
        let s = 1.0 / (mean.iter().map(|v| v * v).sum::<f64>() / dim as f64 + eps as f64).sqrt();
        let normed: Vec<f64> = (0..dim).map(|i| mean[i] * s * kw[i] as f64).collect();
        let out = &mut want[b * dim..(b + 1) * dim];
        out.copy_from_slice(&normed);
        for i in 0..n_rot / 2 {
            let theta = (b * block) as f64 * inv[i] as f64;
            let (sn, cs) = theta.sin_cos();
            out[i] = normed[i] * cs - normed[i + n_rot / 2] * sn;
            out[i + n_rot / 2] = normed[i] * sn + normed[i + n_rot / 2] * cs;
        }
    }
    check("qsa_pool (3 calls)", &read(&pool, want.len()), &want, 1e-2, 1e-4);

    // qsa_score / qsa_select / qsa_mask: 8 queries late enough that most see
    // more blocks than they may pick.
    let (n_tok, pos0, top) = (8usize, 93usize, 10usize);
    let kv_len = pos0 + n_tok;
    let n_blocks = kv_len / block;
    let poolv = rng.vec(n_blocks * dim, 1.0);
    let q = rng.vec(n_tok * n_head * dim, 1.0);
    let scale = 1.0 / (dim as f32).sqrt();
    let (pb, qb, scb, thb) = (buf(&dev, &poolv), buf(&dev, &q), buf(&dev, &vec![0f32; n_tok * n_blocks]), buf(&dev, &vec![0f32; n_tok]));
    let p = QsaScoreParams { n_tok: n_tok as u32, pos0: pos0 as u32, n_head: n_head as u32, dim: dim as u32, n_blocks: n_blocks as u32, block: block as u32, scale };
    run(&dev, &k.qsa_score, &[&qb, &pb, &scb], p.bytes(), [n_blocks.div_ceil(64) as u32, n_tok as u32, 1]);
    let mut want = vec![-1f64; n_tok * n_blocks];
    for t in 0..n_tok {
        let vis = (pos0 + t + 1) / block;
        for b in 0..vis {
            want[t * n_blocks + b] = (0..n_head)
                .map(|h| (0..dim).map(|i| q[(t * n_head + h) * dim + i] as f64 * poolv[b * dim + i] as f64).sum::<f64>().max(0.0))
                .sum::<f64>()
                * scale as f64;
        }
    }
    check("qsa_score", &read(&scb, want.len()), &want, 1e-2, 1e-4);

    let sc = read(&scb, n_tok * n_blocks);
    let p = QsaSelectParams { n_tok: n_tok as u32, pos0: pos0 as u32, n_blocks: n_blocks as u32, block: block as u32, top: top as u32 };
    run(&dev, &k.qsa_select, &[&scb, &thb], p.bytes(), [n_tok as u32, 1, 1]);
    let th = read(&thb, n_tok);
    for t in 0..n_tok {
        let vis = (pos0 + t + 1) / block;
        let mut row: Vec<f32> = sc[t * n_blocks..t * n_blocks + vis].to_vec();
        row.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let want = if vis <= top { -1.0 } else { row[top - 1] };
        assert_eq!(th[t], want, "qsa_select: token {t} threshold");
    }
    eprintln!("  {:<34} ok", "qsa_select");

    let n_hq = 3;
    let s = rng.vec(n_tok * n_hq * kv_len, 5.0);
    let sb = buf(&dev, &s);
    let p = QsaMaskParams { n_tok: n_tok as u32, n_head: n_hq as u32, pos0: pos0 as u32, kv_len: kv_len as u32, n_blocks: n_blocks as u32, block: block as u32 };
    run(&dev, &k.qsa_mask, &[&sb, &scb, &thb], p.bytes(), [kv_len.div_ceil(256) as u32, n_tok as u32, 1]);
    let got = read(&sb, s.len());
    for t in 0..n_tok {
        let pt = pos0 + t;
        let vis = (pt + 1) / block;
        let mut kept = 0;
        for pidx in 0..=pt {
            let dropped = th[t] >= 0.0 && pidx < vis * block && sc[t * n_blocks + pidx / block] < th[t];
            for h in 0..n_hq {
                let i = (t * n_hq + h) * kv_len + pidx;
                if dropped {
                    assert!(got[i] < -1e38, "qsa_mask: token {t} position {pidx} should be dropped");
                } else {
                    assert_eq!(got[i], s[i], "qsa_mask: token {t} position {pidx} should be kept");
                }
            }
            kept += !dropped as usize;
        }
        // The picked blocks plus the incomplete tail block.
        let want = if th[t] < 0.0 { pt + 1 } else { top * block + (pt + 1 - vis * block) };
        assert_eq!(kept, want, "qsa_mask: token {t} keeps {kept} positions");
    }
    eprintln!("  {:<34} ok", "qsa_mask");
}
