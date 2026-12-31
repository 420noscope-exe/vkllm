//! Checks every GPU kernel against a CPU reference on random data.
//! Needs a Vulkan device: `VKLLM_TEST_DEVICE=<index>` picks one (default:
//! the first usable GPU, else any usable device).

use std::sync::Arc;

use engine::kernels::*;
use engine::repack;
use gguf::GgmlType;
use gpu::{Buffer, Device, Instance, MemoryKind};
use half::f16;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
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

fn host_buf(dev: &Device, bytes: &[u8]) -> Buffer {
    let mut b = dev.create_buffer(bytes.len().max(16) as u64, MemoryKind::Host).unwrap();
    b.write(0, bytes).unwrap();
    b
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(b: &Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    b.read_f32(0, &mut out).unwrap();
    out
}

/// Random weights in `ty`'s file format with sane scale fields.
fn random_weights(rng: &mut Rng, ty: GgmlType, n_elems: usize) -> Vec<u8> {
    let h = |v: f32| f16::from_f32(v).to_bits().to_le_bytes();
    match ty {
        GgmlType::F32 => f32_bytes(&(0..n_elems).map(|_| rng.f()).collect::<Vec<_>>()),
        GgmlType::F16 => (0..n_elems).flat_map(|_| h(rng.f())).collect(),
        GgmlType::BF16 => (0..n_elems).flat_map(|_| ((rng.f().to_bits() >> 16) as u16).to_le_bytes()).collect(),
        _ => {
            let bb = ty.block_bytes();
            let nb = n_elems / ty.block_size();
            let mut out = rng.bytes(nb * bb);
            for blk in out.chunks_exact_mut(bb) {
                let mut put = |at: usize, v: f32| blk[at..at + 2].copy_from_slice(&h(v));
                match ty {
                    GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => put(0, rng.f() * 0.1),
                    GgmlType::IQ4_NL | GgmlType::IQ2_XXS => put(0, rng.f() * 0.01),
                    GgmlType::IQ4_XS => put(0, rng.f() * 0.001),
                    GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q8_A => {
                        put(0, rng.f() * 0.1);
                        put(2, rng.f() * 0.1);
                    }
                    GgmlType::Q2_K => {
                        put(80, rng.f() * 0.1);
                        put(82, rng.f() * 0.1);
                    }
                    GgmlType::Q3_K => put(108, rng.f() * 0.1),
                    GgmlType::Q6_K => put(208, rng.f() * 0.01),
                    GgmlType::MXFP4 => blk[0] = 118 + (blk[0] % 12),
                    // E4M3 scales between 0.5 and 2 (codes 0x30..0x3f), and one subnormal.
                    GgmlType::NVFP4 => {
                        for s in 0..4 {
                            blk[s] = 0x30 + (blk[s] % 16);
                        }
                        if blk[4] % 4 == 0 {
                            blk[0] = 5;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            out
        }
    }
}

fn check(name: &str, got: &[f32], want: &[f32], scale: &[f32]) {
    check_tol(name, got, want, scale, 2e-4);
}

fn check_tol(name: &str, got: &[f32], want: &[f32], scale: &[f32], tol: f32) {
    let mut worst = 0f32;
    for i in 0..want.len() {
        let err = (got[i] - want[i]).abs() / (scale[i] + 1e-3);
        worst = worst.max(err);
        assert!(err < tol, "{name}: element {i}: got {} want {} (err {err})", got[i], want[i]);
        assert!(got[i].is_finite(), "{name}: element {i} is not finite");
    }
    eprintln!("  {name:<28} ok (max rel err {worst:.2e})");
}

#[test]
fn matmul_all_formats() {
    let dev = device();
    // Single-token products run once per rows-per-subgroup variant.
    let gemv: Vec<Kernels> = engine::kernels::GEMV_ROWS.iter().map(|&r| Kernels::with_gemv_rows(&dev, r).unwrap()).collect();
    let sg = dev.info().subgroup_size;
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let dummy = host_buf(&dev, &[0u8; 16]);
    for &ty in GPU_TYPES {
        let k: usize = match ty.block_size() {
            256 => 512,
            64 => 192,
            _ => 96,
        };
        let m = 70usize;
        let raw = random_weights(&mut rng, ty, m * k);
        let mut wf = vec![0f32; m * k];
        gguf::dequant::dequantize(ty, &raw, &mut wf).unwrap();
        let nb = m * k / ty.block_size();
        let mut packed = vec![0u8; repack::gpu_bytes(ty, nb)];
        repack::repack(ty, &raw, &mut packed);
        let w = host_buf(&dev, &packed);
        let d_off = repack::scale_offset_words(ty, nb);
        let bias: Vec<f32> = (0..m).map(|_| rng.f()).collect();
        let bias_buf = host_buf(&dev, &f32_bytes(&bias));

        for &n in &[1usize, 3, 37, 67, 130] {
            let x: Vec<f32> = (0..n * k).map(|_| rng.f()).collect();
            let y0: Vec<f32> = (0..n * m).map(|_| rng.f()).collect();
            let xb = host_buf(&dev, &f32_bytes(&x));
            for (kernels, flags) in gemv[..if n == 1 { gemv.len() } else { 1 }]
                .iter()
                .flat_map(|kn| [(kn, 0), (kn, MAT_BIAS | MAT_ACCUMULATE)])
            {
                let yb = host_buf(&dev, &f32_bytes(&y0));
                let mut rec = dev.recorder().unwrap();
                rec.begin().unwrap();
                let p = MatParams {
                    m: m as u32,
                    k: k as u32,
                    n: n as u32,
                    d_off,
                    y_off: 0,
                    y_stride: m as u32,
                    flags,
                    b_off: 0,
                };
                let b = if flags & MAT_BIAS != 0 { bias_buf.whole() } else { dummy.whole() };
                kernels.matmul(&mut rec, ty, w.whole(), p, xb.whole(), yb.whole(), b, sg).unwrap();
                rec.submit_and_wait().unwrap();
                let got = read_f32(&yb, n * m);
                let mut want = vec![0f32; n * m];
                let mut mag = vec![0f32; n * m];
                for t in 0..n {
                    for r in 0..m {
                        let mut s = 0f64;
                        let mut a = 0f64;
                        for c in 0..k {
                            let v = wf[r * k + c] as f64 * x[t * k + c] as f64;
                            s += v;
                            a += v.abs();
                        }
                        if flags != 0 {
                            s += bias[r] as f64 + y0[t * m + r] as f64;
                            a += (bias[r].abs() + y0[t * m + r].abs()) as f64;
                        }
                        want[t * m + r] = s as f32;
                        mag[t * m + r] = a as f32;
                    }
                }
                check(&format!("{} n={n} flags={flags} rows={}", ty.name(), kernels.gemv_rows(ty)), &got, &want, &mag);
            }
        }
    }
}

#[test]
fn norm_rope_glu() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    let mut rng = Rng(12345);
    let (rows, n) = (5usize, 300usize);
    let x: Vec<f32> = (0..rows * n).map(|_| rng.f() * 3.0).collect();
    let w: Vec<f32> = (0..n).map(|_| rng.f()).collect();
    let xb = host_buf(&dev, &f32_bytes(&x));
    let wb = host_buf(&dev, &f32_bytes(&w));
    let yb = host_buf(&dev, &vec![0u8; rows * n * 4]);
    let mut rec = dev.recorder().unwrap();
    rec.begin().unwrap();
    let p = RmsParams { n: n as u32, rows: rows as u32, x_off: 0, eps: 1e-6, add: 0 };
    rec.dispatch(&kernels.rms_norm, &[xb.whole(), wb.whole(), yb.whole()], p.bytes(), [rows as u32, 1, 1]).unwrap();
    rec.submit_and_wait().unwrap();
    let got = read_f32(&yb, rows * n);
    let mut want = vec![0f32; rows * n];
    for r in 0..rows {
        let ss: f32 = x[r * n..(r + 1) * n].iter().map(|v| v * v).sum::<f32>() / n as f32;
        let s = 1.0 / (ss + 1e-6).sqrt();
        for c in 0..n {
            want[r * n + c] = x[r * n + c] * s * w[c];
        }
    }
    check("rms_norm", &got, &want, &vec![1.0; rows * n]);

    // RoPE, both modes.
    let (n_tok, n_heads, hd) = (3usize, 4usize, 64usize);
    for mode in [0u32, 1] {
        let q: Vec<f32> = (0..n_tok * n_heads * hd).map(|_| rng.f()).collect();
        let qb = host_buf(&dev, &f32_bytes(&q));
        let mut rec = dev.recorder().unwrap();
        rec.begin().unwrap();
        let p = RopeParams { n_tok: n_tok as u32, n_heads: n_heads as u32, head_dim: hd as u32, n_rot: hd as u32, pos0: 1000, mode, mscale: 1.0 };
        let table: Vec<f32> = (0..hd / 2).map(|i| 10000f64.powf(-2.0 * i as f64 / hd as f64) as f32).collect();
        let tb = host_buf(&dev, &f32_bytes(&table));
        let threads = (n_tok * n_heads * hd / 2) as u64;
        rec.dispatch(&kernels.rope, &[qb.whole(), tb.whole()], p.bytes(), groups_1d(threads, 256)).unwrap();
        rec.submit_and_wait().unwrap();
        let got = read_f32(&qb, q.len());
        let mut want = q.clone();
        for t in 0..n_tok {
            for h in 0..n_heads {
                let base = (t * n_heads + h) * hd;
                for i in 0..hd / 2 {
                    let theta = (1000 + t) as f64 * 10000f64.powf(-2.0 * i as f64 / hd as f64);
                    let (s, c) = theta.sin_cos();
                    let (i0, i1) = if mode == 0 { (base + 2 * i, base + 2 * i + 1) } else { (base + i, base + i + hd / 2) };
                    let (x0, x1) = (q[i0] as f64, q[i1] as f64);
                    want[i0] = (x0 * c - x1 * s) as f32;
                    want[i1] = (x0 * s + x1 * c) as f32;
                }
            }
        }
        // f32 angle math at position ~1000 loses a few bits; allow for it.
        let mut worst = 0f32;
        for i in 0..q.len() {
            worst = worst.max((got[i] - want[i]).abs());
        }
        assert!(worst < 2e-3, "rope mode {mode}: max abs err {worst}");
        eprintln!("  rope mode {mode} ok (max abs err {worst:.2e})");
    }

    // SwiGLU.
    let g: Vec<f32> = (0..1000).map(|_| rng.f() * 4.0).collect();
    let u: Vec<f32> = (0..1000).map(|_| rng.f()).collect();
    let gb = host_buf(&dev, &f32_bytes(&g));
    let ub = host_buf(&dev, &f32_bytes(&u));
    let mut rec = dev.recorder().unwrap();
    rec.begin().unwrap();
    rec.dispatch(&kernels.glu, &[gb.whole(), ub.whole()], GluParams { n: 1000, mode: 0, alpha: 0.0, limit: 0.0 }.bytes(), groups_1d(1000, 256)).unwrap();
    rec.submit_and_wait().unwrap();
    let got = read_f32(&gb, 1000);
    let want: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
    check("glu silu", &got, &want, &vec![1.0; 1000]);

    // gpt-oss clamped SwiGLU, with values beyond the clamp.
    let g: Vec<f32> = (0..1000).map(|_| rng.f() * 12.0).collect();
    let u: Vec<f32> = (0..1000).map(|_| rng.f() * 12.0).collect();
    let gb = host_buf(&dev, &f32_bytes(&g));
    let ub = host_buf(&dev, &f32_bytes(&u));
    let mut rec = dev.recorder().unwrap();
    rec.begin().unwrap();
    rec.dispatch(&kernels.glu, &[gb.whole(), ub.whole()], GluParams { n: 1000, mode: 2, alpha: 1.702, limit: 7.0 }.bytes(), groups_1d(1000, 256)).unwrap();
    rec.submit_and_wait().unwrap();
    let got = read_f32(&gb, 1000);
    let want: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&g, &u)| {
            let x = g.min(7.0);
            x / (1.0 + (-1.702 * x).exp()) * (u.clamp(-7.0, 7.0) + 1.0)
        })
        .collect();
    check("glu swiglu_oai", &got, &want, &vec![10.0; 1000]);
}

/// What the CPU writes to memory the GPU reads is there when the GPU looks,
/// also in memory the driver has only just got from the operating system:
/// uncached memory then still held zeros in 1 copy of 1,000 (see `pick_type`
/// in gpu/src/memory.rs). A driver that keeps freed memory for the next
/// program, as Linux's does for AMD cards, mostly hides that from this test.
#[test]
fn new_data_reaches_the_gpu() {
    const SIZE: usize = 128 << 10;
    let dev = device();
    let mut rng = Rng(0xfeed);
    let mut rec = dev.recorder().unwrap();
    let out = dev.create_buffer(SIZE as u64, MemoryKind::Readback).unwrap();
    let mut got = vec![0u8; SIZE];
    // Kept until the end: a driver may give freed memory out again, and only new memory went wrong.
    let mut kept = Vec::new();
    for copy in 0..3000 {
        let data: Vec<u8> = (0..SIZE / 8).flat_map(|_| rng.next().to_le_bytes()).collect();
        let src = host_buf(&dev, &data);
        rec.begin().unwrap();
        rec.copy(src.whole(), out.whole()).unwrap();
        rec.submit_and_wait().unwrap();
        out.read(0, &mut got).unwrap();
        let wrong: Vec<usize> = (0..SIZE / 64).filter(|l| got[l * 64..][..64] != data[l * 64..][..64]).collect();
        assert!(wrong.is_empty(), "copy {copy}: the GPU read {} of {} cache lines wrong, the first at byte {}: {:?} for {:?}", wrong.len(), SIZE / 64, wrong[0] * 64, &got[wrong[0] * 64..][..8], &data[wrong[0] * 64..][..8]);
        kept.push(src);
    }
}

/// The caches' f16 values are the nearest ones to the f32 values stored
/// (ties to even), bit for bit, whichever way the driver's `pack2x16float`
/// rounds: Mesa's cuts bits off on AMD cards, and keys and values a little
/// too small moved Inkling 2 Mini's logits hundreds of times more than f32
/// rounding does.
#[test]
fn kv_store_rounds_to_nearest() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    let mut rng = Rng(0xf16);
    let mut v = vec![0.0f32, -0.0, 65504.0, 65519.996, -65519.996, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(0x7fff_ffff), 1.0e-8];
    // f16's subnormal range, steps of 2^-24 (a driver may flush these to 0).
    v.extend((0..500).map(|_| rng.f() * 2f32.powi(-14)));
    v.extend((0..50).map(|i| (i as f32 + 0.5) * 2f32.powi(-24)));
    // Every normal exponent: random values, exact ties, and the floats next to them.
    for e in -14..=15 {
        v.extend((0..200).map(|_| (1.0 + rng.f().abs()) * 2f32.powi(e) * rng.f().signum()).filter(|x| x.abs() < 65520.0));
        for _ in 0..50 {
            let tie = (1.0 + ((rng.next() % 1023) as f32 + 0.5) / 1024.0) * 2f32.powi(e) * rng.f().signum();
            v.extend([tie, f32::from_bits(tie.to_bits() - 1), f32::from_bits(tie.to_bits() + 1)]);
        }
    }
    v.resize(v.len().next_multiple_of(64), 1.0);
    let hd = v.len();
    // The values as the only token's key, and backwards as its value.
    let back: Vec<f32> = v.iter().rev().copied().collect();
    let (kb, vb) = (host_buf(&dev, &f32_bytes(&v)), host_buf(&dev, &f32_bytes(&back)));
    let (kc, vc) = (host_buf(&dev, &vec![0u8; hd * 2]), host_buf(&dev, &vec![0u8; hd * 2]));
    let p = KvParams { n_tok: 1, n_kv: 1, head_dim: hd as u32, pos0: 0, ctx: 1 };
    let mut rec = dev.recorder().unwrap();
    rec.begin().unwrap();
    rec.dispatch(&kernels.kv_store, &[kb.whole(), vb.whole(), kc.whole(), vc.whole()], p.bytes(), groups_1d(hd as u64 / 2, 256)).unwrap();
    rec.submit_and_wait().unwrap();
    for (name, cache, src) in [("keys", &kc, &v), ("values", &vc, &back)] {
        let mut got = vec![0u8; hd * 2];
        cache.read(0, &mut got).unwrap();
        for (i, (g, &x)) in got.chunks_exact(2).zip(src).enumerate() {
            let (g, w) = (f16::from_le_bytes([g[0], g[1]]), f16::from_f32(x));
            let flushed = !w.is_normal() && w.is_finite() && g.to_f32() == 0.0;
            assert!(g.to_bits() == w.to_bits() || flushed || (g.is_nan() && w.is_nan()), "{name}: element {i}: {x:e} stored as {:e}, not {:e}", g.to_f32(), w.to_f32());
        }
    }
    eprintln!("  kv_store: {hd} values stored as the nearest halves");
}

#[test]
fn attention() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    let mut rng = Rng(777);
    // 6 query heads sharing 2 KV heads, 5 new tokens after 9 cached ones.
    let (n_head, n_kv, hd, ctx) = (6usize, 2usize, 64usize, 32usize);
    let (pos0, n_tok) = (9usize, 5usize);
    let kv_len = pos0 + n_tok;
    let n_rep = n_head / n_kv;
    // Full K/V history (f32) for the reference; the cache gets f16.
    let kh: Vec<f32> = (0..kv_len * n_kv * hd).map(|_| rng.f()).collect();
    let vh: Vec<f32> = (0..kv_len * n_kv * hd).map(|_| rng.f()).collect();
    let q: Vec<f32> = (0..n_tok * n_head * hd).map(|_| rng.f()).collect();
    let to_cache = |src: &[f32]| -> Vec<u8> {
        let mut c = vec![0u8; n_kv * ctx * hd * 2];
        for p in 0..kv_len {
            for h in 0..n_kv {
                for d in 0..hd {
                    let v = f16::from_f32(src[(p * n_kv + h) * hd + d]).to_bits().to_le_bytes();
                    let o = ((h * ctx + p) * hd + d) * 2;
                    c[o..o + 2].copy_from_slice(&v);
                }
            }
        }
        c
    };
    // Write the first pos0 positions directly, the new ones through kv_store.
    let mut kc_init = to_cache(&kh);
    let mut vc_init = to_cache(&vh);
    for c in [&mut kc_init, &mut vc_init] {
        for h in 0..n_kv {
            for p in pos0..kv_len {
                let o = (h * ctx + p) * hd * 2;
                c[o..o + hd * 2].fill(0);
            }
        }
    }
    let kc = host_buf(&dev, &kc_init);
    let vc = host_buf(&dev, &vc_init);
    let knew = host_buf(&dev, &f32_bytes(&kh[pos0 * n_kv * hd..]));
    let vnew = host_buf(&dev, &f32_bytes(&vh[pos0 * n_kv * hd..]));
    let qb = host_buf(&dev, &f32_bytes(&q));
    let sb = host_buf(&dev, &vec![0u8; n_tok * n_head * kv_len * 4]);

    let sink_vals: Vec<f32> = (0..n_head).map(|_| rng.f() * 2.0).collect();
    let sink_buf = host_buf(&dev, &f32_bytes(&sink_vals));
    // bidir: every query sees all kv_len keys (one image's tokens in Gemma).
    for (split_len, window, sinks, bidir) in [
        (kv_len as u32, 0u32, false, false),
        (4, 0, false, false),
        (kv_len as u32, 5, true, false),
        (4, 3, true, false),
        (kv_len as u32, 0, false, true),
        (4, 12, false, true),
    ] {
        let splits = (kv_len as u32).div_ceil(split_len);
        let ob = host_buf(&dev, &vec![0u8; splits as usize * n_tok * n_head * hd * 4]);
        let out = host_buf(&dev, &vec![0u8; n_tok * n_head * hd * 4]);
        let mut rec = dev.recorder().unwrap();
        rec.begin().unwrap();
        let kvp = KvParams { n_tok: n_tok as u32, n_kv: n_kv as u32, head_dim: hd as u32, pos0: pos0 as u32, ctx: ctx as u32 };
        rec.dispatch(
            &kernels.kv_store,
            &[knew.whole(), vnew.whole(), kc.whole(), vc.whole()],
            kvp.bytes(),
            groups_1d((n_tok * n_kv * hd / 2) as u64, 256),
        )
        .unwrap();
        let rep_groups = (n_rep as u32).div_ceil(ATTN_REP);
        let mut ap = AttnParams {
            n_tok: n_tok as u32,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            pos0: pos0 as u32,
            kv_len: kv_len as u32,
            ctx: ctx as u32,
            rep_groups,
            extra: (1.0f32 / (hd as f32).sqrt()).to_bits(),
            window,
            bidir: bidir as u32,
        };
        rec.dispatch(
            &kernels.attn_scores,
            &[qb.whole(), kc.whole(), sb.whole()],
            ap.bytes(),
            [(kv_len as u32).div_ceil(64), n_kv as u32 * rep_groups, n_tok as u32],
        )
        .unwrap();
        let sp = SoftmaxParams { n_head: n_head as u32, pos0: pos0 as u32, kv_len: kv_len as u32, window, has_sink: sinks as u32, bidir: bidir as u32 };
        rec.dispatch(&kernels.softmax, &[sb.whole(), sink_buf.whole()], sp.bytes(), [n_head as u32, n_tok as u32, 1]).unwrap();
        ap.extra = split_len;
        let target = if splits == 1 { &out } else { &ob };
        rec.dispatch(
            &kernels.attn_values,
            &[sb.whole(), vc.whole(), target.whole()],
            ap.bytes(),
            [splits, n_kv as u32 * rep_groups, n_tok as u32],
        )
        .unwrap();
        if splits > 1 {
            let n = (n_tok * n_head * hd) as u32;
            rec.dispatch(&kernels.attn_merge, &[ob.whole(), out.whole()], MergeParams { n, splits }.bytes(), groups_1d(n as u64, 256))
                .unwrap();
        }
        rec.submit_and_wait().unwrap();
        let got = read_f32(&out, n_tok * n_head * hd);

        // Reference with the same f16-rounded cache values.
        let r16 = |v: f32| f16::from_f32(v).to_f32();
        let mut want = vec![0f32; n_tok * n_head * hd];
        for t in 0..n_tok {
            for h in 0..n_head {
                let kvh = h / n_rep;
                let qv = &q[(t * n_head + h) * hd..(t * n_head + h + 1) * hd];
                let lo = if window > 0 { (pos0 + t + 1).saturating_sub(window as usize) } else { 0 };
                let limit = if bidir { kv_len } else { pos0 + t + 1 };
                let mut s: Vec<f64> = (lo..limit)
                    .map(|p| {
                        let k = &kh[(p * n_kv + kvh) * hd..(p * n_kv + kvh + 1) * hd];
                        qv.iter().zip(k).map(|(&a, &b)| a as f64 * r16(b) as f64).sum::<f64>() / (hd as f64).sqrt()
                    })
                    .collect();
                let sink = sinks.then(|| sink_vals[h] as f64);
                let m = s.iter().cloned().chain(sink).fold(f64::MIN, f64::max);
                let mut sum: f64 = s.iter_mut().map(|v| {
                    *v = (*v - m).exp();
                    *v
                }).sum();
                if let Some(sk) = sink {
                    sum += (sk - m).exp();
                }
                for d in 0..hd {
                    let o: f64 = (lo..limit).map(|p| s[p - lo] / sum * r16(vh[(p * n_kv + kvh) * hd + d]) as f64).sum();
                    want[(t * n_head + h) * hd + d] = o as f32;
                }
            }
        }
        // f32 exp/dot products on the GPU vs f64 here: allow a little more.
        check_tol(&format!("attention split_len={split_len} window={window} sinks={sinks} bidir={bidir}"), &got, &want, &vec![1.0; want.len()], 1e-3);
    }
}

#[test]
fn mixture_of_experts() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    let sg = dev.info().subgroup_size;
    let mut rng = Rng(4242);
    let (n_tok, n_expert, kx, m, k) = (5usize, 6usize, 2usize, 40usize, 64usize);
    // Router: both gating styles, including a tie.
    for mode in [0u32, 1] {
        let mut logits: Vec<f32> = (0..n_tok * n_expert).map(|_| rng.f() * 3.0).collect();
        logits[3] = logits[1];
        let lb = host_buf(&dev, &f32_bytes(&logits));
        let ids = host_buf(&dev, &vec![0u8; n_tok * kx * 4]);
        let wts = host_buf(&dev, &vec![0u8; n_tok * kx * 4]);
        let mut rec = dev.recorder().unwrap();
        rec.begin().unwrap();
        let rp = RouteParams { n_tok: n_tok as u32, n_expert: n_expert as u32, k: kx as u32, mode, norm: 1 };
        rec.dispatch(&kernels.moe_route, &[lb.whole(), ids.whole(), wts.whole()], rp.bytes(), [1, 1, 1]).unwrap();
        rec.submit_and_wait().unwrap();
        let mut got_ids = vec![0u8; n_tok * kx * 4];
        ids.read(0, &mut got_ids).unwrap();
        let got_ids: Vec<u32> = got_ids.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let got_w = read_f32(&wts, n_tok * kx);
        for t in 0..n_tok {
            let row = &logits[t * n_expert..(t + 1) * n_expert];
            let mut order: Vec<usize> = (0..n_expert).collect();
            order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
            let top = &order[..kx];
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let ws: Vec<f32> = top.iter().map(|&e| (row[e] - mx).exp()).collect();
            let sum: f32 = ws.iter().sum();
            for j in 0..kx {
                assert_eq!(got_ids[t * kx + j] as usize, top[j], "mode {mode} token {t} slot {j}");
                assert!((got_w[t * kx + j] - ws[j] / sum).abs() < 1e-5, "mode {mode} weight");
            }
        }
        eprintln!("  moe_route mode {mode} ok");
    }

    // Expert matmuls (with biases), split over two weight chunks (the second
    // recorded without a barrier), then the weighted sum.
    let gemv: Vec<Kernels> = engine::kernels::GEMV_ROWS.iter().map(|&r| Kernels::with_gemv_rows(&dev, r).unwrap()).collect();
    let types = [GgmlType::MXFP4, GgmlType::NVFP4, GgmlType::IQ4_NL, GgmlType::IQ4_XS, GgmlType::Q4_K, GgmlType::Q5_0, GgmlType::Q8_0, GgmlType::F16];
    for (ty, kernels) in types.into_iter().flat_map(|t| gemv.iter().map(move |kn| (t, kn))) {
        let k = match ty.block_size() {
            256 => 256,
            64 => 64 * k.div_ceil(64),
            _ => k,
        };
        let raw = random_weights(&mut rng, ty, n_expert * m * k);
        let mut wf = vec![0f32; n_expert * m * k];
        gguf::dequant::dequantize(ty, &raw, &mut wf).unwrap();
        let x: Vec<f32> = (0..n_tok * k).map(|_| rng.f()).collect();
        let bias: Vec<f32> = (0..n_expert * m).map(|_| rng.f()).collect();
        let ids: Vec<u32> = (0..n_tok * kx).map(|i| ((i * 7 + 3) % n_expert) as u32).collect();
        let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xb = host_buf(&dev, &f32_bytes(&x));
        let bb = host_buf(&dev, &f32_bytes(&bias));
        let ib = host_buf(&dev, &ids_bytes);
        let yb = host_buf(&dev, &vec![0u8; n_tok * kx * m * 4]);
        let row_bytes = ty.row_bytes(k as u64) as usize;
        let half = n_expert / 2;
        let mut rec = dev.recorder().unwrap();
        rec.begin().unwrap();
        let mut keep = Vec::new();
        for (e0, e1) in [(0, half), (half, n_expert)] {
            let src = &raw[e0 * m * row_bytes..e1 * m * row_bytes];
            let nb = (e1 - e0) * m * k / ty.block_size();
            let mut packed = vec![0u8; engine::repack::gpu_bytes(ty, nb)];
            engine::repack::repack(ty, src, &mut packed);
            let wb = host_buf(&dev, &packed);
            let p = MatIdParams {
                m: m as u32,
                k: k as u32,
                pairs: (n_tok * kx) as u32,
                d_off: engine::repack::scale_offset_words(ty, nb),
                x_div: kx as u32,
                e0: e0 as u32,
                e1: e1 as u32,
                flags: 1,
            };
            kernels.matmul_id(&mut rec, ty, wb.whole(), p, xb.whole(), yb.whole(), bb.whole(), ib.whole(), sg, e0 > 0).unwrap();
            keep.push(wb);
        }
        rec.submit_and_wait().unwrap();
        let got = read_f32(&yb, n_tok * kx * m);
        let mut want = vec![0f32; n_tok * kx * m];
        let mut mag = vec![0f32; n_tok * kx * m];
        for p in 0..n_tok * kx {
            let e = ids[p] as usize;
            let t = p / kx;
            for r in 0..m {
                let w = &wf[(e * m + r) * k..(e * m + r + 1) * k];
                let s: f64 = w.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, b)| *a as f64 * *b as f64).sum();
                want[p * m + r] = s as f32 + bias[e * m + r];
                mag[p * m + r] = w.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, b)| (a * b).abs()).sum::<f32>() + bias[e * m + r].abs();
            }
        }
        check(&format!("mul_mat_vec_id {} rows={}", ty.name(), kernels.gemv_rows(ty)), &got, &want, &mag);
    }

    let (n, kx) = (48usize, 3usize);
    let x0: Vec<f32> = (0..n_tok * n).map(|_| rng.f()).collect();
    let y: Vec<f32> = (0..n_tok * kx * n).map(|_| rng.f()).collect();
    let w: Vec<f32> = (0..n_tok * kx).map(|_| rng.f()).collect();
    let xb = host_buf(&dev, &f32_bytes(&x0));
    let yb = host_buf(&dev, &f32_bytes(&y));
    let wb = host_buf(&dev, &f32_bytes(&w));
    let mut rec = dev.recorder().unwrap();
    rec.begin().unwrap();
    let cp = CombineParams { n_tok: n_tok as u32, n: n as u32, k: kx as u32 };
    rec.dispatch(&kernels.moe_combine, &[xb.whole(), yb.whole(), wb.whole()], cp.bytes(), groups_1d((n_tok * n) as u64, 256)).unwrap();
    rec.submit_and_wait().unwrap();
    let got = read_f32(&xb, n_tok * n);
    let want: Vec<f32> = (0..n_tok * n)
        .map(|i| {
            let (t, c) = (i / n, i % n);
            x0[i] + (0..kx).map(|j| w[t * kx + j] * y[(t * kx + j) * n + c]).sum::<f32>()
        })
        .collect();
    check("moe_combine", &got, &want, &vec![1.0; want.len()]);
}

/// Prompt attention from the f16 cache (flash_prefill) against CPU math, with
/// grouped heads, earlier cached positions, a sliding window and sinks, and
/// ring caches (window + batch slots, position p in slot p % slots) whose
/// early positions have been overwritten.
#[test]
fn flash_prefill_attention() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    let mut rng = Rng(4242);
    // (head width, window, sinks, ring, cross: every query sees keys 0..cross,
    // within its window; pos0 + n_tok is one image's tokens in Gemma)
    let cases = [
        (64usize, 0u32, false, false, 0usize),
        (128, 0, false, false, 0),
        (256, 0, false, false, 0),
        (64, 50, true, false, 0),
        (128, 37, true, false, 0),
        (256, 37, false, false, 0),
        (128, 37, false, true, 0),
        (256, 29, false, true, 0),
        (128, 0, false, false, 211),
        (64, 0, false, false, 37),
        (128, 0, false, false, 160),
        (64, 100, false, false, 160),
        (256, 37, false, false, 160),
    ];
    for (hd, window, sinks, ring, cross) in cases {
        let (n_head, n_kv) = (6usize, 2usize);
        let (pos0, n_tok) = (70usize, 90usize);
        let kv_len = if cross > 0 { cross } else { pos0 + n_tok };
        let ctx = if ring { window as usize + n_tok } else { 256 };
        let kh: Vec<f32> = (0..kv_len * n_kv * hd).map(|_| rng.f()).collect();
        let vh: Vec<f32> = (0..kv_len * n_kv * hd).map(|_| rng.f()).collect();
        let q: Vec<f32> = (0..n_tok * n_head * hd).map(|_| rng.f()).collect();
        let sink: Vec<f32> = (0..n_head).map(|_| rng.f() * 2.0).collect();
        // The cache holds f16; the reference uses the same rounded values.
        let round = |v: f32| f16::from_f32(v).to_f32();
        let to_cache = |src: &[f32]| -> Vec<u8> {
            let mut c = vec![0u8; n_kv * ctx * hd * 2];
            // In position order, so a ring's later positions overwrite earlier ones.
            for p in 0..kv_len {
                for h in 0..n_kv {
                    for d in 0..hd {
                        let o = ((h * ctx + p % ctx) * hd + d) * 2;
                        c[o..o + 2].copy_from_slice(&f16::from_f32(src[(p * n_kv + h) * hd + d]).to_bits().to_le_bytes());
                    }
                }
            }
            c
        };
        let (kc, vc) = (host_buf(&dev, &to_cache(&kh)), host_buf(&dev, &to_cache(&vh)));
        let qb = host_buf(&dev, &f32_bytes(&q));
        let ob = host_buf(&dev, &vec![0u8; n_tok * n_head * hd * 4]);
        let sb = host_buf(&dev, &f32_bytes(&sink));
        let scale = 1.0 / (hd as f32).sqrt();
        let p = FlashPrefillParams {
            n_tok: n_tok as u32,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            pos0: pos0 as u32,
            ctx: ctx as u32,
            window,
            has_sink: sinks as u32,
            scale,
            ring: ring as u32,
            kv_len: cross as u32,
        };
        let mut rec = dev.recorder().unwrap();
        rec.begin().unwrap();
        let kern = kernels.flash_prefill_for(hd).unwrap();
        rec.dispatch(kern, &[qb.whole(), kc.whole(), vc.whole(), ob.whole(), sb.whole()], p.bytes(), [(n_tok as u32).div_ceil(64), n_head as u32, 1]).unwrap();
        rec.submit_and_wait().unwrap();
        let got = read_f32(&ob, n_tok * n_head * hd);
        let mut want = vec![0f32; n_tok * n_head * hd];
        for t in 0..n_tok {
            let pos = pos0 + t;
            let lo = if window > 0 { (pos + 1).saturating_sub(window as usize) } else { 0 };
            let pos = if cross > 0 { cross - 1 } else { pos };
            for h in 0..n_head {
                let kvh = h / (n_head / n_kv);
                let s: Vec<f32> = (lo..=pos)
                    .map(|j| (0..hd).map(|d| q[(t * n_head + h) * hd + d] * round(kh[(j * n_kv + kvh) * hd + d])).sum::<f32>() * scale)
                    .collect();
                let mut m = s.iter().cloned().fold(f32::MIN, f32::max);
                if sinks {
                    m = m.max(sink[h]);
                }
                let mut den: f32 = s.iter().map(|v| (v - m).exp()).sum();
                if sinks {
                    den += (sink[h] - m).exp();
                }
                for d in 0..hd {
                    let num: f32 = s.iter().enumerate().map(|(i, v)| (v - m).exp() * round(vh[((lo + i) * n_kv + kvh) * hd + d])).sum();
                    want[(t * n_head + h) * hd + d] = num / den;
                }
            }
        }
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("flash_prefill hd={hd} window={window} sinks={sinks} ring={ring} cross={cross}: max |diff| {worst:.2e}");
        assert!(worst < 1e-4, "flash_prefill hd={hd} window={window} sinks={sinks} ring={ring} cross={cross}: max |diff| {worst}");
    }
}

/// GPU top-k against a CPU sort (value descending, then token ascending),
/// with ties, NaN (as -inf) and -inf, from tiny to vocabulary-sized inputs.
#[test]
fn top_k_selection() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    let mut rng = Rng(99);
    for (n, k) in [(5usize, 40usize), (1000, 1), (1000, 40), (152_064, 40), (152_064, 256), (201_088, 64), (3000, 300)] {
        // Coarse values so many tie; a few NaNs and -infs.
        let v: Vec<f32> = (0..n)
            .map(|i| match i % 97 {
                3 => f32::NAN,
                5 => f32::NEG_INFINITY,
                _ => (rng.f() * 50.0).round() / 4.0,
            })
            .collect();
        let lb = host_buf(&dev, &f32_bytes(&v));
        let scratch = topk_scratch_bytes(n as u32, k as u32);
        let (a, b) = (host_buf(&dev, &vec![0u8; scratch as usize]), host_buf(&dev, &vec![0u8; scratch as usize]));
        let mut rec = dev.recorder().unwrap();
        rec.begin().unwrap();
        let in_a = kernels.top_k(&mut rec, lb.whole(), n as u32, k as u32, a.whole(), b.whole()).unwrap();
        rec.submit_and_wait().unwrap();
        let kk = k.min(n);
        let mut raw = vec![0u8; kk * 8];
        (if in_a { &a } else { &b }).read(0, &mut raw).unwrap();
        let got: Vec<(f32, u32)> = raw.chunks_exact(8).map(|c| (f32::from_le_bytes(c[..4].try_into().unwrap()), u32::from_le_bytes(c[4..].try_into().unwrap()))).collect();
        let mut want: Vec<(f32, u32)> = v.iter().enumerate().map(|(i, &x)| (if x.is_nan() { f32::NEG_INFINITY } else { x }, i as u32)).collect();
        want.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap().then(x.1.cmp(&y.1)));
        want.truncate(kk);
        assert_eq!(got, want, "top-{k} of {n}");
    }
}

/// Single-token attention (flash_decode + merge) against a CPU softmax:
/// grouped-query repeats above and below ATTN_REP, sliding windows, sinks,
/// one split over several tiles and many splits, 512-wide heads (the `_rep4`
/// kernel) and ring caches (Gemma 4's sliding-window layers).
#[test]
fn flash_decode_attention() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    let (kern8, merge) = kernels.flash_decode.as_ref().unwrap();
    let kern4 = kernels.flash_decode_rep4.as_ref().unwrap();
    let mut rng = Rng(777);
    // (head_dim, heads, kv heads, position, window, sinks, split length, ring slots or 0)
    for (hd, n_head, n_kv, pos, window, sinks, split_len, ring) in [
        (64usize, 14usize, 2usize, 1000usize, 0u32, false, 64usize, 0usize),
        (128, 28, 4, 700, 0, true, 1024, 0),
        (64, 64, 8, 900, 128, true, 64, 0),
        (128, 20, 1, 600, 0, false, 128, 0),
        (256, 8, 2, 300, 0, true, 128, 0),
        (128, 4, 4, 0, 0, false, 64, 0),
        (512, 32, 4, 700, 0, false, 128, 0),
        (512, 12, 1, 300, 0, true, 1024, 0),
        (256, 32, 16, 900, 100, false, 64, 164),
    ] {
        let ctx = if ring > 0 { ring } else { 1024usize };
        let kern = if attn_rep(hd) == ATTN_REP { kern8 } else { kern4 };
        let kv_len = pos + 1;
        let kh: Vec<f32> = (0..kv_len * n_kv * hd).map(|_| rng.f()).collect();
        let vh: Vec<f32> = (0..kv_len * n_kv * hd).map(|_| rng.f()).collect();
        let q: Vec<f32> = (0..n_head * hd).map(|_| rng.f() * 3.0).collect();
        let sink: Vec<f32> = (0..n_head).map(|_| rng.f() * 2.0).collect();
        let round = |v: f32| f16::from_f32(v).to_f32();
        let to_cache = |src: &[f32]| -> Vec<u8> {
            let mut c = vec![0u8; n_kv * ctx * hd * 2];
            // Position p lives in slot p % ctx: with a ring, later positions overwrite earlier ones.
            for p in 0..kv_len {
                for h in 0..n_kv {
                    for d in 0..hd {
                        let o = ((h * ctx + p % ctx) * hd + d) * 2;
                        c[o..o + 2].copy_from_slice(&f16::from_f32(src[(p * n_kv + h) * hd + d]).to_bits().to_le_bytes());
                    }
                }
            }
            c
        };
        let p_start = if window > 0 { kv_len.saturating_sub(window as usize) } else { 0 };
        let splits = (kv_len - p_start).div_ceil(split_len);
        let rep_groups = ((n_head / n_kv) as u32).div_ceil(attn_rep(hd));
        let (kc, vc) = (host_buf(&dev, &to_cache(&kh)), host_buf(&dev, &to_cache(&vh)));
        let qb = host_buf(&dev, &f32_bytes(&q));
        let ob = host_buf(&dev, &vec![0u8; n_head * hd * 4]);
        let part = host_buf(&dev, &vec![0u8; splits * n_head * hd * 4]);
        let ml = host_buf(&dev, &vec![0u8; splits * n_head * 8]);
        let sb = host_buf(&dev, &f32_bytes(&sink));
        let scale = 1.0 / (hd as f32).sqrt();
        let p = FlashDecodeParams {
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            ctx: ctx as u32,
            rep_groups,
            p_start: p_start as u32,
            p_end: kv_len as u32,
            split_len: split_len as u32,
            splits: splits as u32,
            has_sink: sinks as u32,
            scale,
        };
        let mut rec = dev.recorder().unwrap();
        rec.begin().unwrap();
        let out = if splits == 1 { ob.whole() } else { part.whole() };
        rec.dispatch(kern, &[qb.whole(), kc.whole(), vc.whole(), out, ml.whole(), sb.whole()], p.bytes(), [splits as u32, n_kv as u32 * rep_groups, 1]).unwrap();
        if splits > 1 {
            let mp = FlashDecodeMergeParams { n_head: n_head as u32, head_dim: hd as u32, splits: splits as u32, has_sink: sinks as u32 };
            rec.dispatch(merge, &[part.whole(), ml.whole(), sb.whole(), ob.whole()], mp.bytes(), [n_head as u32, 1, 1]).unwrap();
        }
        rec.submit_and_wait().unwrap();
        let got = read_f32(&ob, n_head * hd);
        let mut want = vec![0f32; n_head * hd];
        for h in 0..n_head {
            let kvh = h / (n_head / n_kv);
            let s: Vec<f32> = (p_start..kv_len)
                .map(|j| (0..hd).map(|d| q[h * hd + d] * round(kh[(j * n_kv + kvh) * hd + d])).sum::<f32>() * scale)
                .collect();
            let mut m = s.iter().cloned().fold(f32::MIN, f32::max);
            if sinks {
                m = m.max(sink[h]);
            }
            let mut den: f32 = s.iter().map(|v| (v - m).exp()).sum();
            if sinks {
                den += (sink[h] - m).exp();
            }
            for d in 0..hd {
                let num: f32 = s.iter().enumerate().map(|(i, v)| (v - m).exp() * round(vh[((p_start + i) * n_kv + kvh) * hd + d])).sum();
                want[h * hd + d] = num / den;
            }
        }
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("flash_decode hd={hd} heads={n_head}/{n_kv} pos={pos} window={window} sinks={sinks} splits={splits} ring={ring}: max |diff| {worst:.2e}");
        assert!(worst < 1e-4, "flash_decode hd={hd} heads={n_head}/{n_kv} pos={pos}: max |diff| {worst}");
    }
}

/// The 8-bit products (quantize_q8 + mul_mat_q8) for each format they cover:
/// exact against CPU math on the same int8 activations, and close to the
/// float product. Runs where the device has the integer dot product.
#[test]
fn matmul_q8_formats() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    if kernels.quantize_q8.is_none() {
        eprintln!("no integer dot product on this device; skipping");
        return;
    }
    let mut rng = Rng(0x51ED);
    let dummy = host_buf(&dev, &[0u8; 16]);
    let shapes: Vec<(GgmlType, usize, usize, Vec<usize>)> = match std::env::var("VKLLM_Q8_SHAPE") {
        // e.g. VKLLM_Q8_SHAPE=q4_k,2048,1024,64
        Ok(v) => {
            let f: Vec<&str> = v.split(',').collect();
            let ty = *engine::kernels::Q8_TYPES.iter().find(|t| t.name().eq_ignore_ascii_case(f[0])).unwrap();
            vec![(ty, f[1].parse().unwrap(), f[2].parse().unwrap(), vec![f[3].parse().unwrap()])]
        }
        Err(_) => engine::kernels::Q8_TYPES
            .iter()
            .chain(&[GgmlType::IQ4_XS])
            .map(|&ty| (ty, 200, if ty.block_size() >= 64 { 768 } else { 160 }, vec![33, 130, 257]))
            .collect(),
    };
    for (ty, m, k, ns) in shapes {
        let raw = random_weights(&mut rng, ty, m * k);
        let mut wf = vec![0f32; m * k];
        gguf::dequant::dequantize(ty, &raw, &mut wf).unwrap();
        let nb = m * k / ty.block_size();
        let mut packed = vec![0u8; repack::gpu_bytes(ty, nb)];
        repack::repack(ty, &raw, &mut packed);
        let w = host_buf(&dev, &packed);
        let d_off = repack::scale_offset_words(ty, nb);
        let bias: Vec<f32> = (0..m).map(|_| rng.f()).collect();
        let bias_buf = host_buf(&dev, &f32_bytes(&bias));
        let kern = &kernels.mul_mat_q8[&engine::kernels::kernel_type(ty)];
        for &n in &ns {
            let x: Vec<f32> = (0..n * k).map(|_| rng.f() * 4.0).collect();
            // The activations as the GPU quantizes them (round half to even, like WGSL).
            // `tie`: the step an activation within rounding of a half step
            // may go the other way on the GPU (else 0).
            let mut xq = vec![0f32; n * k];
            let mut tie = vec![0f32; n * k];
            for b in 0..n * k / 32 {
                let blk = &x[b * 32..b * 32 + 32];
                let d = blk.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
                for i in 0..32 {
                    let q = if d > 0.0 { blk[i] * (1.0 / d) } else { 0.0 };
                    xq[b * 32 + i] = q.round_ties_even() * d;
                    if (q.abs().fract() - 0.5).abs() < 1e-4 {
                        tie[b * 32 + i] = d;
                    }
                }
            }
            let y0: Vec<f32> = (0..n * m).map(|_| rng.f()).collect();
            let xb = host_buf(&dev, &f32_bytes(&x));
            let qb = host_buf(&dev, &vec![0u8; n * k]);
            let sb = host_buf(&dev, &vec![0u8; n * k / 32 * 8]);
            for flags in [0, MAT_BIAS | MAT_ACCUMULATE] {
                let yb = host_buf(&dev, &f32_bytes(&y0));
                let p = MatParams { m: m as u32, k: k as u32, n: n as u32, d_off, y_off: 0, y_stride: m as u32, flags, b_off: 0 };
                let b = if flags & MAT_BIAS != 0 { bias_buf.whole() } else { dummy.whole() };
                let mut rec = dev.recorder().unwrap();
                rec.begin().unwrap();
                kernels.quantize_q8(&mut rec, xb.whole(), qb.whole(), sb.whole(), n as u32, k as u32).unwrap();
                kernels.matmul_q8(&mut rec, kern, w.whole(), p, qb.whole(), sb.whole(), yb.whole(), b).unwrap();
                rec.submit_and_wait().unwrap();
                let got = read_f32(&yb, n * m);
                let (mut exact, mut float, mut mag) = (vec![0f32; n * m], vec![0f32; n * m], vec![0f32; n * m]);
                // How far activations rounded the other way could move each output.
                let mut step = vec![0f32; n * m];
                for t in 0..n {
                    for r in 0..m {
                        let (mut s, mut f, mut a) = (0f64, 0f64, 0f64);
                        for c in 0..k {
                            s += wf[r * k + c] as f64 * xq[t * k + c] as f64;
                            f += wf[r * k + c] as f64 * x[t * k + c] as f64;
                            a += (wf[r * k + c] as f64 * x[t * k + c] as f64).abs();
                            step[t * m + r] += wf[r * k + c].abs() * tie[t * k + c];
                        }
                        if flags != 0 {
                            let e = bias[r] as f64 + y0[t * m + r] as f64;
                            s += e;
                            f += e;
                            a += (bias[r].abs() + y0[t * m + r].abs()) as f64;
                        }
                        exact[t * m + r] = s as f32;
                        float[t * m + r] = f as f32;
                        mag[t * m + r] = a as f32;
                    }
                }
                // GPU division may round an activation at a half step the
                // other way: those steps are taken out of the difference.
                let got_adj: Vec<f32> = got.iter().zip(&exact).zip(&step).map(|((g, e), st)| e + (g - e).signum() * ((g - e).abs() - st).max(0.0)).collect();
                check_tol(&format!("q8 {} n={n} flags={flags}", ty.name()), &got_adj, &exact, &mag, 1e-3);
                check_tol(&format!("q8 {} n={n} vs float", ty.name()), &got, &float, &mag, 2e-2);
            }
        }
    }
}

/// The 8-bit expert products of prompts: `moe_sort` lists each expert's
/// (token, slot) pairs, then `mul_mat_id_q8` multiplies them per weight chunk
/// (the second recorded without a barrier), with biases, for gate/up-style
/// inputs (one row per token) and down-style ones (one per pair). Exact
/// against CPU math on the same int8 activations. Some experts get more pairs
/// than one tile holds, some none.
#[test]
fn mixture_of_experts_q8() {
    let dev = device();
    let kernels = Kernels::new(&dev).unwrap();
    if kernels.quantize_q8.is_none() {
        eprintln!("no integer dot product on this device; skipping");
        return;
    }
    let mut rng = Rng(0xE8);
    let (n_tok, n_expert, kx, m) = (300usize, 5usize, 2usize, 72usize);
    let pairs = n_tok * kx;
    // Two distinct experts per token; expert 4 gets none, expert 0 the most.
    let ids: Vec<u32> = (0..n_tok)
        .flat_map(|t| {
            let a = if t % 3 == 0 { 1 } else { 0 };
            let b = [1u32, 2, 3][(rng.next() % 3) as usize];
            [a, if b == a { 3 } else { b }]
        })
        .collect();
    let ib = host_buf(&dev, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let route = host_buf(&dev, &vec![0u8; (n_expert + 1 + pairs) * 4]);
    for &ty in engine::kernels::Q8_TYPES.iter().chain(&[GgmlType::IQ4_XS]) {
        let k = match ty.block_size() {
            256 => 512,
            64 => 192,
            _ => 96,
        };
        let raw = random_weights(&mut rng, ty, n_expert * m * k);
        let mut wf = vec![0f32; n_expert * m * k];
        gguf::dequant::dequantize(ty, &raw, &mut wf).unwrap();
        let bias: Vec<f32> = (0..n_expert * m).map(|_| rng.f()).collect();
        let bb = host_buf(&dev, &f32_bytes(&bias));
        let row_bytes = ty.row_bytes(k as u64) as usize;
        let chunks: Vec<(usize, usize, Buffer, u32)> = [(0usize, 2usize), (2, n_expert)]
            .into_iter()
            .map(|(e0, e1)| {
                let nb = (e1 - e0) * m * k / ty.block_size();
                let mut packed = vec![0u8; repack::gpu_bytes(ty, nb)];
                repack::repack(ty, &raw[e0 * m * row_bytes..e1 * m * row_bytes], &mut packed);
                (e0, e1, host_buf(&dev, &packed), repack::scale_offset_words(ty, nb))
            })
            .collect();
        let kern = &kernels.mul_mat_id_q8[&engine::kernels::kernel_type(ty)];
        for x_div in [kx, 1] {
            let rows = pairs / x_div;
            let x: Vec<f32> = (0..rows * k).map(|_| rng.f() * 4.0).collect();
            let mut xq = vec![0f32; rows * k];
            for b in 0..rows * k / 32 {
                let blk = &x[b * 32..b * 32 + 32];
                let d = blk.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
                for i in 0..32 {
                    xq[b * 32 + i] = if d > 0.0 { (blk[i] * (1.0 / d)).round_ties_even() * d } else { 0.0 };
                }
            }
            let xb = host_buf(&dev, &f32_bytes(&x));
            let qb = host_buf(&dev, &vec![0u8; rows * k]);
            let sb = host_buf(&dev, &vec![0u8; rows * k / 32 * 8]);
            let yb = host_buf(&dev, &vec![0u8; pairs * m * 4]);
            let mut rec = dev.recorder().unwrap();
            rec.begin().unwrap();
            kernels.moe_sort(&mut rec, ib.whole(), route.whole(), pairs as u32, n_expert as u32).unwrap();
            kernels.quantize_q8(&mut rec, xb.whole(), qb.whole(), sb.whole(), rows as u32, k as u32).unwrap();
            for (i, (e0, e1, wb, d_off)) in chunks.iter().enumerate() {
                let p = MatIdQ8Params {
                    m: m as u32,
                    k: k as u32,
                    n: n_tok as u32,
                    d_off: *d_off,
                    x_div: x_div as u32,
                    e0: *e0 as u32,
                    flags: 1,
                    list_off: n_expert as u32 + 1,
                };
                kernels
                    .matmul_id_q8(&mut rec, kern, wb.whole(), p, qb.whole(), sb.whole(), yb.whole(), bb.whole(), route.whole(), (e1 - e0) as u32, i > 0)
                    .unwrap();
            }
            rec.submit_and_wait().unwrap();
            let got = read_f32(&yb, pairs * m);
            let (mut want, mut mag) = (vec![0f32; pairs * m], vec![0f32; pairs * m]);
            for p in 0..pairs {
                let (e, xr) = (ids[p] as usize, p / x_div);
                for r in 0..m {
                    let w = &wf[(e * m + r) * k..(e * m + r + 1) * k];
                    let s: f64 = w.iter().zip(&xq[xr * k..(xr + 1) * k]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    want[p * m + r] = s as f32 + bias[e * m + r];
                    mag[p * m + r] = w.iter().zip(&x[xr * k..(xr + 1) * k]).map(|(a, b)| (a * b).abs()).sum::<f32>() + bias[e * m + r].abs();
                }
            }
            check_tol(&format!("mul_mat_id_q8 {} x_div={x_div}", ty.name()), &got, &want, &mag, 1e-3);
        }
    }
}
