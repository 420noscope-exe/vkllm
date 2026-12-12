//! Checks the diffusion kernels (engine::image::ops) against CPU references.
//! `VKLLM_TEST_DEVICE=<index>` picks the device.

use std::sync::Arc;

use engine::image::ops::{FlashParams, Ops, fs};
use engine::image::tensors::HostMatrix;
use gguf::GgmlType;
use gpu::{Device, Instance, Recorder};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
}

fn setup() -> (Ops, Recorder) {
    let inst: Arc<Instance> = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let info = match std::env::var("VKLLM_TEST_DEVICE") {
        Ok(i) => devs.iter().find(|d| d.index == i.parse::<usize>().unwrap()),
        Err(_) => devs.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()).or_else(|| devs.iter().find(|d| d.unsupported.is_none())),
    }
    .expect("no usable Vulkan device");
    let dev = Device::new(&inst, info).unwrap();
    let rec = dev.recorder().unwrap();
    (Ops::new(&dev).unwrap(), rec)
}

fn close(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let mut worst = 0f32;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let e = (g - w).abs() / scale;
        assert!(e.is_finite(), "{name}: non-finite at {i}: {g} vs {w}");
        worst = worst.max(e);
        assert!(e <= tol, "{name}: element {i}: got {g}, want {w} (relative error {e})");
    }
    eprintln!("{name}: max relative error {worst:.2e}");
}

/// Attention where query i sees key j if `sees(i, j)`.
#[allow(clippy::too_many_arguments)]
fn attention_ref(q: &[f32], k: &[f32], v: &[f32], n_q: usize, n_kv: usize, nh: usize, nhk: usize, d: usize, sees: &dyn Fn(usize, usize) -> bool) -> Vec<f32> {
    let mut o = vec![0f32; n_q * nh * d];
    for i in 0..n_q {
        for h in 0..nh {
            let hk = h / (nh / nhk);
            let mut s: Vec<f32> = (0..n_kv)
                .map(|j| {
                    if !sees(i, j) {
                        return f32::NEG_INFINITY;
                    }
                    (0..d).map(|x| q[(i * nh + h) * d + x] * k[(j * nhk + hk) * d + x]).sum::<f32>() / (d as f32).sqrt()
                })
                .collect();
            let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for x in s.iter_mut() {
                *x = (*x - m).exp();
                sum += *x;
            }
            for (j, p) in s.iter().enumerate() {
                for x in 0..d {
                    o[(i * nh + h) * d + x] += p / sum * v[(j * nhk + hk) * d + x];
                }
            }
        }
    }
    o
}

#[test]
fn flash_attention() {
    let (mut ops, mut rec) = setup();
    let mut rng = Rng(11);
    for (n_q, nh, nhk, d, causal, valid) in [(70, 4, 2, 128, false, 70), (100, 4, 1, 128, true, 37), (200, 2, 2, 128, false, 200), (16, 2, 2, 128, true, 16), (130, 4, 4, 128, true, 130)] {
        let n = n_q;
        let q = rng.vec(n * nh * d);
        let k = rng.vec(n * nhk * d);
        let v = rng.vec(n * nhk * d);
        let (bq, bk, bv) = (ops.upload_f32(&mut rec, &q).unwrap(), ops.upload_f32(&mut rec, &k).unwrap(), ops.upload_f32(&mut rec, &v).unwrap());
        let bo = ops.buffer(n * nh * d).unwrap();
        let p = FlashParams {
            n_q: n as u32,
            n_kv: n as u32,
            n_head: nh as u32,
            n_head_kv: nhk as u32,
            q_stride: (nh * d) as u32,
            kv_stride: (nhk * d) as u32,
            o_stride: (nh * d) as u32,
            causal: causal as u32,
            valid: valid as u32,
            scale: 1.0 / (d as f32).sqrt(),
            q0: 0,
            ..Default::default()
        };
        rec.begin().unwrap();
        ops.attention(&mut rec, bq.whole(), bk.whole(), bv.whole(), bo.whole(), p, d).unwrap();
        rec.submit_and_wait().unwrap();
        let got = ops.read(&mut rec, &bo, 0, n * nh * d).unwrap();
        let sees = |i: usize, j: usize| !causal || (j <= i && j < valid);
        close(&format!("attention n={n} heads={nh}/{nhk} d={d} causal={causal}"), &got, &attention_ref(&q, &k, &v, n, n, nh, nhk, d, &sees), 1e-4);
    }
}

/// Llama 3.2 Vision's encoder attention: 80- (and 128-) wide heads over
/// tiles of `tile` tokens whose last ones are padding, with whole padding
/// tiles after `tiles`; padding queries see only real keys.
#[test]
fn flash_attention_tiles() {
    let (mut ops, mut rec) = setup();
    let mut rng = Rng(23);
    for (tile, tile_valid, tiles, n_tiles, nh, d) in [(70, 64, 2, 2, 2, 128), (16, 16, 2, 2, 1, 128), (16, 16, 2, 2, 1, 80), (24, 21, 3, 4, 2, 80), (40, 33, 1, 4, 3, 80)] {
        let n = tile * n_tiles;
        let q = rng.vec(n * nh * d);
        let k = rng.vec(n * nh * d);
        let v = rng.vec(n * nh * d);
        let (bq, bk, bv) = (ops.upload_f32(&mut rec, &q).unwrap(), ops.upload_f32(&mut rec, &k).unwrap(), ops.upload_f32(&mut rec, &v).unwrap());
        let bo = ops.buffer(n * nh * d).unwrap();
        let p = FlashParams {
            n_q: n as u32,
            n_kv: n as u32,
            n_head: nh as u32,
            n_head_kv: nh as u32,
            q_stride: (nh * d) as u32,
            kv_stride: (nh * d) as u32,
            o_stride: (nh * d) as u32,
            causal: 2,
            valid: n as u32,
            scale: 1.0 / (d as f32).sqrt(),
            q0: 0,
            tile: tile as u32,
            tile_valid: tile_valid as u32,
            tiles: tiles as u32,
        };
        rec.begin().unwrap();
        ops.attention(&mut rec, bq.whole(), bk.whole(), bv.whole(), bo.whole(), p, d).unwrap();
        rec.submit_and_wait().unwrap();
        let got = ops.read(&mut rec, &bo, 0, n * nh * d).unwrap();
        let real = |i: usize| i / tile < tiles && i % tile < tile_valid;
        let sees = |i: usize, j: usize| real(i) || real(j);
        let want = attention_ref(&q, &k, &v, n, n, nh, nh, d, &sees);
        close(&format!("tiled attention {n_tiles}x{tile} ({tiles} real, {tile_valid} each) heads={nh} d={d}"), &got, &want, 1e-4);
    }
}

/// erf in f64: its Taylor series below 2.5, else 1 - erfc by the asymptotic
/// series (relative error of erfc below 1e-3 there, under 1e-6 absolute).
fn erf_ref(x: f64) -> f64 {
    let z = x.abs();
    if z >= 2.5 {
        let t = 1.0 / (2.0 * z * z);
        let series = 1.0 - t + 3.0 * t * t - 15.0 * t.powi(3) + 105.0 * t.powi(4);
        return x.signum() * (1.0 - (-z * z).exp() / (z * std::f64::consts::PI.sqrt()) * series);
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

#[test]
fn gelu_erf() {
    let (mut ops, mut rec) = setup();
    let x: Vec<f32> = (0..2001).map(|i| (i as f32 - 1000.0) / 125.0).collect();
    let bx = ops.upload_f32(&mut rec, &x).unwrap();
    rec.begin().unwrap();
    ops.gelu(&mut rec, bx.whole(), x.len()).unwrap();
    rec.submit_and_wait().unwrap();
    let want: Vec<f32> = x.iter().map(|&v| (0.5 * v as f64 * (1.0 + erf_ref(v as f64 / std::f64::consts::SQRT_2))) as f32).collect();
    close("gelu", &ops.read(&mut rec, &bx, 0, x.len()).unwrap(), &want, 1e-6);
}

#[test]
fn adaln_gate_swiglu_rope() {
    let (mut ops, mut rec) = setup();
    let mut rng = Rng(5);
    let (rows, n) = (7, 300);
    let x = rng.vec(rows * n);
    let m = rng.vec(4 * n);
    let (bx, bm, by) = (ops.upload_f32(&mut rec, &x).unwrap(), ops.upload_f32(&mut rec, &m).unwrap(), ops.buffer(rows * n).unwrap());
    rec.begin().unwrap();
    ops.ln_mod(&mut rec, bx.whole(), bm.whole(), by.whole(), rows, n, n, 2 * n).unwrap();
    rec.submit_and_wait().unwrap();
    let mut want = vec![0f32; rows * n];
    for r in 0..rows {
        let row = &x[r * n..(r + 1) * n];
        let mean = row.iter().sum::<f32>() / n as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        for c in 0..n {
            want[r * n + c] = (row[c] - mean) / (var + 1e-6).sqrt() * (1.0 + m[n + c]) + m[2 * n + c];
        }
    }
    close("ln_mod", &ops.read(&mut rec, &by, 0, rows * n).unwrap(), &want, 1e-5);

    // X += gate * Y[t * stride + off ..]
    let y = rng.vec(rows * (n + 50));
    let by2 = ops.upload_f32(&mut rec, &y).unwrap();
    rec.begin().unwrap();
    ops.gate_add(&mut rec, bx.whole(), by2.whole(), bm.whole(), rows, n, n + 50, 20, 3 * n).unwrap();
    rec.submit_and_wait().unwrap();
    let want: Vec<f32> = (0..rows * n).map(|i| x[i] + m[3 * n + i % n] * y[(i / n) * (n + 50) + 20 + i % n]).collect();
    close("gate_add", &ops.read(&mut rec, &bx, 0, rows * n).unwrap(), &want, 1e-6);

    // SwiGLU from [gate | up] rows into a column range.
    let half = 64;
    let g = rng.vec(rows * 2 * half);
    let bg = ops.upload_f32(&mut rec, &g).unwrap();
    let bo = ops.buffer(rows * 100).unwrap();
    rec.begin().unwrap();
    ops.swiglu(&mut rec, bg.whole(), bo.whole(), rows, half, 2 * half, 100, 30).unwrap();
    rec.submit_and_wait().unwrap();
    let out = ops.read(&mut rec, &bo, 0, rows * 100).unwrap();
    let got: Vec<f32> = (0..rows * half).map(|i| out[(i / half) * 100 + 30 + i % half]).collect();
    let want: Vec<f32> = (0..rows * half)
        .map(|i| {
            let (t, j) = (i / half, i % half);
            let a = g[t * 2 * half + j];
            a / (1.0 + (-a).exp()) * g[t * 2 * half + half + j]
        })
        .collect();
    close("swiglu", &got, &want, 1e-5);

    // RoPE with a table, adjacent pairs.
    let (nt, nh, hd) = (5, 3, 8);
    let x = rng.vec(nt * nh * hd);
    let tab: Vec<f32> = (0..2 * nt * hd / 2).map(|i| ((i * 7 % 13) as f32 * 0.37).cos()).collect();
    let (bx, bt) = (ops.upload_f32(&mut rec, &x).unwrap(), ops.upload_f32(&mut rec, &tab).unwrap());
    rec.begin().unwrap();
    ops.rope(&mut rec, bx.whole(), bt.whole(), nt, nh, hd, nh * hd, 0, nt).unwrap();
    rec.submit_and_wait().unwrap();
    let mut want = x.clone();
    for t in 0..nt {
        for h in 0..nh {
            for i in 0..hd / 2 {
                let (c, s) = (tab[t * hd / 2 + i], tab[nt * hd / 2 + t * hd / 2 + i]);
                let o = (t * nh + h) * hd + 2 * i;
                want[o] = x[o] * c - x[o + 1] * s;
                want[o + 1] = x[o + 1] * c + x[o] * s;
            }
        }
    }
    close("rope_tab", &ops.read(&mut rec, &bx, 0, x.len()).unwrap(), &want, 1e-6);
}

#[test]
fn group_norm_and_conv() {
    let (mut ops, mut rec) = setup();
    let mut rng = Rng(9);
    // GroupNorm over 5000 pixels (two partial chunks), 64 channels, 32 groups, with SiLU.
    let (hw, c, groups) = (5000, 64, 32);
    let x: Vec<f32> = rng.vec(hw * c).iter().map(|v| v * 3.0 + 1.5).collect();
    let gb = rng.vec(2 * c);
    let (bx, bgb) = (ops.upload_f32(&mut rec, &x).unwrap(), ops.upload_f32(&mut rec, &gb).unwrap());
    let (stats, part) = (ops.buffer(2 * groups).unwrap(), ops.buffer(groups * 2).unwrap());
    rec.begin().unwrap();
    ops.group_norm(&mut rec, &bx, &bgb, &stats, &part, hw, c, groups, true).unwrap();
    rec.submit_and_wait().unwrap();
    let cpg = c / groups;
    let mut want = vec![0f32; hw * c];
    for g in 0..groups {
        let vals: Vec<f64> = (0..hw).flat_map(|p| (0..cpg).map(move |j| (p, j))).map(|(p, j)| x[p * c + g * cpg + j] as f64).collect();
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
        for p in 0..hw {
            for j in 0..cpg {
                let ch = g * cpg + j;
                let v = ((x[p * c + ch] as f64 - mean) / (var + 1e-6).sqrt()) as f32 * gb[ch] + gb[c + ch];
                want[p * c + ch] = v / (1.0 + (-v).exp());
            }
        }
    }
    close("group_norm", &ops.read(&mut rec, &bx, 0, hw * c).unwrap(), &want, 1e-4);

    // Convolutions: 3x3, 3x3 with 2x upsampling, 1x1.
    for (h, w, cin, cout, ks, up) in [(9, 13, 8, 12, 3, false), (5, 6, 4, 140, 3, true), (7, 7, 16, 8, 1, false)] {
        let x = rng.vec(h * w * cin);
        let taps = ks * ks;
        let wt = rng.vec(cout * taps * cin);
        let bias = rng.vec(cout);
        let hm = HostMatrix { ty: GgmlType::F32, m: cout, k: taps * cin, data: wt.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mat = ops.upload_mat(&mut rec, &hm, Some(&bias)).unwrap();
        let (ho, wo) = if up { (2 * h, 2 * w) } else { (h, w) };
        let bx = ops.upload_f32(&mut rec, &x).unwrap();
        let by = ops.buffer(ho * wo * cout).unwrap();
        rec.begin().unwrap();
        ops.conv(&mut rec, &mat, bx.whole(), by.whole(), h, w, cin, ks, up).unwrap();
        rec.submit_and_wait().unwrap();
        let mut want = vec![0f32; ho * wo * cout];
        for oy in 0..ho {
            for ox in 0..wo {
                for co in 0..cout {
                    let mut s = bias[co];
                    for tap in 0..taps {
                        let (dy, dx) = if ks == 3 { (tap as i64 / 3 - 1, tap as i64 % 3 - 1) } else { (0, 0) };
                        let (yy, xx) = (oy as i64 + dy, ox as i64 + dx);
                        if yy < 0 || xx < 0 || yy >= ho as i64 || xx >= wo as i64 {
                            continue;
                        }
                        let (iy, ix) = if up { (yy as usize / 2, xx as usize / 2) } else { (yy as usize, xx as usize) };
                        for ci in 0..cin {
                            s += wt[(co * taps + tap) * cin + ci] * x[(iy * w + ix) * cin + ci];
                        }
                    }
                    want[(oy * wo + ox) * cout + co] = s;
                }
            }
        }
        close(&format!("conv {ks}x{ks} {h}x{w}x{cin}->{cout} up={up}"), &ops.read(&mut rec, &by, 0, ho * wo * cout).unwrap(), &want, 1e-5);
    }

    // Matmul into a column range of a wider output, then accumulate.
    let (m, k, n) = (40, 64, 9);
    let wt = rng.vec(m * k);
    let x = rng.vec(n * k);
    let hm = HostMatrix { ty: GgmlType::F32, m, k, data: wt.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mat = ops.upload_mat(&mut rec, &hm, None).unwrap();
    let bx = ops.upload_f32(&mut rec, &x).unwrap();
    let by = ops.buffer(n * 100).unwrap();
    rec.begin().unwrap();
    rec.fill(by.whole(), 0).unwrap();
    ops.matmul(&mut rec, &mat, bx.whole(), fs(&by, 0, n * 100), n, 100, 10, false).unwrap();
    ops.matmul(&mut rec, &mat, bx.whole(), fs(&by, 0, n * 100), n, 100, 10, true).unwrap();
    rec.submit_and_wait().unwrap();
    let out = ops.read(&mut rec, &by, 0, n * 100).unwrap();
    let got: Vec<f32> = (0..n * m).map(|i| out[(i / m) * 100 + 10 + i % m]).collect();
    let want: Vec<f32> = (0..n * m).map(|i| 2.0 * (0..k).map(|j| wt[(i % m) * k + j] * x[(i / m) * k + j]).sum::<f32>()).collect();
    close("matmul column range", &got, &want, 1e-5);
}
