//! Prompt matrix-product speed probe: the float `mul_mat` against the 8-bit
//! `quantize_q8` + `mul_mat_q8` per weight format, as `Kernels::tune_q8` compares
//! them at load. Run explicitly:
//! `cargo test --release --test matmul_speed -- --ignored --nocapture`.
//! `VKLLM_TEST_DEVICE=<index>` picks the device (default 0);
//! `VKLLM_MM_SHAPE=q4_k,4096,4096,512` (format, rows, k, tokens) one shape.

use engine::kernels::*;
use gguf::GgmlType;
use gpu::{Instance, MemoryKind};

#[test]
#[ignore]
fn matmul_speed() {
    let inst = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let idx: usize = std::env::var("VKLLM_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let info = devs.iter().find(|d| d.index == idx).expect("no such device");
    let dev = gpu::Device::new(&inst, info).unwrap();
    eprintln!("device {idx}: {}", info.name);
    let kernels = Kernels::new(&dev).unwrap();
    let shapes: Vec<(GgmlType, u32, u32, u32)> = match std::env::var("VKLLM_MM_SHAPE") {
        Ok(v) => {
            let f: Vec<&str> = v.split(',').collect();
            let ty = *GPU_TYPES.iter().find(|t| t.name().eq_ignore_ascii_case(f[0])).expect("unknown format");
            vec![(ty, f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap())]
        }
        Err(_) => [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q5_1].iter().map(|&t| (t, 4096, 4096, 512)).collect(),
    };
    let sg = dev.info().subgroup_size;
    for (ty, m, k, n) in shapes {
        let nb = m as usize * k as usize / ty.block_size();
        let mk = |bytes: u64| dev.create_buffer(bytes, MemoryKind::Device).unwrap();
        let w = mk(engine::repack::gpu_bytes(ty, nb) as u64);
        let x = mk(n as u64 * k as u64 * 4);
        let y = mk(n as u64 * m as u64 * 4);
        let xq = mk(n as u64 * k as u64);
        let xs = mk(n as u64 * (k / 32) as u64 * 8);
        let p = MatParams { m, k, n, d_off: engine::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m, flags: 0, b_off: 0 };
        let rounds = 5;
        let q8 = kernels.mul_mat_q8.get(&ty);
        let mut rec = dev.recorder().unwrap();
        rec.enable_profiling(rounds * 3).unwrap();
        rec.begin().unwrap();
        rec.fill(w.whole(), 0x3c003c00).unwrap();
        rec.fill(x.whole(), 0).unwrap();
        for _ in 0..rounds {
            kernels.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), sg).unwrap();
            if let Some(q8) = q8 {
                kernels.quantize_q8(&mut rec, x.whole(), xq.whole(), xs.whole(), n, k).unwrap();
                kernels.matmul_q8(&mut rec, q8, w.whole(), p, xq.whole(), xs.whole(), y.whole(), x.whole()).unwrap();
            }
        }
        rec.submit_and_wait().unwrap();
        let t = rec.profile_results().unwrap();
        let per = if q8.is_some() { 3 } else { 1 };
        let best = |o: usize| t.chunks(per).map(|c| c[o].1).fold(f64::MAX, f64::min);
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let f = best(0);
        eprint!("{} {m}x{k} x{n}: float {:.3} ms ({:.2} TFLOP/s)", ty.name(), f / 1e6, flops / f / 1e3);
        if q8.is_some() {
            let (qz, mm) = (best(1), best(2));
            eprint!("  int8 {:.3} + {:.3} ms ({:.2} TFLOP/s, {:.2}x float)", qz / 1e6, mm / 1e6, flops / (qz + mm) / 1e3, f / (qz + mm));
        }
        eprintln!();
    }
}
