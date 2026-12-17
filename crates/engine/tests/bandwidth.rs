//! Memory-bandwidth probe (run explicitly: `cargo test --release --test bandwidth -- --ignored --nocapture`).

use engine::kernels::*;
use gpu::{Buffer, Device, Instance, MemoryKind};

/// A device-local buffer holding `data` (discrete GPUs can't map device memory).
fn upload(dev: &Device, data: &[u8]) -> Buffer {
    let mut stage = dev.create_buffer(data.len() as u64, MemoryKind::Host).unwrap();
    stage.write(0, data).unwrap();
    let buf = dev.create_buffer(data.len() as u64, MemoryKind::Device).unwrap();
    let mut rec = dev.recorder().unwrap();
    rec.begin().unwrap();
    rec.copy(stage.whole(), buf.whole()).unwrap();
    rec.submit_and_wait().unwrap();
    buf
}

#[test]
#[ignore]
fn bandwidth() {
    let inst = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let idx: usize = std::env::var("VKLLM_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let dev = Device::new(&inst, &devs[idx]).unwrap();
    let k = Kernels::new(&dev).unwrap();
    let n: u64 = 32 << 20;
    let a = dev.create_buffer(n * 4, MemoryKind::Device).unwrap();
    let b = dev.create_buffer(n * 4, MemoryKind::Device).unwrap();
    let mut rec = dev.recorder().unwrap();
    rec.enable_profiling(64).unwrap();
    for _ in 0..3 {
        rec.begin().unwrap();
        rec.fill(a.whole(), 0).unwrap();
        rec.fill(b.whole(), 0).unwrap();
        for _ in 0..4 {
            rec.dispatch(&k.add, &[a.whole(), b.whole()], AddParams { n: n as u32 }.bytes(), groups_1d(n, 256)).unwrap();
        }
        rec.submit_and_wait().unwrap();
    }
    for (name, ns) in rec.profile_results().unwrap() {
        eprintln!("{name}: {:.2} ms, {:.1} GB/s (read 2 + write 1 streams)", ns / 1e6, (n * 12) as f64 / ns);
    }

    // Read-dominated: matrix-vector products over 128 MB of weights per format.
    let sg = dev.info().subgroup_size;
    for (ty, kind) in [
        (gguf::GgmlType::F32, MemoryKind::Device),
        (gguf::GgmlType::F32, MemoryKind::Host),
        (gguf::GgmlType::Q8_0, MemoryKind::Device),
        (gguf::GgmlType::Q5_0, MemoryKind::Device),
        (gguf::GgmlType::Q4_0, MemoryKind::Device),
        (gguf::GgmlType::IQ4_NL, MemoryKind::Device),
        (gguf::GgmlType::Q4_K, MemoryKind::Device),
    ] {
        let kk = 4096u64;
        let bytes = 128u64 << 20;
        let m = bytes / ty.row_bytes(kk);
        let nb = (m * kk) as usize / ty.block_size();
        let w = dev.create_buffer(engine::repack::gpu_bytes(ty, nb) as u64, kind).unwrap();
        let x = dev.create_buffer(kk * 4, MemoryKind::Device).unwrap();
        let y = dev.create_buffer(m * 4, MemoryKind::Device).unwrap();
        let mut rec = dev.recorder().unwrap();
        rec.enable_profiling(64).unwrap();
        rec.begin().unwrap();
        rec.fill(w.whole(), 0x3c003c00).unwrap();
        rec.fill(x.whole(), 0).unwrap();
        let p = MatParams { m: m as u32, k: kk as u32, n: 1, d_off: engine::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m as u32, flags: 0, b_off: 0 };
        for _ in 0..4 {
            k.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), sg).unwrap();
        }
        rec.submit_and_wait().unwrap();
        let best = rec.profile_results().unwrap().iter().map(|r| r.1).fold(f64::MAX, f64::min);
        eprintln!("gemv {:?} {:?}: {:.2} ms, {:.1} GB/s", ty, kind, best / 1e6, ty.row_bytes(kk) as f64 * m as f64 / best);
    }

    // Compute-bound: 4096x4096 weights times 512 tokens.
    for ty in [gguf::GgmlType::F32, gguf::GgmlType::Q5_0, gguf::GgmlType::Q4_K] {
        let (m, kk, n) = (4096u64, 4096u64, 512u64);
        let nb = (m * kk) as usize / ty.block_size();
        let w = dev.create_buffer(engine::repack::gpu_bytes(ty, nb) as u64, MemoryKind::Device).unwrap();
        let x = dev.create_buffer(kk * n * 4, MemoryKind::Device).unwrap();
        let y = dev.create_buffer(m * n * 4, MemoryKind::Device).unwrap();
        let mut rec = dev.recorder().unwrap();
        rec.enable_profiling(64).unwrap();
        rec.begin().unwrap();
        rec.fill(w.whole(), 0x3c003c00).unwrap();
        rec.fill(x.whole(), 0).unwrap();
        let p = MatParams { m: m as u32, k: kk as u32, n: n as u32, d_off: engine::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m as u32, flags: 0, b_off: 0 };
        for _ in 0..4 {
            k.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), sg).unwrap();
        }
        rec.submit_and_wait().unwrap();
        let best = rec.profile_results().unwrap().iter().map(|r| r.1).fold(f64::MAX, f64::min);
        eprintln!("gemm {:?}: {:.2} ms, {:.0} GFLOP/s", ty, best / 1e6, (2 * m * kk * n) as f64 / best);
    }

    // Model-shaped (Qwen2.5-0.5B) with random data, sustained for a while.
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = |n: usize| -> Vec<u8> {
        (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 24) as u8 }).collect()
    };
    for (m, kk) in [(4864u64, 896u64), (896, 896), (128, 896), (896, 4864)] {
        let ty = gguf::GgmlType::Q5_0;
        let n = 512u64;
        let nb = (m * kk) as usize / ty.block_size();
        let mut wbytes = rnd(nb * ty.block_bytes());
        for b in wbytes.chunks_exact_mut(22) { b[0] = 0x00; b[1] = 0x20; }
        let mut packed = vec![0u8; engine::repack::gpu_bytes(ty, nb)];
        engine::repack::repack(ty, &wbytes, &mut packed);
        let w = upload(&dev, &packed);
        let xf: Vec<f32> = rnd((kk * n) as usize).iter().map(|&b| b as f32 / 255.0 - 0.5).collect();
        let x = upload(&dev, &xf.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let y = dev.create_buffer(m * n * 4, MemoryKind::Device).unwrap();
        let mut rec = dev.recorder().unwrap();
        rec.enable_profiling(64).unwrap();
        rec.begin().unwrap();
        let p = MatParams { m: m as u32, k: kk as u32, n: n as u32, d_off: engine::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m as u32, flags: 0, b_off: 0 };
        for _ in 0..40 {
            k.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), sg).unwrap();
        }
        rec.submit_and_wait().unwrap();
        let mut t: Vec<f64> = rec.profile_results().unwrap().iter().map(|r| r.1).collect();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let flop = (2 * m * kk * n) as f64;
        eprintln!("gemm Q5_0 {m}x{kk}x{n} random: best {:.0} GFLOP/s, median {:.0} GFLOP/s", flop / t[0], flop / t[t.len() / 2]);
    }
}

/// Token-generation kernels at gpt-oss-20b shapes, on random weights
/// (`cargo test --release --test bandwidth decode -- --ignored --nocapture`).
#[test]
#[ignore]
fn decode() {
    let inst = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let idx: usize = std::env::var("VKLLM_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let dev = Device::new(&inst, &devs[idx]).unwrap();
    let all: Vec<Kernels> = engine::kernels::GEMV_ROWS.iter().map(|&r| Kernels::with_gemv_rows(&dev, r).unwrap()).collect();
    let sg = dev.info().subgroup_size;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: usize| -> Vec<u8> {
        (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 24) as u8 }).collect()
    };
    let kk = 2880u64;
    let x = dev.create_buffer(kk * 16, MemoryKind::Device).unwrap();
    let best = |rec: &gpu::Recorder| rec.profile_results().unwrap().iter().map(|r| r.1).fold(f64::MAX, f64::min);

    use gguf::GgmlType as T;
    for ty in [T::BF16, T::F16, T::Q8_0, T::Q6_K, T::Q4_K, T::Q4_0, T::MXFP4] {
        let kk = if ty.block_size() == 256 { 2816 } else { kk };
        let m = (96u64 << 20) / ty.row_bytes(kk);
        let nb = (m * kk) as usize / ty.block_size();
        let mut packed = vec![0u8; engine::repack::gpu_bytes(ty, nb)];
        engine::repack::repack(ty, &rnd(nb * ty.block_bytes()), &mut packed);
        let w = upload(&dev, &packed);
        let y = dev.create_buffer(m * 4, MemoryKind::Device).unwrap();
        let p = MatParams { m: m as u32, k: kk as u32, n: 1, d_off: engine::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m as u32, flags: 0, b_off: 0 };
        let mut line = format!("gemv    {ty:>6?}:");
        for k in &all {
            let mut rec = dev.recorder().unwrap();
            rec.enable_profiling(64).unwrap();
            rec.begin().unwrap();
            rec.fill(x.whole(), 0).unwrap();
            for _ in 0..8 {
                k.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), sg).unwrap();
            }
            rec.submit_and_wait().unwrap();
            let t = best(&rec);
            line += &format!("  rows={} {:6.1} GB/s", k.gemv_rows(ty), ty.row_bytes(kk) as f64 * m as f64 / t);
        }
        eprintln!("{line}");
    }

    // Expert matmuls: 4 of 16 experts of 2880x2880 per token (gpt-oss has 32; 16 fit lavapipe).
    let (n_expert, used, m) = (16u64, 4u64, 2880u64);
    let ty = T::MXFP4;
    let nb = (n_expert * m * kk) as usize / ty.block_size();
    let mut packed = vec![0u8; engine::repack::gpu_bytes(ty, nb)];
    engine::repack::repack(ty, &rnd(nb * ty.block_bytes()), &mut packed);
    let w = upload(&dev, &packed);
    let mut ids = dev.create_buffer(64, MemoryKind::Host).unwrap();
    let y = dev.create_buffer(used * m * 4, MemoryKind::Device).unwrap();
    let mut line = format!("gemv_id {ty:>6?}:");
    for k in &all {
        let mut rec = dev.recorder().unwrap();
        rec.enable_profiling(64).unwrap();
        let mut t = f64::MAX;
        for rep in 0..8u32 {
            let id: Vec<u8> = (0..used as u32).flat_map(|i| ((rep * 4 + i * 9) % n_expert as u32).to_le_bytes()).collect();
            ids.write(0, &id).unwrap();
            rec.begin().unwrap();
            rec.fill(x.whole(), 0).unwrap();
            let p = MatIdParams { m: m as u32, k: kk as u32, pairs: used as u32, d_off: engine::repack::scale_offset_words(ty, nb), x_div: used as u32, e0: 0, e1: n_expert as u32, flags: 0 };
            k.matmul_id(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), ids.whole(), sg, false).unwrap();
            rec.submit_and_wait().unwrap();
            t = t.min(best(&rec));
        }
        line += &format!("  rows={} {:6.1} GB/s", k.gemv_rows(ty), (used * m * ty.row_bytes(kk)) as f64 / t);
    }
    eprintln!("{line}");
}

/// Prompt-processing matmuls: 4096x4096 weights per format at a few batch
/// sizes (16 and 32 tokens use the 32-token tiles, the rest 128)
/// (`cargo test --release --test bandwidth prefill -- --ignored --nocapture`).
#[test]
#[ignore]
fn prefill() {
    let inst = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let pick = match std::env::var("VKLLM_TEST_DEVICE") {
        Ok(i) => devs.iter().find(|d| d.index == i.parse::<usize>().unwrap()),
        Err(_) => devs.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()),
    };
    let dev = Device::new(&inst, pick.expect("no usable Vulkan device")).unwrap();
    eprintln!("{}", dev.info().name);
    let k = Kernels::new(&dev).unwrap();
    let sg = dev.info().subgroup_size;
    let (m, kk) = (4096u64, 4096u64);
    for ty in [
        gguf::GgmlType::F32,
        gguf::GgmlType::BF16,
        gguf::GgmlType::Q8_0,
        gguf::GgmlType::Q6_K,
        gguf::GgmlType::Q4_K,
        gguf::GgmlType::Q4_1,
        gguf::GgmlType::Q4_0,
        gguf::GgmlType::MXFP4,
    ] {
        let nb = (m * kk) as usize / ty.block_size();
        let w = dev.create_buffer(engine::repack::gpu_bytes(ty, nb) as u64, MemoryKind::Device).unwrap();
        let mut line = format!("gemm {:>6}:", ty.name());
        for n in [16u64, 32, 128, 512] {
            let x = dev.create_buffer(kk * n * 4, MemoryKind::Device).unwrap();
            let y = dev.create_buffer(m * n * 4, MemoryKind::Device).unwrap();
            let mut rec = dev.recorder().unwrap();
            rec.enable_profiling(64).unwrap();
            rec.begin().unwrap();
            rec.fill(w.whole(), 0x3c003c00).unwrap();
            rec.fill(x.whole(), 0).unwrap();
            let p = MatParams { m: m as u32, k: kk as u32, n: n as u32, d_off: engine::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m as u32, flags: 0, b_off: 0 };
            for _ in 0..6 {
                k.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), sg).unwrap();
            }
            rec.submit_and_wait().unwrap();
            let best = rec.profile_results().unwrap().iter().map(|r| r.1).fold(f64::MAX, f64::min);
            line += &format!("  n={n:<3} {:6.0} GFLOP/s", (2 * m * kk * n) as f64 / best);
        }
        eprintln!("{line}");
    }
}
