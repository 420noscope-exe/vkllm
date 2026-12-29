//! Measuring a device's [`DeviceProfile`] and keeping profiles in
//! `$VKLLM_CACHE/devices.json` (see [`gpu::cache_dir`]).
//!
//! The probe times the kernels a model load uses, chosen the way a load
//! chooses them (after [`Kernels::tune`] and [`Kernels::tune_q8`]), on
//! weights filled with a constant:
//!
//! * matrix-vector products of ~24 MB per weight type (one generated token);
//! * matrices of 1,024, 4,096 and 16,384 rows of 4,096 times 16 to 512
//!   tokens per weight type (prompts), with the 8-bit path where the device
//!   and type take it (small products leave much of a GPU idle, so the rate
//!   depends on the rows as well as the tokens);
//! * 64 experts of 512×2048, 4 per token, with every expert seeing 16 to 512 of a batch's
//!   (token, slot) pairs, through `moe_sort` and the 8-bit expert products
//!   (or one matrix-vector product per pair where those don't apply);
//! * `flash_prefill` with 128-wide heads, 512 queries after 512 positions;
//! * 200 small dependent kernels (the cost of each launch and barrier);
//! * an empty submission (the host's round trip per step);
//! * 16 MB copies to and from host memory (hand-offs between devices).
//!
//! Each is the best of a few rounds, after half a second of warm-up (an idle
//! GPU runs at low clocks for a while). A profile takes a few seconds per
//! device and is measured again only when its key ([`profile_key`])
//! changes: another driver, vkllm version, probe version or memory size
//! (switching ECC changes it), or `vkllm devices --measure`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gguf::GgmlType;
use gpu::{Buffer, Device, DeviceInfo, MemoryKind};
use serde::{Deserialize, Serialize};

use super::{DeviceProfile, PROBE_ROWS, PROBE_TOKENS};
use crate::kernels::*;
use crate::repack;

/// Changes whenever what the probe measures changes, so that profiles
/// measured by an older probe are measured again.
pub const PROFILE_VERSION: u32 = 3;

/// Row length of the dense and matrix-vector probes.
const K: u32 = 4096;
/// Experts, rows per expert, row length and experts per token of the expert
/// probe: as many experts per token used as 128 experts with 8 used.
const EXPERTS: u32 = 64;
const EXPERT_ROWS: u32 = 512;
const EXPERT_K: u32 = 2048;
const EXPERTS_USED: u32 = 4;
/// Rounds per measurement (the best counts).
const ROUNDS: usize = 3;

/// What a profile was measured for: the device's UUID, driver and memory
/// size, the vkllm version and [`PROFILE_VERSION`]. A cached profile is used
/// only while all of them still match.
pub fn profile_key(info: &DeviceInfo) -> String {
    format!(
        "{} | {} | {} bytes | vkllm {} | probe {}",
        info.uuid_string(),
        info.driver,
        info.device_local_total(),
        env!("CARGO_PKG_VERSION"),
        PROFILE_VERSION
    )
}

/// The profiles file: `devices.json` in [`gpu::cache_dir`].
pub fn cache_path() -> Option<PathBuf> {
    gpu::cache_dir().map(|d| d.join("devices.json"))
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct CacheFile {
    profiles: Vec<DeviceProfile>,
}

fn read_cache() -> CacheFile {
    cache_path().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// The cached profile of `info`, if one was measured with the same key.
pub fn cached(info: &DeviceInfo) -> Option<DeviceProfile> {
    let key = profile_key(info);
    read_cache().profiles.into_iter().find(|p| p.key == key)
}

/// Saves `profile` to the cache, replacing any older one of the same device
/// (same UUID). Failing to write the cache is not an error: the profile is
/// then measured again next time.
pub fn store(info: &DeviceInfo, profile: &DeviceProfile) {
    let Some(path) = cache_path() else { return };
    let mut file = read_cache();
    let uuid = info.uuid_string();
    file.profiles.retain(|p| !p.key.starts_with(&uuid));
    file.profiles.push(profile.clone());
    let write = || -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&file)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    };
    if let Err(e) = write() {
        runlog::note!("note: couldn't save the device speed profile to {}: {e:#}", path.display());
    }
}

/// The profile of `dev`: the cached one, else a new measurement (which is
/// then cached). `None` for a device without GPU timestamps, which can't be
/// measured.
pub fn profile(dev: &Device) -> Result<Option<DeviceProfile>> {
    if !dev.info().timestamps {
        return Ok(None);
    }
    if let Some(p) = cached(dev.info()) {
        return Ok(Some(p));
    }
    let p = measure(dev).with_context(|| format!("measuring the speed of device {} ({})", dev.info().index, dev.info().name))?;
    store(dev.info(), &p);
    Ok(Some(p))
}

/// Times one recording `rounds` times and returns, per dispatch position
/// within a round, the best time in seconds. `record` records one round.
fn best_times(dev: &Device, rounds: usize, per_round: usize, mut record: impl FnMut(&mut gpu::Recorder) -> Result<()>) -> Result<Vec<f64>> {
    let mut rec = dev.recorder()?;
    rec.enable_profiling((rounds * per_round) as u32 + 1)?;
    rec.begin()?;
    for _ in 0..rounds {
        record(&mut rec)?;
    }
    rec.submit_and_wait()?;
    let t = rec.profile_results()?;
    ensure!(t.len() == rounds * per_round, "expected {} timed dispatches, got {}", rounds * per_round, t.len());
    let mut best = vec![f64::MAX; per_round];
    for (i, (_, ns)) in t.iter().enumerate() {
        best[i % per_round] = best[i % per_round].min(ns * 1e-9);
    }
    Ok(best)
}

/// Measures `dev`'s profile (see the module docs). Needs GPU timestamps.
pub fn measure(dev: &Device) -> Result<DeviceProfile> {
    let info = dev.info().clone();
    ensure!(info.timestamps, "device {} ({}) has no GPU timestamps", info.index, info.name);
    let _alone = crate::quiet::measuring();
    let sg = info.subgroup_size;
    let mut k = Kernels::new(dev)?;
    k.tune(dev, GPU_TYPES)?;
    k.tune_q8(dev, GPU_TYPES)?;
    let mk = |bytes: u64| dev.create_buffer(bytes.max(16), MemoryKind::Device);

    // Weights: the largest any probe needs.
    let gemv_shape = |ty: GgmlType| {
        let m = ((24u64 << 20) / ty.row_bytes(K as u64)).max(64) as u32;
        (m, m as usize * K as usize / ty.block_size())
    };
    let w_bytes = kernel_types()
        .map(|ty| {
            let dense = repack::gpu_bytes(ty, (PROBE_ROWS[PROBE_ROWS.len() - 1] * K) as usize / ty.block_size());
            let experts = repack::gpu_bytes(ty, (EXPERTS * EXPERT_ROWS * EXPERT_K) as usize / ty.block_size());
            let gemv = repack::gpu_bytes(ty, gemv_shape(ty).1);
            dense.max(experts).max(gemv) as u64
        })
        .max()
        .unwrap();
    let max_n = *PROBE_TOKENS.last().unwrap();
    // Expert probe: tokens such that each expert gets `n` pairs.
    let expert_tokens = |n: u32| n * EXPERTS / EXPERTS_USED;
    let max_rows = (max_n as u64 * K as u64).max(expert_tokens(max_n) as u64 * EXPERT_K as u64);
    let max_out = (max_n as u64 * PROBE_ROWS[PROBE_ROWS.len() - 1] as u64).max((expert_tokens(max_n) * EXPERTS_USED) as u64 * EXPERT_ROWS as u64);
    let w = mk(w_bytes)?;
    let x = mk(max_rows * 4)?;
    let y = mk(max_out * 4)?;
    let xq = mk(max_rows)?;
    let xs = mk(max_rows / 32 * 8)?;
    let max_pairs = expert_tokens(max_n) * EXPERTS_USED;
    let mut ids_host = dev.create_buffer(max_pairs as u64 * 4, MemoryKind::Host)?;
    let ids_bytes: Vec<u8> = (0..max_pairs).flat_map(|p| (p % EXPERTS).to_le_bytes()).collect();
    ids_host.write(0, &ids_bytes)?;
    let ids = mk(max_pairs as u64 * 4)?;
    let route = mk((EXPERTS + 1 + max_pairs) as u64 * 4)?;
    let dummy = mk(16)?;
    {
        let mut rec = dev.recorder()?;
        rec.begin()?;
        // Any bit pattern will do; a fixed one avoids NaN and infinity in the floats.
        rec.fill(w.whole(), 0x3c003c00)?;
        rec.fill(x.whole(), 0x3c003c00)?;
        rec.copy(ids_host.whole(), ids.whole())?;
        rec.submit_and_wait()?;
    }

    // Warm up: an idle GPU runs at a fraction of its clocks for a while
    // after work arrives. Half a second of the largest dense product.
    {
        let m = PROBE_ROWS[PROBE_ROWS.len() - 1];
        let ty = GgmlType::F16;
        let p = MatParams { m, k: K, n: max_n, d_off: repack::scale_offset_words(ty, (m * K) as usize / ty.block_size()), y_off: 0, y_stride: m, flags: 0, b_off: 0 };
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < 0.5 {
            let mut rec = dev.recorder()?;
            rec.begin()?;
            for _ in 0..4 {
                k.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), dummy.whole(), sg)?;
            }
            rec.submit_and_wait()?;
        }
    }

    let mut read = BTreeMap::new();
    let mut dense = BTreeMap::new();
    let mut expert = BTreeMap::new();
    for ty in kernel_types() {
        // One token: the matrix-vector kernels as tuned.
        let (m, nb) = gemv_shape(ty);
        let p = MatParams { m, k: K, n: 1, d_off: repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m, flags: 0, b_off: 0 };
        let t = best_times(dev, ROUNDS * 2, 1, |rec| k.matmul(rec, ty, w.whole(), p, x.whole(), y.whole(), dummy.whole(), sg))?[0];
        read.insert(ty.name().to_owned(), repack::gpu_bytes(ty, nb) as f64 / t);

        // Prompts: dense products, 8-bit where a load would use it.
        let mut rates = Vec::new();
        for &m in &PROBE_ROWS {
            let nb = (m * K) as usize / ty.block_size();
            let d_off = repack::scale_offset_words(ty, nb);
            for &n in &PROBE_TOKENS {
                let p = MatParams { m, k: K, n, d_off, y_off: 0, y_stride: m, flags: 0, b_off: 0 };
                let t: f64 = match k.q8_for(ty, n, K) {
                    Some(kern) => {
                        let nk = n as u64 * K as u64;
                        best_times(dev, ROUNDS, 2, |rec| {
                            k.quantize_q8(rec, x.slice(0, nk * 4), xq.slice(0, nk), xs.slice(0, nk / 32 * 8), n, K)?;
                            k.matmul_q8(rec, kern, w.whole(), p, xq.slice(0, nk), xs.slice(0, nk / 32 * 8), y.whole(), dummy.whole())
                        })?
                        .iter()
                        .sum()
                    }
                    None => best_times(dev, ROUNDS, 1, |rec| k.matmul(rec, ty, w.whole(), p, x.whole(), y.whole(), dummy.whole(), sg))?[0],
                };
                rates.push((m as f64 * K as f64 * n as f64) / t);
            }
        }
        dense.insert(ty.name().to_owned(), rates);

        // Prompts: expert products, each expert seeing `n` pairs.
        let nb = (EXPERTS * EXPERT_ROWS * EXPERT_K) as usize / ty.block_size();
        let d_off = repack::scale_offset_words(ty, nb);
        let mut rates = Vec::new();
        for &n in &PROBE_TOKENS {
            let tokens = expert_tokens(n);
            let pairs = tokens * EXPERTS_USED;
            let t: f64 = match k.q8_id_for(ty, tokens, EXPERT_K, EXPERTS as usize) {
                Some(kern) => {
                    let nk = tokens as u64 * EXPERT_K as u64;
                    let p = MatIdQ8Params { m: EXPERT_ROWS, k: EXPERT_K, n: tokens, d_off, x_div: EXPERTS_USED, e0: 0, flags: 0, list_off: EXPERTS + 1 };
                    best_times(dev, ROUNDS, 3, |rec| {
                        k.quantize_q8(rec, x.slice(0, nk * 4), xq.slice(0, nk), xs.slice(0, nk / 32 * 8), tokens, EXPERT_K)?;
                        k.moe_sort(rec, ids.whole(), route.whole(), pairs, EXPERTS)?;
                        k.matmul_id_q8(rec, kern, w.whole(), p, xq.slice(0, nk), xs.slice(0, nk / 32 * 8), y.whole(), dummy.whole(), route.whole(), EXPERTS, false)
                    })?
                    .iter()
                    .sum()
                }
                None => {
                    let p = MatIdParams { m: EXPERT_ROWS, k: EXPERT_K, pairs, d_off, x_div: EXPERTS_USED, e0: 0, e1: EXPERTS, flags: 0 };
                    best_times(dev, ROUNDS, 1, |rec| k.matmul_id(rec, ty, w.whole(), p, x.whole(), y.whole(), dummy.whole(), ids.whole(), sg, false))?[0]
                }
            };
            rates.push((EXPERT_ROWS as f64 * EXPERT_K as f64 * pairs as f64) / t);
        }
        expert.insert(ty.name().to_owned(), rates);
    }
    drop((w, x, y, xq, xs, ids, ids_host, route));

    // Prompt attention: 512 queries at positions 512.. over 128-wide heads.
    let attention = match k.flash_prefill_for(128) {
        Some(kern) => {
            let (n_tok, n_head, n_kv, hd, pos0) = (512u32, 32u32, 8u32, 128u64, 512u32);
            let ctx = pos0 + n_tok;
            let q = mk(n_tok as u64 * n_head as u64 * hd * 4)?;
            let kc = mk(n_kv as u64 * ctx as u64 * hd * 2)?;
            let vc = mk(n_kv as u64 * ctx as u64 * hd * 2)?;
            let out = mk(n_tok as u64 * n_head as u64 * hd * 4)?;
            {
                let mut rec = dev.recorder()?;
                rec.begin()?;
                rec.fill(q.whole(), 0)?;
                rec.fill(kc.whole(), 0)?;
                rec.fill(vc.whole(), 0)?;
                rec.submit_and_wait()?;
            }
            let p = FlashPrefillParams {
                n_tok,
                n_head,
                n_kv,
                pos0,
                ctx,
                window: 0,
                has_sink: 0,
                scale: 1.0 / (hd as f32).sqrt(),
                ring: 0,
                kv_len: 0,
            };
            let t = best_times(dev, ROUNDS, 1, |rec| {
                rec.dispatch(kern, &[q.whole(), kc.whole(), vc.whole(), out.whole(), dummy.whole()], p.bytes(), [n_tok.div_ceil(64), n_head, 1])
            })?[0];
            // Each query sees the positions up to its own: q·k and weights·v.
            let seen: u64 = (0..n_tok as u64).map(|i| pos0 as u64 + i + 1).sum();
            (n_head as u64 * hd * 2 * seen) as f64 / t
        }
        None => 0.0,
    };

    // A small kernel's launch and barrier: 200 dependent dispatches.
    let buf = mk(1024)?;
    let sp = ScaleParams { n: 256, s: 1.0, cap: 0.0 };
    let mut times = best_times(dev, 1, 200, |rec| {
        for _ in 0..200 {
            rec.dispatch(&k.scale, &[buf.whole()], sp.bytes(), [1, 1, 1])?;
        }
        Ok(())
    })?;
    times.sort_by(f64::total_cmp);
    let dispatch = times[times.len() / 2];

    // The host's round trip for one submission with one small kernel.
    let mut submit = f64::MAX;
    let mut rec = dev.recorder()?;
    for _ in 0..20 {
        let t = Instant::now();
        rec.begin()?;
        rec.dispatch(&k.scale, &[buf.whole()], sp.bytes(), [1, 1, 1])?;
        rec.submit_and_wait()?;
        submit = submit.min(t.elapsed().as_secs_f64());
    }

    // Hand-offs: copies between VRAM and host memory.
    let bytes = 16u64 << 20;
    let vram = mk(bytes)?;
    let host = dev.create_buffer(bytes, MemoryKind::Host)?;
    let back = dev.create_buffer(bytes, MemoryKind::Readback)?;
    let copy_rate = |rec: &mut gpu::Recorder, src: &Buffer, dst: &Buffer| -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..ROUNDS {
            let t = Instant::now();
            rec.begin()?;
            rec.copy(src.whole(), dst.whole())?;
            rec.submit_and_wait()?;
            best = best.min(t.elapsed().as_secs_f64());
        }
        Ok(bytes as f64 / (best - submit).max(1e-6))
    };
    let host_write = copy_rate(&mut rec, &vram, &back)?;
    let host_read = copy_rate(&mut rec, &host, &vram)?;
    drop(rec);

    Ok(DeviceProfile {
        key: profile_key(&info),
        name: info.name.clone(),
        read,
        dense,
        expert,
        attention,
        dispatch,
        submit,
        host_write,
        host_read,
    })
}
