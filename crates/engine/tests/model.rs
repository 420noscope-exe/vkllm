//! End-to-end numerical checks on downloaded models (skipped when absent):
//! GPU logits vs. the CPU reference, and batched vs. token-by-token runs.

use engine::{LoadOptions, Model, NoRoom, Sharing};

/// GPU memory usage is process-wide, so these tests must not overlap.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn model_path(name: &str) -> Option<std::path::PathBuf> {
    let store = registry::Store::open_default().ok()?;
    let m = store.get(&registry::ModelName::parse(name).ok()?).ok()??;
    m.model_path(&store).ok()
}

fn compare(name: &str, got: &[f32], want: &[f32]) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    eprintln!("{name}: max |diff| {max_err:.4} over a logit range of {range:.1}; argmax {} vs {}", argmax(got), argmax(want));
    assert!(max_err < 0.02 * range, "{name}: logits diverge");
    assert_eq!(argmax(got), argmax(want), "{name}: different top token");
}

#[test]
fn gpu_matches_cpu_reference() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let inst = engine::gpu::Instance::new(false).unwrap();
    for name in ["smollm2:135m", "qwen2.5:0.5b", "qwen3:0.6b", "tinyllama", "gemma3:270m"] {
        let Some(path) = model_path(name) else {
            eprintln!("skipping {name}: not downloaded");
            continue;
        };
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 64, n_batch: 16, ..Default::default() }).unwrap();
        let tokens = model.tokenizer.encode("The capital of France is", true, false);
        let gpu = model.eval(&tokens).unwrap().to_vec();
        let f = gguf::GgufFile::open(&path).unwrap();
        let cpu = engine::reference::last_logits(&f, &model.hp, &tokens).unwrap();
        compare(name, &gpu, &cpu);

        // One token at a time (matrix-vector path, split attention) must agree with the batch.
        model.truncate(0);
        let mut last = Vec::new();
        for &t in &tokens {
            last = model.eval(&[t]).unwrap().to_vec();
        }
        compare(&format!("{name} (token by token)"), &last, &gpu);
    }
}

#[test]
fn unloading_returns_all_vram() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = model_path("qwen2.5:0.5b").or_else(|| model_path("smollm2:135m")) else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let infos = inst.devices().unwrap();
    let info = infos.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()).unwrap_or(&infos[0]);
    if !info.has_memory_budget {
        eprintln!("no VK_EXT_memory_budget; skipping");
        return;
    }
    // A separate device handle just for reading the (process-wide) heap usage.
    let probe = engine::gpu::Device::new(&inst, info).unwrap();
    let used = || probe.heaps().iter().map(|h| h.usage).sum::<u64>();
    let baseline = used();
    for round in 0..3 {
        let mut model = Model::load(&inst, &path, &LoadOptions { devices: vec![info.index], n_ctx: 512, ..Default::default() }).unwrap();
        let toks = model.tokenizer.encode("hello", true, false);
        model.eval(&toks).unwrap();
        let loaded = used();
        drop(model);
        let after = used();
        eprintln!("round {round}: baseline {} MiB, loaded {} MiB, after drop {} MiB", baseline >> 20, loaded >> 20, after >> 20);
        assert!(loaded > baseline + (100 << 20), "model memory not visible in the budget");
        assert!(after <= baseline + (4 << 20), "VRAM not returned after dropping the model");
    }
}

/// Two models on the same devices, each on a thread of its own, compute what
/// each computes alone; and one that doesn't fit beside the other says so and
/// leaves nothing behind.
#[test]
fn two_models_at_the_same_time() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let found: Vec<_> = ["qwen2.5:0.5b", "gemma3:270m", "smollm2:135m", "qwen3.5:0.8b"].into_iter().filter_map(|n| Some((n, model_path(n)?))).collect();
    let [(a, path_a), .., (b, path_b)] = &found[..] else {
        eprintln!("skipping: needs two small models");
        return;
    };
    let inst = engine::gpu::Instance::new(false).unwrap();
    // One at a time, then in one batch: single tokens take other kernels.
    let run = |m: &mut Model| {
        m.truncate(0);
        let tokens = m.tokenizer.encode("The capital of France is Paris. The capital of Italy is", true, false);
        let one = tokens.iter().map(|&t| m.eval(&[t]).unwrap().to_vec()).next_back().unwrap();
        m.truncate(0);
        (one, m.eval(&tokens).unwrap().to_vec())
    };
    let options = |sharing: Sharing| LoadOptions { n_ctx: 512, allow_host_memory: false, sharing, ..Default::default() };
    let mut first = Model::load(&inst, path_a, &options(Sharing { models: 2, ..Default::default() })).unwrap();
    let beside = Sharing { models: 2, others: 1, busy: first.device_shares() };
    assert!((beside.busy.iter().map(|b| b.1).sum::<f64>() - 1.0).abs() < 1e-6);
    let alone_a = run(&mut first);

    // The second loads while the first computes.
    let mut second = std::thread::scope(|s| {
        let t = s.spawn(|| Model::load(&inst, path_b, &options(beside.clone())).unwrap());
        while !t.is_finished() {
            assert!(run(&mut first) == alone_a, "{a} changed while {b} loaded");
        }
        t.join().unwrap()
    });
    let alone_b = run(&mut second);
    std::thread::scope(|s| {
        s.spawn(|| (0..20).for_each(|i| assert!(run(&mut first) == alone_a, "{a} beside {b}, round {i}")));
        s.spawn(|| (0..20).for_each(|i| assert!(run(&mut second) == alone_b, "{b} beside {a}, round {i}")));
    });
    drop(second);

    // A context that no device holds, which a model alone would put in system memory.
    let huge = LoadOptions { n_ctx: 1 << 28, allow_host_memory: true, ..options(beside) };
    let err = Model::load(&inst, path_b, &huge).err().expect("doesn't fit");
    eprintln!("{err:#}");
    assert!(err.downcast_ref::<NoRoom>().is_some(), "{err:#}");
    assert!(run(&mut first) == alone_a);
}

/// The GPU's penalized top-k candidates match a CPU selection over the full logits.
#[test]
fn gpu_top_k_matches_full_logits() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = model_path("qwen2.5:0.5b").or_else(|| model_path("smollm2:135m")) else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 64, n_batch: 16, ..Default::default() }).unwrap();
    let tokens = model.tokenizer.encode("The capital of France is Paris. The capital of Italy is", true, false);
    let logits = model.eval(&tokens).unwrap().to_vec();
    let pen = engine::sampler::Penalties {
        counts: tokens.iter().take(9).enumerate().map(|(i, &t)| (t, 1 + i as u32 % 3)).collect::<std::collections::BTreeMap<_, _>>().into_iter().collect(),
        repeat: 1.3,
        frequency: 0.2,
        presence: 0.1,
    };
    let mut want: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
    for &(t, c) in &pen.counts {
        let e = &mut want[t as usize].1;
        if *e > 0.0 { *e /= pen.repeat } else { *e *= pen.repeat }
        *e -= c as f32 * pen.frequency + pen.presence;
    }
    want.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    for k in [1usize, 40, 256] {
        model.truncate(0);
        let got = model.eval_top(&tokens, k, &pen).unwrap().to_vec();
        assert_eq!(got.len(), k);
        // Same tokens in the same order; the logits match to rounding (the
        // GPU may fuse the penalty arithmetic).
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g.1 - w.1).abs() < 1e-4, "k={k} #{i}: {g:?} vs {w:?}");
            if i + 1 < k && (want[i + 1].1 - w.1).abs() > 1e-4 {
                assert_eq!(g.0, w.0, "k={k} #{i}");
            }
        }
        eprintln!("top-{k}: best {:?}", got[0]);
    }
}

/// Two devices with every step split into many submissions give the same
/// logits as one device (the second device's commands are recorded before its
/// input arrives, so none of its work may start early).
#[test]
fn split_steps_across_devices() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = model_path("qwen2.5:0.5b").or_else(|| model_path("smollm2:135m")) else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let usable: Vec<usize> = inst.devices().unwrap().iter().filter(|d| d.unsupported.is_none()).map(|d| d.index).collect();
    if usable.len() < 2 {
        eprintln!("needs two devices; skipping");
        return;
    }
    let opts = |devices: Vec<usize>| LoadOptions { devices, n_ctx: 64, n_batch: 32, ..Default::default() };
    let mut one = Model::load(&inst, &path, &opts(vec![usable[0]])).unwrap();
    let tokens = one.tokenizer.encode("The capital of France is Paris. The capital of Italy is Rome. The capital of", true, false);
    let want = one.eval(&tokens).unwrap().to_vec();
    drop(one);
    let mut two = Model::load(&inst, &path, &opts(usable[..2].to_vec())).unwrap();
    two.set_submit_flops(1);
    let got = two.eval(&tokens).unwrap().to_vec();
    compare("two devices, split steps", &got, &want);
    let next = two.eval(&[tokens[3]]).unwrap().to_vec();
    let mut one = Model::load(&inst, &path, &opts(vec![usable[0]])).unwrap();
    one.eval(&tokens).unwrap();
    compare("two devices, split steps (next token)", &next, &one.eval(&[tokens[3]]).unwrap().to_vec());
}

/// A long prompt, then an unrelated one (which keeps the first cache aside),
/// then the first again: its cache comes back from the snapshot and the
/// logits match the original run.
#[test]
fn cache_snapshots_restore_exactly() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = model_path("qwen2.5:0.5b").or_else(|| model_path("smollm2:135m")) else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 2048, ..Default::default() }).unwrap();
    let long: String = (0..60).map(|i| format!("Tool {i}: looks up record number {i} in the archive. ")).collect();
    let a = model.tokenizer.encode(&format!("{long}\nQuestion: what does tool 7 do?"), true, false);
    let b = model.tokenizer.encode("Write a title for this chat.", true, false);
    assert!(a.len() > 600);

    let run = |model: &mut Model, p: &[u32]| -> (usize, Vec<f32>) {
        let common = model.reuse_prefix(p).unwrap().min(p.len() - 1);
        model.truncate(common);
        (common, model.eval(&p[common..]).unwrap().to_vec())
    };
    let (c0, first) = run(&mut model, &a);
    assert_eq!(c0, 0);
    let (c1, _) = run(&mut model, &b);
    assert!(c1 < 5, "unrelated prompt shares {c1} tokens");
    let (c2, again) = run(&mut model, &a);
    assert_eq!(c2, a.len() - 1, "the first prompt's cache was not restored");
    compare("restored from snapshot", &again, &first);
    // And the second prompt's cache, saved on the way back, comes back too (it is short: not kept).
    let (c3, _) = run(&mut model, &b);
    assert!(c3 < 5);
}

/// Prompt attention over several batches (keys from earlier batches in the
/// cache) agrees with the token-by-token path.
#[test]
fn long_prompt_in_batches_matches_token_by_token() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let inst = engine::gpu::Instance::new(false).unwrap();
    for name in ["qwen2.5:0.5b", "qwen3:0.6b", "smollm2:135m"] {
        let Some(path) = model_path(name) else { continue };
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 512, n_batch: 64, ..Default::default() }).unwrap();
        let text: String = (0..40).map(|i| format!("Item {i} is stored on shelf {}. ", i * 7 % 13)).collect();
        let tokens = model.tokenizer.encode(&format!("{text}Which shelf holds item 12?"), true, false);
        assert!(tokens.len() > 200, "{}", tokens.len());
        let batched = model.eval(&tokens).unwrap().to_vec();
        model.truncate(0);
        let mut last = Vec::new();
        for &t in &tokens {
            last = model.eval(&[t]).unwrap().to_vec();
        }
        compare(&format!("{name} ({} tokens in batches of 64)", tokens.len()), &batched, &last);
    }
}
