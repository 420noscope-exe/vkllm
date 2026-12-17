//! Gemma 4 E2B/E4B (per-layer embeddings, and last layers that reuse an
//! earlier layer's KV cache) on the GPU: the same tokens in one batch, in
//! batches of 16 and partly one at a time must agree, also split over two
//! devices, and, given llama.cpp's logits for the same tokens, match those:
//!
//! ```text
//! VKLLM_TEST_GEMMA4_E4B=/path/to/gemma4-e4b.gguf VKLLM_TEST_GEMMA4_E4B_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
//!     [VKLLM_TEST_GEMMA4_E4B_DRAFT=/path/to/draft.gguf] cargo test --release -p engine --test gemma4_e4b -- --nocapture --test-threads 1
//! ```
//!
//! The reference folder holds `ids.txt` (comma-separated token ids) and
//! `logits.bin` (llama.cpp's f32 logits after the last of them), and
//! optionally `ids_long.txt` and `logits_long.bin` for a prompt longer than
//! the sliding window plus a batch, so that the sliding-window layers' ring
//! caches wrap. With `prompt.txt` (and `prompt_long.txt`) beside them, the
//! text llama.cpp tokenized into those ids, vkllm's tokenizer must give the
//! same ids. With `greedy.txt` (and `greedy_long.txt`), llama.cpp's greedy
//! continuation of the prompt, vkllm's must start with the same tokens (at
//! least the first `VKLLM_TEST_GREEDY_MIN` of them, default all). Without a
//! reference folder, 300 tokens of a fixed pattern only check the batches
//! against each other.
//!
//! The first test runs twice: with the 8-bit prompt matmuls (`VKLLM_INT8=1`,
//! skipped where the device has no 8-bit dot product) and with the float
//! ones (`VKLLM_INT8=0`), whose batches of every size take the same path,
//! so only that run compares batch sizes against each other. With two
//! devices in `VKLLM_TEST_DEVICES`, the float run also loads the model split
//! over both, once with the boundary before the cache-sharing layers' sources
//! (the second device computes its per-layer inputs from the host's copy of
//! the embeddings) and once with it among the sharing layers (the loader
//! moves it back to the first source). With the draft model, greedy
//! generation with drafts must give the same tokens as without, and, given
//! `VKLLM_TEST_GEMMA4_E4B_DRAFT_REF`, a folder of llama.cpp draft runs
//! (`<name>.log` with lines `IDS n: <ids>`, `NEXT <id>` and `DRAFTS: <ids>`,
//! and `<name>.draft_logits.bin`, the f32 logits of each draft step, from a
//! driver that runs llama.cpp's `gemma4-assistant` as
//! `common/speculative.cpp` does), the draft's steps must match those.

use std::path::{Path, PathBuf};

use engine::generate::{GenerateParams, generate};
use engine::{LoadOptions, Model};

fn read_ids(p: &Path) -> Vec<u32> {
    std::fs::read_to_string(p).unwrap().split(',').filter_map(|s| s.trim().parse().ok()).collect()
}

fn read_logits(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

/// Compares two logit vectors: the same best token, every logit within
/// `tol` of the reference's range and the mean difference within a fifth
/// of that.
fn report(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert!(close(name, got, want, tol), "{name}: a different best token");
}

/// [`report`] without the best-token check: whether the best tokens agree.
fn close(name: &str, got: &[f32], want: &[f32], tol: f32) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: vocabulary sizes differ");
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let mean_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).sum::<f32>() / got.len() as f32;
    eprintln!(
        "  {name}: max |diff| {max_err:.4}, mean {mean_err:.4} over a logit range of {range:.1}; argmax {} vs {}",
        argmax(got),
        argmax(want)
    );
    assert!(got.iter().all(|v| v.is_finite()), "{name}: non-finite logits");
    assert!(max_err < tol * range, "{name}: logits diverge");
    assert!(mean_err < tol / 5.0 * range, "{name}: logits diverge on average");
    argmax(got) == argmax(want)
}

/// Greedy-decodes `want.len()` tokens after the cached prompt whose last
/// logits are `logits`, and checks that at least the first `min` are
/// `want`'s (llama.cpp's), up to and including the reply's end
/// (`<turn|>`): past it both runs go on with tokens no one would generate,
/// so they may part there.
fn greedy(model: &mut Model, name: &str, logits: &[f32], want: &[u32], min: usize) {
    let end = want.iter().position(|&t| model.tokenizer.is_eog(t)).map_or(want.len(), |i| i + 1);
    let want = &want[..end];
    let mut got = vec![argmax(logits) as u32];
    while got.len() < want.len() {
        let next = argmax(model.eval(&got[got.len() - 1..]).unwrap()) as u32;
        got.push(next);
    }
    let same = got.iter().zip(want).take_while(|(a, b)| a == b).count();
    eprintln!("  {name}: {same} of {} tokens as llama.cpp: {:?}", want.len(), model.tokenizer.decode(&got, true));
    assert!(same >= min.min(want.len()), "{name}: a different greedy continuation from llama.cpp's after {same} tokens");
}

struct Setup {
    path: PathBuf,
    reference: Option<PathBuf>,
    devices: Vec<usize>,
    greedy_min: usize,
}

fn setup() -> Option<Setup> {
    let Some(path) = std::env::var_os("VKLLM_TEST_GEMMA4_E4B").map(PathBuf::from) else {
        eprintln!("skipping: set VKLLM_TEST_GEMMA4_E4B to a Gemma 4 E2B or E4B GGUF");
        return None;
    };
    Some(Setup {
        path,
        reference: std::env::var_os("VKLLM_TEST_GEMMA4_E4B_REF").map(PathBuf::from),
        devices: std::env::var("VKLLM_TEST_DEVICES").map_or(Vec::new(), |v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect()),
        greedy_min: std::env::var("VKLLM_TEST_GREEDY_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
    })
}

#[test]
fn gemma4_e4b_matches_itself_and_llama_cpp() {
    let Some(s) = setup() else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let tokens = match &s.reference {
        Some(dir) => read_ids(&dir.join("ids.txt")),
        None => (0..300u32).map(|i| (i * 7919 + 13) % 200_000 + 50).collect(),
    };
    let n = tokens.len();
    assert!(n > 8, "need more than 8 tokens");
    let long = s.reference.as_ref().map(|d| d.join("ids_long.txt")).filter(|p| p.exists()).map(|p| read_ids(&p));
    let load = |split: Option<Vec<f32>>| {
        let opts = LoadOptions { n_ctx: 8192, n_batch: 512, devices: s.devices.clone(), split, ..Default::default() };
        Model::load(&inst, &s.path, &opts).unwrap()
    };

    for int8 in ["1", "0"] {
        // SAFETY: this file's tests run one at a time (--test-threads 1) and read the variable at load.
        unsafe { std::env::set_var("VKLLM_INT8", int8) };
        let mut model = load(None);
        assert!(model.hp.n_embd_per_layer > 0 && model.hp.n_layer_kv < model.hp.n_layer, "not an E2B/E4B model");
        let float = int8 == "0";
        if !float && !model.shards().iter().all(|s| s.device.int8_dot.0) {
            eprintln!("no 8-bit dot product here: float matmuls only");
            continue;
        }
        eprintln!(
            "{} ({} matmuls): layers per device {:?}",
            s.path.display(),
            if float { "float" } else { "8-bit" },
            model.shards().iter().map(|s| s.layers.clone()).collect::<Vec<_>>()
        );

        if let (Some(dir), false) = (&s.reference, float) {
            for (text, ids) in [("prompt.txt", "ids.txt"), ("prompt_long.txt", "ids_long.txt")] {
                if let Ok(text) = std::fs::read_to_string(dir.join(text)) {
                    let want = read_ids(&dir.join(ids));
                    let got = model.tokenizer.encode(&text, false, true);
                    let first = got.iter().zip(&want).position(|(a, b)| a != b);
                    assert!(first.is_none() && got.len() == want.len(), "{ids}: vkllm tokenizes differently from llama.cpp (first difference at {first:?})");
                    eprintln!("  {ids}: {} tokens, same as llama.cpp", got.len());
                }
            }
        }

        let whole = model.eval(&tokens).unwrap().to_vec();
        if let Some(dir) = &s.reference {
            report("one batch vs llama.cpp", &whole, &read_logits(&dir.join("logits.bin")), 0.05);
            if dir.join("greedy.txt").exists() {
                greedy(&mut model, "greedy continuation", &whole, &read_ids(&dir.join("greedy.txt")), s.greedy_min);
            }
        }

        if float {
            // A short rewind keeps the cache.
            assert_eq!(model.truncate(n - 3), n - 3, "a short rewind keeps the cache");
            let again = model.eval(&tokens[n - 3..]).unwrap().to_vec();
            report("after a rewind vs one batch", &again, &whole, 0.02);

            model.truncate(0);
            let mut by16 = Vec::new();
            for c in tokens.chunks(16) {
                by16 = model.eval(c).unwrap().to_vec();
            }
            report("batches of 16 vs one batch", &by16, &whole, 0.02);

            model.truncate(0);
            model.eval(&tokens[..n - 8]).unwrap();
            let mut steps = Vec::new();
            for &t in &tokens[n - 8..] {
                steps = model.eval(&[t]).unwrap().to_vec();
            }
            report("last 8 one at a time vs one batch", &steps, &whole, 0.02);
        }

        let long_whole = match (&s.reference, &long) {
            (Some(dir), Some(long)) => {
                model.truncate(0);
                let got = model.eval(long).unwrap().to_vec();
                report("long prompt vs llama.cpp", &got, &read_logits(&dir.join("logits_long.bin")), 0.05);
                if dir.join("greedy_long.txt").exists() {
                    greedy(&mut model, "long prompt greedy continuation", &got, &read_ids(&dir.join("greedy_long.txt")), s.greedy_min);
                }
                Some(got)
            }
            _ => None,
        };
        drop(model);

        if float && s.devices.len() >= 2 {
            let n_layer_kv;
            {
                let m = load(None);
                n_layer_kv = m.hp.n_layer_kv;
            }
            // 1:3 puts the boundary before the sources (the second device
            // builds its per-layer inputs from the host's x0); 3:1 puts it
            // among the sharing layers, which the loader moves back.
            for split in [vec![1.0, 3.0], vec![3.0, 1.0]] {
                let mut model = load(Some(split.clone()));
                let ranges: Vec<_> = model.shards().iter().map(|s| s.layers.clone()).collect();
                eprintln!("split {split:?}: layers per device {ranges:?}");
                assert!(ranges.len() >= 2, "split {split:?}: expected two devices");
                assert!(ranges.last().unwrap().start <= n_layer_kv - 2, "split {split:?}: the sharing layers' sources are on another device");
                let got = model.eval(&tokens).unwrap().to_vec();
                report(&format!("split {split:?} vs one device"), &got, &whole, 0.02);
                if let Some(want) = &long_whole {
                    // Longer than a micro-batch: pipelined across the devices.
                    model.truncate(0);
                    let got = model.eval(long.as_ref().unwrap()).unwrap().to_vec();
                    report(&format!("split {split:?}, long prompt vs one device"), &got, want, 0.02);
                }
            }
        }
    }
    unsafe { std::env::remove_var("VKLLM_INT8") };
}

/// Greedy output after `tokens`, `n` tokens at most, with the prompt run
/// the way generation with drafts runs it: all but its last token, then the
/// last token alone (see `qwen35_mtp.rs`).
fn plain_greedy(model: &mut Model, tokens: &[u32], n: usize) -> Vec<u32> {
    model.truncate(0);
    let k = tokens.len();
    model.eval(&tokens[..k - 1]).unwrap();
    let mut logits = model.eval(&tokens[k - 1..]).unwrap().to_vec();
    let mut out = tokens.to_vec();
    while out.len() < k + n {
        let t = argmax(&logits) as u32;
        if model.tokenizer.is_eog(t) {
            break;
        }
        out.push(t);
        logits = model.eval(&[t]).unwrap().to_vec();
    }
    out
}

#[test]
fn gemma4_e4b_drafts_keep_the_output() {
    let Some(s) = setup() else { return };
    let Some(draft) = std::env::var_os("VKLLM_TEST_GEMMA4_E4B_DRAFT").map(PathBuf::from) else {
        eprintln!("skipping: set VKLLM_TEST_GEMMA4_E4B_DRAFT to the model's gemma4-assistant GGUF");
        return;
    };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let opts = LoadOptions { n_ctx: 4096, n_batch: 512, devices: s.devices.clone(), draft: Some(draft.clone()), ..Default::default() };
    let mut model = Model::load(&inst, &s.path, &opts).unwrap();
    model.load_draft(&draft).unwrap();
    // A prompt with a reply long enough to draft on (the reference folder's
    // short prompt is answered in one word).
    let tokens = model.tokenizer.encode("<bos><|turn>user\nWrite a short poem about the sea.<turn|>\n<|turn>model\n", false, true);
    let run = |model: &mut Model, draft: usize, fixed: bool| {
        let mut p = GenerateParams { num_predict: Some(96), draft: Some(draft), draft_fixed: fixed, ..Default::default() };
        p.sampler.temperature = 0.0;
        p.sampler.repeat_penalty = 1.0;
        model.truncate(0);
        let g = generate(model, &tokens, &p, &mut |_| true).unwrap();
        eprintln!(
            "  draft {draft}{}: {} tokens in {:.0} ms, {} of {} drafts accepted",
            if fixed { "" } else { " (tuned)" },
            g.stats.gen_tokens,
            g.stats.gen_time.as_secs_f64() * 1e3,
            g.stats.accepted,
            g.stats.drafted
        );
        (g.context, g.stats.accepted, g.stats.drafted)
    };
    run(&mut model, 0, true);
    let plain = plain_greedy(&mut model, &tokens, 96);
    eprintln!("  {:?}", model.tokenizer.decode(&plain[tokens.len()..], true));
    // Up to 6 as the draft-length tuner picks them (first, while it has
    // measured nothing: it starts at 6, then tries fewer), then fixed counts.
    for (d, fixed) in [(6, false), (1, true), (3, true), (6, true)] {
        let (spec, accepted, drafted) = run(&mut model, d, fixed);
        let diff = plain.iter().zip(&spec).position(|(a, b)| a != b);
        assert!(diff.is_none() && plain.len() == spec.len(), "drafting {d} (fixed: {fixed}) changed the output (first at {diff:?})");
        assert!(accepted > 0, "drafting {d}: no draft accepted out of {drafted}");
    }
}

#[test]
fn gemma4_e4b_draft_matches_llama_cpp() {
    let Some(s) = setup() else { return };
    let (Some(draft), Some(dir)) = (
        std::env::var_os("VKLLM_TEST_GEMMA4_E4B_DRAFT").map(PathBuf::from),
        std::env::var_os("VKLLM_TEST_GEMMA4_E4B_DRAFT_REF").map(PathBuf::from),
    ) else {
        eprintln!("skipping: set VKLLM_TEST_GEMMA4_E4B_DRAFT and VKLLM_TEST_GEMMA4_E4B_DRAFT_REF");
        return;
    };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let opts = LoadOptions { n_ctx: 8192, n_batch: 512, devices: s.devices.clone(), draft: Some(draft.clone()), ..Default::default() };
    let mut model = Model::load(&inst, &s.path, &opts).unwrap();
    model.load_draft(&draft).unwrap();
    let mut logs: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "log")).collect();
    logs.sort();
    assert!(!logs.is_empty(), "no <name>.log in {}", dir.display());
    for log_path in logs {
        let name = log_path.file_stem().unwrap().to_string_lossy().into_owned();
        let log = std::fs::read_to_string(&log_path).unwrap();
        let ids = |prefix: &str| -> Vec<u32> {
            let line = log.lines().find(|l| l.starts_with(prefix)).unwrap_or_else(|| panic!("{name}: no {prefix} line"));
            line.split(':').nth(1).unwrap_or(&line[prefix.len()..]).split_whitespace().map(|v| v.parse().unwrap()).collect()
        };
        let (tokens, next, drafts) = (ids("IDS"), ids("NEXT ")[0], ids("DRAFTS"));
        let want = read_logits(&dir.join(format!("{name}.draft_logits.bin")));
        let n = tokens.len();
        let n_vocab = want.len() / drafts.len();
        model.truncate(0);
        model.eval(&tokens[..n - 1]).unwrap();
        let got_next = model.verify_rows(&tokens[n - 1..], 1).unwrap()[0][0].0;
        assert_eq!(got_next, next, "{name}: the model's next token differs from llama.cpp's");
        model.draft_seed(0).unwrap();
        let mut tok = next;
        for (step, &d) in drafts.iter().enumerate() {
            tok = model.draft_next(tok, n).unwrap();
            let got = model.draft_logits().unwrap();
            let want = &want[step * n_vocab..(step + 1) * n_vocab];
            if !close(&format!("{name} ({n} tokens), draft {step}"), &got, want, 0.05) {
                // A near-tie in llama.cpp's logits may go the other way here;
                // the drafts part after that.
                let gap = want[d as usize] - want[tok as usize];
                assert!(gap < 0.5, "{name}: draft {step} is {tok}, llama.cpp's {d}, {gap:.2} better there");
                eprintln!("  {name}: a near-tie at draft {step} ({gap:.2} apart in llama.cpp's logits)");
                break;
            }
            assert_eq!(tok, d, "{name}: draft {step} differs from llama.cpp's");
        }
    }
}
