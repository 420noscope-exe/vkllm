//! Qwen 4 (`qwen4exp`: hyper-connections, Gated DeltaNet, QSA, Engram) on
//! the GPU: the same tokens in one batch, in batches of 16 and partly one at
//! a time must agree (the recurrent states and the Engram history carry
//! across batches), and, given llama.cpp's logits for the same tokens, match
//! those:
//!
//! ```text
//! VKLLM_TEST_QWEN4=/path/to/qwen4.gguf VKLLM_TEST_QWEN4_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
//!     cargo test --release -p engine --test qwen4 -- --nocapture
//! ```
//!
//! The reference folder holds `ids.txt` (comma-separated token ids) and
//! `logits.bin` (llama.cpp's f32 logits after the last of them), and
//! optionally `ids_long.txt` and `logits_long.bin` for a prompt past 2048
//! tokens, where QSA picks blocks instead of attending to everything. With
//! `prompt.txt` (and `prompt_long.txt`) beside them, the text llama.cpp
//! tokenized into those ids, vkllm's tokenizer must give the same ids. With
//! `greedy.txt` (and `greedy_long.txt`), llama.cpp's greedy continuation of
//! the prompt, vkllm's greedy continuation must be the same tokens.
//! Without a reference folder, 300 tokens of a fixed pattern only check the
//! batches against each other.
//!
//! The test runs twice: with the 8-bit prompt matmuls (`VKLLM_INT8=1`,
//! skipped where the device has no 8-bit dot product) and with the float ones
//! (`VKLLM_INT8=0`), whose batches of every size take the same path, so only
//! that run compares batch sizes against each other.
//!
//! The logits are compared to llama.cpp loosely: this model amplifies
//! rounding. vkllm's own 8-bit and float paths differ by up to a tenth of
//! the logit range on the same prompt, about as much as either differs from
//! llama.cpp's CPU run, while all three pick the same tokens.

use std::path::{Path, PathBuf};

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
    assert_eq!(argmax(got), argmax(want), "{name}: a different best token");
    assert!(max_err < tol * range, "{name}: logits diverge");
    assert!(mean_err < tol / 5.0 * range, "{name}: logits diverge on average");
}

/// Greedy-decodes `want.len()` tokens after the cached prompt whose last
/// logits are `logits`, and checks they are `want` (llama.cpp's).
fn greedy(model: &mut Model, name: &str, logits: &[f32], want: &[u32]) {
    let mut got = vec![argmax(logits) as u32];
    while got.len() < want.len() {
        let next = argmax(model.eval(&got[got.len() - 1..]).unwrap()) as u32;
        got.push(next);
    }
    eprintln!("  {name}: {:?}", model.tokenizer.decode(&got, true));
    assert_eq!(got, want, "{name}: a different greedy continuation from llama.cpp's");
}

#[test]
fn qwen4_matches_itself_and_llama_cpp() {
    let Some(path) = std::env::var_os("VKLLM_TEST_QWEN4").map(PathBuf::from) else {
        eprintln!("skipping: set VKLLM_TEST_QWEN4 to a qwen4exp GGUF");
        return;
    };
    let reference = std::env::var_os("VKLLM_TEST_QWEN4_REF").map(PathBuf::from);
    let devices: Vec<usize> = std::env::var("VKLLM_TEST_DEVICES").map_or(Vec::new(), |v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect());
    let inst = engine::gpu::Instance::new(false).unwrap();
    let tokens = match &reference {
        Some(dir) => read_ids(&dir.join("ids.txt")),
        None => (0..300u32).map(|i| (i * 7919 + 13) % 200_000 + 50).collect(),
    };
    let n = tokens.len();
    assert!(n > 24, "need more than 24 tokens");
    let long = reference.as_ref().map(|d| d.join("ids_long.txt")).filter(|p| p.exists()).map(|p| read_ids(&p));

    // First with the 8-bit prompt matmuls (where the device has them), then
    // with the float ones, where batches of every size take the same path
    // and must agree closely.
    for int8 in ["1", "0"] {
        // SAFETY: this file's one test is the only reader, and it reads the variable at load.
        unsafe { std::env::set_var("VKLLM_INT8", int8) };
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 4096, n_batch: 512, devices: devices.clone(), ..Default::default() }).unwrap();
        assert_eq!(model.hp.arch, engine::arch::Arch::Qwen4);
        let float = int8 == "0";
        if !float && !model.shards().iter().all(|s| s.device.int8_dot.0) {
            eprintln!("no 8-bit dot product here: float matmuls only");
            continue;
        }
        eprintln!("{} ({} matmuls): layers per device {:?}", path.display(), if float { "float" } else { "8-bit" }, model.shards().iter().map(|s| s.layers.clone()).collect::<Vec<_>>());

        if let (Some(dir), false) = (&reference, float) {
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
        if let Some(dir) = &reference {
            report("one batch vs llama.cpp", &whole, &read_logits(&dir.join("logits.bin")), 0.2);
            if dir.join("greedy.txt").exists() {
                greedy(&mut model, "greedy continuation", &whole, &read_ids(&dir.join("greedy.txt")));
            }
        }

        if float {
            // The recurrent state can't step back: any rewind starts over.
            assert_eq!(model.truncate(n - 1), 0, "a rewind must clear the cache");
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

        // Past 2048 positions QSA keeps only each query's best blocks.
        if let (Some(dir), Some(long)) = (&reference, &long) {
            assert!(long.len() > 2048 + 64, "ids_long.txt should run well past 2048 tokens");
            model.truncate(0);
            let got = model.eval(long).unwrap().to_vec();
            report("long prompt vs llama.cpp", &got, &read_logits(&dir.join("logits_long.bin")), 0.2);
            if dir.join("greedy_long.txt").exists() {
                greedy(&mut model, "long prompt greedy continuation", &got, &read_ids(&dir.join("greedy_long.txt")));
            }
            if float {
                // The same, with the last 16 positions decoded one at a time (the scores path for single queries).
                model.truncate(0);
                model.eval(&long[..long.len() - 16]).unwrap();
                let mut last = Vec::new();
                for &t in &long[long.len() - 16..] {
                    last = model.eval(&[t]).unwrap().to_vec();
                }
                report("long prompt, last 16 one at a time", &last, &got, 0.02);
            }
        }
    }
}
