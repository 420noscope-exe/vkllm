//! MiniCPM5 (1B: the `llama` graph with 128-wide heads, wider than
//! `n_embd / n_head`, a `llama-bpe` vocabulary of 130,560 tokens and an
//! untied output matrix) against llama.cpp:
//!
//! ```text
//! VKLLM_TEST_MINICPM5=/path/to/minicpm5.gguf VKLLM_TEST_MINICPM5_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
//!     cargo test --release -p engine --test minicpm5 -- --nocapture
//! ```
//!
//! The reference folder holds `prompt.txt` and `prompt_long.txt` (chat
//! prompts in MiniCPM5's template), `ids.txt` and `ids_long.txt`
//! (llama.cpp's tokens for them, comma-separated), `logits.bin` and
//! `logits_long.bin` (llama.cpp's f32 logits after the last token) and
//! `greedy.txt` and `greedy_long.txt` (llama.cpp's greedy continuations).
//! The tokenizer test needs no GPU. On the GPU, the prompt in one batch, in
//! batches of 16 and partly one at a time must agree, the logits must match
//! llama.cpp's and the greedy continuation must start with the same tokens
//! (at least the first `VKLLM_TEST_GREEDY_MIN`, default all: a near-tie
//! between two tokens can flip with rounding, after which the texts part).
//! The GPU test runs with the 8-bit prompt matmuls (`VKLLM_INT8=1`, skipped
//! where the device has no 8-bit dot product) and the float ones (`VKLLM_INT8=0`).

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

fn env_paths() -> Option<(PathBuf, PathBuf)> {
    let model = std::env::var_os("VKLLM_TEST_MINICPM5").map(PathBuf::from);
    let reference = std::env::var_os("VKLLM_TEST_MINICPM5_REF").map(PathBuf::from);
    if model.is_none() || reference.is_none() {
        eprintln!("skipping: set VKLLM_TEST_MINICPM5 to MiniCPM5's GGUF and VKLLM_TEST_MINICPM5_REF to a reference folder");
    }
    Some((model?, reference?))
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
/// logits are `logits`, and checks that at least the first `min` are
/// `want`'s (llama.cpp's).
fn greedy(model: &mut Model, name: &str, logits: &[f32], want: &[u32], min: usize) {
    let mut got = vec![argmax(logits) as u32];
    while got.len() < want.len() {
        let next = argmax(model.eval(&got[got.len() - 1..]).unwrap()) as u32;
        got.push(next);
    }
    let same = got.iter().zip(want).take_while(|(a, b)| a == b).count();
    eprintln!("  {name}: {same} of {} tokens as llama.cpp: {:?}", want.len(), model.tokenizer.decode(&got, true));
    assert!(same >= min.min(want.len()), "{name}: a different greedy continuation from llama.cpp's after {same} tokens");
}

#[test]
fn minicpm5_tokenizer_matches_llama_cpp() {
    let Some((path, dir)) = env_paths() else { return };
    let f = gguf::GgufFile::open(&path).unwrap();
    let tok = engine::tokenizer::Tokenizer::from_gguf(&f).unwrap();
    for (text, ids) in [("prompt.txt", "ids.txt"), ("prompt_long.txt", "ids_long.txt")] {
        let text = std::fs::read_to_string(dir.join(text)).unwrap();
        let want = read_ids(&dir.join(ids));
        let got = tok.encode(&text, false, true);
        let first = got.iter().zip(&want).position(|(a, b)| a != b);
        assert!(first.is_none() && got.len() == want.len(), "{ids}: vkllm tokenizes differently from llama.cpp (first difference at {first:?})");
        assert_eq!(tok.decode(&got, true), text, "{ids}: decoding doesn't give the text back");
        eprintln!("  {ids}: {} tokens, same as llama.cpp", got.len());
    }
}

#[test]
fn minicpm5_matches_itself_and_llama_cpp() {
    let Some((path, dir)) = env_paths() else { return };
    let devices: Vec<usize> = std::env::var("VKLLM_TEST_DEVICES").map_or(Vec::new(), |v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect());
    let greedy_min: usize = std::env::var("VKLLM_TEST_GREEDY_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let inst = engine::gpu::Instance::new(false).unwrap();
    let tokens = read_ids(&dir.join("ids.txt"));
    let long = read_ids(&dir.join("ids_long.txt"));
    let n = tokens.len();
    assert!(n > 8, "need more than 8 tokens");

    for int8 in ["1", "0"] {
        // SAFETY: this file's GPU test is the only reader, and it reads the variable at load.
        unsafe { std::env::set_var("VKLLM_INT8", int8) };
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 8192, n_batch: 512, devices: devices.clone(), ..Default::default() }).unwrap();
        assert_eq!(model.hp.arch, engine::arch::Arch::Llama);
        let float = int8 == "0";
        if !float && !model.shards().iter().all(|s| s.device.int8_dot.0) {
            eprintln!("no 8-bit dot product here: float matmuls only");
            continue;
        }
        eprintln!("{} ({} matmuls): layers per device {:?}", path.display(), if float { "float" } else { "8-bit" }, model.shards().iter().map(|s| s.layers.clone()).collect::<Vec<_>>());

        let whole = model.eval(&tokens).unwrap().to_vec();
        report("one batch vs llama.cpp", &whole, &read_logits(&dir.join("logits.bin")), 0.1);
        greedy(&mut model, "greedy continuation", &whole, &read_ids(&dir.join("greedy.txt")), greedy_min);

        model.truncate(0);
        let mut by16 = Vec::new();
        for c in tokens.chunks(16) {
            by16 = model.eval(c).unwrap().to_vec();
        }
        report("batches of 16 vs one batch", &by16, &whole, if float { 0.02 } else { 0.05 });

        model.truncate(n - 8);
        let mut steps = Vec::new();
        for &t in &tokens[n - 8..] {
            steps = model.eval(&[t]).unwrap().to_vec();
        }
        report("last 8 one at a time vs one batch", &steps, &whole, if float { 0.02 } else { 0.05 });

        model.truncate(0);
        let got = model.eval(&long).unwrap().to_vec();
        report("long prompt vs llama.cpp", &got, &read_logits(&dir.join("logits_long.bin")), 0.1);
        greedy(&mut model, "long prompt greedy continuation", &got, &read_ids(&dir.join("greedy_long.txt")), greedy_min);
    }
}
