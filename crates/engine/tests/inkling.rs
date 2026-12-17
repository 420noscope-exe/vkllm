//! Inkling 2 Mini (`inkling2_loop`: 24 layers whose middle 12 run three
//! times, depth mixing, relative-position attention without RoPE, short
//! convolutions, 8 of 128 experts) against llama.cpp:
//!
//! ```text
//! VKLLM_TEST_INKLING=/path/to/inkling-2-mini.gguf VKLLM_TEST_INKLING_REF=/path/to/ref VKLLM_TEST_DEVICES=1,2 \
//!     cargo test --release -p engine --test inkling -- --nocapture
//! ```
//!
//! The reference folder holds `prompt.txt` and `prompt_long.txt` (chat
//! prompts in Inkling 2's format; the long one is past the 1024-position
//! sliding window), `ids.txt` and `ids_long.txt` (llama.cpp's tokens for
//! them, comma-separated), `logits.bin` and `logits_long.bin` (llama.cpp's
//! f32 logits after the last token) and `greedy.txt` and `greedy_long.txt`
//! (llama.cpp's greedy continuations). The tokenizer test needs no GPU. On
//! the GPU, the prompt in one batch, in batches of 16 and partly one at a
//! time must agree, a rewind within the convolutions' history must give
//! the same logits again, the logits must match llama.cpp's and the greedy
//! continuation must start with the same tokens (at least the first
//! `VKLLM_TEST_GREEDY_MIN`, default all: a near-tie between two tokens can
//! flip with rounding, after which the texts part). The GPU test runs with
//! the 8-bit prompt matmuls (`VKLLM_INT8=1`, skipped where the device has no
//! 8-bit dot product) and the float ones (`VKLLM_INT8=0`).
//!
//! The long prompt's logits get a fifth of the range, not a tenth: over 2341
//! tokens, 48 layer visits each choosing 8 of 128 experts, near-ties in the
//! routing flip with any change of rounding, and each flip moves what
//! follows. llama.cpp's own logits move by 1.7 (mean 0.34, over a range of
//! 51) between batches of 64 and 512; vkllm's float path lands 2.1 from
//! them (mean 0.38), its 8-bit path 8.7 (mean 1.44), and 3.0 when the 8-bit
//! activations are rounded half away from zero instead of to even, which
//! changes only the odd exact tie. The best token and the greedy text still
//! agree.
//!
//! The draft model (the tag's DSpark draft, `dflash`) is tested with
//! `VKLLM_TEST_INKLING_DRAFT=/path/to/draft.gguf` and, against llama.cpp's
//! speculative driver, `VKLLM_TEST_INKLING_DRAFT_REF=/path/to/folder`
//! holding `short.log` (the output of `ref_dspark`: the prompt's `IDS`, one
//! `ROUND <k> pos <p> last <token> DRAFTS <ids> ACCEPTED <a> NEXT <token>`
//! line per block of 4 drafts, and the greedy `GEN` tokens) and
//! `short.r<k>.base.bin`, the f32 logits of round k's block rows before the
//! Markov head (5 × n_vocab). Greedy generation with drafts must give the
//! same tokens as without; while vkllm's rounds start where llama.cpp's
//! did, its blocks' logits must be close and most drafts the same.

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

fn env_paths() -> Option<(PathBuf, PathBuf)> {
    let model = std::env::var_os("VKLLM_TEST_INKLING").map(PathBuf::from);
    let reference = std::env::var_os("VKLLM_TEST_INKLING_REF").map(PathBuf::from);
    if model.is_none() || reference.is_none() {
        eprintln!("skipping: set VKLLM_TEST_INKLING to Inkling 2 Mini's GGUF and VKLLM_TEST_INKLING_REF to a reference folder");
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
fn inkling_tokenizer_matches_llama_cpp() {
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
fn inkling_matches_itself_and_llama_cpp() {
    let Some((path, dir)) = env_paths() else { return };
    let devices: Vec<usize> = std::env::var("VKLLM_TEST_DEVICES").map_or(Vec::new(), |v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect());
    let greedy_min: usize = std::env::var("VKLLM_TEST_GREEDY_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let inst = engine::gpu::Instance::new(false).unwrap();
    let tokens = read_ids(&dir.join("ids.txt"));
    let long = read_ids(&dir.join("ids_long.txt"));
    let n = tokens.len();
    assert!(n > 8, "need more than 8 tokens");
    assert!(long.len() > 1100, "the long prompt should pass the sliding window");

    for int8 in ["1", "0"] {
        // SAFETY: this file's GPU test is the only reader, and it reads the variable at load.
        unsafe { std::env::set_var("VKLLM_INT8", int8) };
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 8192, n_batch: 512, devices: devices.clone(), ..Default::default() }).unwrap();
        assert_eq!(model.hp.arch, engine::arch::Arch::Inkling2);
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

        // Back 8 positions (within the convolutions' history), then one at a time.
        assert_eq!(model.truncate(n - 8), n - 8, "the cache should rewind within the convolutions' history");
        let mut steps = Vec::new();
        for &t in &tokens[n - 8..] {
            steps = model.eval(&[t]).unwrap().to_vec();
        }
        report("last 8 one at a time vs one batch", &steps, &whole, if float { 0.02 } else { 0.05 });

        model.truncate(0);
        let got = model.eval(&long).unwrap().to_vec();
        report("long prompt vs llama.cpp", &got, &read_logits(&dir.join("logits_long.bin")), 0.2);
        greedy(&mut model, "long prompt greedy continuation", &got, &read_ids(&dir.join("greedy_long.txt")), greedy_min);
    }
}


/// Greedy output after `tokens`, `n` tokens at most, with the prompt run
/// the way generation with drafts runs it: all but its last token, then the
/// last token alone (a prompt in one batch may take the 8-bit matmuls and
/// one token shorter the float ones, which can flip a near-tie).
fn plain_greedy(model: &mut Model, tokens: &[u32], n: usize) -> Vec<u32> {
    model.truncate(0);
    let k = tokens.len();
    model.eval(&tokens[..k - 1]).unwrap();
    let mut logits = model.eval(&tokens[k - 1..]).unwrap().to_vec();
    let mut out = Vec::new();
    while out.len() < n {
        let t = argmax(&logits) as u32;
        if model.tokenizer.is_eog(t) {
            break;
        }
        out.push(t);
        logits = model.eval(&[t]).unwrap().to_vec();
    }
    out
}

/// Greedy generation of `n` tokens after `tokens`, drafting `draft` tokens
/// per step (0: none), or up to `draft` as the draft-length tuner picks
/// unless `fixed`: the tokens, and (accepted, drafted).
fn run_greedy(model: &mut Model, tokens: &[u32], n: usize, draft: usize, fixed: bool) -> (Vec<u32>, usize, usize) {
    let mut p = GenerateParams { num_predict: Some(n), draft: Some(draft), draft_fixed: fixed, ..Default::default() };
    p.sampler.temperature = 0.0;
    p.sampler.repeat_penalty = 1.0;
    model.truncate(0);
    let g = generate(model, tokens, &p, &mut |_| true).unwrap();
    eprintln!(
        "  draft {draft}{}: {} tokens in {:.0} ms ({:.1}/s), {} of {} drafts accepted",
        if fixed { "" } else { " (tuned)" },
        g.stats.gen_tokens,
        g.stats.gen_time.as_secs_f64() * 1e3,
        g.stats.gen_tokens as f64 / g.stats.gen_time.as_secs_f64(),
        g.stats.accepted,
        g.stats.drafted
    );
    (g.context[tokens.len()..].to_vec(), g.stats.accepted, g.stats.drafted)
}

#[test]
fn inkling_draft_keeps_the_output_and_matches_llama_cpp() {
    let Some(draft) = std::env::var_os("VKLLM_TEST_INKLING_DRAFT").map(PathBuf::from) else {
        eprintln!("skipping: set VKLLM_TEST_INKLING_DRAFT to the tag's draft GGUF (and VKLLM_TEST_INKLING to the model's)");
        return;
    };
    let Some(path) = std::env::var_os("VKLLM_TEST_INKLING").map(PathBuf::from) else {
        eprintln!("skipping: set VKLLM_TEST_INKLING to Inkling 2 Mini's GGUF");
        return;
    };
    let reference = std::env::var_os("VKLLM_TEST_INKLING_DRAFT_REF").map(PathBuf::from);
    let devices: Vec<usize> = std::env::var("VKLLM_TEST_DEVICES").map_or(Vec::new(), |v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect());
    let inst = engine::gpu::Instance::new(false).unwrap();
    let opts = LoadOptions { n_ctx: 4096, n_batch: 512, devices, draft: Some(draft.clone()), ..Default::default() };
    let mut model = Model::load(&inst, &path, &opts).unwrap();
    model.load_draft(&draft).unwrap();
    assert_eq!(model.max_draft(), 7);

    let log = reference.as_ref().map(|d| std::fs::read_to_string(d.join("short.log")).unwrap());
    let ids_after = |line: &str, key: &str| -> Vec<u32> {
        let rest = &line[line.find(key).unwrap() + key.len()..];
        rest.split_whitespace().take_while(|w| w.parse::<u32>().is_ok()).map(|w| w.parse().unwrap()).collect()
    };
    let tokens: Vec<u32> = match &log {
        Some(log) => {
            let line = log.lines().find(|l| l.starts_with("IDS")).expect("no IDS line");
            line.split(':').nth(1).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect()
        }
        None => model.tokenizer.encode(
            "<|message_user|><|content_text|>Write a haiku about the sea, then explain its imagery in two sentences.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_model|>",
            false,
            true,
        ),
    };

    // Drafting keeps greedy output as it is.
    let n_gen = 96;
    run_greedy(&mut model, &tokens, n_gen, 0, true);
    let plain = plain_greedy(&mut model, &tokens, n_gen);
    eprintln!("  {:?}", model.tokenizer.decode(&plain, true));
    // Up to 7 as the draft-length tuner picks them (first, while it has
    // measured nothing: it starts at 7, then tries fewer), then fixed counts.
    for (d, fixed) in [(7, false), (4, true), (7, true), (1, true)] {
        let (spec, accepted, drafted) = run_greedy(&mut model, &tokens, n_gen, d, fixed);
        let diff = plain.iter().zip(&spec).position(|(a, b)| a != b);
        assert!(diff.is_none() && plain.len() == spec.len(), "drafting {d} (fixed: {fixed}) changed the output (first at {diff:?})");
        assert!(accepted > 0, "drafting {d}: no draft accepted out of {drafted}");
    }

    // llama.cpp's rounds of 4 drafts, while they start where vkllm's do.
    let (Some(dir), Some(log)) = (reference, log) else { return };
    let rounds: Vec<(usize, u32, Vec<u32>, usize)> = log
        .lines()
        .filter(|l| l.starts_with("ROUND"))
        .map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            (w[3].parse().unwrap(), w[5].parse().unwrap(), ids_after(l, "DRAFTS"), ids_after(l, "ACCEPTED")[0] as usize)
        })
        .collect();
    let want_gen = ids_after(log.lines().find(|l| l.starts_with("GEN")).unwrap(), ":");
    let n = tokens.len();
    let same = plain.iter().zip(&want_gen).take_while(|(a, b)| a == b).count();
    eprintln!("  greedy: {same} of {} tokens as llama.cpp's", want_gen.len().min(plain.len()));
    model.truncate(0);
    model.eval(&tokens[..n - 1]).unwrap();
    let mut next = model.verify_rows(&tokens[n - 1..], 1).unwrap()[0][0].0;
    let (mut matched, mut compared, mut accepted, mut drafted) = (0, 0, 0, 0);
    let mut in_step = true;
    for (k, (pos, last, want_drafts, want_a)) in rounds.iter().enumerate() {
        if model.cached().len() >= n + n_gen {
            break;
        }
        in_step &= model.cached().len() == *pos && next == *last;
        let drafts = model.draft_block(next, 4).unwrap();
        if in_step {
            compared += 1;
            matched += (drafts == *want_drafts) as usize;
            let base = dir.join(format!("short.r{k}.base.bin"));
            if base.exists() {
                let want = read_logits(&base);
                let got = model.draft_block_logits().unwrap();
                assert_eq!(got.len(), want.len(), "round {k}: block sizes differ");
                let rows = want.len() / model.hp.n_vocab;
                for r in 0..rows {
                    let (g, w) = (&got[r * model.hp.n_vocab..(r + 1) * model.hp.n_vocab], &want[r * model.hp.n_vocab..(r + 1) * model.hp.n_vocab]);
                    let range = w.iter().cloned().fold(f32::MIN, f32::max) - w.iter().cloned().fold(f32::MAX, f32::min);
                    let max_err = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    let mean_err = g.iter().zip(w).map(|(a, b)| (a - b).abs()).sum::<f32>() / w.len() as f32;
                    eprintln!("  round {k} row {r}: max |diff| {max_err:.4}, mean {mean_err:.4} over a range of {range:.1}");
                    assert!(g.iter().all(|v| v.is_finite()), "round {k} row {r}: non-finite logits");
                    assert!(max_err < 0.1 * range && mean_err < 0.02 * range, "round {k} row {r}: the block's logits diverge from llama.cpp's");
                }
            }
            eprintln!("  round {k} at {pos}: drafts {drafts:?}, llama.cpp's {want_drafts:?} (it accepted {want_a})");
        }
        let mut batch = vec![next];
        batch.extend(&drafts);
        let rows = model.verify_rows(&batch, 1).unwrap();
        let mut a = 0;
        let mut pick = rows[0][0].0;
        while a < drafts.len() && pick == drafts[a] {
            a += 1;
            pick = rows[a][0].0;
        }
        model.uncache(drafts.len() - a).unwrap();
        accepted += a;
        drafted += drafts.len();
        next = pick;
    }
    eprintln!("  {matched} of {compared} blocks drafted as llama.cpp's; {accepted} of {drafted} drafts accepted (llama.cpp: {})", log.lines().find(|l| l.starts_with("ACCEPTED")).unwrap_or(""));
    assert!(compared > 0, "no round started where llama.cpp's did");
    assert!(matched * 4 >= compared * 3, "too few blocks drafted as llama.cpp's");
}
