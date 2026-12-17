//! Qwen 3.5/3.6's multi-token prediction head (speculative decoding, see
//! `model/mtp.rs`), on a model that has one (Ollama's qwen3.6:27b and
//! qwen3.6:35b), against llama.cpp's head:
//!
//! ```text
//! VKLLM_TEST_QWEN35_MTP=/path/to/qwen35.gguf VKLLM_TEST_QWEN35_MTP_REF=/path/to/ref \
//!     [VKLLM_TEST_DEVICES=1,2] cargo test --release -p engine --test qwen35_mtp -- --nocapture --test-threads 1
//! ```
//!
//! The reference folder holds `ref.log`, the output of llama.cpp's public
//! API run as its `draft-mtp` driver does (the target context's `h_nextn`
//! rows, then an MTP context over the pairs and three greedy drafts): lines
//! `IDS n: <ids>` (the prompt), `NEXT <id>` (the trunk's pick after it) and
//! `DRAFTS: <ids>`, and `draft_logits.bin`, the head's f32 logits of each
//! draft step.
//!
//! Checks the trunk's pick and the head's drafts and logits (prompts in
//! batches of 16 and of 512, so the head's carried-over state crosses
//! batches); that greedy generation gives the same tokens with and without
//! drafting (the plain run takes the prompt the way drafting does, see
//! [`greedy`]); and, feeding the trunk drafts taken from the plain output with
//! one wrong token at every possible place (and none), that the Gated
//! DeltaNet states go back to the last accepted row and the head's cache
//! follows (its drafts then match a fresh run's).

use std::path::PathBuf;

use engine::generate::{GenerateParams, generate};
use engine::sampler::Penalties;
use engine::{LoadOptions, Model};

struct Ref {
    ids: Vec<u32>,
    next: u32,
    drafts: Vec<u32>,
    logits: Vec<f32>,
}

fn setup() -> Option<(PathBuf, Option<Ref>, Vec<usize>)> {
    let Some(path) = std::env::var_os("VKLLM_TEST_QWEN35_MTP").map(PathBuf::from) else {
        eprintln!("skipping: set VKLLM_TEST_QWEN35_MTP to a Qwen 3.5/3.6 GGUF with a multi-token prediction block");
        return None;
    };
    let reference = std::env::var_os("VKLLM_TEST_QWEN35_MTP_REF").map(PathBuf::from).map(|dir| {
        let log = std::fs::read_to_string(dir.join("ref.log")).unwrap();
        let ids = |prefix: &str| -> Vec<u32> {
            let line = log.lines().find(|l| l.starts_with(prefix)).unwrap_or_else(|| panic!("no {prefix} line in ref.log"));
            line.split(':').nth(1).unwrap_or(&line[prefix.len()..]).split_whitespace().map(|v| v.parse().unwrap()).collect()
        };
        let logits = std::fs::read(dir.join("draft_logits.bin")).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        Ref { ids: ids("IDS"), next: ids("NEXT ")[0], drafts: ids("DRAFTS"), logits }
    });
    let devices = std::env::var("VKLLM_TEST_DEVICES").map_or(Vec::new(), |v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect());
    Some((path, reference, devices))
}

/// A prompt: the reference's, else a chat turn.
fn prompt(model: &Model, r: &Option<Ref>) -> Vec<u32> {
    match r {
        Some(r) => r.ids.clone(),
        None => {
            let text = "<|im_start|>user\nWrite a short paragraph about the history of the bicycle.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            model.tokenizer.encode(text, true, true)
        }
    }
}

#[test]
fn qwen35_mtp_drafts_match_llama_cpp() {
    let Some((path, Some(r), devices)) = setup() else {
        eprintln!("skipping: set VKLLM_TEST_QWEN35_MTP_REF too");
        return;
    };
    let inst = engine::gpu::Instance::new(false).unwrap();
    for n_batch in [16, 512] {
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 1024, n_batch, devices: devices.clone(), ..Default::default() }).unwrap();
        assert!(model.has_draft(), "{}: no multi-token prediction head", path.display());
        let n_vocab = model.hp.n_vocab;
        let tokens = r.ids.clone();
        let n = tokens.len();
        model.eval_top(&tokens[..n - 1], 1, &Penalties::default()).unwrap();
        let next = model.verify_rows(&tokens[n - 1..], 4).unwrap()[0][0].0;
        model.draft_seed(0).unwrap();
        let mut drafts = Vec::new();
        let mut tok = next;
        for s in 0..r.drafts.len() {
            tok = model.draft_next(tok, n).unwrap();
            drafts.push(tok);
            let got = model.draft_logits().unwrap();
            let want = &r.logits[s * n_vocab..(s + 1) * n_vocab];
            let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
            let max = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let mean = got.iter().zip(want).map(|(a, b)| (a - b).abs()).sum::<f32>() / n_vocab as f32;
            let top = want.iter().cloned().fold(f32::MIN, f32::max);
            let second = want.iter().cloned().filter(|&v| v < top).fold(f32::MIN, f32::max);
            eprintln!(
                "  batches of {n_batch}, draft {s}: {tok} (llama.cpp {}, its top two {top:.3}, {second:.3}); logits max |diff| {max:.3}, mean {mean:.4} over a range of {range:.1}",
                r.drafts[s]
            );
            if s == 0 {
                // Later steps feed back the head's own state, which is only as close.
                assert!(max < 0.1 * range && mean < 0.02 * range, "the head's logits diverge from llama.cpp's");
            }
        }
        eprintln!("{} (batches of {n_batch}): next {next} (llama.cpp {}), drafts {drafts:?} (llama.cpp {:?})", path.display(), r.next, r.drafts);
        assert_eq!(next, r.next, "the trunk's pick differs");
        assert_eq!(drafts[0], r.drafts[0], "the head's first draft differs");
        assert_eq!(drafts, r.drafts, "the head's later drafts differ");
    }
}

/// Greedy output, `n` tokens at most, with the prompt run the way
/// generation with drafts runs it: all but its last token, then the last
/// token alone (whose row seeds the head). A plain [`generate`] runs the
/// prompt in one batch, whose 8-bit matmuls round the last row differently
/// from the float path of a single token, enough to flip a near-tie later
/// on (0.05 apart on a logit of 26, 25 tokens after a picture, for 35b).
fn greedy(model: &mut Model, tokens: &[u32], n: usize) -> Vec<u32> {
    model.truncate(0);
    let k = tokens.len();
    model.eval(&tokens[..k - 1]).unwrap();
    let mut logits = model.eval(&tokens[k - 1..]).unwrap().to_vec();
    let mut out = tokens.to_vec();
    while out.len() < k + n {
        let t = logits.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
        if model.tokenizer.is_eog(t) {
            break;
        }
        out.push(t);
        logits = model.eval(&[t]).unwrap().to_vec();
    }
    out
}

#[test]
fn qwen35_mtp_speculative_matches_plain() {
    let Some((path, r, devices)) = setup() else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 1024, n_batch: 64, devices: devices.clone(), ..Default::default() }).unwrap();
    let tokens = prompt(&model, &r);
    let run = |model: &mut Model, draft: usize| {
        let mut p = GenerateParams { num_predict: Some(64), draft: Some(draft), draft_fixed: true, ..Default::default() };
        p.sampler.temperature = 0.0;
        p.sampler.repeat_penalty = 1.0;
        model.truncate(0);
        let g = generate(model, &tokens, &p, &mut |_| true).unwrap();
        eprintln!(
            "  draft {draft}: {} tokens in {:.0} ms, {} of {} drafts accepted",
            g.stats.gen_tokens,
            g.stats.gen_time.as_secs_f64() * 1e3,
            g.stats.accepted,
            g.stats.drafted
        );
        g.context
    };
    run(&mut model, 0);
    let plain = greedy(&mut model, &tokens, 64);
    eprintln!("  {:?}", model.tokenizer.decode(&plain[tokens.len()..], true));
    for draft in [1, 2, 4] {
        let spec = run(&mut model, draft);
        let diff = plain.iter().zip(&spec).position(|(a, b)| a != b);
        assert!(diff.is_none() && plain.len() == spec.len(), "{}: drafting {draft} changed the output (first at {diff:?})", path.display());
    }
}

#[test]
fn qwen35_mtp_rollback_matches_plain() {
    let Some((path, r, devices)) = setup() else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let opts = LoadOptions { n_ctx: 1024, n_batch: 16, devices: devices.clone(), ..Default::default() };
    let mut model = Model::load(&inst, &path, &opts).unwrap();
    eprintln!("{}: devices {devices:?}, layers {:?}", path.display(), model.shards().iter().map(|s| s.layers.clone()).collect::<Vec<_>>());
    let vocab = model.hp.n_vocab as u32;
    let tokens = prompt(&model, &r);
    let plain = greedy(&mut model, &tokens, 64);

    model.truncate(0);
    let n = tokens.len();
    model.eval_top(&tokens[..n - 1], 1, &Penalties::default()).unwrap();
    let mut next = model.verify_rows(&tokens[n - 1..], 1).unwrap()[0][0].0;
    model.draft_seed(0).unwrap();
    let mut ctx = tokens.clone();
    let (mut step, mut accepted) = (0, 0);
    while ctx.len() + 6 < plain.len() {
        assert_eq!(next, plain[ctx.len()], "{}: output differs at {}", path.display(), ctx.len());
        ctx.push(next);
        // 1 to 4 drafts, the first wrong one at every place in turn (or none).
        let k = 1 + step % 4;
        let bad = (step / 4) % (k + 1);
        let mut batch = vec![next];
        for j in 0..k {
            let t = plain[ctx.len() + j];
            batch.push(if j == bad { (t + 1) % vocab } else { t });
        }
        let rows = model.verify_rows(&batch, 1).unwrap();
        let mut a = 0;
        let mut pick = rows[0][0].0;
        while a < k && pick == batch[a + 1] {
            a += 1;
            ctx.push(pick);
            pick = rows[a][0].0;
        }
        assert_eq!(a, bad.min(k), "drafts before the wrong one are the plain output");
        accepted += a;
        model.uncache(k - a).unwrap();
        model.draft_seed(a).unwrap();
        next = pick;
        step += 1;
    }
    // The head's cache kept up through the rollbacks: its drafts and logits
    // from here match those of a fresh run over the same context.
    let draft3 = |model: &mut Model, next: u32, at: usize| -> (Vec<u32>, Vec<f32>) {
        let mut drafts = Vec::new();
        let mut tok = next;
        let mut first = Vec::new();
        for s in 0..3 {
            tok = model.draft_next(tok, at).unwrap();
            if s == 0 {
                first = model.draft_logits().unwrap();
            }
            drafts.push(tok);
        }
        (drafts, first)
    };
    let (drafts, logits) = draft3(&mut model, next, ctx.len());
    model.truncate(0);
    model.eval_top(&ctx[..ctx.len() - 1], 1, &Penalties::default()).unwrap();
    let fresh_next = model.verify_rows(&ctx[ctx.len() - 1..], 1).unwrap()[0][0].0;
    assert_eq!(fresh_next, next, "a fresh run picks another token");
    model.draft_seed(0).unwrap();
    let (want, want_logits) = draft3(&mut model, next, ctx.len());
    let max = logits.iter().zip(&want_logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let range = want_logits.iter().cloned().fold(f32::MIN, f32::max) - want_logits.iter().cloned().fold(f32::MAX, f32::min);
    eprintln!(
        "{}: {step} verification steps, {accepted} drafts accepted; then drafts {drafts:?} (fresh run {want:?}), first step's logits within {max:.4} (range {range:.1})",
        path.display()
    );
    assert_eq!(drafts, want, "the head's drafts after the rollbacks differ");
    // The fresh run caught the head up in batches of 16, the other run in
    // verification batches of 2 to 5 rows. Dense models agree within 0.001;
    // with experts (qwen35moe), batch-size-dependent rounding moves the
    // head's logits by up to 0.5 (batches of 16 against 512 vs llama.cpp).
    assert!(max < 0.03 * range, "the head's logits after the rollbacks differ");
}
