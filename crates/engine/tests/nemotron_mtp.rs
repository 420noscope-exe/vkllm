//! Nemotron 3.5's multi-token prediction head (speculative decoding, see
//! `model/mtp.rs`) on the GPU against the CPU reference, on a model with a
//! NextN block: nemotron-3.5-lightning cut down to a few blocks of each kind
//! plus its prediction block (the last one picked), or any small model of
//! that layout:
//!
//! ```text
//! python3 tools/truncate_gguf.py nemotron-3.5-lightning /tmp/tiny-lightning.gguf --pick 0,1,2,5,52 --vocab 32000
//! VKLLM_TEST_NEMOTRON_MTP=/tmp/tiny-lightning.gguf cargo test --release -p engine --test nemotron_mtp -- --nocapture
//! ```
//!
//! Checks the trunk's logits and the head's drafts (prompts in batches of 16
//! and of 128, so the head's carried-over state crosses batches), and that
//! greedy generation gives the same tokens with and without drafting. A
//! random head's drafts are all rejected, so a third test feeds the trunk
//! drafts taken from the plain output with one wrong token at every possible
//! place (and none), which checks that the Mamba2 states go back to the
//! last accepted row and that the head's cache follows.

use engine::generate::{GenerateParams, generate};
use engine::sampler::Penalties;
use engine::{LoadOptions, Model};

fn paths() -> Option<Vec<std::path::PathBuf>> {
    match std::env::var_os("VKLLM_TEST_NEMOTRON_MTP") {
        Some(p) => Some(std::env::split_paths(&p).collect()),
        None => {
            eprintln!("skipping: set VKLLM_TEST_NEMOTRON_MTP to (truncated) GGUFs with a multi-token prediction block, separated by ':'");
            None
        }
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

fn prompt(vocab: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 7919 + 13) % (vocab - 100) + 50).collect()
}

#[test]
fn nemotron_mtp_drafts_match_reference() {
    let Some(paths) = paths() else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    for path in paths {
        let f = gguf::GgufFile::open(&path).unwrap();
        let mut cpu = None;
        for n_batch in [16, 128] {
            let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 256, n_batch, ..Default::default() }).unwrap();
            assert!(model.has_draft(), "{}: no multi-token prediction head", path.display());
            let tokens = prompt(model.hp.n_vocab as u32, 40);
            let n = tokens.len();
            let (want_next, want_drafts, want_logits) = cpu
                .get_or_insert_with(|| {
                    let last = engine::reference::last_logits(&f, &model.hp, &tokens).unwrap();
                    let next = argmax(&last);
                    let (drafts, logits) = engine::reference::nextn_drafts(&f, &model.hp, &tokens, next, 3).unwrap();
                    (next, drafts, logits)
                })
                .clone();
            // The prompt but its last token, then that one as a verification row.
            model.eval_top(&tokens[..n - 1], 1, &Penalties::default()).unwrap();
            let rows = model.verify_rows(&tokens[n - 1..], 4).unwrap();
            let next = rows[0][0].0;
            model.draft_seed(0).unwrap();
            let mut drafts = Vec::new();
            let mut tok = next;
            for _ in 0..3 {
                tok = model.draft_next(tok, n).unwrap();
                drafts.push(tok);
            }
            let top = want_logits.iter().cloned().fold(f32::MIN, f32::max);
            let second = want_logits.iter().cloned().filter(|&v| v < top).fold(f32::MIN, f32::max);
            eprintln!(
                "{} (batches of {n_batch}): next {next} (CPU {want_next}), drafts {drafts:?} (CPU {want_drafts:?}; first step's top two logits {top:.3}, {second:.3})",
                path.display()
            );
            assert_eq!(next, want_next, "the trunk's pick differs");
            assert_eq!(drafts[0], want_drafts[0], "the head's first draft differs");
            assert_eq!(drafts, want_drafts, "the head's later drafts differ");
        }
    }
}

#[test]
fn nemotron_mtp_speculative_matches_plain() {
    let Some(paths) = paths() else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    for path in paths {
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 256, n_batch: 32, ..Default::default() }).unwrap();
        let tokens = prompt(model.hp.n_vocab as u32, 40);
        let run = |model: &mut Model, draft: usize| {
            let mut p = GenerateParams { num_predict: Some(64), draft: Some(draft), draft_fixed: true, ..Default::default() };
            p.sampler.temperature = 0.0;
            p.sampler.repeat_penalty = 1.0;
            model.truncate(0);
            let g = generate(model, &tokens, &p, &mut |_| true).unwrap();
            eprintln!("  draft {draft}: {} tokens, {} of {} drafts accepted", g.stats.gen_tokens, g.stats.accepted, g.stats.drafted);
            g.context
        };
        let plain = run(&mut model, 0);
        for draft in [1, 2, 4] {
            let spec = run(&mut model, draft);
            let diff = plain.iter().zip(&spec).position(|(a, b)| a != b);
            assert!(diff.is_none() && plain.len() == spec.len(), "{}: drafting {draft} changed the output (first at {diff:?})", path.display());
        }
        // Again after a reload with prompt batches of a different size.
        drop(model);
        let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 256, n_batch: 7, ..Default::default() }).unwrap();
        assert_eq!(run(&mut model, 3), plain, "drafting after prompt batches of 7 changed the output");
    }
}

#[test]
fn nemotron_mtp_rollback_matches_plain() {
    let Some(paths) = paths() else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    // One device, then the model split over two (the same one twice if
    // there is only one), which runs long prompts as pipelined micro-batches.
    let first = inst.devices().unwrap().iter().find(|d| d.unsupported.is_none()).unwrap().index;
    let second = inst.devices().unwrap().iter().filter(|d| d.unsupported.is_none()).nth(1).map_or(first, |d| d.index);
    for (path, devices) in paths.iter().flat_map(|p| [(p, vec![first]), (p, vec![first, second])]) {
        let f = gguf::GgufFile::open(path).unwrap();
        let split = (devices.len() > 1).then(|| vec![1.0; devices.len()]);
        let mut model = Model::load(&inst, path, &LoadOptions { n_ctx: 256, n_batch: 16, devices: devices.clone(), split, ..Default::default() }).unwrap();
        eprintln!("{}: devices {devices:?}, layers {:?}", path.display(), model.shards().iter().map(|s| s.layers.clone()).collect::<Vec<_>>());
        let vocab = model.hp.n_vocab as u32;
        let tokens = prompt(vocab, 40);
        let mut p = GenerateParams { num_predict: Some(80), draft: Some(0), ..Default::default() };
        p.sampler.temperature = 0.0;
        p.sampler.repeat_penalty = 1.0;
        let plain = generate(&mut model, &tokens, &p, &mut |_| true).unwrap().context;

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
        // The head's cache kept up through the rollbacks: its drafts from here match the CPU.
        let mut drafts = Vec::new();
        let mut tok = next;
        for _ in 0..3 {
            tok = model.draft_next(tok, ctx.len()).unwrap();
            drafts.push(tok);
        }
        let (want, _) = engine::reference::nextn_drafts(&f, &model.hp, &ctx, next, 3).unwrap();
        eprintln!("{}: {step} verification steps, {accepted} drafts accepted; then drafts {drafts:?} (CPU {want:?})", path.display());
        assert_eq!(drafts, want, "the head's drafts after the rollbacks differ");
    }
}
