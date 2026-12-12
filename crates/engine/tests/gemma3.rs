//! Gemma 3 on the GPU against the CPU reference. gemma3:270m is small
//! enough to check whole; for the bigger sizes, cut one sliding-window and
//! one global layer out of the registry model:
//!
//! ```text
//! VKLLM_TEST_GEMMA3=~/.local/share/vkllm/models/blobs/sha256-<gemma3:270m model blob> \
//!     cargo test --release -p engine --test gemma3 -- --nocapture
//! python3 tools/truncate_gguf.py gemma3:27b /tmp/tiny-gemma3.gguf --pick 4,5 --vocab 32000
//! VKLLM_TEST_GEMMA3=/tmp/tiny-gemma3.gguf cargo test --release -p engine --test gemma3 -- --nocapture
//! ```
//!
//! The second half shrinks the sliding window ($VKLLM_TEST_WINDOW) so the
//! sliding-window layers' ring caches wrap several times within the test,
//! in prompt batches (flash prefill) and one token at a time.

use engine::{LoadOptions, Model};

#[test]
fn gemma3_matches_reference() {
    let Some(path) = std::env::var_os("VKLLM_TEST_GEMMA3") else {
        eprintln!("skipping: set VKLLM_TEST_GEMMA3 to a (truncated) gemma3 GGUF");
        return;
    };
    let path = std::path::Path::new(&path);
    let inst = engine::gpu::Instance::new(false).unwrap();
    let f = gguf::GgufFile::open(path).unwrap();
    let n_tok: usize = std::env::var("VKLLM_TEST_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    for window in [None, Some(24)] {
        // SAFETY: tests in this file run one at a time and nothing else reads the variable concurrently.
        unsafe {
            match window {
                Some(w) => std::env::set_var("VKLLM_TEST_WINDOW", w.to_string()),
                None => std::env::remove_var("VKLLM_TEST_WINDOW"),
            }
        }
        let label = window.map_or("full window".to_owned(), |w| format!("window {w}"));
        let mut model = Model::load(&inst, path, &LoadOptions { n_ctx: 256, n_batch: 16, ..Default::default() }).unwrap();
        assert_eq!(model.hp.arch, engine::arch::Arch::Gemma3);
        assert_eq!(model.ring_slack().is_some(), window.is_some(), "{label}: ring caches");
        // Every sixth layer is global (unless the file lists the windowed layers itself).
        let hp = &model.hp;
        if f.get_array("gemma3.attention.sliding_window_pattern").is_none() {
            for l in 0..hp.n_layer {
                assert_eq!(hp.layer_window(l) == 0, (l + 1) % 6 == 0, "layer {l} window");
            }
        }
        // Sliding-window layers: their own RoPE base and no scaling.
        for l in (0..hp.n_layer).filter(|&l| hp.layer_window(l) > 0) {
            assert!(!hp.attn(l).rope_scaled, "layer {l} rope scaling");
        }
        let vocab = model.hp.n_vocab as u32;
        let tokens: Vec<u32> = (0..n_tok as u32).map(|i| (i * 7919 + 13) % (vocab - 100) + 50).collect();
        let cpu = engine::reference::last_logits(&f, &model.hp, &tokens).unwrap();
        eprintln!("{label}: first logits {:?}", &cpu[..3]);

        let gpu = model.eval(&tokens).unwrap().to_vec();
        report(&format!("{label}, batched"), &gpu, &cpu);

        // Rewinding a little keeps the cache; the logits come out the same.
        let back = 5;
        assert_eq!(model.truncate(n_tok - back), n_tok - back, "{label}: short rewind");
        let again = model.eval(&tokens[n_tok - back..]).unwrap().to_vec();
        report(&format!("{label}, after a rewind"), &again, &cpu);
        if let Some(slack) = model.ring_slack() {
            // Rewinding past what the ring still holds drops the whole cache.
            assert_eq!(model.truncate(n_tok - slack - window.unwrap() - 1), 0, "{label}: long rewind");
        }

        model.truncate(0);
        let mut last = Vec::new();
        for &t in &tokens {
            last = model.eval(&[t]).unwrap().to_vec();
        }
        report(&format!("{label}, token by token"), &last, &cpu);
    }
    unsafe { std::env::remove_var("VKLLM_TEST_WINDOW") };
}

/// The pseudo-random tokens here drive all of gemma3:270m's 18 layers about
/// 1.5% of the logit range away from the f32 CPU pass (two layers: 0.1%; a
/// real prompt in tests/model.rs: 0.03%), with the same best token.
fn report(name: &str, got: &[f32], want: &[f32]) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    eprintln!("  {name}: max |diff| {max_err:.4} over a logit range of {range:.1}; argmax {} vs {}", argmax(got), argmax(want));
    assert!(max_err < 0.02 * range, "{name}: logits diverge");
    assert_eq!(argmax(got), argmax(want), "{name}: best token differs");
    assert!(got.iter().all(|v| v.is_finite()), "{name}: non-finite logits");
}
