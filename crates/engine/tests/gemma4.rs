//! Gemma 4 on the GPU against the CPU reference, on a truncated model (one
//! sliding-window and one global layer):
//!
//! ```text
//! python3 tools/truncate_gguf.py gemma4:31b /tmp/tiny-gemma4.gguf --pick 4,5 --vocab 32000
//! VKLLM_TEST_GEMMA4=/tmp/tiny-gemma4.gguf cargo test --release -p engine --test gemma4 -- --nocapture
//! ```
//!
//! The second half shrinks the sliding window ($VKLLM_TEST_WINDOW) so the
//! sliding-window layer's ring cache wraps several times within the test.

use engine::{LoadOptions, Model};

#[test]
fn gemma4_matches_reference() {
    let Some(path) = std::env::var_os("VKLLM_TEST_GEMMA4") else {
        eprintln!("skipping: set VKLLM_TEST_GEMMA4 to a (truncated) gemma4 GGUF");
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
        assert_eq!(model.ring_slack().is_some(), window.is_some(), "{label}: ring caches");
        // The cap saturates a truncated model's logits; compare them uncapped once.
        if window.is_none() {
            model.hp.logit_softcap = 0.0;
        }
        let vocab = model.hp.n_vocab as u32;
        let tokens: Vec<u32> = (0..n_tok as u32).map(|i| (i * 7919 + 13) % (vocab - 100) + 50).collect();
        let cpu = engine::reference::last_logits(&f, &model.hp, &tokens).unwrap();
        eprintln!("{label}: softcap {}, first logits {:?}", model.hp.logit_softcap, &cpu[..3]);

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

fn report(name: &str, got: &[f32], want: &[f32]) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    eprintln!("  {name}: max |diff| {max_err:.4} over a logit range of {range:.1}; argmax {} vs {}", argmax(got), argmax(want));
    assert!(max_err < 0.02 * range, "{name}: logits diverge");
    assert!(got.iter().all(|v| v.is_finite()), "{name}: non-finite logits");
}
