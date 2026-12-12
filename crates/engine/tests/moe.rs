//! GPU vs CPU reference on (truncated) mixture-of-experts models, e.g.
//! `VKLLM_TEST_MODELS=a.gguf,b.gguf cargo test --release -p engine --test moe -- --nocapture`.
//! Uses fixed token ids so it works with vocabulary-truncated test files.

use engine::{LoadOptions, Model};

#[test]
fn moe_models_match_reference() {
    let Ok(list) = std::env::var("VKLLM_TEST_MODELS") else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    for path in list.split(',').filter(|p| !p.is_empty()) {
        let path = std::path::Path::new(path);
        let n_tok: usize = std::env::var("VKLLM_TEST_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
        let mut model = Model::load(&inst, path, &LoadOptions { n_ctx: 256, n_batch: 64, ..Default::default() }).unwrap();
        let vocab = model.hp.n_vocab as u32;
        let tokens: Vec<u32> = (0..n_tok as u32).map(|i| (i * 7919 + 13) % (vocab - 100) + 50).collect();
        let t0 = std::time::Instant::now();
        let gpu = model.eval(&tokens).unwrap().to_vec();
        eprintln!("{}: GPU batched {:.2}s", path.display(), t0.elapsed().as_secs_f64());
        let f = gguf::GgufFile::open(path).unwrap();
        let t0 = std::time::Instant::now();
        let cpu = engine::reference::last_logits(&f, &model.hp, &tokens).unwrap();
        eprintln!("  CPU reference {:.1}s", t0.elapsed().as_secs_f64());
        report(&format!("{} batched", model.hp.arch_name), &gpu, &cpu);

        model.truncate(0);
        let mut last = Vec::new();
        for &t in &tokens {
            last = model.eval(&[t]).unwrap().to_vec();
        }
        report(&format!("{} token by token", model.hp.arch_name), &last, &cpu);
    }
}

fn report(name: &str, got: &[f32], want: &[f32]) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    eprintln!("  {name}: max |diff| {max_err:.4} over a logit range of {range:.1}; argmax {} vs {}", argmax(got), argmax(want));
    assert!(max_err < 0.02 * range, "{name}: logits diverge");
}
