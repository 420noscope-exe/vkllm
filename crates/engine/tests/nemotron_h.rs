//! Nemotron-H (Mamba2 / attention / ReLU² FFN hybrid, and its MoE variant)
//! on the GPU against the CPU reference, on models cut down to a few blocks
//! of each kind:
//!
//! ```text
//! python3 tools/truncate_gguf.py nemotron-3-nano:4b /tmp/tiny-nemotron.gguf --pick 0,1,2,12 --vocab 32000
//! python3 tools/truncate_gguf.py nemotron-cascade-2:30b /tmp/tiny-nemotron-moe.gguf --pick 0,1,2,5 --vocab 32000
//! VKLLM_TEST_NEMOTRON=/tmp/tiny-nemotron.gguf:/tmp/tiny-nemotron-moe.gguf \
//!     cargo test --release -p engine --test nemotron_h -- --nocapture
//! ```
//!
//! Each model runs the same tokens in prompt batches of 16 (so the Mamba2
//! states carry across batches), as one batch, and one token at a time.

use engine::arch::LayerKind;
use engine::{LoadOptions, Model};

#[test]
fn nemotron_h_matches_reference() {
    let Some(paths) = std::env::var_os("VKLLM_TEST_NEMOTRON") else {
        eprintln!("skipping: set VKLLM_TEST_NEMOTRON to (truncated) nemotron_h GGUFs, separated by ':'");
        return;
    };
    let inst = engine::gpu::Instance::new(false).unwrap();
    for path in std::env::split_paths(&paths) {
        let f = gguf::GgufFile::open(&path).unwrap();
        let n_tok: usize = std::env::var("VKLLM_TEST_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
        let mut cpu = None;
        for n_batch in [16, 128] {
            let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 256, n_batch, ..Default::default() }).unwrap();
            let hp = &model.hp;
            assert_eq!(hp.arch, engine::arch::Arch::NemotronH);
            assert!(hp.kinds.contains(&LayerKind::Mamba) && hp.kinds.contains(&LayerKind::Attention) && hp.kinds.contains(&LayerKind::Ffn));
            eprintln!("{}: blocks {:?}, {} experts", path.display(), hp.kinds, hp.n_expert);
            let vocab = hp.n_vocab as u32;
            let tokens: Vec<u32> = (0..n_tok as u32).map(|i| (i * 7919 + 13) % (vocab - 100) + 50).collect();
            let cpu = cpu.get_or_insert_with(|| engine::reference::last_logits(&f, &model.hp, &tokens).unwrap()).clone();

            let gpu = model.eval(&tokens).unwrap().to_vec();
            report(&format!("batches of {n_batch}"), &gpu, &cpu);

            // The recurrent state can't step back: any rewind starts over.
            assert_eq!(model.truncate(n_tok - 1), 0, "a rewind must clear the cache");
            assert!(model.cached().is_empty());
            let again = model.eval(&tokens).unwrap().to_vec();
            report(&format!("batches of {n_batch}, after clearing"), &again, &cpu);

            if n_batch == 16 {
                model.truncate(0);
                let mut last = Vec::new();
                for &t in &tokens {
                    last = model.eval(&[t]).unwrap().to_vec();
                }
                report("token by token", &last, &cpu);
            }
        }
    }
}

fn report(name: &str, got: &[f32], want: &[f32]) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    eprintln!("  {name}: max |diff| {max_err:.4} over a logit range of {range:.1}; argmax {} vs {}", argmax(got), argmax(want));
    assert!(got.iter().all(|v| v.is_finite()), "{name}: non-finite logits");
    assert!(max_err < 0.02 * range, "{name}: logits diverge");
}
