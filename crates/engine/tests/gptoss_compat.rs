//! Ollama's first gpt-oss conversion ("gptoss" names and metadata) must behave
//! exactly like the current one: same weights, so identical logits and tokens.
//! `VKLLM_GPTOSS_OLD=old.gguf VKLLM_GPTOSS_NEW=new.gguf cargo test --release -p engine --test gptoss_compat -- --nocapture`

use engine::{LoadOptions, Model};

#[test]
fn old_and_new_gpt_oss_agree() {
    let (Ok(old), Ok(new)) = (std::env::var("VKLLM_GPTOSS_OLD"), std::env::var("VKLLM_GPTOSS_NEW")) else { return };
    let inst = engine::gpu::Instance::new(false).unwrap();
    let opts = LoadOptions { n_ctx: 256, n_batch: 64, ..Default::default() };
    let tokens: Vec<u32> = (0..150u32).map(|i| (i * 7919 + 13) % 31900 + 50).collect();
    let mut a = Model::load(&inst, std::path::Path::new(&old), &opts).unwrap();
    let la = a.eval(&tokens).unwrap().to_vec();
    let text = "Hello, World! It's CamelCaseTokens and 12345 numbers — naïve café 你好.";
    let ta = a.tokenizer.encode(text, false, true);
    eprintln!("old: {} / {:?}", a.hp.arch_name, a.hp.rope_scaling);
    drop(a);
    let mut b = Model::load(&inst, std::path::Path::new(&new), &opts).unwrap();
    let lb = b.eval(&tokens).unwrap().to_vec();
    let tb = b.tokenizer.encode(text, false, true);
    eprintln!("new: {} / {:?}", b.hp.arch_name, b.hp.rope_scaling);
    let diff = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    eprintln!("max |logit diff| old vs new: {diff}; tokens {} vs {}", ta.len(), tb.len());
    assert_eq!(ta, tb, "tokenization differs");
    assert!(diff < 1e-4, "logits differ");
}
