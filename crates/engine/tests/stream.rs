//! Experts streamed from disk give the same logits as experts in VRAM.
//!
//! `VKLLM_STREAM_MODELS=qwen3-coder:30b,gpt-oss:20b cargo test --release -p engine --test stream -- --nocapture`
//! takes models of the local store (or GGUF paths) that fit in VRAM; nothing
//! runs without it. `VKLLM_STREAM_VRAM_MB` (default 1500) and
//! `VKLLM_STREAM_RAM_MB` (default 1000) set the size of the expert slots per
//! device and of the cache in system memory: small, so that experts come and
//! go and large batches take several passes. `VKLLM_STREAM_DEVICES=1,2` runs
//! on these devices, with the layers split evenly. The weights outside the
//! experts stay as they are in the file, so that nothing else differs;
//! `VKLLM_STREAM_CORE=q8` shows what converting them to 8-bit changes instead.

use std::path::PathBuf;
use std::time::Instant;

use engine::model::{CoreWeights, StreamMode, StreamOptions};
use engine::{LoadOptions, Model};

const TEXT: &str = "The harbour master kept two ledgers. In the first she wrote the names of ships, \
their tonnage and the hour they came in; in the second, what the crews said about the weather. \
fn main() { let mut total = 0u64; for (i, line) in input.lines().enumerate() { total += line.len() as u64 * i as u64; } \
println!(\"{total}\"); } Le vieux pont fut reconstruit en 1874, après la grande crue. 1, 1, 2, 3, 5, 8, 13, 21, 34, 55. \
Explain briefly why the sky is blue, then list three uses for a brick, and end with a short poem about rain.";

const N_BATCH: usize = 256;

fn path_of(name: &str) -> PathBuf {
    if name.ends_with(".gguf") {
        return name.into();
    }
    let store = registry::Store::open_default().unwrap();
    store.get(&registry::ModelName::parse(name).unwrap()).unwrap().unwrap_or_else(|| panic!("{name} is not in the store")).model_path(&store).unwrap()
}

/// Logits after a prompt given 200 tokens at a time, then after each of a few
/// tokens, then the same with a longer prompt given at once: more than a
/// batch (`N_BATCH`), so streamed experts take it layer by layer.
fn run(m: &mut Model) -> Vec<Vec<f32>> {
    let mut out = pass(m, TEXT, 200);
    m.truncate(0);
    out.extend(pass(m, &[TEXT; 5].join("\n"), usize::MAX));
    out
}

fn pass(m: &mut Model, text: &str, step: usize) -> Vec<Vec<f32>> {
    let tokens = m.tokenizer.encode(text, true, false);
    let (prompt, rest) = tokens.split_at(tokens.len() - 12);
    let mut out = Vec::new();
    let t = Instant::now();
    for part in prompt.chunks(step) {
        out.push(m.eval(part).unwrap().to_vec());
    }
    let (n, dt) = (prompt.len(), t.elapsed().as_secs_f64());
    let t = Instant::now();
    for &t in rest {
        out.push(m.eval(&[t]).unwrap().to_vec());
    }
    eprintln!("  prompt {:.1} tokens/s ({n}), single tokens {:.1}/s", n as f64 / dt, rest.len() as f64 / t.elapsed().as_secs_f64());
    out
}

/// How far logits `g` are from `w`: the Kullback-Leibler divergence of their
/// distributions, and whether both pick the same token.
fn distance(g: &[f32], w: &[f32]) -> (f64, bool) {
    let best = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    let log_softmax = |v: &[f32]| {
        let top = v[best(v)] as f64;
        let sum: f64 = v.iter().map(|&x| (x as f64 - top).exp()).sum();
        v.iter().map(|&x| x as f64 - top - sum.ln()).collect::<Vec<f64>>()
    };
    let (p, q) = (log_softmax(w), log_softmax(g));
    (p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum(), best(g) == best(w))
}

#[test]
fn streamed_experts_match_loaded_ones() {
    let Ok(list) = std::env::var("VKLLM_STREAM_MODELS") else { return };
    let mb = |key: &str, default: u64| std::env::var(key).ok().map_or(default, |v| v.parse().unwrap()) << 20;
    let inst = engine::gpu::Instance::new(std::env::var_os("VKLLM_VALIDATION").is_some()).unwrap();
    for name in list.split(',').filter(|p| !p.is_empty()) {
        eprintln!("{name}: loaded");
        let path = path_of(name);
        // The same devices and split for both: another split rounds differently.
        let devices: Vec<usize> = std::env::var("VKLLM_STREAM_DEVICES").map_or(Vec::new(), |v| v.split(',').map(|d| d.parse().unwrap()).collect());
        let split = (!devices.is_empty()).then(|| vec![1.0; devices.len()]);
        let opts = LoadOptions { n_ctx: 2048, n_batch: N_BATCH, allow_host_memory: false, devices, split, ..Default::default() };
        let want = run(&mut Model::load(&inst, &path, &LoadOptions { stream: StreamOptions { mode: StreamMode::Off, ..Default::default() }, ..opts.clone() }).unwrap());
        eprintln!("{name}: streamed");
        let core = std::env::var("VKLLM_STREAM_CORE").map_or(CoreWeights::File, |v| v.parse().unwrap());
        let stream = StreamOptions { core, mode: StreamMode::On, vram: Some(mb("VKLLM_STREAM_VRAM_MB", 1500)), ram: Some(mb("VKLLM_STREAM_RAM_MB", 1000)), ..Default::default() };
        let mut m = Model::load(&inst, &path, &LoadOptions { stream, ..opts }).unwrap();
        let mut worst = 0f32;
        for round in 0..2 {
            let got = run(&mut m);
            eprintln!("  {:?}", m.stream_stats().unwrap());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let span = w.iter().cloned().fold(f32::MIN, f32::max) - w.iter().cloned().fold(f32::MAX, f32::min);
                let diff = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let (kl, same) = distance(g, w);
                eprintln!("  round {round} step {i}: max |diff| {diff:.5} of {span:.1}, KL {kl:.5}, best token {}", if same { "the same" } else { "differs" });
                worst = worst.max(diff / span);
            }
            m.truncate(0);
        }
        assert!(worst < 0.01 || core == CoreWeights::Q8, "{name}: logits differ");
    }
}
