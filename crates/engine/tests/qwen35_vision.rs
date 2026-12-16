//! Qwen 3.5 and 3.6 with images, against llama.cpp (its `mtmd` library, as
//! `llama-server` runs it): the image encoder's merged embeddings and, with
//! the text model, the logits after a prompt that holds the image and the
//! greedy continuation (which drafting with the model's multi-token
//! prediction head, if it has one, must leave as it is).
//!
//! ```text
//! VKLLM_TEST_QWEN35_PROJECTOR=/path/to/projector.gguf VKLLM_TEST_QWEN35_VISION_REF=/path/to/ref \
//!     [VKLLM_TEST_QWEN35=/path/to/qwen35.gguf VKLLM_TEST_DEVICES=1,2] [VKLLM_TEST_DEVICE=1] \
//!     cargo test --release -p engine --test qwen35_vision -- --nocapture --test-threads 1
//! ```
//!
//! The reference folder holds `image.png` (or any format the server takes),
//! `embd.bin` (llama.cpp's f32 embeddings of the image, a row of the text
//! model's width per merged token) and, for the text model, `prompt.txt` (a
//! rendered prompt with `[img-0]` where the image goes), `ids.txt` (the
//! token ids llama.cpp evaluated, comma-separated, 4294967295 for each image
//! embedding), `logits.bin` (llama.cpp's f32 logits after the prompt) and
//! `greedy.txt` (its greedy continuation, comma-separated ids; at least the
//! first `VKLLM_TEST_GREEDY_MIN` of them, default all, must match). With
//! `inp_pos_emb.bin` and `layer_out-N.bin` (llama.cpp's patch states before
//! the first encoder layer and after layer N, from its eval callback), the
//! states are compared too, for finding where a difference starts.
//!
//! Make the reference with the projector's weights converted to F32: for
//! BF16 weights llama.cpp's CPU backend rounds the activations to BF16, which
//! alone moves its embeddings by about 1% (vkllm keeps them in F32).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine::generate::{GenerateParams, generate};
use engine::model::IMAGE_EMBD;
use engine::qwen_vision::{QwenVision, QwenVisionConfig, preprocess};
use engine::{LoadOptions, Model};
use gpu::{Device, Instance};

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn read_ids(p: &Path) -> Vec<u32> {
    std::fs::read_to_string(p).unwrap().split(',').filter_map(|s| s.trim().parse().ok()).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

/// Compares two logit vectors: the same best token, every logit within
/// `tol` of the reference's range and the mean difference within a fifth
/// of that.
fn report(name: &str, got: &[f32], want: &[f32], tol: f32) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let mean_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).sum::<f32>() / got.len() as f32;
    eprintln!("  {name}: max |diff| {max_err:.4}, mean {mean_err:.4} over a logit range of {range:.1}; argmax {} vs {}", argmax(got), argmax(want));
    assert!(got.iter().all(|v| v.is_finite()), "{name}: non-finite logits");
    assert_eq!(argmax(got), argmax(want), "{name}: a different best token");
    assert!(max_err < tol * range, "{name}: logits diverge");
    assert!(mean_err < tol / 5.0 * range, "{name}: logits diverge on average");
}

/// The test image: `image.png`, else the first file named `image.*`.
fn image_bytes(dir: &Path) -> Vec<u8> {
    let p = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_stem().is_some_and(|s| s == "image"))
        .expect("the reference folder has no image.*");
    std::fs::read(p).unwrap()
}

/// Compares embeddings row by row: each row's error relative to its size,
/// worst and on average.
fn compare_rows(got: &[f32], want: &[f32], width: usize) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "a different number of embeddings");
    let mut worst = 0f32;
    let mut sum = 0f32;
    let rows = want.len() / width;
    for (g, w) in got.chunks(width).zip(want.chunks(width)) {
        let err = g.iter().zip(w).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        let norm = w.iter().map(|b| b * b).sum::<f32>().sqrt().max(1e-6);
        worst = worst.max(err / norm);
        sum += err / norm;
    }
    (worst, sum / rows as f32)
}

/// The encoder alone: the image's token grid and its embeddings.
#[test]
fn encoder_matches_llama_cpp() {
    let (Some(proj), Some(dir)) = (env_path("VKLLM_TEST_QWEN35_PROJECTOR"), env_path("VKLLM_TEST_QWEN35_VISION_REF")) else {
        eprintln!("skipping: set VKLLM_TEST_QWEN35_PROJECTOR and VKLLM_TEST_QWEN35_VISION_REF");
        return;
    };
    let f = gguf::GgufFile::open(&proj).unwrap();
    let cfg = QwenVisionConfig::from_gguf(&f).unwrap();
    let inst: Arc<Instance> = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let info = match std::env::var("VKLLM_TEST_DEVICE") {
        Ok(i) => devs.iter().find(|d| d.index == i.parse::<usize>().unwrap()),
        Err(_) => devs.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()),
    }
    .expect("no usable Vulkan device");
    let dev = Device::new(&inst, info).unwrap();
    let mut enc = QwenVision::load(&dev, &f).unwrap();
    let img = preprocess(&image_bytes(&dir), &cfg).unwrap();
    let (nx, ny) = img.grid();
    eprintln!("image: {}x{} patches, {nx}x{ny} tokens", img.pw, img.ph);
    let t = std::time::Instant::now();
    let got = enc.encode(&img).unwrap();
    eprintln!("encoded in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    // llama.cpp's patch states, where the folder has them: `inp_pos_emb.bin`
    // before the first layer, `layer_out-N.bin` after layer N.
    let mut names: Vec<(usize, String)> = vec![(0, "inp_pos_emb".into())];
    names.extend((0..cfg.n_layer).map(|l| (l + 1, format!("layer_out-{l}"))));
    for (n_blocks, name) in names {
        let p = dir.join(format!("{name}.bin"));
        if p.exists() {
            let (worst, mean) = compare_rows(&enc.states(&img, n_blocks).unwrap(), &read_f32(&p), cfg.width);
            eprintln!("{name}: relative error worst {worst:.4}, mean {mean:.4}");
        }
    }
    let want = read_f32(&dir.join("embd.bin"));
    assert_eq!(got.len(), nx * ny * cfg.n_out, "a different number of tokens from llama.cpp's");
    let (worst, mean) = compare_rows(&got, &want, cfg.n_out);
    eprintln!("embeddings: relative error worst {worst:.4}, mean {mean:.4}");
    assert!(got.iter().all(|v| v.is_finite()), "non-finite embeddings");
    assert!(worst < 0.05 && mean < 0.01, "embeddings differ from llama.cpp's");
    // Again: the same result (nothing left over from the first run).
    assert_eq!(enc.encode(&img).unwrap(), got, "second run differs");
}

/// The text model with the image: the prompt's tokens as llama.cpp lays them
/// out, its logits after the prompt in one batch, in batches of 16 (which
/// cut through the image) and with the image's last rows and the text after
/// it one token at a time, and the greedy continuation.
#[test]
fn text_with_image_matches_llama_cpp() {
    let (Some(path), Some(proj), Some(dir)) =
        (env_path("VKLLM_TEST_QWEN35"), env_path("VKLLM_TEST_QWEN35_PROJECTOR"), env_path("VKLLM_TEST_QWEN35_VISION_REF"))
    else {
        eprintln!("skipping: set VKLLM_TEST_QWEN35, VKLLM_TEST_QWEN35_PROJECTOR and VKLLM_TEST_QWEN35_VISION_REF");
        return;
    };
    if !dir.join("logits.bin").exists() {
        eprintln!("skipping: no logits.bin in the reference folder");
        return;
    }
    let devices: Vec<usize> = std::env::var("VKLLM_TEST_DEVICES")
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_default();
    let inst = Instance::new(false).unwrap();
    let want = read_f32(&dir.join("logits.bin"));
    let prompt = std::fs::read_to_string(dir.join("prompt.txt")).unwrap();
    let image = image_bytes(&dir);
    let min = std::env::var("VKLLM_TEST_GREEDY_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    for n_batch in [512usize, 16] {
        let opts = LoadOptions { n_ctx: 2048, n_batch, devices: devices.clone(), projector: Some(proj.clone()), ..Default::default() };
        let mut model = Model::load(&inst, &path, &opts).unwrap();
        assert!(model.supports_images() && model.image_tags());
        let n_vocab = model.hp.n_vocab;
        let want = &want[..n_vocab];
        model.set_images(&[&image]).unwrap();
        let tokens = engine::prompt::encode_prompt(&model, &prompt).unwrap();
        let ids = dir.join("ids.txt");
        if ids.exists() {
            assert_eq!(tokens, read_ids(&ids), "a different token layout from llama.cpp's");
        }
        let n_img = tokens.iter().filter(|&&t| t == IMAGE_EMBD).count();
        assert_eq!(Some(n_img), model.image_len(0));
        // A prompt without its tag, and a tag without an image, are refused.
        assert!(engine::prompt::encode_prompt(&model, "no tag").is_err());
        eprintln!("n_batch {n_batch}: {} tokens, {n_img} of them the image's", tokens.len());
        let t = std::time::Instant::now();
        let got = model.eval(&tokens).unwrap().to_vec();
        eprintln!("  prompt in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        // As in `qwen35.rs`: the dense 27b's 64 layers of 4-bit weights drift
        // further from llama.cpp's CPU run than the smaller models (2.7 over a
        // range of 34 with the moons picture, against 1.3 for the 35b).
        report("whole prompt", &got, want, 0.1);
        if n_batch == 16 {
            // The image's last rows, then the text, one token at a time.
            let last = tokens.iter().rposition(|&t| t == IMAGE_EMBD).unwrap();
            let split = last - 3;
            assert_eq!(model.truncate(split), 0, "recurrent states start over");
            model.eval(&tokens[..split]).unwrap();
            let mut step = Vec::new();
            for &t in &tokens[split..] {
                step = model.eval(&[t]).unwrap().to_vec();
            }
            report("token by token", &step, want, 0.1);
            continue;
        }
        // The prompt again with one more token: the cache, image included, is kept.
        let mut ext = tokens.clone();
        ext.push(argmax(&got) as u32);
        assert_eq!(model.reuse_prefix(&ext).unwrap(), tokens.len(), "the cached prompt wasn't reused");
        let greedy = dir.join("greedy.txt");
        if greedy.exists() {
            let want = read_ids(&greedy);
            let mut out = vec![argmax(&got) as u32];
            while out.len() < want.len() {
                let next = argmax(model.eval(&out[out.len() - 1..]).unwrap()) as u32;
                out.push(next);
            }
            let same = out.iter().zip(&want).take_while(|(a, b)| a == b).count();
            eprintln!("  greedy: {same} of {} tokens as llama.cpp: {:?}", want.len(), model.tokenizer.decode(&out, true));
            assert!(same >= min.min(want.len()), "a different greedy continuation from llama.cpp's after {same} tokens");
        }
        // With the multi-token prediction head (loaded when the model has
        // one): drafting keeps greedy output as it is, with the image's rows
        // in the head's cache too. Drafting runs the prompt's last token
        // alone (its row seeds the head), which rounds differently from the
        // last row of a whole prompt in one batch, so the plain run here
        // does the same (a plain `generate` flipped a near-tie 0.05 apart,
        // 25 tokens in, on 35b).
        if model.has_draft() {
            let run = |model: &mut Model, draft: usize| {
                let mut p = GenerateParams { num_predict: Some(32), draft: Some(draft), ..Default::default() };
                p.sampler.temperature = 0.0;
                p.sampler.repeat_penalty = 1.0;
                model.truncate(0);
                let g = generate(model, &tokens, &p, &mut |_| true).unwrap();
                eprintln!("  drafting {draft}: {} of {} drafts accepted", g.stats.accepted, g.stats.drafted);
                g.context
            };
            model.truncate(0);
            let k = tokens.len();
            model.eval(&tokens[..k - 1]).unwrap();
            let mut logits = model.eval(&tokens[k - 1..]).unwrap().to_vec();
            let mut plain = tokens.clone();
            while plain.len() < k + 32 {
                let t = argmax(&logits) as u32;
                if model.tokenizer.is_eog(t) {
                    break;
                }
                plain.push(t);
                logits = model.eval(&[t]).unwrap().to_vec();
            }
            assert_eq!(run(&mut model, 3), plain, "drafting changed the output after an image");
        }
        // Another image in its place: nothing from its start on is reused.
        let mut other = image.clone();
        other.push(0);
        model.set_images(&[&other]).unwrap();
        let first = tokens.iter().position(|&t| t == IMAGE_EMBD).unwrap();
        assert!(model.reuse_prefix(&tokens).unwrap() <= first);
    }
}
