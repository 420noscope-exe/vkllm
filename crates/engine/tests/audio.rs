//! Gemma 4 E2B/E4B's audio input against llama.cpp (its `mtmd` library, as
//! `llama-server` and Ollama run it): decoding a sound file to 16 kHz mono,
//! the audio encoder's embeddings and, with the text model, the logits after
//! a prompt that holds the audio and the greedy continuation.
//!
//! ```text
//! VKLLM_TEST_AUDIO_PROJECTOR=/path/to/projector.gguf VKLLM_TEST_AUDIO_REF=/path/to/ref \
//!     [VKLLM_TEST_AUDIO=/path/to/model.gguf VKLLM_TEST_DEVICES=1,2] [VKLLM_TEST_DEVICE=1] \
//!     cargo test --release -p engine --test audio -- --nocapture --test-threads 1
//! ```
//!
//! The reference folder holds `media0.<ext>` (the sound file), `pcm0.bin`
//! (llama.cpp's decoded f32 samples at 16 kHz), `embd<j>.bin` (its f32
//! embeddings of the j-th 30-second segment, a row of the text model's width
//! per token) and, for the text model, `prompt.txt` (a rendered prompt with
//! `[img-0]` where the audio goes, as Ollama tags media), `ids.txt` (the
//! token ids llama.cpp evaluated, comma-separated, 4294967295 for each audio
//! embedding), `logits.bin` (its f32 logits after the prompt) and
//! `greedy.txt` (its greedy continuation; at least the first
//! `VKLLM_TEST_GREEDY_MIN` tokens, default all, must match).
//! `VKLLM_TEST_DUMP=<file>` writes vkllm's embeddings (f32) to that file.
//!
//! Make the reference with the projector's weights converted to F32 (see
//! `vision.rs`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine::gemma_audio::{self, GemmaAudio};
use engine::model::IMAGE_EMBD;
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

/// The sound file of a reference folder (`media0.*`).
fn audio_bytes(dir: &Path) -> Vec<u8> {
    let p = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_stem().is_some_and(|s| s == "media0"))
        .expect("the reference folder has no media0.*");
    std::fs::read(p).unwrap()
}

/// llama.cpp's embeddings of all segments, in order.
fn ref_embeddings(dir: &Path) -> Vec<f32> {
    let mut out = Vec::new();
    for j in 0.. {
        let p = dir.join(format!("embd{j}.bin"));
        if !p.exists() {
            break;
        }
        out.extend(read_f32(&p));
    }
    out
}

/// Compares embeddings row by row: each row's error relative to its size,
/// worst, on average, and how many rows are off by more than 5%.
fn compare_rows(got: &[f32], want: &[f32], width: usize) -> (f32, f32, usize) {
    assert_eq!(got.len(), want.len(), "a different number of embeddings");
    let (mut worst, mut sum, mut over) = (0f32, 0f32, 0);
    for (g, w) in got.chunks(width).zip(want.chunks(width)) {
        let err = g.iter().zip(w).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        let norm = w.iter().map(|b| b * b).sum::<f32>().sqrt().max(1e-6);
        worst = worst.max(err / norm);
        sum += err / norm;
        over += (err / norm > 0.05) as usize;
    }
    (worst, sum / (want.len() / width) as f32, over)
}

/// Logits: the same best token, every logit within `tol` of the reference's
/// range and the mean within a fifth of that, once a common shift is taken
/// out (see `vision.rs`).
fn report(name: &str, got: &[f32], want: &[f32], tol: f32) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let shift = (got.iter().zip(want).map(|(a, b)| (a - b) as f64).sum::<f64>() / got.len() as f64) as f32;
    let max_rest = got.iter().zip(want).map(|(a, b)| (a - b - shift).abs()).fold(0f32, f32::max);
    let mean_rest = got.iter().zip(want).map(|(a, b)| (a - b - shift).abs()).sum::<f32>() / got.len() as f32;
    eprintln!(
        "  {name}: max |diff| {max_rest:.4}, mean {mean_rest:.4} over a logit range of {range:.1} after a shift of {shift:.3}; argmax {} vs {}",
        argmax(got),
        argmax(want)
    );
    assert!(got.iter().all(|v| v.is_finite()), "{name}: non-finite logits");
    assert_eq!(argmax(got), argmax(want), "{name}: a different best token");
    assert!(max_rest < tol * range, "{name}: logits diverge");
    assert!(mean_rest < tol / 5.0 * range, "{name}: logits diverge on average");
}

/// Decoding (and resampling, for files not at 16 kHz) gives llama.cpp's
/// samples: to within 1e-5 of full scale, MP3 within 1e-4 (vkllm's minimp3
/// port and llama.cpp's dr_mp3 round differently, by under one 16-bit step).
#[test]
fn decoding_matches_llama_cpp() {
    let Some(dir) = env_path("VKLLM_TEST_AUDIO_REF") else {
        eprintln!("skipping: set VKLLM_TEST_AUDIO_REF");
        return;
    };
    let bytes = audio_bytes(&dir);
    let got = gemma_audio::decode(&bytes, gemma_audio::SAMPLE_RATE).unwrap();
    let want = read_f32(&dir.join("pcm0.bin"));
    let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let mean = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).sum::<f32>() / want.len().max(1) as f32;
    eprintln!("{} samples (llama.cpp {}), |diff| max {max:.2e}, mean {mean:.2e}", got.len(), want.len());
    assert_eq!(got.len(), want.len(), "a different number of samples");
    let mp3 = bytes.starts_with(b"ID3") || bytes.first() == Some(&0xff);
    assert!(max <= if mp3 { 1e-4 } else { 1e-5 }, "samples differ");
}

/// The encoder's embeddings of every segment: within 1% on average, and at
/// most one row in a hundred more than 5% off. A few rows are that touchy in
/// the model itself: on a 29 s speech clip, noise of 1e-7 added to the
/// samples moves one row by 19% in vkllm's own encoder, so llama.cpp's and
/// vkllm's rounding can part there as much.
#[test]
fn encoder_matches_llama_cpp() {
    let (Some(proj), Some(dir)) = (env_path("VKLLM_TEST_AUDIO_PROJECTOR"), env_path("VKLLM_TEST_AUDIO_REF")) else {
        eprintln!("skipping: set VKLLM_TEST_AUDIO_PROJECTOR and VKLLM_TEST_AUDIO_REF");
        return;
    };
    let f = gguf::GgufFile::open(&proj).unwrap();
    let inst: Arc<Instance> = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let info = match std::env::var("VKLLM_TEST_DEVICE") {
        Ok(i) => devs.iter().find(|d| d.index == i.parse::<usize>().unwrap()),
        Err(_) => devs.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()),
    }
    .expect("no usable Vulkan device");
    let dev = Device::new(&inst, info).unwrap();
    let mut enc = GemmaAudio::load(&dev, &f).unwrap();
    let clip = gemma_audio::preprocess(&audio_bytes(&dir), enc.cfg.n_mel).unwrap();
    let t = std::time::Instant::now();
    let got = enc.encode(&clip).unwrap();
    eprintln!(
        "{:.1} s of audio: {} segments, {} tokens, encoded in {:.0} ms",
        clip.samples.len() as f64 / gemma_audio::SAMPLE_RATE as f64,
        clip.segments.len(),
        clip.n_tokens(),
        t.elapsed().as_secs_f64() * 1e3
    );
    if let Some(p) = env_path("VKLLM_TEST_DUMP") {
        std::fs::write(p, got.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    let want = ref_embeddings(&dir);
    let (worst, mean, over) = compare_rows(&got, &want, enc.cfg.n_out);
    let rows = want.len() / enc.cfg.n_out;
    eprintln!("embeddings: relative error worst {worst:.4}, mean {mean:.4}; {over} of {rows} rows over 5%");
    assert!(got.iter().all(|v| v.is_finite()), "non-finite embeddings");
    assert!(mean < 0.01 && over * 100 <= rows, "embeddings differ from llama.cpp's");
    assert_eq!(enc.encode(&clip).unwrap(), got, "second run differs");
}

/// The text model with the audio: the prompt's tokens as llama.cpp lays them
/// out, its logits after the prompt (in one batch and in batches of 16), the
/// last tokens one at a time, and the greedy continuation.
#[test]
fn text_with_audio_matches_llama_cpp() {
    let (Some(path), Some(proj), Some(dir)) =
        (env_path("VKLLM_TEST_AUDIO"), env_path("VKLLM_TEST_AUDIO_PROJECTOR"), env_path("VKLLM_TEST_AUDIO_REF"))
    else {
        eprintln!("skipping: set VKLLM_TEST_AUDIO, VKLLM_TEST_AUDIO_PROJECTOR and VKLLM_TEST_AUDIO_REF");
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
    let audio = audio_bytes(&dir);
    let min = std::env::var("VKLLM_TEST_GREEDY_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    for n_batch in [2048usize, 16] {
        let opts = LoadOptions { n_ctx: 4096, n_batch, devices: devices.clone(), projector: Some(proj.clone()), ..Default::default() };
        let mut model = Model::load(&inst, &path, &opts).unwrap();
        assert!(model.supports_images() && model.supports_audio());
        let n_vocab = model.hp.n_vocab;
        let want = &want[..n_vocab];
        model.set_images(&[&audio]).unwrap();
        let tokens = engine::prompt::encode_prompt(&model, &prompt).unwrap();
        assert_eq!(tokens, read_ids(&dir.join("ids.txt")), "a different token layout from llama.cpp's");
        let n_audio = tokens.iter().filter(|&&t| t == IMAGE_EMBD).count();
        assert_eq!(Some(n_audio), model.image_len(0));
        eprintln!("n_batch {n_batch}: {} tokens, {n_audio} of them the audio's", tokens.len());
        let t = std::time::Instant::now();
        let got = model.eval(&tokens).unwrap().to_vec();
        eprintln!("  prompt in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        if let Some(p) = env_path("VKLLM_TEST_DUMP") {
            let p = format!("{}.logits-{n_batch}.bin", p.display());
            std::fs::write(p, got.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        report("whole prompt", &got, want, 0.1);
        if n_batch == 16 {
            // The audio's last rows and the text after it, one token at a time.
            let split = tokens.iter().rposition(|&t| t == IMAGE_EMBD).unwrap() - 3;
            let kept = model.truncate(split);
            if kept == 0 {
                model.eval(&tokens[..split]).unwrap();
            }
            let mut step = Vec::new();
            for &t in &tokens[split..] {
                step = model.eval(&[t]).unwrap().to_vec();
            }
            report("token by token", &step, want, 0.1);
            continue;
        }
        let greedy = dir.join("greedy.txt");
        if greedy.exists() {
            let want = read_ids(&greedy);
            let mut out = vec![argmax(&got) as u32];
            while out.len() < want.len() {
                let l = model.eval(&[*out.last().unwrap()]).unwrap();
                out.push(argmax(l) as u32);
            }
            let same = out.iter().zip(&want).take_while(|(a, b)| a == b).count();
            eprintln!("  greedy: {same} of {} tokens as llama.cpp's", want.len());
            assert!(same >= min.min(want.len()), "greedy output differs from llama.cpp's at token {same}");
        }
    }
}
