//! Llama 3.2 Vision (`mllama`) on the GPU against the CPU reference
//! (`engine::reference::vision_states`, `last_logits_with_image`), on a
//! cut-down model: one self-attention and one cross-attention layer (the
//! last two, whose gates are the largest), two local and one global encoder
//! layer, and the whole vocabulary (the image token is its last row):
//!
//! ```text
//! python3 tools/truncate_gguf.py llama3.2-vision:11b /tmp/tiny-mllama.gguf --pick 37,38 --vocab 0 --vision 2,1
//! VKLLM_TEST_MLLAMA=/tmp/tiny-mllama.gguf cargo test --release -p engine --test mllama -- --nocapture --test-threads 1
//! ```
//!
//! The CPU encoder takes a few seconds per image.

use std::sync::Arc;

use engine::vision::{MllamaVision, VisionConfig, preprocess};
use engine::{LoadOptions, Model};
use gpu::{Device, Instance};

fn test_model() -> Option<std::path::PathBuf> {
    let p = std::env::var_os("VKLLM_TEST_MLLAMA");
    if p.is_none() {
        eprintln!("skipping: set VKLLM_TEST_MLLAMA to a (cut-down) llama3.2-vision GGUF");
    }
    p.map(Into::into)
}

/// A synthetic `w`×`h` picture as PNG: colour gradients, stripes and a disc.
fn picture(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let disc = (fx - 0.4).powi(2) + (fy - 0.6).powi(2) < 0.05;
        let stripe = (x / (5 + 3 * seed) + y / 11) % 2 == 0;
        let r = (255.0 * fx) as u8;
        let g = if disc { 230 } else { (255.0 * fy) as u8 };
        let b = if stripe { (40 * seed % 256) as u8 } else { 200 };
        image::Rgb([r, g, b])
    });
    let mut out = Vec::new();
    image::DynamicImage::ImageRgb8(img).write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png).unwrap();
    out
}

/// Encoder states (`width` values per token) must agree token by token.
fn compare_states(label: &str, got: &[f32], want: &[f32], width: usize) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let worst_cos = got
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .map(|(a, b)| {
            let (ab, aa, bb) = a.iter().zip(b).fold((0f64, 0f64, 0f64), |s, (&x, &y)| (s.0 + x as f64 * y as f64, s.1 + x as f64 * x as f64, s.2 + y as f64 * y as f64));
            ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
        })
        .fold(1f64, f64::min);
    eprintln!("{label}: max |diff| {max_err:.4} of peak {peak:.2}, worst token cosine {worst_cos:.6}");
    assert!(worst_cos > 0.999, "{label}: states diverge");
    assert!(max_err < 0.02 * peak, "{label}: states diverge");
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

/// Logits must agree, and their error must be small next to what the image
/// changes (`without`: the reference's logits with the image ignored).
fn compare_logits(label: &str, got: &[f32], want: &[f32], without: Option<&[f32]>) {
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprint!("{label}: max |diff| {max_err:.4} over a logit range of {range:.1}; argmax {} vs {}", argmax(got), argmax(want));
    if let Some(wo) = without {
        let effect = want.iter().zip(wo).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprint!("; the image moves logits by up to {effect:.3}");
        assert!(max_err < 0.1 * effect, "{label}: error {max_err} not small next to the image's effect {effect}");
    }
    eprintln!();
    assert!(max_err < 0.02 * range, "{label}: logits diverge");
    assert_eq!(argmax(got), argmax(want), "{label}: different top token");
}

/// The encoder on the GPU against the CPU, for images of 1, 2 and 4 tiles.
#[test]
fn encoder_matches_reference() {
    let Some(path) = test_model() else { return };
    let f = gguf::GgufFile::open(&path).unwrap();
    let cfg = VisionConfig::from_gguf(&f).unwrap();
    let inst: Arc<Instance> = Instance::new(false).unwrap();
    let devs = inst.devices().unwrap();
    let info = match std::env::var("VKLLM_TEST_DEVICE") {
        Ok(i) => devs.iter().find(|d| d.index == i.parse::<usize>().unwrap()),
        Err(_) => devs.iter().find(|d| d.unsupported.is_none() && !d.is_cpu()),
    }
    .expect("no usable Vulkan device");
    let dev = Device::new(&inst, info).unwrap();
    let mut enc = MllamaVision::load(&dev, &f).unwrap();
    // (width, height) → (tiles, aspect ratio id)
    for (w, h, tiles, ar) in [(200u32, 150u32, 1usize, 1usize), (640, 480, 2, 2), (500, 2000, 4, 8), (1300, 700, 4, 6)] {
        let img = preprocess(&picture(w, h, tiles as u32), &cfg).unwrap();
        assert_eq!((img.n_tiles, img.ar_id), (tiles, ar), "{w}x{h}: tiles and aspect ratio");
        let t = std::time::Instant::now();
        let cpu = engine::reference::vision_states(&f, &img).unwrap();
        let t_cpu = t.elapsed();
        let gpu = enc.encode(&f, &img).unwrap();
        eprintln!("{w}x{h}: CPU {:.1}s", t_cpu.as_secs_f64());
        assert_eq!(gpu.len(), tiles * cfg.tile_tokens() * cfg.n_out);
        compare_states(&format!("{w}x{h} ({tiles} tiles)"), &gpu, &cpu, cfg.n_out);
        // The same image again: the same states (nothing left over from before).
        let again = enc.encode(&f, &img).unwrap();
        assert_eq!(again, gpu, "{w}x{h}: second run differs");
    }
}

/// The text model with an image: batched and token by token, more tokens
/// after the image, another image, and no image.
#[test]
fn text_with_image_matches_reference() {
    let Some(path) = test_model() else { return };
    let inst = Instance::new(false).unwrap();
    let f = gguf::GgufFile::open(&path).unwrap();
    let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 128, n_batch: 16, ..Default::default() }).unwrap();
    assert_eq!(model.hp.arch, engine::arch::Arch::Mllama);
    assert!(model.supports_images());
    let hp = model.hp.clone();
    let image_token = model.image_token().unwrap();
    assert_eq!(image_token, 128256);
    // The tag in prompt text becomes the image token.
    assert_eq!(model.tokenizer.encode("<|image|>What is this?", false, true)[0], image_token);

    let cfg = VisionConfig::from_gguf(&f).unwrap();
    let (png1, png2) = (picture(640, 480, 1), picture(300, 900, 2));
    let states1 = engine::reference::vision_states(&f, &preprocess(&png1, &cfg).unwrap()).unwrap();
    let states2 = engine::reference::vision_states(&f, &preprocess(&png2, &cfg).unwrap()).unwrap();

    let text: Vec<u32> = (0..14u32).map(|i| (i * 7919 + 13) % 120_000 + 50).collect();
    let at = 4;
    let mut tokens = text.clone();
    tokens.insert(at, image_token);

    // No image: the cross-attention layer passes every token through.
    model.set_image(None).unwrap();
    let gpu = model.eval(&text).unwrap().to_vec();
    let cpu = engine::reference::last_logits(&f, &hp, &text).unwrap();
    compare_logits("no image", &gpu, &cpu, None);
    // An image token without an image is an error.
    model.truncate(0);
    assert!(model.eval(&tokens).is_err());

    // With the image, all at once.
    model.truncate(0);
    model.set_image(Some(&png1)).unwrap();
    let gpu = model.eval(&tokens).unwrap().to_vec();
    let cpu = engine::reference::last_logits_with_image(&f, &hp, &tokens, Some((&states1, at))).unwrap();
    let ignored = engine::reference::last_logits(&f, &hp, &tokens).unwrap();
    compare_logits("image, batched", &gpu, &cpu, Some(&ignored));

    // Token by token (matrix-vector and split attention paths).
    model.truncate(0);
    let mut last = Vec::new();
    for &t in &tokens {
        last = model.eval(&[t]).unwrap().to_vec();
    }
    compare_logits("image, token by token", &last, &cpu, Some(&ignored));

    // More tokens after the cached image.
    let more: Vec<u32> = (0..9u32).map(|i| (i * 104_729 + 7) % 120_000 + 50).collect();
    let gpu = model.eval(&more).unwrap().to_vec();
    let all: Vec<u32> = tokens.iter().chain(&more).copied().collect();
    let cpu_all = engine::reference::last_logits_with_image(&f, &hp, &all, Some((&states1, at))).unwrap();
    compare_logits("image, more tokens", &gpu, &cpu_all, None);

    // Another image: only the tokens before the image token are reused.
    model.set_image(Some(&png2)).unwrap();
    let n = model.reuse_prefix(&tokens).unwrap();
    assert_eq!(n, at, "cached tokens reused with another image");
    model.truncate(n);
    let gpu = model.eval(&tokens[n..]).unwrap().to_vec();
    let cpu = engine::reference::last_logits_with_image(&f, &hp, &tokens, Some((&states2, at))).unwrap();
    compare_logits("second image", &gpu, &cpu, Some(&ignored));
    // The same image again: everything is reused, and the logits stay.
    let n = model.reuse_prefix(&tokens).unwrap();
    assert_eq!(n, tokens.len(), "cached tokens reused with the same image");

    // An image token beyond the images given is an error.
    assert!(model.eval(&[image_token]).is_err());
}

/// Several images, as Meta's `create_vision_mask` has the tokens see them
/// (see `engine::reference::cross_image_mask`): text before any image, an
/// image, text, two images in a row, text; all at once, token by token,
/// continued from a cached prefix, and with the second image changed.
#[test]
fn several_images_match_reference() {
    let Some(path) = test_model() else { return };
    let inst = Instance::new(false).unwrap();
    let f = gguf::GgufFile::open(&path).unwrap();
    let mut model = Model::load(&inst, &path, &LoadOptions { n_ctx: 128, n_batch: 16, ..Default::default() }).unwrap();
    let hp = model.hp.clone();
    let image_token = model.image_token().unwrap();
    let cfg = VisionConfig::from_gguf(&f).unwrap();
    // One tile each (1601 tokens), so that the CPU encoder stays quick.
    let pngs: Vec<Vec<u8>> = (1..=4).map(|s| picture(200 + 10 * s, 150, s)).collect();
    let states: Vec<Vec<f32>> = pngs.iter().map(|p| engine::reference::vision_states(&f, &preprocess(p, &cfg).unwrap()).unwrap()).collect();

    let word = |i: u32| (i * 7919 + 13) % 120_000 + 50;
    let mut tokens: Vec<u32> = (0..3).map(word).collect();
    let mut tags = Vec::new();
    for (run, len) in [(1, 4), (2, 5)] {
        for _ in 0..run {
            tags.push(tokens.len());
            tokens.push(image_token);
        }
        tokens.extend((0..len).map(|i| word(100 * run + i)));
    }
    // The CPU's logits after `tokens[..end]` with the images behind its tags.
    let want_at = |end: usize, imgs: &[usize]| {
        let list: Vec<(&[f32], usize)> =
            imgs.iter().zip(&tags).filter(|&(_, &t)| t < end).map(|(&i, &t)| (&states[i][..], t)).collect();
        engine::reference::last_logits_with_images(&f, &hp, &tokens[..end], &list).unwrap()
    };
    let want = |imgs: &[usize]| want_at(tokens.len(), imgs);
    let ignored = engine::reference::last_logits(&f, &hp, &tokens).unwrap();
    let images = |ids: &[usize]| ids.iter().map(|&i| &pngs[i][..]).collect::<Vec<_>>();

    // Fewer images than image tokens is an error.
    model.set_images(&images(&[0, 1])).unwrap();
    assert!(model.eval(&tokens).is_err());

    // All at once (the tokens are cut before the second group of images).
    model.truncate(0);
    model.set_images(&images(&[0, 1, 2])).unwrap();
    let cpu = want(&[0, 1, 2]);
    let gpu = model.eval(&tokens).unwrap().to_vec();
    compare_logits("three images, batched", &gpu, &cpu, Some(&ignored));
    // The last tokens see the second and third image, not the first.
    let other_first = want(&[3, 1, 2]);
    let effect = cpu.iter().zip(&other_first).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("  the first image moves the last logits by {effect:.4}");

    // Token by token, checking on the way: between the first and second
    // image (sees the first), at the second image token (sees only the
    // second) and at the third, in a row with it (sees both).
    model.truncate(0);
    let mut last = Vec::new();
    let checks = [(tags[0] + 2, "between the first and second image"), (tags[1], "at the second image"), (tags[2], "at the third image")];
    for (i, &t) in tokens.iter().enumerate() {
        last = model.eval(&[t]).unwrap().to_vec();
        if let Some(&(_, label)) = checks.iter().find(|c| c.0 == i) {
            let ignored = engine::reference::last_logits(&f, &hp, &tokens[..=i]).unwrap();
            compare_logits(&format!("  {label}"), &last, &want_at(i + 1, &[0, 1, 2]), Some(&ignored));
        }
    }
    compare_logits("three images, token by token", &last, &cpu, Some(&ignored));

    // From a cached prefix that ends inside the first image's text: the
    // caches still hold the second group, so the first image is loaded again.
    let n = model.reuse_prefix(&tokens).unwrap();
    assert_eq!(n, tokens.len(), "cached tokens with the same images");
    let cut = tags[0] + 2;
    model.truncate(cut);
    let gpu = model.eval(&tokens[cut..]).unwrap().to_vec();
    compare_logits("three images, continued", &gpu, &cpu, Some(&ignored));

    // Another second image: only the tokens before it are reused.
    model.set_images(&images(&[0, 3, 2])).unwrap();
    let n = model.reuse_prefix(&tokens).unwrap();
    assert_eq!(n, tags[1], "cached tokens reused past a changed image");
    model.truncate(n);
    let gpu = model.eval(&tokens[n..]).unwrap().to_vec();
    compare_logits("second image changed", &gpu, &want(&[0, 3, 2]), Some(&ignored));

    // More images in a row than the cross-attention caches hold.
    let crowd = engine::model::cross_images() + 1;
    let mut row = vec![word(1)];
    row.extend(std::iter::repeat_n(image_token, crowd));
    row.push(word(2));
    model.truncate(0);
    let big: Vec<Vec<u8>> = (0..crowd as u32).map(|s| picture(1300, 700, s + 1)).collect();
    model.set_images(&big.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    let err = model.eval(&row).unwrap_err();
    eprintln!("  {crowd} big images in a row: {err:#}");
    assert!(format!("{err:#}").contains("VKLLM_CROSS_IMAGES"));
}
