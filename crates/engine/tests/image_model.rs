//! Checks on downloaded image models (`vkllm pull x/flux2-klein:4b`,
//! `vkllm pull x/z-image-turbo`); each test is skipped when its model isn't
//! in the model store.

use engine::image::ModelFiles;
use registry::{ModelName, Store};

fn model_files(name: &str) -> Option<(Store, ModelFiles)> {
    let store = Store::open(&[]).ok()?;
    let m = store.get(&ModelName::parse(name).ok()?).ok()??;
    let files = ModelFiles::new(m.tensor_files(&store).ok()?);
    Some((store, files))
}

fn flux_files() -> Option<(Store, ModelFiles)> {
    model_files("x/flux2-klein:4b")
}

#[test]
fn tokenizer_json_matches_gguf_vocabulary() {
    let Some((store, files)) = flux_files() else {
        eprintln!("x/flux2-klein:4b not downloaded; skipping");
        return;
    };
    let hf = engine::tokenizer::Tokenizer::from_hf_json(&files.json("tokenizer/tokenizer.json").unwrap(), "qwen2").unwrap();
    // Same vocabulary as Qwen3's GGUF, if one is around.
    let Some(q) = store.get(&ModelName::parse("qwen3:0.6b").unwrap()).unwrap() else {
        eprintln!("qwen3:0.6b not downloaded; checking known ids only");
        assert_eq!(hf.encode("<|im_start|>user\nHello world<|im_end|>", false, true), [151644, 872, 198, 9707, 1879, 151645]);
        return;
    };
    let g = gguf::GgufFile::open(q.model_path(&store).unwrap()).unwrap();
    let gg = engine::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    for text in [
        "<|im_start|>user\na corgi wearing sunglasses, a sign says \"VKLLM\"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "Ünïcödé — 日本語のテキスト 12345 don't stop!!",
        "   leading spaces\n\nand\ttabs",
    ] {
        assert_eq!(hf.encode(text, false, true), gg.encode(text, false, true), "{text:?}");
    }
}

#[test]
fn mlx_int4_converts_to_q4_1_exactly() {
    let Some((_, files)) = flux_files() else {
        eprintln!("x/flux2-klein:4b not downloaded; skipping");
        return;
    };
    let name = "transformer/proj_out";
    let q = files.linear(name).unwrap();
    assert_eq!(q.ty, gguf::GgmlType::Q4_1);
    let got = q.to_f32().unwrap();
    // MLX affine: w = scale * q + bias per group, q packed 8 per u32 from the low bits.
    let w = files.tensor(&format!("{name}.weight")).unwrap();
    let s = files.f32(&format!("{name}.weight_scale")).unwrap();
    let b = files.f32(&format!("{name}.weight_qbias")).unwrap();
    let words: Vec<u32> = w.bytes().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let (m, k) = (q.m, q.k);
    let gs = k / (s.len() / m);
    let mut worst = 0f32;
    for r in 0..m {
        for c in 0..k {
            let qv = (words[(r * k + c) / 8] >> (4 * (c % 8))) & 0xf;
            let g = r * (k / gs) + c / gs;
            let want = s[g] * qv as f32 + b[g];
            // Q4_1 keeps scale and offset in f16.
            let e = (got[r * k + c] - want).abs() / want.abs().max(1e-3);
            worst = worst.max(e);
        }
    }
    eprintln!("{name}: {m}x{k}, group {gs}, worst relative difference {worst:.2e}");
    assert!(worst < 2e-2, "conversion differs by {worst}");
}

/// MLX 8-bit affine weights (F32 scales in the transformer, BF16 in the
/// text encoder) convert to Q8_A that decodes to MLX's own values.
#[test]
fn mlx_int8_converts_to_q8_a_exactly() {
    let Some((_, files)) = model_files("x/z-image-turbo") else {
        eprintln!("x/z-image-turbo not downloaded; skipping");
        return;
    };
    for name in ["transformer/layers.0.attention.to_q", "transformer/all_final_layer.2-1.linear", "text_encoder/model.layers.0.mlp.down_proj"] {
        let q = files.linear(name).unwrap();
        assert_eq!(q.ty, gguf::GgmlType::Q8_A);
        assert_eq!(files.linear_bytes(name).unwrap(), q.data.len() as u64 + if files.has(&format!("{name}.bias")) { q.m as u64 * 4 } else { 0 });
        let got = q.to_f32().unwrap();
        // MLX affine: w = scale * q + bias per group, q packed 4 per u32 from the low byte.
        let raw = files.tensor(&format!("{name}.weight")).unwrap();
        let s = files.f32(&format!("{name}.weight_scale")).unwrap();
        let b = files.f32(&format!("{name}.weight_qbias")).unwrap();
        let bytes = raw.bytes();
        let (m, k) = (q.m, q.k);
        assert_eq!(bytes.len(), m * k);
        let gs = k / (s.len() / m);
        let mut worst = 0f32;
        for r in 0..m {
            for c in 0..k {
                let g = r * (k / gs) + c / gs;
                let want = s[g] * bytes[r * k + c] as f32 + b[g];
                // Q8_A keeps scale and minimum in f16: error relative to the group's range.
                let range = (s[g] * 255.0).abs().max(1e-6);
                worst = worst.max((got[r * k + c] - want).abs() / range);
            }
        }
        eprintln!("{name}: {m}x{k}, group {gs}, worst difference {worst:.2e} of the group's range");
        assert!(worst < 2e-3, "{name}: conversion differs by {worst} of the range");
    }
}
