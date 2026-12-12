//! Tokenizer round trips on downloaded models (skipped when absent).

use engine::tokenizer::Tokenizer;

fn model_path(name: &str) -> Option<std::path::PathBuf> {
    let store = registry::Store::open_default().ok()?;
    let m = store.get(&registry::ModelName::parse(name).ok()?).ok()??;
    m.model_path(&store).ok()
}

const SAMPLES: &[&str] = &[
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog. 1234567 numbers?",
    "  leading spaces and\ttabs\nnew lines\n\n\nmore",
    "Unicode: héllo wörld — 你好世界 🦀 ﬁ",
    "<|im_start|>user\nWhat's 2+2?<|im_end|>\n<|im_start|>assistant\n",
    "I'm can't won't they're we've I'll he'd",
];

#[test]
fn round_trips() {
    for name in ["qwen2.5:0.5b", "smollm2:135m"] {
        let Some(path) = model_path(name) else {
            eprintln!("skipping {name}: not downloaded");
            continue;
        };
        let f = gguf::GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&f).unwrap();
        for s in SAMPLES {
            let ids = tok.encode(s, false, true);
            let back = tok.decode(&ids, true);
            assert_eq!(&back, s, "{name}: round trip of {s:?} via {ids:?}");
            eprintln!("{name}: {s:?} -> {} tokens", ids.len());
        }
        // Control tokens are recognised as single tokens.
        let ids = tok.encode("<|im_start|>", false, true);
        assert_eq!(ids.len(), 1, "{name}");
    }
}

#[test]
fn qwen_known_ids() {
    let Some(path) = model_path("qwen2.5:0.5b") else { return };
    let f = gguf::GgufFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&f).unwrap();
    // Qwen2's tokenizer.json: "Hello" = 9707, ", world" = [11, 1879], "!" = 0.
    assert_eq!(tok.encode("Hello, world!", false, true), vec![9707, 11, 1879, 0]);
    assert_eq!(tok.token_id("<|im_start|>"), Some(151644));
    assert!(tok.is_eog(151645));
}

/// Gemma 4 against llama.cpp's tokenizer test vectors
/// (`models/ggml-vocab-gemma-4.gguf.{inp,out}` from llama.cpp, MIT licence).
/// Needs any Gemma 4 GGUF (a truncated one is enough) in `$VKLLM_TEST_GEMMA4`.
#[test]
fn gemma4_matches_llama_cpp() {
    let Some(path) = std::env::var_os("VKLLM_TEST_GEMMA4") else {
        eprintln!("skipping: set VKLLM_TEST_GEMMA4 to a gemma4 GGUF");
        return;
    };
    let f = gguf::GgufFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&f).unwrap();
    let inp = include_str!("data/gemma4-vocab.inp");
    let out = include_str!("data/gemma4-vocab.out");
    let cases: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
    let want: Vec<&str> = out.lines().collect();
    assert_eq!(cases.len(), want.len(), "test file layout");
    let mut bad = 0;
    for (text, ids) in cases.iter().zip(&want) {
        let want: Vec<u32> = ids.split_whitespace().map(|v| v.parse().unwrap()).collect();
        let got = tok.encode(text, false, false);
        if got != want {
            bad += 1;
            eprintln!("{text:?}\n  want {want:?}\n  got  {got:?}");
        }
        assert_eq!(tok.decode(&got, false), *text, "round trip of {text:?}");
    }
    assert_eq!(bad, 0, "{bad} of {} cases differ", want.len());
    // BOS is always added, and the chat markers are single control tokens.
    assert_eq!(tok.encode("hi", true, false)[0], 2);
    assert_eq!(tok.encode("<|turn>user\n", false, true).len(), 3);
}

/// Gemma 3's SentencePiece vocabulary (`llama` tokenizer, merged by score,
/// newlines as user-defined tokens) against the same llama.cpp vectors as
/// Gemma 4: both vocabularies hold the same ordinary pieces with the same ids
/// (they differ only among the special and unused ids below ~6400), so
/// ordinary text must tokenize identically. Needs a Gemma 3 GGUF (e.g.
/// gemma3:270m's blob, or a truncated one) in `$VKLLM_TEST_GEMMA3`.
#[test]
fn gemma3_matches_llama_cpp() {
    let Some(path) = std::env::var_os("VKLLM_TEST_GEMMA3") else {
        eprintln!("skipping: set VKLLM_TEST_GEMMA3 to a gemma3 GGUF");
        return;
    };
    let f = gguf::GgufFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&f).unwrap();
    let inp = include_str!("data/gemma4-vocab.inp");
    let out = include_str!("data/gemma4-vocab.out");
    let cases: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
    let want: Vec<&str> = out.lines().collect();
    assert_eq!(cases.len(), want.len(), "test file layout");
    let mut bad = 0;
    for (text, ids) in cases.iter().zip(&want) {
        let want: Vec<u32> = ids.split_whitespace().map(|v| v.parse().unwrap()).collect();
        let got = tok.encode(text, false, false);
        if got != want {
            bad += 1;
            eprintln!("{text:?}\n  want {want:?}\n  got  {got:?}");
        }
        assert_eq!(tok.decode(&got, false), *text, "round trip of {text:?}");
    }
    assert_eq!(bad, 0, "{bad} of {} cases differ", want.len());
    // BOS first, no dummy space prefix (Ollama's 4B+ files don't say so), and
    // the chat markers are single control tokens that end generation.
    let ids = tok.encode("<start_of_turn>user\nHi<end_of_turn>", true, true);
    assert_eq!(ids.len(), 6, "{ids:?}"); // <bos> <start_of_turn> user \n Hi <end_of_turn>
    assert_eq!((ids[0], ids[1], ids[3], ids[5]), (2, 105, 107, 106), "{ids:?}");
    assert_eq!(tok.decode(&ids[2..3], false), "user");
    assert!(tok.is_eog(106) && tok.is_eog(1));
}
