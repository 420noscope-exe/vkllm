//! Tokenizers built from GGUF vocabularies.
//!
//! * `gpt2`: byte-level BPE (Llama 3, Qwen, SmolLM, ...). Text is split by a
//!   model-specific pre-tokenizer regex, bytes are mapped to printable
//!   characters, then merges are applied in rank order.
//! * `llama`: SentencePiece BPE (Llama 2, Mistral, TinyLlama). Spaces become
//!   `▁`, adjacent pieces are merged by vocabulary score, and unknown
//!   characters fall back to `<0xXX>` byte tokens.
//! * `gemma4`: SentencePiece-style BPE (Gemma 4). Spaces become `▁`, the text
//!   is split only into runs of newlines and runs of everything else, merges
//!   are applied in rank order on raw UTF-8 characters, and unknown characters
//!   fall back to `<0xXX>` byte tokens.
//!
//! Special tokens (`<|im_start|>`, ...) are matched in the text first.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use anyhow::{Context, Result, bail};
use gguf::{Array, GgufFile};

/// GGUF `tokenizer.ggml.token_type` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    /// Ordinary text token.
    Normal,
    /// The unknown token.
    Unknown,
    /// Control token (BOS, EOS, chat markers): not printed unless asked.
    Control,
    /// Added token matched literally in text.
    UserDefined,
    /// Unused slot.
    Unused,
    /// SentencePiece byte fallback (`<0xAB>`).
    Byte,
}

impl TokenType {
    fn from_i64(v: i64) -> Self {
        match v {
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => TokenType::Normal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bpe,
    Spm,
    /// Gemma 4 and Ergo: rank-ordered merges over `▁`-escaped UTF-8 (no byte
    /// mapping).
    Gemma4,
}

/// A GGUF vocabulary with byte-level BPE (`gpt2`: Llama 3, Qwen, ... with
/// their pre-tokenizer rules), SentencePiece (`llama`) or SentencePiece-style
/// BPE (Gemma 4's `gemma4`, and Ergo's `bpe` with the pre-tokenizer `ergo`)
/// encoding.
pub struct Tokenizer {
    kind: Kind,
    tokens: Vec<String>,
    types: Vec<TokenType>,
    scores: Vec<f32>,
    /// Bytes each token decodes to.
    bytes: Vec<Vec<u8>>,
    index: HashMap<String, u32>,
    /// (left, right) → (rank, merged token).
    merges: HashMap<(u32, u32), (u32, u32)>,
    pre: Vec<fancy_regex::Regex>,
    /// Tokens matched literally in text: (text, id, is_control), longest first.
    specials: Vec<(String, u32, bool)>,
    /// For each byte, the `specials` that start with it, in their order.
    special_starts: Vec<Vec<u32>>,
    byte_to_char: [char; 256],
    byte_tokens: [Option<u32>; 256],
    add_space_prefix: bool,
    /// SentencePiece-style BPE: merges never cross into or out of a run of
    /// newlines (Gemma 4, but not Ergo).
    newline_runs: bool,
    /// Beginning-of-sequence token.
    pub bos: Option<u32>,
    /// End-of-sequence token.
    pub eos: Option<u32>,
    /// Unknown token.
    pub unk: Option<u32>,
    /// Whether prompts start with BOS.
    pub add_bos: bool,
    /// Whether encoded text ends with EOS.
    pub add_eos: bool,
    eog: HashSet<u32>,
}

/// What a tokenizer is built from (GGUF metadata or a tokenizer.json).
struct Parts {
    kind: Kind,
    tokens: Vec<String>,
    types: Vec<TokenType>,
    scores: Vec<f32>,
    merges: Vec<String>,
    pre_name: String,
    bos: Option<u32>,
    eos: Option<u32>,
    unk: Option<u32>,
    eog: Vec<u32>,
    /// Also treat the usual end-of-turn control tokens as end of generation.
    eog_by_name: bool,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
}

/// GPT-2's reversible byte → printable character mapping.
fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (b'!' as u32..=b'~' as u32).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    map
}

// Pre-tokenizer patterns (from llama.cpp's llama-vocab.cpp).
const RE_LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const RE_QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen 3.5 and Qwen 4 (`qwen35`, `qwen4`): Qwen 2's, with combining marks
/// kept with their letters (llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35).
const RE_QWEN35: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const RE_GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const RE_DIGITS: &str = r"\p{N}";
// Tekken (Mistral, Nemotron-H): letters may carry combining marks (\p{M}), as
// in its tokenizer.json and current llama.cpp.
const RE_TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const RE_GPT4O: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn pre_patterns(pre: &str) -> Vec<&'static str> {
    match pre {
        "qwen2" | "deepseek-r1-qwen" | "megrez" | "hunyuan" => vec![RE_QWEN2],
        "qwen35" | "qwen4" => vec![RE_QWEN35],
        "smollm" | "starcoder" | "refact" | "command-r" | "codeshell" | "exaone" | "minerva" => vec![RE_DIGITS, RE_GPT2],
        "gpt-2" | "gpt2" | "phi-2" | "olmo" | "jais" | "stablelm2" | "mpt" | "poro-chat" | "bloom" => vec![RE_GPT2],
        // llama.cpp treats "pixtral" as Tekken (Nemotron 3.5 Lightning's label).
        "tekken" | "pixtral" => vec![RE_TEKKEN],
        "gpt-4o" | "seed-coder" | "llama4" | "kimi-k2" | "inkling2" => vec![RE_GPT4O],
        // "llama-bpe", "llama3", "dbrx", "falcon3", "default", and anything unknown.
        _ => vec![RE_LLAMA3],
    }
}

const EOG_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "<|end_of_text|>",
    "<｜end▁of▁sentence｜>",
    "<|return|>",
    "<|call|>",
    "<|end▁of▁sentence|>",
    // Ergo's other way to end.
    "<eos>",
    // Gemma 4: end of turn, and a tool call waiting for its result.
    "<turn|>",
    "<|tool_response>",
];

#[derive(Clone, Copy)]
struct Sym {
    id: u32,
    prev: i32,
    next: i32,
    /// Byte range in the input (SentencePiece only).
    start: u32,
    len: u32,
}

/// Heap entry: lower `key` merges first; ties go to the leftmost pair.
#[derive(PartialEq)]
struct Cand {
    key: f64,
    left: i32,
    right: i32,
    merged: u32,
    len: u32,
}
impl Eq for Cand {}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        o.key.partial_cmp(&self.key).unwrap_or(Ordering::Equal).then(o.left.cmp(&self.left))
    }
}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Tokenizer {
    /// Builds the tokenizer from `tokenizer.ggml.*` metadata.
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let model = f.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model {
            "gpt2" => Kind::Bpe,
            "llama" => Kind::Spm,
            "gemma4" => Kind::Gemma4,
            // antirez's Ergo files (llama.cpp's say "llama").
            "bpe" if f.get_str("tokenizer.ggml.pre") == Some("ergo") => Kind::Gemma4,
            other => bail!("unsupported tokenizer model {other:?}"),
        };
        let tokens = match f.get_array("tokenizer.ggml.tokens") {
            Some(Array::String(t)) => t.clone(),
            _ => bail!("GGUF has no tokenizer.ggml.tokens"),
        };
        let n = tokens.len();
        let types: Vec<TokenType> = match f.get_array("tokenizer.ggml.token_type").and_then(|a| a.as_i64_vec()) {
            Some(v) if v.len() == n => v.into_iter().map(TokenType::from_i64).collect(),
            _ => vec![TokenType::Normal; n],
        };
        let scores = match f.get_array("tokenizer.ggml.scores").and_then(|a| a.as_f32_vec()) {
            Some(v) if v.len() == n => v,
            _ => vec![0.0; n],
        };
        let merges = match f.get_array("tokenizer.ggml.merges") {
            Some(Array::String(m)) if kind != Kind::Spm => m.clone(),
            _ => Vec::new(),
        };
        let mut pre_name = f.get_str("tokenizer.ggml.pre").unwrap_or("default");
        // gpt-oss's o200k vocabulary; Ollama's first conversion labels it "default".
        if pre_name == "default" && matches!(f.architecture(), Some("gpt-oss" | "gptoss")) {
            pre_name = "gpt-4o";
        }
        // Nemotron-H uses Mistral's Tekken vocabulary and splitting rule (its
        // tokenizer.json), but Ollama's conversions label it "default".
        if pre_name == "default" && matches!(f.architecture(), Some("nemotron_h" | "nemotron_h_moe")) {
            pre_name = "tekken";
        }
        let id = |k: &str| f.get_u64(k).map(|v| v as u32).filter(|&v| (v as usize) < n);
        let mut eog: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"]
            .iter()
            .filter_map(|k| id(k))
            .collect();
        // An explicit list (gpt-oss: <|return|>, <|call|>) is authoritative;
        // otherwise the usual end-of-turn tokens are recognised by name.
        let listed = f.get_array("tokenizer.ggml.eos_token_ids").and_then(|a| a.as_i64_vec()).unwrap_or_default();
        eog.extend(listed.iter().filter(|&&t| t >= 0 && (t as usize) < n).map(|&t| t as u32));
        Self::build(Parts {
            kind,
            tokens,
            types,
            scores,
            merges,
            pre_name: pre_name.to_owned(),
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            unk: id("tokenizer.ggml.unknown_token_id"),
            eog,
            eog_by_name: listed.is_empty(),
            // Gemma 4 always starts with BOS, whatever the file says (as llama.cpp does).
            add_bos: model == "gemma4" || f.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(kind == Kind::Spm),
            add_eos: f.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(false),
            // Gemma's SentencePiece models add no dummy prefix; Ollama's own
            // Gemma 3 conversions (4B and up) don't say so in the file.
            add_space_prefix: f
                .get_bool("tokenizer.ggml.add_space_prefix")
                .unwrap_or(kind == Kind::Spm && !f.architecture().is_some_and(|a| a.starts_with("gemma"))),
        })
    }

    /// A byte-level BPE tokenizer from a Hugging Face `tokenizer.json`
    /// (`model.vocab`, `model.merges`, `added_tokens`) with the pre-tokenizer
    /// named `pre` (as in GGUF's `tokenizer.ggml.pre`, e.g. `qwen2`).
    pub fn from_hf_json(json: &serde_json::Value, pre: &str) -> Result<Self> {
        let model = &json["model"];
        anyhow::ensure!(model["type"].as_str() == Some("BPE"), "only BPE tokenizer.json files are supported");
        let vocab = model["vocab"].as_object().context("tokenizer.json has no model.vocab")?;
        let added = json["added_tokens"].as_array().cloned().unwrap_or_default();
        let max_id = vocab
            .values()
            .filter_map(|v| v.as_u64())
            .chain(added.iter().filter_map(|a| a["id"].as_u64()))
            .max()
            .context("empty vocabulary")?;
        let n = max_id as usize + 1;
        let mut tokens = vec![String::new(); n];
        let mut types = vec![TokenType::Normal; n];
        for (t, id) in vocab {
            let id = id.as_u64().context("bad vocab id")? as usize;
            tokens[id] = t.clone();
        }
        for a in &added {
            let (Some(id), Some(t)) = (a["id"].as_u64(), a["content"].as_str()) else { continue };
            tokens[id as usize] = t.to_owned();
            types[id as usize] = if a["special"].as_bool() == Some(true) { TokenType::Control } else { TokenType::UserDefined };
        }
        // Merges are "a b" strings, or [a, b] pairs in newer files.
        let merges = model["merges"]
            .as_array()
            .context("tokenizer.json has no model.merges")?
            .iter()
            .filter_map(|m| match m {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Array(p) => Some(format!("{} {}", p.first()?.as_str()?, p.get(1)?.as_str()?)),
                _ => None,
            })
            .collect();
        Self::build(Parts {
            kind: Kind::Bpe,
            scores: vec![0.0; n],
            tokens,
            types,
            merges,
            pre_name: pre.to_owned(),
            bos: None,
            eos: None,
            unk: None,
            eog: Vec::new(),
            eog_by_name: true,
            add_bos: false,
            add_eos: false,
            add_space_prefix: false,
        })
    }

    fn build(p: Parts) -> Result<Self> {
        let Parts { kind, tokens, types, scores, .. } = p;
        let index: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();

        let byte_to_char = bytes_to_unicode();
        let char_to_byte: HashMap<char, u8> = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let mut byte_tokens = [None; 256];

        let bytes: Vec<Vec<u8>> = tokens
            .iter()
            .zip(&types)
            .enumerate()
            .map(|(id, (t, ty))| match (kind, ty) {
                // Runs of spaces, in files that keep them escaped.
                (Kind::Spm | Kind::Gemma4, TokenType::UserDefined) => t.replace('\u{2581}', " ").into_bytes(),
                (_, TokenType::Control | TokenType::UserDefined | TokenType::Unknown) => t.as_bytes().to_vec(),
                (Kind::Spm | Kind::Gemma4, TokenType::Byte) => {
                    let b = parse_byte_token(t).unwrap_or(b'?');
                    byte_tokens[b as usize] = Some(id as u32);
                    vec![b]
                }
                (Kind::Spm | Kind::Gemma4, _) => t.replace('\u{2581}', " ").into_bytes(),
                (Kind::Bpe, _) => {
                    // Byte-level: every char maps back to one byte; anything else is literal.
                    let mut out = Vec::with_capacity(t.len());
                    for c in t.chars() {
                        match char_to_byte.get(&c) {
                            Some(&b) => out.push(b),
                            None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                        }
                    }
                    out
                }
            })
            .collect();

        let mut merges = HashMap::new();
        for (rank, line) in p.merges.iter().enumerate() {
            // The separator is the first space after the first character (which may itself be a space).
            let first = line.chars().next().map_or(0, char::len_utf8);
            let Some(split) = line[first..].find(' ').map(|p| p + first) else { continue };
            let (a, b) = (&line[..split], &line[split + 1..]);
            if let (Some(&ia), Some(&ib), Some(&im)) = (index.get(a), index.get(b), index.get(&format!("{a}{b}"))) {
                merges.entry((ia, ib)).or_insert((rank as u32, im));
            }
        }

        let pre = if kind == Kind::Bpe {
            pre_patterns(&p.pre_name)
                .into_iter()
                .map(|p| fancy_regex::Regex::new(p).context("compiling pre-tokenizer regex"))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };

        let mut specials: Vec<(String, u32, bool)> = tokens
            .iter()
            .zip(&types)
            .enumerate()
            .filter(|(_, (t, ty))| !t.is_empty() && matches!(ty, TokenType::Control | TokenType::UserDefined))
            .map(|(i, (t, ty))| {
                // Ergo's runs of spaces are matched in the text before any merging.
                let text = if p.pre_name == "ergo" { t.replace('\u{2581}', " ") } else { t.clone() };
                (text, i as u32, *ty == TokenType::Control)
            })
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut special_starts = vec![Vec::new(); 256];
        for (i, (text, ..)) in specials.iter().enumerate() {
            special_starts[text.as_bytes()[0] as usize].push(i as u32);
        }

        let mut eog: HashSet<u32> = p.eog.into_iter().collect();
        if p.eog_by_name {
            for (i, t) in tokens.iter().enumerate() {
                if EOG_TEXTS.contains(&t.as_str()) && types[i] == TokenType::Control {
                    eog.insert(i as u32);
                }
            }
        }

        Ok(Tokenizer {
            kind,
            add_bos: p.add_bos,
            add_eos: p.add_eos,
            add_space_prefix: p.add_space_prefix,
            newline_runs: p.pre_name != "ergo",
            tokens,
            types,
            scores,
            bytes,
            index,
            merges,
            pre,
            specials,
            special_starts,
            byte_to_char,
            byte_tokens,
            bos: p.bos,
            eos: p.eos,
            unk: p.unk,
            eog,
        })
    }

    /// Vocabulary size.
    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    /// The token's vocabulary string (e.g. `Ġhello`, `<|im_end|>`).
    pub fn token_text(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map_or("", |s| s.as_str())
    }

    /// The id of the token whose vocabulary string is `text`.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.index.get(text).copied()
    }

    /// Whether `id` is a control token.
    pub fn is_control(&self, id: u32) -> bool {
        self.types.get(id as usize) == Some(&TokenType::Control)
    }

    /// End-of-generation tokens (EOS, end-of-turn, ...).
    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.contains(&id)
    }

    /// All end-of-generation tokens.
    pub fn eog_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.eog.iter().copied()
    }

    /// The bytes a token stands for when printing generated text. Control
    /// tokens print nothing unless `special` is set.
    pub fn piece(&self, id: u32, special: bool) -> &[u8] {
        let Some(b) = self.bytes.get(id as usize) else { return &[] };
        if !special && self.is_control(id) {
            return &[];
        }
        b
    }

    /// Text of `ids` (control tokens only with `special`).
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.piece(id, special));
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Tokenizes `text`. `add_special` adds BOS/EOS as the model wants;
    /// `parse_special` turns control-token text like `<|im_start|>` into
    /// those tokens (user-defined tokens are always matched).
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        if add_special && self.add_bos
            && let Some(b) = self.bos
        {
            out.push(b);
        }
        let mut first_text = true;
        for seg in self.split_special(text, parse_special) {
            match seg {
                Segment::Token(id) => out.push(id),
                Segment::Text(s) => {
                    match self.kind {
                        Kind::Bpe => self.encode_bpe(s, &mut out),
                        Kind::Spm => self.encode_spm(s, first_text && self.add_space_prefix, &mut out),
                        Kind::Gemma4 => self.encode_sp_bpe(s, &mut out),
                    }
                    first_text = false;
                }
            }
        }
        if add_special && self.add_eos
            && let Some(e) = self.eos
        {
            out.push(e);
        }
        out
    }

    fn split_special<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Segment<'a>> {
        // Left to right, taking the longest token at each position.
        let mut out = Vec::new();
        let (mut at, mut pos) = (0, 0);
        while pos < text.len() {
            let hit = self.special_starts[text.as_bytes()[pos] as usize]
                .iter()
                .map(|&i| &self.specials[i as usize])
                .find(|(s, _, control)| (parse_special || !control) && text.as_bytes()[pos..].starts_with(s.as_bytes()));
            let Some((s, id, _)) = hit else {
                pos += 1;
                continue;
            };
            if pos > at {
                out.push(Segment::Text(&text[at..pos]));
            }
            out.push(Segment::Token(*id));
            pos += s.len();
            at = pos;
        }
        if at < text.len() {
            out.push(Segment::Text(&text[at..]));
        }
        out
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let mut pieces: Vec<&str> = vec![text];
        for re in &self.pre {
            let mut next = Vec::with_capacity(pieces.len() * 2);
            for p in pieces {
                let mut at = 0;
                for m in re.find_iter(p) {
                    let Ok(m) = m else { break };
                    if m.start() > at {
                        next.push(&p[at..m.start()]);
                    }
                    if m.end() > m.start() {
                        next.push(m.as_str());
                    }
                    at = m.end();
                }
                if at < p.len() {
                    next.push(&p[at..]);
                }
            }
            pieces = next;
        }
        let mut syms = Vec::new();
        let mut buf = [0u8; 4];
        for piece in pieces {
            // Whole piece in the vocabulary (common for words): no merging needed.
            let mapped: String = piece.bytes().map(|b| self.byte_to_char[b as usize]).collect();
            if let Some(&id) = self.index.get(&mapped) {
                out.push(id);
                continue;
            }
            syms.clear();
            for c in mapped.chars() {
                let id = match self.index.get(c.encode_utf8(&mut buf) as &str) {
                    Some(&id) => id,
                    None => match self.unk {
                        Some(u) => u,
                        None => continue,
                    },
                };
                let i = syms.len() as i32;
                syms.push(Sym { id, prev: i - 1, next: i + 1, start: 0, len: 0 });
            }
            if let Some(last) = syms.last_mut() {
                last.next = -1;
            }
            self.merge(&mut syms, |a, b| self.merges.get(&(a, b)).map(|&(rank, m)| (rank as f64, m)));
            let mut i = if syms.is_empty() { -1 } else { 0 };
            while i >= 0 {
                out.push(syms[i as usize].id);
                i = syms[i as usize].next;
            }
        }
    }

    fn encode_spm(&self, text: &str, prefix: bool, out: &mut Vec<u32>) {
        let mut s = String::with_capacity(text.len() + 3);
        if prefix {
            s.push('\u{2581}');
        }
        s.push_str(&text.replace(' ', "\u{2581}"));
        if s.is_empty() {
            return;
        }
        // Symbols are UTF-8 characters; ids are filled in after merging.
        let mut syms: Vec<Sym> = Vec::new();
        for (i, (start, c)) in s.char_indices().enumerate() {
            let i = i as i32;
            syms.push(Sym { id: u32::MAX, prev: i - 1, next: i + 1, start: start as u32, len: c.len_utf8() as u32 });
        }
        syms.last_mut().unwrap().next = -1;

        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Cand>, syms: &[Sym], l: i32, r: i32| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (syms[l as usize], syms[r as usize]);
            let text = &s[a.start as usize..(b.start + b.len) as usize];
            if let Some(&id) = self.index.get(text) {
                // Highest score first.
                heap.push(Cand { key: -(self.scores[id as usize] as f64), left: l, right: r, merged: id, len: a.len + b.len });
            }
        };
        for i in 0..syms.len() as i32 - 1 {
            push(&mut heap, &syms, i, i + 1);
        }
        while let Some(c) = heap.pop() {
            let (l, r) = (c.left as usize, c.right as usize);
            if syms[l].len == 0 || syms[r].len == 0 || syms[l].next != c.right || syms[l].len + syms[r].len != c.len {
                continue;
            }
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            syms[l].next = syms[r].next;
            let after = syms[r].next;
            if after >= 0 {
                syms[after as usize].prev = c.left;
            }
            let (p, nx) = (syms[l].prev, syms[l].next);
            push(&mut heap, &syms, p, c.left);
            push(&mut heap, &syms, c.left, nx);
        }
        let mut i = 0i32;
        while i >= 0 {
            let sym = syms[i as usize];
            let text = &s[sym.start as usize..(sym.start + sym.len) as usize];
            match self.index.get(text) {
                Some(&id) => out.push(id),
                None => {
                    for b in text.bytes() {
                        if let Some(t) = self.byte_tokens[b as usize].or(self.unk) {
                            out.push(t);
                        }
                    }
                }
            }
            i = sym.next;
        }
    }

    /// SentencePiece-style BPE: characters, with `▁` for spaces, merged by
    /// the rank of the merges; characters without a token become bytes.
    fn encode_sp_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // Characters missing from the vocabulary; they never merge.
        const UNKNOWN: u32 = u32::MAX - 1;
        let s = text.replace(' ', "\u{2581}");
        let mut syms = Vec::new();
        let mut buf = [0u8; 4];
        let mut rest = s.as_str();
        while !rest.is_empty() {
            // Gemma 4: runs of newlines and runs of anything else.
            let nl = self.newline_runs && rest.starts_with('\n');
            let end = if self.newline_runs { rest.find(|c| (c == '\n') != nl).unwrap_or(rest.len()) } else { rest.len() };
            let (piece, tail) = rest.split_at(end);
            rest = tail;
            if nl && let Some(&id) = self.index.get(piece) {
                out.push(id);
                continue;
            }
            syms.clear();
            for (start, c) in piece.char_indices() {
                let id = self.index.get(c.encode_utf8(&mut buf) as &str).copied().unwrap_or(UNKNOWN);
                let i = syms.len() as i32;
                syms.push(Sym { id, prev: i - 1, next: i + 1, start: start as u32, len: c.len_utf8() as u32 });
            }
            if let Some(last) = syms.last_mut() {
                last.next = -1;
            }
            self.merge(&mut syms, |a, b| self.merges.get(&(a, b)).map(|&(rank, m)| (rank as f64, m)));
            let mut i = if syms.is_empty() { -1 } else { 0 };
            while i >= 0 {
                let sym = syms[i as usize];
                if sym.id == UNKNOWN {
                    for b in piece[sym.start as usize..(sym.start + sym.len) as usize].bytes() {
                        out.extend(self.byte_tokens[b as usize].or(self.unk));
                    }
                } else {
                    out.push(sym.id);
                }
                i = sym.next;
            }
        }
    }

    /// Generic best-pair-first merging over a linked list of symbols.
    fn merge(&self, syms: &mut [Sym], pair: impl Fn(u32, u32) -> Option<(f64, u32)>) {
        if syms.len() < 2 {
            return;
        }
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Cand>, syms: &[Sym], l: i32, r: i32| {
            if l < 0 || r < 0 {
                return;
            }
            if let Some((key, merged)) = pair(syms[l as usize].id, syms[r as usize].id) {
                heap.push(Cand { key, left: l, right: r, merged, len: 0 });
            }
        };
        for i in 0..syms.len() as i32 - 1 {
            push(&mut heap, syms, i, i + 1);
        }
        let dead = u32::MAX;
        while let Some(c) = heap.pop() {
            let (l, r) = (c.left as usize, c.right as usize);
            if syms[l].id == dead || syms[r].id == dead || syms[l].next != c.right {
                continue;
            }
            // The pair must still be the one this candidate was made from.
            if pair(syms[l].id, syms[r].id).map(|(_, m)| m) != Some(c.merged) {
                continue;
            }
            syms[l].id = c.merged;
            syms[r].id = dead;
            syms[l].next = syms[r].next;
            let after = syms[r].next;
            if after >= 0 {
                syms[after as usize].prev = c.left;
            }
            let (p, nx) = (syms[l].prev, syms[l].next);
            push(&mut heap, syms, p, c.left);
            push(&mut heap, syms, c.left, nx);
        }
    }
}

enum Segment<'a> {
    Text(&'a str),
    Token(u32),
}

fn parse_byte_token(t: &str) -> Option<u8> {
    let hex = t.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

/// Turns a stream of token bytes into valid UTF-8 text, holding back
/// incomplete multi-byte sequences until the rest arrives.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Adds bytes and returns the text that is complete so far.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) => match e.error_len() {
                // Incomplete sequence at the end: wait for more bytes.
                None => e.valid_up_to(),
                // Genuinely invalid bytes: emit lossily.
                Some(_) => self.pending.len(),
            },
        };
        let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        out
    }

    /// Returns whatever is left (lossily) and resets.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}
