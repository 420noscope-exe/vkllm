//! Model hyperparameters and supported architectures.

use anyhow::{Context, Result, bail, ensure};
use gguf::GgufFile;

/// Widest attention head the kernels handle.
pub const MAX_HEAD_DIM: usize = 512;

/// A model family the forward pass knows, from GGUF `general.architecture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// LLaMA 1-3, Mistral, TinyLlama, SmolLM, ...
    Llama,
    /// Qwen 2 / 2.5 (q/k/v biases).
    Qwen2,
    /// Qwen 3 dense (per-head q/k RMS norms).
    Qwen3,
    /// Qwen 3 mixture of experts (Qwen3-30B-A3B, Qwen3-Coder).
    Qwen3Moe,
    /// OpenAI gpt-oss: mixture of experts with MXFP4 experts, attention sinks,
    /// alternating sliding-window layers and YaRN.
    GptOss,
    /// Google Gemma 3 (270M to 27B): five sliding-window layers per global
    /// one, each with its own RoPE base (linear scaling on the global layers
    /// only), q/k norms, norms after attention and the FFN, and GELU.
    Gemma3,
    /// Google Gemma 4 (dense): sliding-window layers with global layers
    /// between them that have other head shapes, keys reused as values,
    /// norms after attention and the FFN, GELU, and a final logit softcap.
    Gemma4,
    /// NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`): a hybrid where each
    /// block is one of a Mamba2 mixer, attention without positional encoding,
    /// or a ReLU² feed-forward network (a mixture of experts with a shared
    /// expert in the MoE models), each with its own pre-norm and residual.
    NemotronH,
    /// Meta Llama 3.2 Vision (`mllama`): a LLaMA 3 text model with gated
    /// cross-attention layers between its blocks that attend to the image
    /// encoder's output (see `vision.rs`).
    Mllama,
    /// Qwen 4 (`qwen4exp`, e.g. Qwen4-35B-A3B): hyper-connections (several
    /// residual streams mixed before and after every sub-block, see
    /// [`Qwen4Shape`]), Gated DeltaNet linear attention in three layers of
    /// four and gated full attention with QSA block-sparse selection in the
    /// fourth, a mixture of experts with a gated shared expert in every
    /// layer, and an n-gram hash embedding table (Engram) read on the host
    /// (see `model/qwen4.rs`).
    Qwen4,
    /// Qwen 3.5 and 3.6 (`qwen35`, dense, e.g. qwen3.6:27b; `qwen35moe`, e.g.
    /// qwen3.6:35b): Gated DeltaNet linear attention in three layers of four
    /// and gated full attention in the fourth, each layer with a pre-norm
    /// and plain residuals, then a SwiGLU FFN or a mixture of experts with a
    /// sigmoid-gated shared expert (see `model/qwen35.rs`).
    Qwen35,
    /// Thinking Machines' Inkling 2 (`inkling2`; `inkling2_loop`, e.g.
    /// inkling-2-mini): no positional encoding but a learned relative-position
    /// bias and a per-token attention sink, short causal convolutions on keys,
    /// values and both sub-block outputs, attention over the depth (each
    /// sub-block's input mixes the earlier blocks' outputs), sigmoid-routed
    /// experts with the SITU activation, and in `inkling2_loop` a core of
    /// layers run several times, its later passes steered by the previous
    /// pass (see [`InklingShape`] and `model/inkling.rs`).
    Inkling2,
    /// Amazon Ergo (`ergo`): norms on both sides of attention and the FFN,
    /// per-channel residual scales, sliding-window layers with RoPE and a
    /// global layer without it in every four, ungated ReLU² feed-forward
    /// networks, and sigmoid-routed experts whose outputs are normed one by
    /// one, with a shared expert (see `model/ergo.rs`).
    Ergo,
}

impl Arch {
    /// The family for a GGUF architecture name (`llama`, `mistral`, `qwen2`,
    /// `qwen3`, `qwen3moe`, `gpt-oss`, `gptoss`, `gemma3`, `gemma4`,
    /// `nemotron_h`, `nemotron_h_moe`, `mllama`, `qwen4exp`, `qwen35`,
    /// `qwen35moe`, `inkling2`, `inkling2_loop`, `ergo`), or `None` if unsupported.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "llama" | "mistral" => Arch::Llama,
            "qwen2" => Arch::Qwen2,
            "qwen3" => Arch::Qwen3,
            "qwen3moe" => Arch::Qwen3Moe,
            "gpt-oss" | "gptoss" => Arch::GptOss,
            "gemma3" => Arch::Gemma3,
            "gemma4" => Arch::Gemma4,
            "nemotron_h" | "nemotron_h_moe" => Arch::NemotronH,
            "mllama" => Arch::Mllama,
            "qwen4exp" => Arch::Qwen4,
            "qwen35" | "qwen35moe" => Arch::Qwen35,
            "inkling2" | "inkling2_loop" => Arch::Inkling2,
            "ergo" => Arch::Ergo,
            _ => return None,
        })
    }
}

/// How the router's logits become expert weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gating {
    /// Softmax over all experts, keep the top k (renormalised if `norm`).
    SoftmaxTopK { norm: bool },
    /// Keep the top k logits, softmax over those.
    TopKSoftmax,
    /// Nemotron-H, Inkling 2 and Ergo: each expert's weight is sigmoid(logit); the top k are
    /// picked by weight plus the layer's selection bias (`exp_probs_b`), then
    /// their unbiased weights are renormalised (if `norm`) and multiplied by `scale`.
    Sigmoid { norm: bool, scale: f32 },
}

/// Feed-forward activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// silu(gate) * up
    SwiGlu,
    /// gpt-oss: clamp, sigmoid(alpha x), (up + 1)
    SwiGluOai { alpha: f32, limit: f32 },
    /// gelu(gate) * up, GELU with the tanh approximation (Gemma).
    GeGlu,
    /// relu(up)², with no gate (Nemotron-H, Ergo).
    ReluSqr,
}

/// What a block computes. Transformer models are all [`LayerKind::Transformer`];
/// Nemotron-H gives each block exactly one mixer; Llama 3.2 Vision has
/// [`LayerKind::CrossAttention`] blocks between its transformer blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Attention, then a feed-forward network.
    Transformer,
    /// A Mamba2 selective state-space mixer (no KV cache: a fixed-size state).
    Mamba,
    /// Attention only.
    Attention,
    /// A feed-forward network only (dense ReLU², or a mixture of experts).
    Ffn,
    /// Llama 3.2 Vision: gated attention to the image's tokens (queries from
    /// the text, keys and values from the image encoder; no self-attention,
    /// no RoPE), then a gated feed-forward network. Tokens before the image
    /// (and every token when there is no image) pass through unchanged.
    CrossAttention,
    /// Qwen 3.5, 3.6 and 4: Gated DeltaNet linear attention (no KV cache: a
    /// fixed-size state per value head, see [`DeltaNet`]), then the
    /// feed-forward network.
    DeltaNet,
}

/// Mamba2 shapes (GGUF `ssm.*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ssm {
    /// Width of the causal convolution (`ssm.conv_kernel`).
    pub d_conv: usize,
    /// Inner width: heads × head width (`ssm.inner_size`).
    pub d_inner: usize,
    /// State size per head dimension (`ssm.state_size`).
    pub d_state: usize,
    /// SSM heads, each with its own time step and decay (`ssm.time_step_rank`).
    pub n_head: usize,
    /// Groups sharing B and C, and the groups of the gated RMS norm (`ssm.group_count`).
    pub n_group: usize,
}

impl Ssm {
    /// Width of each SSM head.
    pub fn head_dim(&self) -> usize {
        self.d_inner / self.n_head
    }

    /// Channels through the convolution: x, B and C.
    pub fn conv_channels(&self) -> usize {
        self.d_inner + 2 * self.n_group * self.d_state
    }

    /// Rows of `ssm_in`: z, x, B, C and the time steps.
    pub fn d_in_proj(&self) -> usize {
        2 * self.d_inner + 2 * self.n_group * self.d_state + self.n_head
    }

    /// Floats of convolution state per layer: the last `d_conv - 1` inputs of each channel.
    pub fn conv_state_len(&self) -> usize {
        (self.d_conv - 1) * self.conv_channels()
    }

    /// Floats of recurrent state per layer: `d_state` per inner dimension.
    pub fn ssm_state_len(&self) -> usize {
        self.d_inner * self.d_state
    }
}

/// Gated DeltaNet shapes of Qwen 3.5, 3.6 and 4 (GGUF `ssm.*`, as
/// llama.cpp reads them for `qwen35`, `qwen35moe` and `qwen4exp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNet {
    /// Width of the causal convolution over q, k and v (`ssm.conv_kernel`).
    pub d_conv: usize,
    /// Query/key heads (`ssm.group_count`).
    pub n_k_head: usize,
    /// Value heads, each with its own state, decay and update rate
    /// (`ssm.time_step_rank`); a multiple of `n_k_head`. Value head `h`
    /// reads query/key head `h % n_k_head` (the converter tiles them so).
    pub n_v_head: usize,
    /// Width of every query, key and value head (`ssm.state_size`).
    pub head_dim: usize,
}

impl DeltaNet {
    /// Reads `{arch}.ssm.conv_kernel`, `ssm.group_count`, `ssm.time_step_rank`
    /// and `ssm.state_size`, and checks `ssm.inner_size` (the value width)
    /// when the file has it.
    fn from_gguf(f: &GgufFile, arch: &str) -> Result<Self> {
        let key = |k: &str| format!("{arch}.{k}");
        let req = |k: &str| f.get_u64(&key(k)).map(|v| v as usize).with_context(|| format!("missing {}", key(k)));
        let delta = DeltaNet {
            d_conv: req("ssm.conv_kernel")?,
            n_k_head: req("ssm.group_count")?,
            n_v_head: req("ssm.time_step_rank")?,
            head_dim: req("ssm.state_size")?,
        };
        ensure!(
            delta.d_conv >= 2 && delta.n_k_head > 0 && delta.head_dim > 0 && delta.n_v_head % delta.n_k_head == 0,
            "unsupported linear attention shape {delta:?}"
        );
        if let Some(inner) = f.get_u64(&key("ssm.inner_size")) {
            ensure!(inner as usize == delta.value_dim(), "{} ({inner}) is not the value width {}", key("ssm.inner_size"), delta.value_dim());
        }
        Ok(delta)
    }

    /// Query (or key) channels: `n_k_head * head_dim`.
    pub fn key_dim(&self) -> usize {
        self.n_k_head * self.head_dim
    }

    /// Value channels: `n_v_head * head_dim`.
    pub fn value_dim(&self) -> usize {
        self.n_v_head * self.head_dim
    }

    /// Channels through the convolution: q, k and v.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Floats of convolution state: the last `d_conv - 1` inputs per channel.
    pub fn conv_state_len(&self) -> usize {
        (self.d_conv - 1) * self.conv_channels()
    }

    /// Floats of recurrent state: a `head_dim` × `head_dim` matrix per value head.
    pub fn state_len(&self) -> usize {
        self.n_v_head * self.head_dim * self.head_dim
    }
}

/// Qwen 4's QSA indexer (`attention.indexer.*`): each full-attention layer
/// scores blocks of `block` consecutive positions by one pooled key and
/// attends to the `top_k / block` best blocks plus the query's own
/// incomplete block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Indexer {
    /// Indexer query heads (`attention.indexer.head_count`).
    pub n_head: usize,
    /// Width of each indexer head (`attention.indexer.key_length`).
    pub head_dim: usize,
    /// Positions attended to besides the tail (`attention.indexer.top_k`).
    pub top_k: usize,
    /// Positions per block (`attention.compress_ratios`, the same for every
    /// layer that has one).
    pub block: usize,
}

impl Indexer {
    /// Blocks each query may pick.
    pub fn top_blocks(&self) -> usize {
        self.top_k / self.block
    }

    /// Whether every query at a position below `end` sees all of its
    /// complete blocks, so that QSA equals dense causal attention.
    pub fn dense_below(&self, end: usize) -> bool {
        end / self.block <= self.top_blocks()
    }
}

/// Qwen 4's Engram n-gram hash embedding (`ple.*`): for every token, each of
/// `(ngram - 1) * heads_per_ngram` heads hashes the token with its
/// predecessors (2-grams up to `ngram`-grams) into a row of the
/// `per_layer_token_embd` table; the rows, concatenated, are mixed into the
/// residual streams of layer `layer` through a key/value gate and a causal
/// convolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ple {
    /// The layer that reads the table (`ple.layers`; only one is supported).
    pub layer: usize,
    /// Longest n-gram hashed (`ple.ngram_size`); also the convolution's dilation.
    pub ngram: usize,
    /// Heads per n-gram length (`ple.heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Taps of the causal convolution (`ple.conv_kernel`).
    pub conv_kernel: usize,
    /// The token that cuts an n-gram (`ple.eos_token_id`): it and everything
    /// before it read as this token.
    pub eos: u64,
    /// The token an image embedding hashes as (`ple.image_token_id`,
    /// `<|image_pad|>`; [`Ple::eos`] for a file without the key), as
    /// llama.cpp's `ple_embd_token`: an image's positions, and the
    /// predecessors of the tokens after it, read as this token.
    pub image_token: u64,
    /// Width of one table row (`embedding_length_per_layer_input`).
    pub head_dim: usize,
    /// Per n-gram position multipliers of the hash (`ple.layer_multipliers`).
    pub multipliers: Vec<u64>,
    /// First row of each head's range (`ple.head_offsets`).
    pub offsets: Vec<u64>,
    /// Rows of each head's range (`ple.head_vocab_sizes`).
    pub vocab_sizes: Vec<u64>,
}

impl Ple {
    /// Hash heads (table rows read per token).
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Width of the concatenated rows of one token.
    pub fn width(&self) -> usize {
        self.n_heads() * self.head_dim
    }

    /// Positions of convolution history: `(conv_kernel - 1) * ngram`.
    pub fn conv_history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram
    }

    /// The table rows of the token at `ctx[0]` with its predecessors
    /// `ctx[1..]` (nearest first, `None` where there is none), as llama.cpp's
    /// `qwen4exp` input does it: a missing predecessor or an EOS among them
    /// reads as EOS from there on back (the token's own EOS cuts nothing);
    /// n-gram `n` hashes `XOR_j ctx[j] * multipliers[j]` over its `n`
    /// tokens (wrapping u64), and head `g` of it takes row
    /// `hash % vocab_sizes[h] + offsets[h]`, `h = (n - 2) * heads_per_ngram + g`.
    pub fn rows(&self, token: u32, prev: impl Fn(usize) -> Option<u32>, out: &mut Vec<u64>) {
        let mut ctx = vec![token as u64; self.ngram];
        let mut cut = false;
        for (s, c) in ctx.iter_mut().enumerate().skip(1) {
            let t = if cut { None } else { prev(s) };
            cut = cut || t.is_none_or(|t| t as u64 == self.eos);
            *c = if cut { self.eos } else { t.unwrap() as u64 };
        }
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
            }
            let base = (n - 2) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let h = base + g;
                out.push(mixed % self.vocab_sizes[h] + self.offsets[h]);
            }
        }
    }
}

/// Qwen 4's extra shapes (see [`Arch::Qwen4`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Shape {
    /// Residual streams (`hyper_connection.count`): the hidden state of a
    /// token is `hc` rows of `n_embd`.
    pub hc: usize,
    /// Width of the low-rank gate of each stream mixer (`hyper_connection.low_rank`).
    pub hc_rank: usize,
    /// The QSA indexer of the full-attention layers (`None`: dense attention).
    pub indexer: Option<Indexer>,
    /// The Engram table, if the model has one.
    pub ple: Option<Ple>,
}

impl Qwen4Shape {
    /// Reads the `{arch}.hyper_connection.*`, `attention.indexer.*`,
    /// `attention.compress_ratios` and `ple.*` keys (as llama.cpp's
    /// `qwen4exp` loader does), for a trunk of `n_layer` layers. (The
    /// linear-attention shapes are [`HParams::delta`].)
    fn from_gguf(f: &GgufFile, arch: &str, n_layer: usize) -> Result<Self> {
        let key = |k: &str| format!("{arch}.{k}");
        let req = |k: &str| f.get_u64(&key(k)).map(|v| v as usize).with_context(|| format!("missing {}", key(k)));
        let ints = |k: &str| f.get_array(&key(k)).and_then(|a| a.as_i64_vec());
        let hc = req("hyper_connection.count")?;
        let hc_rank = req("hyper_connection.low_rank")?;
        ensure!(hc > 1 && hc_rank > 0, "bad hyper-connection shape ({hc} streams, rank {hc_rank})");
        // One block size for every QSA layer; 0 marks a layer without one.
        let ratios: Vec<usize> = match ints("attention.compress_ratios") {
            Some(v) => v.iter().map(|&r| r.max(0) as usize).collect(),
            None => f.get_u64(&key("attention.compress_ratios")).map(|r| vec![r as usize; n_layer]).unwrap_or_default(),
        };
        let mut block = 0;
        for &r in ratios.iter().take(n_layer).filter(|&&r| r > 0) {
            ensure!(block == 0 || block == r, "QSA layers with different block sizes ({block} and {r}) are not supported");
            block = r;
        }
        let indexer = match (f.get_u64(&key("attention.indexer.head_count")), block) {
            (Some(n_head), b) if b > 0 => {
                let ix = Indexer {
                    n_head: n_head as usize,
                    head_dim: req("attention.indexer.key_length")?,
                    top_k: req("attention.indexer.top_k")?,
                    block: b,
                };
                ensure!(ix.n_head > 0 && ix.block > 1 && ix.top_k % ix.block == 0 && ix.top_k > 0, "unsupported QSA indexer {ix:?}");
                Some(ix)
            }
            _ => None,
        };
        let ple = match ints("ple.layers") {
            Some(layers) if !layers.is_empty() => {
                ensure!(layers.len() == 1, "{} lists {} layers; only one is supported", key("ple.layers"), layers.len());
                let layer = layers[0] as usize;
                ensure!(layer < n_layer, "Engram layer {layer} is out of range");
                let u64s = |k: &str| ints(k).map(|v| v.into_iter().map(|x| x as u64).collect::<Vec<u64>>()).with_context(|| format!("missing {}", key(k)));
                let eos = f.get_u64(&key("ple.eos_token_id")).with_context(|| format!("missing {}", key("ple.eos_token_id")))?;
                let p = Ple {
                    layer,
                    ngram: req("ple.ngram_size")?,
                    heads_per_ngram: req("ple.heads_per_ngram")?,
                    conv_kernel: req("ple.conv_kernel")?,
                    eos,
                    image_token: f.get_u64(&key("ple.image_token_id")).filter(|&t| t != 0).unwrap_or(eos),
                    head_dim: req("embedding_length_per_layer_input")?,
                    multipliers: u64s("ple.layer_multipliers")?,
                    offsets: u64s("ple.head_offsets")?,
                    vocab_sizes: u64s("ple.head_vocab_sizes")?,
                };
                ensure!((2..=8).contains(&p.ngram) && p.heads_per_ngram > 0 && p.conv_kernel > 0 && p.head_dim > 0, "unsupported Engram shape");
                ensure!(p.multipliers.len() >= p.ngram, "{} has too few entries", key("ple.layer_multipliers"));
                ensure!(
                    p.offsets.len() >= p.n_heads() && p.vocab_sizes.len() >= p.n_heads() && p.vocab_sizes[..p.n_heads()].iter().all(|&v| v > 0),
                    "bad Engram head ranges"
                );
                Some(p)
            }
            _ => None,
        };
        Ok(Qwen4Shape { hc, hc_rank, indexer, ple })
    }

    /// The table rows the Engram layer reads, `max(offset + vocab size)`.
    pub fn ple_rows(&self) -> u64 {
        self.ple.as_ref().map_or(0, |p| (0..p.n_heads()).map(|h| p.offsets[h] + p.vocab_sizes[h]).max().unwrap_or(0))
    }
}

/// The attention shape of one layer. Most models use one shape throughout;
/// Gemma 4's global layers differ from its sliding-window layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerAttn {
    /// Key/value heads.
    pub n_head_kv: usize,
    /// Width of each query, key and value head.
    pub head_dim: usize,
    /// Leading dims of each head that RoPE rotates.
    pub n_rot: usize,
    /// RoPE frequency base.
    pub rope_base: f32,
    /// Whether the file's `rope_freqs` factors apply (LLaMA 3: every layer;
    /// Gemma 4: global layers only, for its proportional RoPE).
    pub rope_factors: bool,
    /// Whether the model's context-extension scaling ([`HParams::rope_scaling`])
    /// applies (every layer, except Gemma 3's sliding-window layers).
    pub rope_scaled: bool,
    /// Sliding window in positions, counting the query's own (0: full attention).
    pub window: usize,
    /// No `attn_v`: values are the key projection, before its norm and RoPE (Gemma 4 global layers).
    pub v_from_k: bool,
}

/// How rotary position frequencies are stretched beyond the training context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    /// Plain RoPE.
    None,
    /// Positions divided by `factor`.
    Linear { factor: f32 },
    /// YaRN: frequencies between the `beta_fast` and `beta_slow` correction dims
    /// are blended from interpolated to extrapolated (weight `ext_factor`), for a
    /// model trained at `orig_ctx` and stretched by `factor`; attention is scaled
    /// by `attn_factor` (times YaRN's log term).
    Yarn { factor: f32, orig_ctx: f32, beta_fast: f32, beta_slow: f32, ext_factor: f32, attn_factor: f32 },
}

/// Inkling 2's extra shapes (see [`Arch::Inkling2`] and `model/inkling.rs`).
#[derive(Debug, Clone, PartialEq)]
pub struct InklingShape {
    /// The looped core: physical layers `loop_start..loop_end` run `passes`
    /// times in a row (`loop.*` keys; `inkling2` has no core: 0..0, 1 pass).
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    /// Width of the low-rank controllers that mix the previous pass's
    /// messages into a looped layer's inputs (`loop.gate_rank`).
    pub gate_rank: usize,
    /// Layers per block of the depth mixing (`attn_res.block_size`): the
    /// first layer of each block starts a new residual stream and the
    /// stream it ends joins the mixed states.
    pub block: usize,
    /// Relative-position features per head (`attention.relative_length`)
    /// and the distances the full-attention layers' bias covers
    /// (`attention.relative_extent`; the sliding-window layers' bias covers
    /// their window).
    pub n_rel: usize,
    pub rel_extent: usize,
    /// L2 caps of query and key heads (`attention.qk_clip`) and of the
    /// relative-position features (`attention.relative_clip`).
    pub qk_clip: f32,
    pub rel_clip: f32,
    /// The full-attention layers scale queries and relative features by
    /// `1 + alpha · ln(max(1, (pos + 1) / floor))`
    /// (`attention.log_scale_floor`, `attention.log_scale_alpha`).
    pub log_floor: f32,
    pub log_alpha: f32,
    /// Taps of the short convolutions (`shortconv.l_cache`).
    pub conv_len: usize,
    /// SITU, the experts' activation: `beta · tanh(g / beta) · sigmoid(g)
    /// · lb · tanh(u / lb)` (`activation.situ_beta`, `situ_linear_beta`).
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// Factor on the renormalised expert weights (`expert_weights_scale`).
    pub expert_scale: f32,
}

impl InklingShape {
    /// Reads the `{arch}.*` keys llama.cpp's `inkling2` and `inkling2_loop`
    /// loaders read, for `n_layer` physical layers.
    fn from_gguf(f: &GgufFile, arch: &str, n_layer: usize) -> Result<Self> {
        let key = |k: &str| format!("{arch}.{k}");
        let req = |k: &str| f.get_u64(&key(k)).map(|v| v as usize).with_context(|| format!("missing {}", key(k)));
        let reqf = |k: &str| f.get_f32(&key(k)).with_context(|| format!("missing {}", key(k)));
        let looped = arch == "inkling2_loop";
        let s = InklingShape {
            loop_start: if looped { req("loop.start")? } else { 0 },
            loop_end: if looped { req("loop.end")? } else { 0 },
            passes: if looped { req("loop.count")? } else { 1 },
            gate_rank: if looped { req("loop.gate_rank")? } else { 0 },
            block: req("attn_res.block_size")?,
            n_rel: req("attention.relative_length")?,
            rel_extent: req("attention.relative_extent")?,
            qk_clip: reqf("attention.qk_clip")?,
            rel_clip: reqf("attention.relative_clip")?,
            log_floor: req("attention.log_scale_floor")? as f32,
            log_alpha: reqf("attention.log_scale_alpha")?,
            conv_len: req("shortconv.l_cache")?,
            situ_beta: reqf("activation.situ_beta")?,
            situ_linear_beta: reqf("activation.situ_linear_beta")?,
            expert_scale: f.get_f32(&key("expert_weights_scale")).filter(|&v| v != 0.0).unwrap_or(1.0),
        };
        ensure!(s.block > 0 && s.n_rel > 0 && s.rel_extent > 0 && s.log_floor > 0.0, "bad Inkling 2 shape {s:?}");
        ensure!((2..=MAX_CONV_LEN).contains(&s.conv_len), "Inkling 2 convolutions of {} taps are not supported", s.conv_len);
        for v in [s.qk_clip, s.rel_clip, s.situ_beta, s.situ_linear_beta] {
            ensure!(v.is_finite() && v > 0.0, "bad Inkling 2 shape {s:?}");
        }
        ensure!(s.log_alpha.is_finite() && s.log_alpha >= 0.0, "bad Inkling 2 log scale {}", s.log_alpha);
        if looped {
            ensure!(!f.get_bool(&key("loop.varying")).unwrap_or(false), "Inkling 2 with a varying loop count is not supported");
            ensure!(
                s.passes >= 2 && s.gate_rank > 0 && s.loop_start > 0 && s.loop_start < s.loop_end && s.loop_end <= n_layer
                    && s.loop_start % s.block == 0 && s.loop_end % s.block == 0,
                "bad Inkling 2 loop: layers {}..{}, {} passes, rank {} (blocks of {})",
                s.loop_start, s.loop_end, s.passes, s.gate_rank, s.block
            );
        }
        Ok(s)
    }

    /// Whether physical layer `l` is in the looped core.
    pub fn in_core(&self, l: usize) -> bool {
        (self.loop_start..self.loop_end).contains(&l)
    }

    /// Times physical layer `l` runs per token: each run has its own KV
    /// cache and convolution history.
    pub fn visits(&self, l: usize) -> usize {
        if self.in_core(l) { self.passes } else { 1 }
    }

    /// Layer runs per token (llama.cpp's cache slots and "visits").
    pub fn n_visits(&self, n_layer: usize) -> usize {
        n_layer + (self.passes - 1) * (self.loop_end - self.loop_start)
    }

    /// Earlier block outputs mixed into physical layer `l`'s inputs (the
    /// passes over the core each start from the prelude's blocks): one per
    /// block that starts before `l`.
    pub fn blocks_before(&self, l: usize) -> usize {
        l.div_ceil(self.block)
    }
}

/// Most taps of Inkling 2's short convolutions (as llama.cpp allows).
pub const MAX_CONV_LEN: usize = 64;

/// Hyperparameters read from GGUF metadata (`{arch}.*` keys), with
/// architecture-specific defaults filled in.
#[derive(Debug, Clone)]
pub struct HParams {
    /// Model family.
    pub arch: Arch,
    /// `general.architecture` as written in the file.
    pub arch_name: String,
    /// Transformer blocks (the trunk; trailing multi-token prediction blocks
    /// are counted in [`HParams::n_nextn`] instead).
    pub n_layer: usize,
    /// Hidden size (residual stream width).
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads (fewer than `n_head` with GQA/MQA).
    pub n_head_kv: usize,
    /// Width of each query/key head.
    pub head_dim: usize,
    /// Width of each value head (must equal `head_dim` for now).
    pub head_dim_v: usize,
    /// Feed-forward hidden size of dense layers.
    pub n_ff: usize,
    /// Vocabulary size (rows of the output matrix).
    pub n_vocab: usize,
    /// Context length the model was trained for; caps the automatic context.
    pub n_ctx_train: usize,
    /// Leading dims of each head that RoPE rotates (partial rotary if < `head_dim`).
    pub n_rot: usize,
    /// RoPE frequency base (theta).
    pub rope_base: f32,
    /// Linear RoPE frequency scale from the file.
    pub rope_freq_scale: f32,
    /// 0: adjacent pairs (LLaMA), 1: halves (NeoX).
    pub rope_mode: u32,
    /// Context-extension scheme.
    pub rope_scaling: RopeScaling,
    /// RMS norm epsilon.
    pub rms_eps: f32,
    /// Mixture of experts (0 experts: dense).
    pub n_expert: usize,
    /// Experts each token is routed to.
    pub n_expert_used: usize,
    /// Feed-forward hidden size of each expert.
    pub n_ff_exp: usize,
    /// First layers with a dense feed-forward network in a mixture of
    /// experts (`leading_dense_block_count`; Ergo).
    pub n_dense_lead: usize,
    /// How router logits become expert weights.
    pub gating: Gating,
    /// Feed-forward activation.
    pub activation: Activation,
    /// Sliding-window size for the layers that use one (0: none).
    pub sliding_window: usize,
    /// Per-layer attention shapes (see [`HParams::attn`]); `n_head_kv`,
    /// `head_dim` and `n_rot` above are the largest of these.
    pub layers: Vec<LayerAttn>,
    /// Factor applied to token embeddings (Gemma 3 and 4: sqrt(n_embd)).
    pub embd_scale: f32,
    /// Attention logit scale; `None` for the usual 1/sqrt(head_dim) (Gemma 4: 1;
    /// Gemma 3 27B: 1/sqrt(n_embd / n_head)).
    pub attn_scale: Option<f32>,
    /// Values are RMS-normalized (without weights) before caching (Gemma 4).
    pub v_norm: bool,
    /// Norms on the attention and FFN outputs before the residual add
    /// (`post_attention_norm`, `post_ffw_norm`; Gemma 3 and 4, Ergo), and Gemma 4's
    /// per-layer output scale.
    pub sandwich_norms: bool,
    /// Final logits become `cap * tanh(logits / cap)` (0: off; Gemma 4: 30;
    /// Gemma 3 only if its file sets `final_logit_softcapping`).
    pub logit_softcap: f32,
    /// What each block computes (all [`LayerKind::Transformer`] but for Nemotron-H).
    pub kinds: Vec<LayerKind>,
    /// Mamba2 shapes, for models with [`LayerKind::Mamba`] blocks.
    pub ssm: Option<Ssm>,
    /// Feed-forward width of the shared expert next to the routed ones (Nemotron-H MoE, Ergo; 0: none).
    pub n_ff_shexp: usize,
    /// Positions each cross-attention layer's cache holds: the most image
    /// tokens one image yields (Llama 3.2 Vision: 4 tiles of 1601; 0 without
    /// cross-attention layers).
    pub n_cross_ctx: usize,
    /// Multi-token prediction ("NextN") blocks stored after the trunk, as
    /// `blk.{n_layer}.*` (Nemotron 3.5 Lightning: 1; 0 for other models).
    /// They predict the token after next from the trunk's last hidden state
    /// and serve as a built-in draft model for speculative decoding.
    pub n_nextn: usize,
    /// KV heads of the multi-token prediction block's attention (0 without one).
    pub nextn_head_kv: usize,
    /// LayerNorm epsilon (`attention.layer_norm_epsilon`): the Nemotron-H
    /// multi-token prediction head ends in a mean-centred LayerNorm.
    pub norm_eps: f32,
    /// Qwen 4's hyper-connections, QSA and Engram shapes.
    pub qwen4: Option<Qwen4Shape>,
    /// Gated DeltaNet shapes, for models with [`LayerKind::DeltaNet`]
    /// layers (Qwen 3.5, 3.6 and 4).
    pub delta: Option<DeltaNet>,
    /// M-RoPE sections (`rope.dimension_sections`, rotated pairs per
    /// position component: temporal, height, width, extra); all 0 without
    /// them. Qwen 3.5/3.6: `[11, 11, 10, 0]`, interleaved as in Qwen3-VL.
    /// Text has the same position in every component, which is plain
    /// RoPE; image tokens differ (see `qk_rope_store_mrope`).
    pub rope_sections: [u32; 4],
    /// Width of each layer's per-layer embedding (Gemma 4 E2B/E4B,
    /// `embedding_length_per_layer_input`; 0: none). A token's input to
    /// layer l mixes row l of its `per_layer_token_embd` entry with a
    /// projection of its embedding (see `model/ple.rs`).
    pub n_embd_per_layer: usize,
    /// Layers from this one on have no KV cache of their own and attend over
    /// an earlier layer's (Gemma 4 E2B/E4B, `attention.shared_kv_layers`; see
    /// [`HParams::kv_source`]); `n_layer` when every layer has its own.
    pub n_layer_kv: usize,
    /// Inkling 2's loop, depth-mixing, convolution and attention shapes.
    pub inkling: Option<InklingShape>,
}

impl HParams {
    /// Reads the hyperparameters of `f`; fails for unsupported architectures or
    /// missing required keys.
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let arch_name = f.architecture().context("GGUF has no general.architecture")?.to_owned();
        let Some(arch) = Arch::from_name(&arch_name) else {
            bail!("architecture {arch_name:?} is not supported yet (supported: llama, mistral, qwen2, qwen3, qwen3moe, gpt-oss, gemma3, gemma4, nemotron_h, nemotron_h_moe, mllama, qwen4exp, qwen35, qwen35moe, inkling2, inkling2_loop, ergo)");
        };
        let key = |k: &str| format!("{arch_name}.{k}");
        let req = |k: &str| f.get_u64(&key(k)).map(|v| v as usize).with_context(|| format!("missing {}", key(k)));
        let n_embd = req("embedding_length")?;
        // One count, or (Inkling 2) the same count per layer.
        let n_head = match f.get_array(&key("attention.head_count")).and_then(|a| a.as_i64_vec()) {
            Some(v) => {
                ensure!(!v.is_empty() && v[0] > 0 && v.iter().all(|&h| h == v[0]), "per-layer {} that differ are not supported", key("attention.head_count"));
                v[0] as usize
            }
            None => req("attention.head_count")?,
        };
        // Nemotron-H: no KV heads marks a block without attention.
        let hybrid = arch == Arch::NemotronH;
        let qwen4 = arch == Arch::Qwen4;
        let qwen35 = arch == Arch::Qwen35;
        // Both have Gated DeltaNet layers between their attention layers.
        let gdn = qwen4 || qwen35;
        // `block_count` includes the multi-token prediction blocks that
        // Nemotron 3.5 Lightning, Qwen 3.5/3.6 and Qwen 4 append after their
        // trunk (as llama.cpp does); the per-layer arrays below cover them too.
        let n_layer_all = req("block_count")?;
        let n_nextn = if hybrid || gdn { f.get_u64(&key("nextn_predict_layers")).unwrap_or(0) as usize } else { 0 };
        ensure!(n_nextn <= 1, "{arch_name} with {n_nextn} multi-token prediction blocks is not supported yet (only 1)");
        ensure!(n_nextn < n_layer_all, "bad {}", key("nextn_predict_layers"));
        let n_layer = n_layer_all - n_nextn;
        // A single value, or (Gemma 4, Nemotron-H) one per layer.
        let mut kv_heads: Vec<usize> = match f.get_array(&key("attention.head_count_kv")).and_then(|a| a.as_i64_vec()) {
            Some(v) => {
                ensure!(v.len() == n_layer_all && v.iter().all(|&h| h > 0 || (hybrid && h == 0)), "bad per-layer {}", key("attention.head_count_kv"));
                v.into_iter().map(|h| h as usize).collect()
            }
            None => vec![f.get_u64(&key("attention.head_count_kv")).map_or(n_head, |v| v as usize); n_layer_all],
        };
        let nextn_head_kv = kv_heads.split_off(n_layer).first().copied().unwrap_or(0);
        ensure!(n_nextn == 0 || nextn_head_kv > 0, "multi-token prediction block without attention is not supported");
        let n_head_kv = kv_heads.iter().copied().max().unwrap_or(n_head);
        // Nemotron-H: a block with neither KV heads nor a feed-forward width is
        // a Mamba2 mixer, one with KV heads is attention, the rest are FFNs.
        let mut ff_lens: Vec<usize> = match f.get_array(&key("feed_forward_length")).and_then(|a| a.as_i64_vec()) {
            Some(v) => {
                ensure!(v.len() == n_layer_all && v.iter().all(|&n| n >= 0), "bad per-layer {}", key("feed_forward_length"));
                v.into_iter().map(|n| n as usize).collect()
            }
            // Qwen 4 and Qwen 3.5's mixtures of experts have no dense layers,
            // and may not say how wide they would be.
            None if qwen4 || arch_name == "qwen35moe" => {
                vec![f.get_u64(&key("feed_forward_length")).or_else(|| f.get_u64(&key("expert_feed_forward_length"))).unwrap_or(0) as usize; n_layer_all]
            }
            None => vec![req("feed_forward_length")?; n_layer_all],
        };
        ff_lens.truncate(n_layer);
        // Llama 3.2 Vision lists its cross-attention layers.
        let cross: Vec<usize> = if arch == Arch::Mllama {
            let v = f
                .get_array(&key("attention.cross_attention_layers"))
                .and_then(|a| a.as_i64_vec())
                .with_context(|| format!("missing {}", key("attention.cross_attention_layers")))?;
            ensure!(v.iter().all(|&l| l >= 0 && (l as usize) < n_layer), "bad {}", key("attention.cross_attention_layers"));
            v.into_iter().map(|l| l as usize).collect()
        } else {
            Vec::new()
        };
        // Qwen 3.5/3.6 and 4: linear attention except in every
        // `full_attention_interval`-th layer, unless `attention.recurrent_layers`
        // lists them (as llama.cpp reads it).
        let recurrent: Vec<bool> = if gdn {
            match f.get_array(&key("attention.recurrent_layers")).and_then(|a| a.as_i64_vec()) {
                Some(v) => {
                    ensure!(v.len() >= n_layer, "bad {}", key("attention.recurrent_layers"));
                    v.iter().take(n_layer).map(|&r| r != 0).collect()
                }
                None => {
                    let every = f.get_u64(&key("full_attention_interval")).unwrap_or(4) as usize;
                    ensure!(every > 0, "bad {}", key("full_attention_interval"));
                    (0..n_layer).map(|l| (l + 1) % every != 0).collect()
                }
            }
        } else {
            Vec::new()
        };
        let kinds: Vec<LayerKind> = (0..n_layer)
            .map(|l| match (hybrid, kv_heads[l] > 0, ff_lens[l] > 0) {
                _ if cross.contains(&l) => LayerKind::CrossAttention,
                _ if gdn && recurrent[l] => LayerKind::DeltaNet,
                (false, _, _) => LayerKind::Transformer,
                (true, true, _) => LayerKind::Attention,
                (true, false, true) => LayerKind::Ffn,
                (true, false, false) => LayerKind::Mamba,
            })
            .collect();
        // Image tokens per image: up to `max_num_tiles` tiles of a class
        // token plus one per patch.
        let n_cross_ctx = if cross.is_empty() {
            0
        } else {
            let image = req("vision.image_size")?;
            let patch = req("vision.patch_size")?;
            ensure!(patch > 0 && image % patch == 0, "unsupported vision image size {image} (patches of {patch})");
            req("vision.max_num_tiles")? * ((image / patch).pow(2) + 1)
        };
        let ssm = if kinds.contains(&LayerKind::Mamba) {
            let s = Ssm {
                d_conv: req("ssm.conv_kernel")?,
                d_inner: req("ssm.inner_size")?,
                d_state: req("ssm.state_size")?,
                n_head: req("ssm.time_step_rank")?,
                n_group: req("ssm.group_count")?,
            };
            ensure!(
                s.d_conv >= 2 && s.n_head > 0 && s.n_group > 0 && s.d_inner % s.n_head == 0 && s.d_inner % s.n_group == 0 && s.n_head % s.n_group == 0,
                "unsupported Mamba2 shape {s:?}"
            );
            Some(s)
        } else {
            None
        };
        let head_dim = f.get_u64(&key("attention.key_length")).map_or(n_embd / n_head, |v| v as usize);
        let head_dim_v = f.get_u64(&key("attention.value_length")).map_or(head_dim, |v| v as usize);
        // Inkling 2 pads its embedding and output matrices past the vocabulary.
        let n_vocab = match f.get_u64(&key("vocab_size_unpadded")).or_else(|| f.get_u64(&key("vocab_size"))) {
            Some(v) => v as usize,
            None => f.get_array("tokenizer.ggml.tokens").map(|a| a.len()).context("unknown vocabulary size")?,
        };
        // Ollama's first gpt-oss conversion ("gptoss") gives the factor but not the type.
        let default_scaling = if arch == Arch::GptOss { "yarn" } else { "none" };
        let rope_scale_type = f.get_str(&key("rope.scaling.type")).unwrap_or(default_scaling);
        let rope_factor = f.get_f32(&key("rope.scaling.factor")).unwrap_or(1.0);
        let rope_freq_scale = match rope_scale_type {
            "linear" | "yarn" if rope_factor > 0.0 => 1.0 / rope_factor,
            _ => 1.0,
        };
        let rope_scaling = match rope_scale_type {
            "linear" if rope_factor > 1.0 => RopeScaling::Linear { factor: rope_factor },
            "yarn" if rope_factor > 1.0 => RopeScaling::Yarn {
                factor: rope_factor,
                orig_ctx: f.get_f32(&key("rope.scaling.original_context_length")).unwrap_or(4096.0),
                beta_fast: f.get_f32(&key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0),
                beta_slow: f.get_f32(&key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0),
                ext_factor: f.get_f32(&key("rope.scaling.yarn_ext_factor")).filter(|v| *v >= 0.0).unwrap_or(1.0),
                attn_factor: f.get_f32(&key("rope.scaling.attn_factor")).unwrap_or(1.0),
            },
            _ => RopeScaling::None,
        };
        let n_expert = f.get_u64(&key("expert_count")).unwrap_or(0) as usize;
        let n_rot = f.get_u64(&key("rope.dimension_count")).map_or(head_dim, |v| v as usize);
        let rope_base = match f.get_f32(&key("rope.freq_base")) {
            Some(b) => b,
            None if arch == Arch::Gemma3 => f.get_f32(&key("rope.global.freq_base")).unwrap_or(1_000_000.0),
            None => 10000.0,
        };
        let sliding_window = f.get_u64(&key("attention.sliding_window")).unwrap_or(0) as usize;
        // Gemma 4 lists which layers are windowed; gpt-oss alternates, starting
        // windowed; Gemma 3 has a global layer after every five windowed ones
        // (or every n-th layer for a single `sliding_window_pattern` n, as in llama.cpp),
        // Ergo after every three (antirez's files say `global_period`).
        let swa_pattern: Vec<bool> = match f.get_array(&key("attention.sliding_window_pattern")) {
            Some(gguf::Array::Bool(v)) => {
                ensure!(v.len() == n_layer, "bad {}", key("attention.sliding_window_pattern"));
                v.clone()
            }
            _ => {
                let period = match arch {
                    Arch::GptOss => 2,
                    Arch::Gemma3 => f.get_u64(&key("attention.sliding_window_pattern")).map_or(6, |v| v as usize),
                    Arch::Ergo => f
                        .get_u64(&key("attention.sliding_window_pattern"))
                        .or_else(|| f.get_u64(&key("attention.global_period")))
                        .map_or(4, |v| v as usize),
                    _ => 0,
                };
                (0..n_layer).map(|l| period > 0 && (l + 1) % period != 0).collect()
            }
        };
        // Gemma 3: windowed layers use their own RoPE base (llama.cpp's
        // `rope.freq_base_swa`, Ollama's first conversion `rope.local.freq_base`;
        // 10000 when absent) without the rope scaling; the global layers use
        // `rope.freq_base` (or Ollama's `rope.global.freq_base`).
        let rope_base_swa = f
            .get_f32(&key("rope.freq_base_swa"))
            .or_else(|| f.get_f32(&key("rope.local.freq_base")))
            .unwrap_or(10000.0);
        let layers: Vec<LayerAttn> = (0..n_layer)
            .map(|l| {
                let swa = swa_pattern[l] && sliding_window > 0;
                let shape = LayerAttn {
                    // Blocks without attention keep the model's shape (unused).
                    n_head_kv: if kv_heads[l] > 0 { kv_heads[l] } else { n_head_kv },
                    head_dim,
                    n_rot,
                    rope_base,
                    rope_factors: true,
                    rope_scaled: true,
                    window: if swa { sliding_window } else { 0 },
                    v_from_k: false,
                };
                if arch == Arch::Gemma3 && swa {
                    return LayerAttn { rope_base: rope_base_swa, rope_scaled: false, ..shape };
                }
                // Nemotron-H's attention has no positional encoding.
                // Nor have Ergo's global layers.
                if hybrid || (arch == Arch::Ergo && !swa) {
                    return LayerAttn { n_rot: 0, ..shape };
                }
                if arch != Arch::Gemma4 {
                    return shape;
                }
                let has_v = f.tensor(&format!("blk.{l}.attn_v.weight")).is_some();
                if swa {
                    let hd = f.get_u64(&key("attention.key_length_swa")).map_or(head_dim, |v| v as usize);
                    LayerAttn {
                        head_dim: hd,
                        n_rot: f.get_u64(&key("rope.dimension_count_swa")).map_or(hd, |v| v as usize),
                        rope_base: f.get_f32(&key("rope.freq_base_swa")).unwrap_or(rope_base),
                        rope_factors: false,
                        v_from_k: !has_v,
                        ..shape
                    }
                } else {
                    LayerAttn { v_from_k: !has_v, ..shape }
                }
            })
            .collect();
        let gemma4 = arch == Arch::Gemma4;
        let shared_kv = if gemma4 { f.get_u64(&key("attention.shared_kv_layers")).unwrap_or(0) as usize } else { 0 };
        let gemma = matches!(arch, Arch::Gemma3 | Arch::Gemma4);
        let mut hp = HParams {
            arch,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            n_ff: ff_lens.iter().copied().max().unwrap_or(0),
            n_vocab,
            n_ctx_train: f.get_u64(&key("context_length")).map_or(4096, |v| v as usize),
            n_rot: layers.iter().map(|a| a.n_rot).max().unwrap_or(n_rot),
            rope_base,
            rope_freq_scale,
            // Qwen 3.5's and 4's interleaved M-RoPE is plain NeoX RoPE for
            // text, whose position is the same in every section.
            rope_mode: match arch {
                Arch::Llama | Arch::Mllama | Arch::Ergo => 0,
                Arch::Qwen2
                | Arch::Qwen3
                | Arch::Qwen3Moe
                | Arch::GptOss
                | Arch::Gemma3
                | Arch::Gemma4
                | Arch::NemotronH
                | Arch::Qwen4
                | Arch::Qwen35
                | Arch::Inkling2 => 1,
            },
            rope_scaling,
            rms_eps: f.get_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5),
            n_expert,
            n_expert_used: f.get_u64(&key("expert_used_count")).unwrap_or(0) as usize,
            n_ff_exp: f.get_u64(&key("expert_feed_forward_length")).map_or(0, |v| v as usize),
            n_dense_lead: if arch == Arch::Ergo { f.get_u64(&key("leading_dense_block_count")).unwrap_or(0) as usize } else { 0 },
            gating: match arch {
                Arch::GptOss => Gating::TopKSoftmax,
                Arch::NemotronH => Gating::Sigmoid {
                    norm: f.get_bool(&key("expert_weights_norm")).unwrap_or(false),
                    scale: f.get_f32(&key("expert_weights_scale")).filter(|&s| s > 0.0).unwrap_or(1.0),
                },
                // antirez's files leave out the renormalisation, which Ergo always has.
                Arch::Ergo => Gating::Sigmoid {
                    norm: f.get_bool(&key("expert_weights_norm")).unwrap_or(true),
                    scale: f.get_f32(&key("expert_weights_scale")).filter(|&s| s > 0.0).unwrap_or(1.0),
                },
                // Qwen 3.5 and 4 always renormalise (llama.cpp passes norm_w = true).
                Arch::Qwen4 | Arch::Qwen35 => Gating::SoftmaxTopK { norm: true },
                // Inkling 2: sigmoid weights, always renormalised (llama.cpp's norm_w = true).
                Arch::Inkling2 => Gating::Sigmoid { norm: true, scale: f.get_f32(&key("expert_weights_scale")).filter(|&s| s != 0.0).unwrap_or(1.0) },
                _ => Gating::SoftmaxTopK { norm: f.get_bool(&key("expert_weights_norm")).unwrap_or(matches!(arch, Arch::Qwen3Moe | Arch::Gemma4)) },
            },
            activation: match arch {
                Arch::GptOss => Activation::SwiGluOai { alpha: 1.702, limit: 7.0 },
                Arch::Gemma3 | Arch::Gemma4 => Activation::GeGlu,
                Arch::NemotronH | Arch::Ergo => Activation::ReluSqr,
                _ => Activation::SwiGlu,
            },
            sliding_window,
            head_dim: layers.iter().map(|a| a.head_dim).max().unwrap_or(head_dim),
            head_dim_v: if gemma4 { layers.iter().map(|a| a.head_dim).max().unwrap_or(head_dim_v) } else { head_dim_v },
            layers,
            embd_scale: if gemma { (n_embd as f32).sqrt() } else { 1.0 },
            attn_scale: match arch {
                Arch::Gemma4 => Some(1.0),
                // Gemma 3 27B scales by its query_pre_attn_scalar, n_embd / n_head
                // (168), not by the head width (128); llama.cpp tells it by its 62 layers.
                Arch::Gemma3 if n_layer == 62 => Some(1.0 / ((n_embd / n_head) as f32).sqrt()),
                _ => None,
            },
            v_norm: gemma4,
            sandwich_norms: gemma || arch == Arch::Ergo,
            logit_softcap: if gemma || arch == Arch::Inkling2 { f.get_f32(&key("final_logit_softcapping")).unwrap_or(0.0).max(0.0) } else { 0.0 },
            kinds,
            ssm,
            n_ff_shexp: if hybrid || gdn || arch == Arch::Ergo { f.get_u64(&key("expert_shared_feed_forward_length")).unwrap_or(0) as usize } else { 0 },
            n_cross_ctx,
            n_nextn,
            nextn_head_kv,
            norm_eps: f.get_f32(&key("attention.layer_norm_epsilon")).unwrap_or(1e-5),
            qwen4: if qwen4 { Some(Qwen4Shape::from_gguf(f, &arch_name, n_layer)?) } else { None },
            delta: if gdn { Some(DeltaNet::from_gguf(f, &arch_name)?) } else { None },
            rope_sections: match f.get_array(&key("rope.dimension_sections")).and_then(|a| a.as_i64_vec()) {
                Some(v) => {
                    ensure!(v.len() <= 4 && v.iter().all(|&s| (0..=4096).contains(&s)), "bad {}", key("rope.dimension_sections"));
                    let mut s = [0u32; 4];
                    for (d, &x) in s.iter_mut().zip(&v) {
                        *d = x as u32;
                    }
                    s
                }
                None => [0; 4],
            },
            arch_name: arch_name.clone(),
            n_embd_per_layer: if gemma4 { f.get_u64(&key("embedding_length_per_layer_input")).unwrap_or(0) as usize } else { 0 },
            n_layer_kv: n_layer - shared_kv.min(n_layer),
            inkling: if arch == Arch::Inkling2 { Some(InklingShape::from_gguf(f, &arch_name, n_layer)?) } else { None },
        };
        if hp.n_expert > 0 {
            if hp.n_expert_used == 0 || hp.n_expert_used > hp.n_expert || hp.n_expert_used > 16 {
                bail!("unsupported expert configuration ({} of {})", hp.n_expert_used, hp.n_expert);
            }
            if hp.n_ff_exp == 0 {
                hp.n_ff_exp = hp.n_ff;
            }
        }
        if (matches!(hp.arch, Arch::Qwen3Moe | Arch::GptOss) || hp.arch_name == "qwen35moe") && hp.n_expert == 0 {
            bail!("{} model has no experts", hp.arch_name);
        }
        if hp.arch == Arch::Ergo {
            ensure!(f.get_u64(&key("expert_gating_func")).unwrap_or(2) == 2, "Ergo with other than sigmoid expert gating is not supported");
            ensure!(hp.n_expert > 0 && hp.n_ff_shexp > 0, "Ergo without experts and a shared expert is not supported");
            ensure!(hp.n_embd <= hp.n_head * hp.head_dim && hp.n_embd <= hp.n_ff.max(hp.n_ff_shexp), "unsupported Ergo shape: {} wide with {} heads of {}", hp.n_embd, hp.n_head, hp.head_dim);
        }
        if hp.arch_name == "qwen35" {
            ensure!(hp.n_expert == 0 && hp.n_ff > 0, "qwen35 model without a dense feed-forward network");
        }
        if hp.arch == Arch::NemotronH {
            ensure!(
                f.get_u64(&key("expert_group_count")).unwrap_or(1) <= 1,
                "Nemotron-H with grouped expert routing is not supported yet"
            );
            ensure!(f.get_u64(&key("moe_latent_size")).unwrap_or(0) == 0, "Nemotron-H latent MoE (Nemotron 3 Super) is not supported yet");
            ensure!(hp.n_expert == 0 || hp.n_ff_shexp > 0, "Nemotron-H MoE without a shared expert is not supported yet");
        }
        if hp.n_layer_kv < hp.n_layer {
            // As llama.cpp: shared layers read the last layer with its own
            // cache of their kind, n_layer_kv - 2 (sliding-window) or - 1 (global).
            ensure!(hp.n_layer_kv >= 2, "{} shared KV layers leave fewer than two with a cache", hp.n_layer - hp.n_layer_kv);
            for l in hp.n_layer_kv..hp.n_layer {
                let (a, s) = (&hp.layers[l], &hp.layers[hp.kv_source(l)]);
                ensure!(
                    a.window == s.window && a.head_dim == s.head_dim && a.n_head_kv == s.n_head_kv && a.n_rot == s.n_rot,
                    "layer {l} shares the KV cache of layer {}, which has another shape",
                    hp.kv_source(l)
                );
            }
        }
        if hp.n_embd_per_layer > 0 {
            ensure!(hp.n_embd_per_layer % 32 == 0, "per-layer embeddings of {} values are not supported", hp.n_embd_per_layer);
        }
        if hp.n_nextn > 0 && hp.n_head % hp.nextn_head_kv != 0 {
            bail!("multi-token prediction block: head_count ({}) is not a multiple of head_count_kv ({})", hp.n_head, hp.nextn_head_kv);
        }
        for (l, a) in hp.layers.iter().enumerate() {
            if hp.n_head % a.n_head_kv != 0 {
                bail!("layer {l}: head_count ({}) is not a multiple of head_count_kv ({})", hp.n_head, a.n_head_kv);
            }
            if a.head_dim % 2 != 0 || a.head_dim > MAX_HEAD_DIM || a.n_rot > a.head_dim || a.n_rot % 2 != 0 {
                bail!("layer {l}: unsupported head size {} (rotary {})", a.head_dim, a.n_rot);
            }
        }
        if hp.head_dim_v != hp.head_dim {
            bail!("unsupported head sizes {} (keys) and {} (values)", hp.head_dim, hp.head_dim_v);
        }
        Ok(hp)
    }

    /// Attention shape of layer `l`.
    pub fn attn(&self, l: usize) -> &LayerAttn {
        &self.layers[l]
    }

    /// Sliding window of layer `l` (0: full attention).
    pub fn layer_window(&self, l: usize) -> usize {
        self.layers[l].window
    }

    /// Per-pair rotary frequencies (angle = position * `table[i]`) and the
    /// magnitude scale for the model's widest rotary size and base, folding in
    /// linear/LLaMA 3/YaRN scaling exactly as ggml's rope does.
    /// `freq_factors`: the `rope_freqs` tensor (LLaMA 3, Gemma 4).
    pub fn rope_table(&self, freq_factors: Option<&[f32]>) -> (Vec<f32>, f32) {
        self.rope_table_for(self.n_rot, self.rope_base, freq_factors)
    }

    /// [`HParams::rope_table`] for layer `l`'s rotary size and base (and its
    /// frequency factors and scaling, where they apply).
    pub fn layer_rope_table(&self, l: usize, freq_factors: Option<&[f32]>) -> (Vec<f32>, f32) {
        let a = &self.layers[l];
        let scaling = if a.rope_scaled { self.rope_scaling } else { RopeScaling::None };
        self.rope_table_scaled(a.n_rot, a.rope_base, freq_factors.filter(|_| a.rope_factors), scaling)
    }

    fn rope_table_for(&self, n: usize, base: f32, freq_factors: Option<&[f32]>) -> (Vec<f32>, f32) {
        self.rope_table_scaled(n, base, freq_factors, self.rope_scaling)
    }

    fn rope_table_scaled(&self, n: usize, base: f32, freq_factors: Option<&[f32]>, scaling: RopeScaling) -> (Vec<f32>, f32) {
        let base = base as f64;
        let (freq_scale, ext, attn, dims) = match scaling {
            RopeScaling::None => (1.0f64, 0.0f64, 1.0f64, (0.0, 0.0)),
            RopeScaling::Linear { factor } => (1.0 / factor as f64, 0.0, 1.0, (0.0, 0.0)),
            RopeScaling::Yarn { factor, orig_ctx, beta_fast, beta_slow, ext_factor, attn_factor } => {
                let corr = |beta: f64| n as f64 * (orig_ctx as f64 / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
                let lo = corr(beta_fast as f64).floor().max(0.0);
                let hi = corr(beta_slow as f64).ceil().min(n as f64 - 1.0);
                (1.0 / factor as f64, ext_factor as f64, attn_factor as f64, (lo, hi))
            }
        };
        let table = (0..n / 2)
            .map(|i| {
                let mut inv = base.powf(-2.0 * i as f64 / n as f64);
                if let Some(ff) = freq_factors {
                    inv /= ff.get(i).copied().unwrap_or(1.0) as f64;
                }
                let mix = if ext != 0.0 {
                    let y = (i as f64 - dims.0) / (dims.1 - dims.0).max(0.001);
                    (1.0 - y.clamp(0.0, 1.0)) * ext
                } else {
                    0.0
                };
                (inv * (freq_scale * (1.0 - mix) + mix)) as f32
            })
            .collect();
        let mscale = if ext != 0.0 { attn * (1.0 + 0.1 * (1.0 / freq_scale).ln()) } else { attn };
        (table, mscale as f32)
    }

    /// Whether layer `l` attends to the text (and so has a KV cache of its tokens).
    pub fn has_attention(&self, l: usize) -> bool {
        matches!(self.kinds[l], LayerKind::Transformer | LayerKind::Attention)
    }

    /// Whether layer `l` is a cross-attention layer (Llama 3.2 Vision), whose
    /// cache holds the image's keys and values ([`HParams::n_cross_ctx`] positions).
    pub fn is_cross(&self, l: usize) -> bool {
        self.kinds[l] == LayerKind::CrossAttention
    }

    /// Whether the model keeps a recurrent state (Mamba2 blocks, Gated
    /// DeltaNet layers, Qwen 4's Engram convolution), which can only move
    /// forward: such caches can't be rewound or saved aside.
    pub fn is_recurrent(&self) -> bool {
        self.ssm.is_some() || self.delta.is_some() || self.qwen4.is_some()
    }

    /// Floats of hidden state per token between layers (and between
    /// devices): `n_embd`, Qwen 4's `hc` streams of it, or Inkling 2's
    /// current stream plus the block outputs its depth mixing keeps (laid
    /// out stream by stream, see `model/inkling.rs`).
    pub fn n_resid(&self) -> usize {
        let streams = match (&self.qwen4, &self.inkling) {
            (Some(q), _) => q.hc,
            (None, Some(i)) => 1 + i.blocks_before(self.n_layer),
            (None, None) => 1,
        };
        self.n_embd * streams
    }

    /// The layer whose KV cache layer `l` attends over: `l` itself, or for
    /// Gemma 4's shared layers (from [`HParams::n_layer_kv`] on) the last
    /// layer with its own cache of the same kind, as llama.cpp picks it.
    pub fn kv_source(&self, l: usize) -> usize {
        if l < self.n_layer_kv { l } else { self.n_layer_kv - if self.layers[l].window > 0 { 2 } else { 1 } }
    }

    /// Whether layer `l` reads another layer's KV cache instead of its own.
    pub fn shares_kv(&self, l: usize) -> bool {
        l >= self.n_layer_kv
    }

    /// Query heads per KV head (the GQA group size) of layer `l`.
    pub fn n_rep(&self, l: usize) -> usize {
        self.n_head / self.layers[l].n_head_kv
    }
}
