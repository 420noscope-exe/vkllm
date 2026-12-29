//! A loaded model: weights, KV cache and scratch buffers spread over one or
//! more Vulkan devices, plus the forward pass.
//!
//! Multi-GPU works by layer split (pipeline parallelism): each device holds a
//! contiguous range of layers and their KV cache. A step runs device 0's
//! layers, hands the hidden state (n_tokens x n_embd floats) to device 1
//! through host memory, and so on. That hand-off is a few KB per token, so
//! devices of any vendor combine without peer-to-peer support.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use gguf::{GgmlType, GgufFile, TensorInfo};
use gpu::{Buffer, BufferSlice, Device, DeviceInfo, Instance, MemoryKind, Recorder};

use crate::arch::{Arch, HParams, LayerAttn, LayerKind};
use crate::kernels::*;
pub use crate::placement::AUTO_CTX_MIN;
use crate::placement::{FIT_MARGIN, Placement};
use crate::quiet;
use crate::repack;
use crate::sampler::Penalties;
use crate::tokenizer::Tokenizer;
use crate::vision::{MllamaVision, PreparedImage};

mod cross;
mod draft;
mod ergo;
mod gated_attn;
mod gdn;
mod hybrid;
mod inkling;
mod mtp;
mod qwen35;
mod qwen4;
mod spark;
mod stream;
mod images;
mod place;
mod ple;
mod share;

pub use images::{IMAGE_EMBD, ProjectorKind, projector_kind};
pub use draft::MAX_DRAFT;
pub use cross::cross_images;
pub use mtp::{MTP_MAX_DRAFT, Nextn, nextn_from_env};
pub use place::PlaceReport;
pub use share::{LEAST_CTX_MAX, NoRoom, SHARED_CTX_MIN, Sharing, shared_ctx};
pub use stream::{parse_size, CoreWeights, StreamMode, StreamOptions, StreamStats};

/// How to load a model.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Vulkan device indices (as listed by `vkllm devices`). Empty: every usable GPU.
    pub devices: Vec<usize>,
    /// Relative share of layers per device (same order as `devices`).
    /// `None`: proportional to each device's free memory.
    pub split: Option<Vec<f32>>,
    /// Context length (KV cache positions). 0: by total VRAM (see [`default_ctx`]), capped at the
    /// model's training context, and shrunk (not below [`AUTO_CTX_MIN`]) until the model and its
    /// KV cache fit in VRAM.
    pub n_ctx: usize,
    /// Most tokens processed per forward pass.
    pub n_batch: usize,
    /// Put weights, KV cache and scratch in system memory when they don't fit in VRAM.
    pub allow_host_memory: bool,
    /// Record per-kernel GPU timings.
    pub profile: bool,
    /// Bytes to leave free on the last device (besides room for `draft`).
    pub reserve_last: u64,
    /// The draft model to be loaded after the model ([`Model::load_draft`]):
    /// room is kept on the last device for its weights and buffers (with
    /// Inkling 2's, a KV cache of the chosen context).
    pub draft: Option<std::path::PathBuf>,
    /// Which multi-token prediction head to load for speculative decoding,
    /// if the model has one (Nemotron 3.5 Lightning, Qwen 3.6 27b and 35b;
    /// see `model/mtp.rs`). A head costs its weights (~1.1 GB for Nemotron,
    /// 0.3 and 0.55 GB for Qwen 3.6 27b and 35b), a small KV cache and
    /// snapshots of the recurrent (Mamba2 or Gated DeltaNet) states, and
    /// keeping its cache up to date costs time on every batch.
    /// [`Nextn::On`] by default here; `run` and `serve` set it from
    /// [`nextn_from_env`] (Qwen 3.5/3.6's head unless `$VKLLM_DRAFT` is 0,
    /// Nemotron's only when it asks for drafts).
    pub nextn: Nextn,
    /// The model's vision projector (a separate GGUF in Ollama's store, layer
    /// `application/vnd.ollama.image.projector`): the image encoder of Qwen
    /// 3.5/3.6, Qwen 4, Gemma 3 and 4, LLaVA or Inkling 2 (see [`projector_kind`]),
    /// loaded onto the last device so the model takes images (see
    /// [`Model::set_images`]). Ignored for other models and projectors.
    pub projector: Option<std::path::PathBuf>,
    /// How layers are placed on two or more devices without `split` (see
    /// [`crate::placement`]): [`Placement::Auto`] by default.
    pub placement: Placement,
    /// Reading the experts of a mixture-of-experts model from disk as they
    /// are needed, for models larger than memory (see [`StreamOptions`]).
    pub stream: StreamOptions,
    /// The files after the first of a split model that the model store holds
    /// under other names (see [`gguf::GgufFile::open_split`]). Empty for a
    /// model in one file, or whose files keep their names.
    pub parts: Vec<std::path::PathBuf>,
    /// The other models on the same devices, loaded now or meant to be
    /// (see [`Sharing`]). None by default: the model may fill the devices.
    pub sharing: Sharing,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            devices: Vec::new(),
            split: None,
            n_ctx: 0,
            n_batch: 512,
            allow_host_memory: true,
            profile: false,
            reserve_last: 0,
            draft: None,
            nextn: Nextn::On,
            projector: None,
            placement: Placement::Auto,
            stream: StreamOptions::default(),
            parts: Vec::new(),
            sharing: Sharing::default(),
        }
    }
}

/// Scratch budget for attention scores (n_head x query chunk x n_ctx floats).
const SCORES_BUDGET: u64 = 64 << 20;
/// Estimated FLOPs per GPU submission before a forward pass is split into
/// another one (keeps each job well under driver hang timeouts, even on slow GPUs).
const SUBMIT_FLOPS: u64 = 40_000_000_000;

/// Most prompt tokens the layers take at once when experts are streamed
/// (see [`Model::forward_wide`]).
const WIDE_BATCH: usize = 4096;
/// Share of a device's free memory that speed-based placement fills (`legacy`).
const VRAM_FILL: f64 = 0.85;
/// Devices whose measured read rates are within this factor count as equally
/// fast (`legacy` placement).
const SAME_SPEED: f64 = 1.05;
/// Largest piece of a weight tensor uploaded through staging at once.
const STAGING_BYTES: usize = 32 << 20;

struct Chunk {
    buf: Buffer,
    row0: u32,
    rows: u32,
    d_off: u32,
}

/// A weight tensor on one device, split into row chunks that each fit in a
/// storage buffer binding.
struct Tensor {
    ty: GgmlType,
    k: u32,
    /// Expert tensors: rows per expert (chunks hold whole experts). 0 otherwise.
    rows_per_expert: u32,
    /// Empty for streamed experts, whose weights are in the device's bank.
    chunks: Vec<Chunk>,
    /// For streamed experts: which ones (see `stream`).
    stream: Option<stream::StreamRef>,
}

impl Tensor {
    fn whole(&self) -> BufferSlice<'_> {
        self.chunks[0].buf.whole()
    }

    /// Weights in the tensor, over all experts.
    fn params(&self) -> u64 {
        let rows = self.stream.map_or_else(|| self.chunks.iter().map(|c| c.rows as u64).sum(), |s| s.rows as u64);
        rows * self.k as u64
    }
}

/// Takes the uploaded tensor `name` out of `tensors`, if it is there.
fn take_tensor(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Option<Tensor> {
    let i = tensors.iter().position(|(n, _)| n == name)?;
    Some(tensors.swap_remove(i).1)
}

/// Takes the uploaded tensor `name` out of `tensors`, or fails naming it.
fn need_tensor(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Result<Tensor> {
    take_tensor(tensors, name).with_context(|| format!("missing {name}"))
}

/// Rows of a tensor, over all its chunks.
fn tensor_rows(t: &Tensor) -> usize {
    t.chunks.iter().map(|c| c.rows as usize).sum()
}

struct Layer {
    attn_norm: Tensor,
    wq: Tensor,
    /// None for layers that reuse another layer's KV cache (see `kv_src`).
    wk: Option<Tensor>,
    /// None when values are the key projection (Gemma 4 global layers).
    wv: Option<Tensor>,
    wo: Tensor,
    bq: Option<Tensor>,
    bk: Option<Tensor>,
    bv: Option<Tensor>,
    bo: Option<Tensor>,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    /// Per-head attention-sink logits (gpt-oss).
    sinks: Option<Tensor>,
    /// Sliding window (0: full attention).
    window: u32,
    /// Head shapes and RoPE of this layer.
    attn: LayerAttn,
    /// Index of this layer's table in `Shard::rope_tables`.
    rope: usize,
    /// Positions the cache holds: `n_ctx`, or for ring caches (see
    /// [`Model::ring`]) the window plus a batch, position p in slot p % len.
    cache_len: u32,
    ffn_norm: Tensor,
    ffn: Ffn,
    /// Gemma's norms on the attention and FFN outputs (before the residual add).
    post_attn_norm: Option<Tensor>,
    post_ffn_norm: Option<Tensor>,
    /// Ergo's per-channel factors on the residuals the two are added to.
    resid: Option<(Tensor, Tensor)>,
    /// Factor on the layer's output (Gemma 4's `layer_output_scale`; 1 otherwise).
    out_scale: f32,
    /// Cross-attention layers (Llama 3.2 Vision): tanh of the attention and
    /// feed-forward gates. Their caches hold the image's keys and values.
    cross: Option<(f32, f32)>,
    /// Gemma 4 E2B/E4B: the local index of the layer whose KV cache this one
    /// attends over (it computes queries only and has a placeholder cache).
    kv_src: Option<usize>,
    /// Gemma 4 E2B/E4B: the layer's per-layer input weights (see `ple.rs`).
    ple: Option<ple::LayerPle>,
    k_cache: Buffer,
    v_cache: Buffer,
}

enum Ffn {
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
    },
    /// Mixture of experts: a router picks `n_expert_used` experts per token.
    Moe {
        router: Tensor,
        router_b: Option<Tensor>,
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        gate_b: Option<Tensor>,
        up_b: Option<Tensor>,
        down_b: Option<Tensor>,
    },
    /// Gemma 4 26B-A4B: a dense GELU MLP and a mixture of experts side by side.
    /// x = attn_out; dense = norm₁(MLP(norm(x))); router logits from
    /// rms(x) · `router_norm` / √n_embd; experts read norm(x; `pre_norm_2`) through
    /// fused gate/up rows; each expert's output is scaled by `down_scale`; the
    /// FFN output is norm(dense + norm₂(experts)) (see llama.cpp's gemma4.cpp).
    Gemma4Moe {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        post_norm_1: Tensor,
        router: Tensor,
        router_norm: Tensor,
        pre_norm_2: Tensor,
        gate_up_exps: Tensor,
        down_exps: Tensor,
        down_scale: Tensor,
        post_norm_2: Tensor,
    },
    /// `down(relu(up)²)` (Ergo's first layers).
    Plain { up: Tensor, down: Tensor },
    /// Ergo's mixture of experts (see `ergo.rs`).
    Ergo(Box<ergo::Moe>),
}

/// Scratch for mixture-of-experts layers.
struct MoeAct {
    router: Buffer,
    ids: Buffer,
    wts: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    /// `moe_sort`'s lists of the pairs by expert (8-bit expert products).
    route: Buffer,
    /// The slots of experts streamed from disk, when they are.
    bank: Option<stream::Bank>,
}

impl MoeAct {
    /// Expert tensor `w`'s weights in the bank, if it is streamed.
    fn view(&self, w: &Tensor) -> Result<Option<stream::View<'_>>> {
        w.stream.as_ref().map(|r| self.bank.as_ref().context("streamed experts without a bank")?.view(r)).transpose()
    }
}

/// Per-step scratch buffers.
struct Act {
    x: Buffer,
    cur: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    att: Buffer,
    scores: Buffer,
    part: Buffer,
    gate: Buffer,
    up: Buffer,
    moe: Option<MoeAct>,
    logits: Option<Buffer>,
    /// Activations quantized for the 8-bit products (int8, then scales).
    q8: Option<(Buffer, Buffer)>,
    /// Mamba2 scratch (Nemotron-H).
    ssm: Option<hybrid::SsmAct>,
}

/// What a device holds, for reporting.
#[derive(Debug, Clone)]
pub struct ShardInfo {
    /// The device.
    pub device: DeviceInfo,
    /// Layers it holds.
    pub layers: Range<usize>,
    /// Whether it holds the output norm and matrix (the last device).
    pub output: bool,
    /// Bytes of weights it holds.
    pub weight_bytes: u64,
    /// Bytes of KV cache for its layers.
    pub cache_bytes: u64,
    /// Bytes of scratch buffers (activations, scores, logits, 8-bit inputs).
    pub scratch_bytes: u64,
    /// Whether its weights went to system memory because VRAM was full.
    pub weights_in_host_memory: bool,
    /// Whether its KV cache went to system memory because VRAM was full
    /// (read every token over PCIe: generation slows as the context fills).
    pub cache_in_host_memory: bool,
    /// Whether its scratch buffers went to system memory because VRAM was full.
    pub scratch_in_host_memory: bool,
    /// Rows per subgroup of the matrix-vector kernels, per weight type.
    pub gemv_layout: Vec<(GgmlType, u32)>,
}

struct TopBufs {
    /// Top-k scratch (ping-pong).
    a: Buffer,
    b: Buffer,
    /// (token, count) penalty pairs, written by the CPU.
    pen: Buffer,
    /// The k best (value bits, token) pairs.
    out: Buffer,
}

/// A top-k request for the last device's forward pass.
#[derive(Clone, Copy)]
struct TopReq {
    k: u32,
    pen: PenaltyParams,
}

/// Most candidates `Model::eval_top` returns.
pub const TOP_K_MAX: usize = 256;

struct Shard {
    // Declared first so it is dropped (and waits for the GPU) before any buffer.
    rec: Recorder,
    layers: Vec<Layer>,
    /// Nemotron-H's blocks (then `layers` is empty).
    hybrid: Vec<hybrid::Block>,
    /// Qwen 4's layers, final mixer and kernels (then `layers` is empty).
    qwen4: Option<qwen4::Qwen4>,
    /// Qwen 3.5/3.6's layers (`layers` is empty for them).
    qwen35: Option<qwen35::Qwen35>,
    /// Inkling 2's layers, output head and kernels (`layers` is empty for it).
    inkling: Option<inkling::Inkling>,
    /// Gemma 4 E2B/E4B: the per-layer inputs of this device's layers.
    ple: Option<ple::PerLayer>,
    output_norm: Option<Tensor>,
    output: Option<Tensor>,
    act: Act,
    io_in: Buffer,
    io_out: Buffer,
    /// Last device only: final-normed hidden states for embeddings.
    hidden_out: Option<Buffer>,
    /// Last device only: buffers for selecting the best logits on the GPU.
    top: Option<TopBufs>,
    /// Last device only: the multi-token prediction head, if loaded.
    mtp: Option<mtp::Mtp>,
    /// Last device only: the DSpark draft model, if loaded.
    spark: Option<spark::Spark>,
    /// Layers whose input is copied out for a draft model (see `spark::Tap`).
    taps: Vec<spark::Tap>,
    /// Mamba2 state snapshot to restore before the next batch (after drafts
    /// were rejected; see `hybrid`).
    restore: Option<usize>,
    dummy: Buffer,
    /// Per-pair rotary frequencies (see HParams::layer_rope_table), one per
    /// distinct rotary size, base and factors among the model's layers.
    rope_tables: Vec<Buffer>,
    rope_mscale: f32,
    kernels: Kernels,
    info: ShardInfo,
    q_chunk: usize,
    split_len: usize,
    /// Byte offset of flash_decode's per-split (max, sum) in `act.part`.
    ml_off: u64,
    /// Work per submission (see SUBMIT_FLOPS).
    submit_flops: u64,
    /// Llama 3.2 Vision: which image tokens in the cross-attention caches
    /// the positions from the first image token on see (earlier positions,
    /// and all without an image, pass through those layers unchanged).
    cross: Vec<cross::Seen>,
    /// The batch is one image's tokens, which attend to each other both
    /// ways (Gemma 3 and 4; see `images.rs`): every query sees the whole
    /// batch, within its sliding window.
    bidir: bool,
    /// Streamed experts: the hidden states of a batch longer than `n_batch`,
    /// between layers (see [`Model::forward_wide`]).
    wide: Option<Buffer>,
    /// Rows per piece of such a batch; 0 for a normal batch.
    piece: usize,
    dev: Device,
}

/// Static facts about the loaded model.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// `general.name`.
    pub name: String,
    /// `general.architecture`.
    pub architecture: String,
    /// Total weight elements.
    pub parameters: u64,
    /// Quantization label from `general.file_type` (e.g. `Q4_K_M`).
    pub file_type: String,
    /// The GGUF's Jinja chat template, if any.
    pub chat_template: Option<String>,
    /// Training context length.
    pub context_length: usize,
    /// Sampling settings the file recommends (`general.sampling.*`, else for
    /// Ergo Amazon's), as options for [`crate::generate::apply_options`]:
    /// the defaults for a file that no Ollama model describes.
    pub sampling: serde_json::Value,
}

/// See [`ModelInfo::sampling`].
fn recommended_sampling(gguf: &GgufFile, hp: &HParams) -> serde_json::Value {
    const KEYS: [(&str, &str); 6] = [
        ("temp", "temperature"),
        ("top_k", "top_k"),
        ("top_p", "top_p"),
        ("min_p", "min_p"),
        ("penalty_repeat", "repeat_penalty"),
        ("penalty_last_n", "repeat_last_n"),
    ];
    let mut o = serde_json::Map::new();
    if hp.arch == Arch::Ergo {
        o.insert("temperature".into(), 1.0.into());
        o.insert("top_p".into(), 0.99.into());
    }
    for (key, option) in KEYS {
        match gguf.get(&format!("general.sampling.{key}")) {
            Some(v) if v.as_i64().is_some() => o.insert(option.into(), v.as_i64().into()),
            Some(v) if v.as_f32().is_some() => o.insert(option.into(), v.as_f32().into()),
            _ => None,
        };
    }
    o.into()
}

/// A model loaded onto one or more devices, with its tokenizer and KV cache.
///
/// [`Model::load`] places layers on devices (see [`LoadOptions`]);
/// [`Model::eval`] and [`Model::eval_top`] append tokens to the cache and
/// return the logits or the best candidates for the last one. The cache can
/// be rewound with [`Model::truncate`] and is reused across prompts with
/// [`Model::reuse_prefix`]. Dropping the model frees all of its GPU memory.
pub struct Model {
    /// Hyperparameters.
    pub hp: HParams,
    /// The model's tokenizer.
    pub tokenizer: Tokenizer,
    /// Metadata for display.
    pub info: ModelInfo,
    /// Context length (KV cache positions) in use.
    pub n_ctx: usize,
    /// Most tokens per forward pass (prompts are processed in chunks of this).
    pub n_batch: usize,
    shards: Vec<Shard>,
    gguf: GgufFile,
    embd: TensorInfo,
    /// Tokens whose keys/values are in the cache, in order.
    cache: Vec<u32>,
    /// Sliding-window layers with ring caches (Gemma 3 and 4): (window, slots).
    /// Positions below `ring_floor` have been overwritten, so the cache can
    /// only be rewound to where the window doesn't reach below it.
    ring: Option<(usize, usize)>,
    ring_floor: usize,
    /// Inkling 2's convolution history rings: (earlier positions a step
    /// reads, ring rows). Positions below `conv_floor` have been
    /// overwritten, so the cache can only be rewound to where the
    /// convolutions don't reach below it.
    conv_ring: Option<(usize, usize)>,
    conv_floor: usize,
    /// Mamba2 states (Nemotron-H) only move forward: the cache can't be
    /// rewound, only cleared.
    recurrent: bool,
    /// Earlier cache contents kept aside (see `reuse_prefix`).
    snapshots: Vec<Snapshot>,
    logits: Vec<f32>,
    /// The candidates after the most recent `eval_top`.
    top: Vec<(u32, f32)>,
    embd_row: Vec<f32>,
    /// Inkling 2's token embedding norm (`token_embd_norm`), applied on the host.
    embd_norm: Option<Vec<f32>>,
    /// GPU time per (shard, kernel name) (total ns, dispatches) over the
    /// generated tokens since the last prompt batch.
    profile: Vec<(usize, String, f64, usize)>,
    profile_steps: usize,
    /// Host time over the same tokens (ns): recording commands, waiting for
    /// the GPUs, and everything in `forward_mode`.
    profile_host: [f64; 3],
    /// Gemma 4's draft model for speculative decoding, if loaded (see `draft`).
    draft: Option<draft::Draft>,
    /// Rows of the last verification batch (multi-token prediction drafts).
    verify_len: usize,
    /// What speculative decoding has measured on this model so far (see
    /// `generate::DraftTuner`), kept from one request to the next.
    pub(crate) draft_stats: crate::generate::DraftStats,
    /// Llama 3.2 Vision's image encoder and image state.
    image: Option<ImageState>,
    /// The image encoder of a model loaded with its projector (Qwen, Gemma,
    /// LLaVA, Inkling 2) and the images of the prompt (see `images.rs`).
    images: Option<images::Images>,
    /// Whether room was kept for a draft model on the last device (see
    /// [`LoadOptions::draft`]): false when it doesn't fit beside the model.
    draft_room: bool,
    /// The planner's pick and its predicted speeds, when it placed the layers.
    placement: Option<crate::placement::Chosen>,
    /// The experts read from disk as they are needed, if they are (see `stream`).
    stream: Option<stream::StopOnDrop>,
    _instance: Arc<Instance>,
}

/// Llama 3.2 Vision: the encoder, the images for the next prompts, the
/// images behind the cache's image tokens, and the images the
/// cross-attention caches hold (see `cross.rs`). Images are known by a hash
/// of their encoded bytes.
struct ImageState {
    encoder: MllamaVision,
    /// The `<|image|>` token, which marks where an image goes.
    token: u32,
    /// The images given for the prompts that follow ([`Model::set_images`]),
    /// in the order of their image tokens.
    given: Vec<(u64, PreparedImage)>,
    /// The cache's image tokens: position and image, in order.
    tags: Vec<(usize, u64)>,
    /// The images whose keys and values the cross-attention caches hold,
    /// one after another from slot 0, and their token counts.
    loaded: Vec<(u64, usize)>,
}

/// A saved KV-cache prefix: clients like Open WebUI interleave a long chat
/// (with a long system prompt and tool list) with short side requests (titles,
/// tags, follow-ups), which would otherwise evict the chat's cache each time.
struct Snapshot {
    tokens: Vec<u32>,
    /// Per shard, per layer: keys and values, `[kv_head][position][dim]` f16
    /// for `tokens.len()` positions.
    kv: Vec<Vec<(Buffer, Buffer)>>,
    /// Llama 3.2 Vision: the image tokens in `tokens` (position and image).
    /// The cross-attention caches aren't kept: restoring needs those images
    /// at hand.
    tags: Vec<(usize, u64)>,
    /// Models with a projector: the image runs `tokens` hold (restoring
    /// needs the same images in the prompt at those places).
    spans: Vec<images::Span>,
    used: Instant,
}

/// Shortest cache worth keeping aside, and how many are kept.
const SNAPSHOT_MIN: usize = 256;
const SNAPSHOT_MAX: usize = 4;

fn tensor_info<'a>(f: &'a GgufFile, name: &str) -> Result<&'a TensorInfo> {
    f.tensor(name).with_context(|| format!("model is missing tensor {name}"))
}

/// A tensor to allocate: where its rows go and how big each chunk is.
struct Planned {
    name: String,
    ty: GgmlType,
    k: u32,
    rows_per_expert: u32,
    /// (row0, rows, gpu bytes)
    chunks: Vec<(u32, u32, u64)>,
}

/// How large the GPU buffers holding one tensor's chunks may be on a device.
#[derive(Debug, Clone, Copy)]
struct ChunkLimits {
    /// Any chunk: the binding limit (`maxStorageBufferRange`), at most 1 GiB,
    /// rounded down to 256 bytes.
    max: u64,
    /// Chunks of 3-D expert tensors: the device's block size (64 MiB unless
    /// `$VKLLM_BLOCK_MB` says otherwise), but always at least one expert.
    ///
    /// Each expert tensor used to be one chunk with a block of its own, 120 to
    /// 170 MiB for qwen3-coder:30b. Loading that across four NVIDIA cards
    /// (three GTX 1070 and a 1660 SUPER, driver 581.80, Windows) lost one of the
    /// 1070s on its first copy, with a 0x10E bugcheck twice, whichever load
    /// order; the same layout loaded on another 1070, and 5.5 GB of other
    /// models in ≤ 64 MiB blocks loaded on the failing one. Chunks of at most
    /// one block load it on every order tried. Splitting
    /// costs one expert dispatch per chunk, recorded without barriers between
    /// them (see `Kernels::matmul_id`).
    expert: u64,
}

impl ChunkLimits {
    fn for_device(dev: &Device) -> Result<Self> {
        let max = dev.info().max_storage_buffer_range.min(1 << 30) / 256 * 256;
        Ok(ChunkLimits { max, expert: dev.block_limit()?.min(max) / 256 * 256 })
    }
}

/// Splits `t` into chunks of whole rows (whole experts for a 3-D
/// `[k, rows, experts]` tensor), each within `limits`, and sizes each chunk's
/// GPU buffer. Fails if the type has no GPU kernel or a single row (expert)
/// exceeds the binding limit.
fn plan_tensor(t: &TensorInfo, limits: ChunkLimits) -> Result<Planned> {
    let max_bytes = limits.max;
    // 3-D [k, rows, experts] tensors: chunks hold whole experts.
    let rows_per_expert = if t.dims.len() == 3 { t.dims[1] } else { 0 };
    let ty = t.ty;
    ensure!(
        GPU_TYPES.contains(&ty),
        "tensor {} uses {}, which has no GPU kernel yet",
        t.name,
        ty.name()
    );
    let k = t.row_len();
    let rows = t.n_rows();
    let row_blocks = (k / ty.block_size() as u64) as usize;
    // Whole-block chunks of whole rows, each within the binding limit.
    let row_gpu = repack::gpu_bytes(ty, row_blocks).max(4) as u64;
    let mut rows_per_chunk = (max_bytes / row_gpu).clamp(1, rows.max(1));
    if rows_per_expert > 0 {
        ensure!(rows_per_chunk >= rows_per_expert, "an expert of {} is too large for this device's buffers", t.name);
        let target = (limits.expert / row_gpu).max(rows_per_expert);
        rows_per_chunk = rows_per_chunk.min(target) / rows_per_expert * rows_per_expert;
    }
    let mut chunks = Vec::new();
    let mut r = 0;
    while r < rows.max(1) {
        let n = rows_per_chunk.min(rows - r).max(1);
        let bytes = repack::gpu_bytes(ty, row_blocks * n as usize) as u64;
        ensure!(bytes <= max_bytes || n == 1, "tensor {} row is too large for this device", t.name);
        chunks.push((r as u32, n as u32, bytes.max(16)));
        r += n;
    }
    Ok(Planned { name: t.name.clone(), ty, k: k as u32, rows_per_expert: rows_per_expert as u32, chunks })
}

/// Keeps only the first `rows` rows of a planned tensor (no-op if it has no more).
fn trim_rows(p: &mut Planned, rows: u32) {
    let row_blocks = (p.k as usize) / p.ty.block_size();
    p.chunks.retain(|c| c.0 < rows);
    if let Some(c) = p.chunks.last_mut()
        && c.0 + c.1 > rows
    {
        c.1 = rows - c.0;
        c.2 = (repack::gpu_bytes(p.ty, row_blocks * c.1 as usize) as u64).max(16);
    }
}

/// Text models that take images through a projector: Qwen 3.5/3.6, Qwen 4,
/// Gemma 3 and 4, LLaVA (a LLaMA text model) and Inkling 2.
fn images_arch(hp: &HParams) -> bool {
    matches!(hp.arch, Arch::Qwen35 | Arch::Qwen4 | Arch::Gemma3 | Arch::Gemma4 | Arch::Llama | Arch::Inkling2)
}

/// Positions layer `l`'s KV cache holds. Gemma 3's and 4's, Inkling 2's and Ergo's
/// sliding-window layers keep a ring of the window plus one batch (enough for every query
/// of a batch to see its whole window) when that is less than the context;
/// cross-attention layers hold [`cross::cross_images`] full-size images'
/// tokens (one group of images in a row); every other layer holds the whole
/// context.
fn cache_len(hp: &HParams, l: usize, n_ctx: usize, n_batch: usize) -> usize {
    if hp.is_cross(l) {
        return hp.n_cross_ctx * cross::cross_images();
    }
    let w = hp.attn(l).window;
    if matches!(hp.arch, Arch::Gemma3 | Arch::Gemma4 | Arch::Inkling2 | Arch::Ergo) && w > 0 { n_ctx.min(w + n_batch) } else { n_ctx }
}

/// The rotary tables of a model and which one each layer uses, plus each
/// layer's cache length (see [`cache_len`]).
struct RopeTables<'a> {
    tables: &'a [(Vec<f32>, f32)],
    of_layer: &'a [usize],
    cache_lens: &'a [usize],
}

/// Rough per-layer and fixed memory needs, used to split layers across devices.
struct Budget {
    layer_weights: Vec<u64>,
    layer_cache: Vec<u64>,
    /// The last device's fixed share: the output weights and what else
    /// runs there every token (a draft model's room, a multi-token
    /// prediction head). Fewer layers go there in its place.
    output_weights: u64,
    /// More room the last device needs that costs no time per token: the
    /// image encoder (a vision projector's, or Llama 3.2 Vision's). It must
    /// fit, but doesn't move layers off the device when they are shared out
    /// by free memory, so loading it leaves the pipeline as balanced as
    /// without it (gemma4:31b's prompt speed on two P40s fell 3.6% when
    /// its projector moved two layers).
    output_room: u64,
    scratch: u64,
}

/// Context length when none is asked for, by total VRAM (as Ollama does):
/// 4K tokens below 24 GiB, 32K below 48 GiB, 256K from there.
pub fn default_ctx(vram: u64) -> usize {
    const GIB: u64 = 1 << 30;
    match vram {
        v if v < 24 * GIB => 4096,
        v if v < 48 * GIB => 32768,
        _ => 262144,
    }
}

/// Whether each device's share under `ranges` (its layers' weights and KV
/// cache, its scratch, and the output on the last device) fits in
/// [`FIT_MARGIN`] of its `free` VRAM. Devices with no layers, other than the
/// last, aren't used and need nothing.
fn fits_vram(ranges: &[Range<usize>], free: &[u64], b: &Budget) -> bool {
    let n = ranges.len();
    ranges.iter().zip(free).enumerate().all(|(i, (r, &f))| {
        let last = i + 1 == n;
        if r.is_empty() && !last {
            return true;
        }
        let layers: u64 = r.clone().map(|l| b.layer_weights[l] + b.layer_cache[l]).sum();
        let need = layers + b.scratch + if last { b.output_weights + b.output_room } else { 0 };
        need as f64 <= f as f64 * FIT_MARGIN
    })
}

/// The input rows of `tokens` at cache slots from `pos0` into `out`, `r`
/// floats per token (Qwen 4: one copy of the embedding per residual
/// stream): token embeddings times `scale`, and for image placeholders
/// ([`IMAGE_EMBD`]) their row of the image's embeddings (unscaled).
fn embed_rows(gguf: &GgufFile, embd: &TensorInfo, images: Option<&images::Images>, scale: f32, tokens: &[u32], pos0: usize, out: &mut [u8], r: usize) -> Result<()> {
    let e = embd.row_len() as usize;
    let rb = embd.row_bytes() as usize;
    let mut row = vec![0f32; e];
    for (t, &tok) in tokens.iter().enumerate() {
        let (src, sc): (&[f32], f32) = if tok == IMAGE_EMBD {
            let row = images.and_then(|q| q.row(pos0 + t));
            (row.with_context(|| format!("no image embedding for position {}", pos0 + t))?, 1.0)
        } else {
            gguf::dequant::dequantize(embd.ty, &gguf.read_range(embd, tok as usize * rb, rb)?, &mut row)?;
            (&row, scale)
        };
        ensure!(src.len() == e, "an embedding row of {} values, expected {e}", src.len());
        for dst in out[t * r * 4..(t + 1) * r * 4].chunks_exact_mut(e * 4) {
            for (d, v) in dst.chunks_exact_mut(4).zip(src) {
                d.copy_from_slice(&(v * sc).to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Moves device boundaries that fall between a Gemma 4 layer that reuses
/// another layer's KV cache and that layer back to the first such source,
/// so that every shared layer is on the device that holds its cache (the
/// later device takes the layers in between).
fn keep_kv_sources(hp: &HParams, ranges: &mut [Range<usize>]) {
    let Some(lo) = (hp.n_layer_kv..hp.n_layer).map(|l| hp.kv_source(l)).min() else { return };
    let mut start = 0;
    for r in ranges.iter_mut() {
        let end = if r.end > lo && r.end < hp.n_layer { lo.max(start) } else { r.end };
        *r = start..end;
        start = end;
    }
}

/// Layer ranges per device (in order) for `free_mem` bytes of free VRAM and
/// measured read rates `speeds`:
/// faster devices are filled first, up to VRAM_FILL of their free memory.
/// Devices run one after another, so spreading layers adds no speed, only
/// hand-offs: within each group of devices within SAME_SPEED of each other,
/// only as many as needed are used (the last device, which holds the output,
/// first, then by free memory), sharing by free memory. Unused devices get
/// an empty range. `None` when the model doesn't fit that way.
fn split_by_speed(n_layer: usize, free_mem: &[u64], speeds: &[f64], b: &Budget) -> Option<Vec<Range<usize>>> {
    let n = free_mem.len();
    let per_layer: Vec<u64> = b.layer_weights.iter().zip(&b.layer_cache).map(|(&w, &c)| w + c).collect();
    let avg = per_layer.iter().sum::<u64>() as f64 / n_layer as f64;
    // Free memory for layers (by which they are shared out), and how many
    // average layers fit in it (less the output device's `output_room`).
    let free: Vec<f64> = free_mem
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            let out = if i + 1 == n { b.output_weights } else { 0 } as f64;
            (m as f64 * VRAM_FILL - b.scratch as f64 - out).max(0.0)
        })
        .collect();
    let cap: Vec<usize> = free
        .iter()
        .enumerate()
        .map(|(i, f)| ((f - if i + 1 == n { b.output_room as f64 } else { 0.0 }).max(0.0) / avg) as usize)
        .collect();
    // The output device always runs, so it needs a layer.
    if cap[n - 1] == 0 {
        return None;
    }
    let mut count = vec![0usize; n];
    let mut left = n_layer;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| speeds[b].total_cmp(&speeds[a]));
    let mut g = 0;
    while g < n && left > 0 {
        // Devices about as fast as the fastest remaining one.
        let mut group: Vec<usize> = order[g..].iter().copied().take_while(|&d| speeds[order[g]] <= speeds[d] * SAME_SPEED).collect();
        g += group.len();
        group.sort_by(|&a, &b| (b + 1 == n).cmp(&(a + 1 == n)).then(free[b].total_cmp(&free[a])));
        // As few of them as hold what's left.
        let mut room = 0;
        let mut used = 0;
        while used < group.len() && room < left {
            room += cap[group[used]];
            used += 1;
        }
        let group = &group[..used];
        let take = left.min(room);
        if take == 0 {
            continue;
        }
        // Share by free memory, largest remainders first, within each device's room.
        let total: f64 = group.iter().map(|&d| free[d]).sum();
        let mut extra: Vec<(usize, usize, f64)> = group
            .iter()
            .map(|&d| {
                let want = take as f64 * free[d] / total;
                let e = (want.floor() as usize).min(cap[d]);
                (d, e, want - e as f64)
            })
            .collect();
        let mut given: usize = extra.iter().map(|e| e.1).sum();
        extra.sort_by(|a, b| b.2.total_cmp(&a.2));
        while given < take {
            let Some(e) = extra.iter_mut().find(|e| e.1 < cap[e.0]) else { break };
            e.1 += 1;
            e.2 = f64::MIN;
            given += 1;
            extra.sort_by(|a, b| b.2.total_cmp(&a.2));
        }
        for (d, e, _) in extra {
            count[d] += e;
        }
        left -= given;
    }
    if left > 0 || count[n - 1] == 0 {
        return None;
    }
    let mut start = 0;
    Some(
        count
            .iter()
            .map(|&c| {
                let r = start..start + c;
                start += c;
                r
            })
            .collect(),
    )
}


impl Model {
    /// Loads a GGUF model onto the requested devices.
    ///
    /// With two or more devices and no explicit split, the layers go where
    /// [`LoadOptions::placement`] says (see [`crate::placement`]): the
    /// planner's pick, or the next candidate when something of it doesn't
    /// fit in VRAM after all, else (and with `legacy`) by measured read rate
    /// and free memory as before the planner.
    ///
    /// Beside other models ([`Sharing::others`]) it is loaded wholly in VRAM
    /// or fails with [`NoRoom`]. Anything that goes wrong once the file has
    /// been read counts as that: with the devices to itself, the load
    /// either works or says what is wrong.
    pub fn load(instance: &Arc<Instance>, path: &std::path::Path, opts: &LoadOptions) -> Result<Model> {
        let t_start = Instant::now();
        // On the disk before anything is loaded: drivers have taken the whole
        // computer down here.
        runlog::record!("opening the model file {}", path.file_name().unwrap_or_default().display());
        let mut prep = place::Prepared::open(instance, path, opts)?;
        runlog::record!(
            "loading a {} model: {}, {:.1} GB in {} tensors, asked for context {}, batch {}, devices {:?}, split {:?}, {} models beside it",
            prep.hp.arch_name,
            prep.gguf.get_u64("general.file_type").map_or("unknown quantization", GgmlType::file_type_name),
            prep.gguf.tensor_bytes() as f64 / 1e9,
            prep.gguf.tensors.len(),
            opts.n_ctx,
            opts.n_batch,
            opts.devices,
            opts.split,
            opts.sharing.others,
        );
        runlog::sync();
        let tokenizer = Tokenizer::from_gguf(&prep.gguf)?;
        let embd = tensor_info(&prep.gguf, "token_embd.weight")?.clone();
        ensure!(gguf::dequant::supported(embd.ty), "token embedding type {} is not supported", embd.ty);
        let beside = opts.sharing.others > 0;
        let no_room = |e: anyhow::Error| if beside { NoRoom(format!("{e:#}")).into() } else { e };
        let placed = if beside {
            prep.load_beside(instance, opts).map_err(no_room)?
        } else if prep.must_stream(opts)? {
            prep.load_streamed(instance, opts)?
        } else if let Some(p) = prep.load_planned(instance, opts)? {
            p
        } else if prep.should_stream(opts)? {
            prep.load_streamed(instance, opts)?
        } else {
            prep.load_legacy(instance, opts)?
        };
        let place::Placed { shards, n_ctx, draft_room, chosen, stream } = placed;
        let cache_lens = prep.cache_lens(n_ctx);
        let n_batch = prep.n_batch;
        let place::Prepared { gguf, hp, projector, .. } = prep;

        // Llama 3.2 Vision's image encoder, on the device with the output.
        let image = if crate::vision::has_encoder(&gguf) {
            let last = shards.last().context("no device holds the model")?;
            let encoder = MllamaVision::load(&last.dev, &gguf).context("loading the image encoder").map_err(no_room)?;
            ensure!(
                encoder.cfg.n_out == hp.n_embd && encoder.cfg.max_image_tokens() <= hp.n_cross_ctx,
                "the image encoder's output ({} tokens of {}) doesn't fit the text model",
                encoder.cfg.max_image_tokens(),
                encoder.cfg.n_out
            );
            let token = tokenizer.token_id("<|image|>").context("the vocabulary has no <|image|> token")?;
            Some(ImageState { encoder, token, given: Vec::new(), tags: Vec::new(), loaded: Vec::new() })
        } else {
            None
        };
        let images = match &projector {
            Some(f) => {
                let last = shards.last().context("no device holds the model")?;
                Some(images::Images::load(&last.dev, f, &hp, &tokenizer).map_err(no_room)?)
            }
            None => None,
        };

        // Upload is done; let the OS drop page-cache copies of GPU-only
        // tensors (not of the tables read on the host).
        for t in &gguf.tensors {
            if t.name != embd.name && !t.name.starts_with("per_layer_token_embd.") {
                gguf.release_pages(t);
            }
        }

        let params: u64 = gguf.tensors.iter().map(|t| t.n_elements()).sum();
        let info = ModelInfo {
            name: gguf.get_str("general.name").unwrap_or("").to_owned(),
            architecture: hp.arch_name.clone(),
            parameters: params,
            file_type: gguf.get_u64("general.file_type").map_or("unknown", GgmlType::file_type_name).to_owned(),
            chat_template: gguf.get_str("tokenizer.chat_template").map(str::to_owned),
            context_length: hp.n_ctx_train,
            sampling: recommended_sampling(&gguf, &hp),
        };
        let ring = (0..hp.n_layer).find(|&l| !hp.is_cross(l) && cache_lens[l] < n_ctx).map(|l| (hp.attn(l).window, cache_lens[l]));
        let recurrent = hp.is_recurrent();
        let conv_ring = hp.inkling.as_ref().map(|s| (s.conv_len - 1, inkling::CONV_RING));
        let embd_norm = match hp.arch {
            Arch::Inkling2 => {
                let t = tensor_info(&gguf, "token_embd_norm.weight")?;
                ensure!(t.ty == GgmlType::F32 && t.n_elements() == hp.n_embd as u64, "token_embd_norm.weight should be {} F32 values", hp.n_embd);
                let mut v = vec![0f32; hp.n_embd];
                gguf::dequant::dequantize(t.ty, gguf.tensor_data(t), &mut v)?;
                Some(v)
            }
            _ => None,
        };
        let model = Model {
            embd_row: vec![0.0; hp.n_embd],
            embd_norm,
            logits: vec![0.0; hp.n_vocab],
            top: Vec::with_capacity(TOP_K_MAX),
            hp,
            tokenizer,
            info,
            n_ctx,
            n_batch,
            shards,
            gguf,
            embd,
            cache: Vec::new(),
            ring,
            ring_floor: 0,
            conv_ring,
            conv_floor: 0,
            recurrent,
            snapshots: Vec::new(),
            profile: Vec::new(),
            profile_host: [0.0; 3],
            draft: None,
            verify_len: 0,
            draft_stats: Default::default(),
            image,
            images,
            profile_steps: 0,
            draft_room,
            placement: chosen,
            stream: stream.map(stream::StopOnDrop),
            _instance: instance.clone(),
        };
        if let Some(s) = &model.stream {
            s.0.start(&opts.stream)?;
        }
        if std::env::var_os("VKLLM_VERBOSE").is_some() {
            runlog::note!("loaded in {:.2}s", t_start.elapsed().as_secs_f64());
        }
        Ok(model)
    }

    fn scratch_bytes(hp: &HParams, n_ctx: usize, n_batch: usize) -> u64 {
        let max_k = hp.n_embd.max(hp.n_head * hp.head_dim).max(hp.n_ff).max(hp.n_expert_used * hp.n_ff_exp);
        // Floats per token, plus the 8-bit copy of the widest input (1.25 bytes per value).
        let experts = if hp.n_expert > 0 { hp.n_expert + hp.n_expert_used * (hp.n_ff_exp * 3 + hp.n_embd + 3) } else { 0 };
        let ssm = hp.ssm.map_or(0, |s| s.d_in_proj() + s.conv_channels() + s.d_inner);
        let per_tok = hp.n_embd * 2 + hp.n_head * hp.head_dim * 2 + hp.n_head_kv * hp.head_dim * 2 + hp.n_ff.max(hp.n_ff_shexp) * 2 + max_k.div_ceil(3) + experts + ssm;
        let f = 4u64;
        let scores = SCORES_BUDGET.min((hp.n_head * n_batch * n_ctx) as u64 * f).max((hp.n_head * hp.n_cross_ctx * cross::cross_images()) as u64 * f);
        // Qwen 4: the residual streams are `hc` rows wide (x, the hand-offs).
        let resid = ((hp.n_resid() - hp.n_embd) * 3 * n_batch) as u64 * f;
        (per_tok * n_batch) as u64 * f + scores + (hp.n_vocab as u64 * f) * 2 + resid + qwen4::scratch_bytes(hp, n_ctx, n_batch) + qwen35::scratch_bytes(hp, n_batch) + inkling::scratch_bytes(hp, n_batch)
    }

    /// Splits layers over devices: by `split` if given, else by free memory.
    fn split_layers(hp: &HParams, devs: &[DeviceInfo], split: Option<&[f32]>, b: &Budget) -> Result<Vec<Range<usize>>> {
        let n = devs.len();
        let weights: Vec<f64> = match split {
            Some(s) => {
                ensure!(s.len() == n, "--split needs one value per device ({n})");
                ensure!(s.iter().all(|&v| v >= 0.0) && s.iter().any(|&v| v > 0.0), "--split values must be >= 0");
                s.iter().map(|&v| v as f64).collect()
            }
            None => devs
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    let mut free = d.device_local_available() as f64;
                    if free <= 0.0 {
                        free = d.heaps.iter().map(|h| h.available()).max().unwrap_or(0) as f64;
                    }
                    // Fixed costs come off the top before sharing out layers
                    // (here, where the model may not fit, the encoder's room too).
                    free -= b.scratch as f64;
                    if i + 1 == n {
                        free -= (b.output_weights + b.output_room) as f64;
                    }
                    free.max(1.0)
                })
                .collect(),
        };
        let total: f64 = weights.iter().sum();
        let per_layer: Vec<f64> = b.layer_weights.iter().zip(&b.layer_cache).map(|(&w, &c)| (w + c) as f64).collect();
        let all: f64 = per_layer.iter().sum();
        let mut ranges = Vec::with_capacity(n);
        let mut start = 0;
        let mut acc_target = 0.0;
        let mut acc = 0.0;
        for (i, w) in weights.iter().enumerate() {
            acc_target += w / total * all;
            let mut end = start;
            if i + 1 == n {
                end = hp.n_layer;
            } else {
                while end < hp.n_layer && acc + per_layer[end] / 2.0 <= acc_target {
                    acc += per_layer[end];
                    end += 1;
                }
            }
            ranges.push(start..end);
            start = end;
        }
        Ok(ranges)
    }

    /// What each device holds, in pipeline order.
    pub fn shards(&self) -> Vec<ShardInfo> {
        self.shards.iter().map(|s| s.info.clone()).collect()
    }

    /// How this model spreads over its devices: (Vulkan index, share of its
    /// weights) for each, about the share of its running time the device is
    /// busy for. For [`Sharing::busy`] of the next model.
    pub fn device_shares(&self) -> Vec<(usize, f64)> {
        let total = self.shards.iter().map(|s| s.info.weight_bytes).sum::<u64>().max(1) as f64;
        self.shards.iter().map(|s| (s.info.device.index, s.info.weight_bytes as f64 / total)).collect()
    }

    /// The planner's pick and its predicted speeds, when the planner placed
    /// the layers (two or more devices, no `--split`, not `legacy`).
    pub fn placement(&self) -> Option<&crate::placement::Chosen> {
        self.placement.as_ref()
    }

    /// Tokens currently in the KV cache.
    pub fn cached(&self) -> &[u32] {
        &self.cache
    }

    /// Forgets cached tokens after the first `n` and returns how many are
    /// left: `n`, or 0 when ring caches (see [`Model::ring_slack`]) have
    /// already overwritten keys that position `n` would still see (or, for
    /// Inkling 2, convolution inputs it would still read), or the
    /// model keeps a recurrent state (Nemotron-H's Mamba2 blocks, which
    /// can't step back), so everything must be recomputed.
    pub fn truncate(&mut self, n: usize) -> usize {
        if !self.can_rewind(n) {
            self.cache.clear();
        }
        self.cache.truncate(n);
        if self.cache.is_empty() {
            self.ring_floor = 0;
            self.conv_floor = 0;
        }
        if let Some(q) = &mut self.images {
            q.truncate(self.cache.len());
        }
        if let Some(img) = &mut self.image {
            let n = self.cache.len();
            img.tags.retain(|t| t.0 < n);
            // Fresh `cross_seen` comes with the next eval; until then nothing sees an image.
            for sh in &mut self.shards {
                sh.cross.clear();
            }
        }
        self.cache.len()
    }

    /// Empties the cache, whatever state it is in.
    fn reset_cache(&mut self) {
        self.cache.clear();
        self.snapshots.clear();
        self.truncate(0);
    }

    /// What reading experts from disk has done since the model was loaded,
    /// if this model does (see [`StreamOptions`]).
    pub fn stream_stats(&self) -> Option<StreamStats> {
        self.stream.as_ref().map(|s| s.0.stats())
    }

    /// Whether the cache can be cut back to `n` tokens: always without ring
    /// caches, else only while the window of position `n` (and the inputs
    /// of Inkling 2's convolutions) stay above the positions that were
    /// overwritten; with a recurrent state, never.
    fn can_rewind(&self, n: usize) -> bool {
        if self.recurrent {
            return n >= self.cache.len();
        }
        if let Some((back, _)) = self.conv_ring
            && n < self.cache.len()
            && n.saturating_sub(back) < self.conv_floor
        {
            return false;
        }
        match self.ring {
            Some((window, _)) => n >= self.cache.len() || (n + 1).saturating_sub(window) >= self.ring_floor,
            None => true,
        }
    }

    /// With ring caches (Gemma 3's and 4's sliding-window layers keep only their
    /// window plus one batch of positions), how far back from the end the
    /// cache can be rewound and continued without recomputing: `Some(slots
    /// - window)`. `None` for models whose caches hold every position.
    pub fn ring_slack(&self) -> Option<usize> {
        let conv = self.conv_ring.map(|(back, rows)| rows - back);
        match (self.ring.map(|(window, slots)| slots - window), conv) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Prepares the cache for a prompt and returns how many of its first
    /// tokens are already cached. When a saved snapshot shares a longer
    /// prefix than the current cache, the snapshot is restored; a long cache
    /// that the prompt would mostly discard is saved first (up to
    /// SNAPSHOT_MAX, least recently used dropped; in VRAM, else in system
    /// memory while an eighth of that stays free, else in the place of the
    /// least recently used ones, else not at all).
    ///
    /// With Llama 3.2 Vision, a prefix only counts up to the first image
    /// token whose image isn't the prompt's image at that place (the one
    /// given by [`Model::set_images`]; when none are given, one the
    /// cross-attention caches hold); with the projector models, likewise
    /// up to the first cached image that isn't the prompt's (see
    /// [`Model::set_images`]).
    pub fn reuse_prefix(&mut self, prompt: &[u32]) -> Result<usize> {
        let (given, loaded): (Vec<u64>, Vec<u64>) = match &self.image {
            Some(i) => (i.given.iter().map(|g| g.0).collect(), i.loaded.iter().map(|l| l.0).collect()),
            None => (Vec::new(), Vec::new()),
        };
        let lcp = |a: &[u32], tags: &[(usize, u64)]| {
            let n = a.iter().zip(prompt).take_while(|(x, y)| x == y).count();
            let wanted = |i: usize, key: u64| if given.is_empty() { loaded.contains(&key) } else { given.get(i) == Some(&key) };
            match tags.iter().enumerate().find(|&(i, t)| t.0 < n && !wanted(i, t.1)) {
                Some((_, t)) => t.0,
                None => n,
            }
        };
        let mut cur = lcp(&self.cache, self.image.as_ref().map_or(&[][..], |i| &i.tags[..]));
        // Images in prompts: only as far as the cached images are the prompt's.
        if let Some(q) = &self.images {
            cur = q.prefix_cap(cur);
        }
        // Ring caches can't be saved aside cheaply, and only rewind a little;
        // recurrent states don't rewind at all.
        if self.ring.is_some() || self.conv_ring.is_some() || self.recurrent {
            return Ok(self.truncate(cur));
        }
        let images = self.images.as_ref();
        let best = self
            .snapshots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let n = lcp(&s.tokens, &s.tags);
                (i, images.map_or(n, |q| q.cap_with(&s.spans, n)))
            })
            .max_by_key(|&(_, n)| n);
        let restore = best.filter(|&(_, n)| n >= cur + 32);
        // Marked as just used, the snapshot to restore survives the eviction a save may do.
        let target = restore.map(|(i, n)| {
            self.snapshots[i].used = Instant::now();
            (self.snapshots[i].tokens.clone(), n)
        });
        if (target.is_some() || self.cache.len() - cur >= SNAPSHOT_MIN) && self.cache.len() >= SNAPSHOT_MIN {
            self.save_snapshot()?;
        }
        match target {
            Some((tokens, n)) => {
                let i = self.snapshots.iter().position(|s| s.tokens == tokens).context("snapshot vanished")?;
                self.copy_snapshot(i, false)?;
                self.cache = tokens;
                self.cache.truncate(n);
                if let Some(q) = &mut self.images {
                    q.set_spans(&self.snapshots[i].spans, n);
                }
                // Its images are the ones at hand; the next eval puts them in
                // the cross-attention caches if they hold others.
                if let Some(img) = &mut self.image {
                    img.tags = self.snapshots[i].tags.iter().copied().filter(|t| t.0 < n).collect();
                    for sh in &mut self.shards {
                        sh.cross.clear();
                    }
                }
                Ok(n)
            }
            None => Ok(cur),
        }
    }

    /// Frees the caches of earlier prompts kept aside (see
    /// [`Model::reuse_prefix`]), so that their memory can go to another
    /// model. Returns their size in bytes, 0 when there were none. The
    /// current cache stays.
    pub fn drop_snapshots(&mut self) -> u64 {
        let bytes = self.snapshots.iter().flat_map(|s| s.kv.iter().flatten()).map(|(k, v)| k.size() + v.size()).sum();
        self.snapshots.clear();
        bytes
    }

    /// Keeps the current cache aside.
    fn save_snapshot(&mut self) -> Result<()> {
        let cache = self.cache.clone();
        // Drop snapshots this one covers; skip it if one covers it.
        self.snapshots.retain(|s| !cache.starts_with(&s.tokens));
        if self.snapshots.iter().any(|s| s.tokens.starts_with(&cache)) {
            return Ok(());
        }
        // Older ones make room for it.
        let kv = loop {
            match self.snapshot_buffers(cache.len()) {
                Some(kv) => break kv,
                None if self.snapshots.is_empty() => return Ok(()), // no room: just don't keep it
                None => self.drop_oldest_snapshot(),
            }
        };
        if self.snapshots.len() >= SNAPSHOT_MAX {
            self.drop_oldest_snapshot();
        }
        let tags = self.image.as_ref().map_or(Vec::new(), |i| i.tags.clone());
        let spans = self.images.as_ref().map_or(Vec::new(), |q| q.spans());
        self.snapshots.push(Snapshot { tokens: cache, kv, tags, spans, used: Instant::now() });
        self.copy_snapshot(self.snapshots.len() - 1, true)
    }

    fn drop_oldest_snapshot(&mut self) {
        if let Some(old) = (0..self.snapshots.len()).min_by_key(|&i| self.snapshots[i].used) {
            self.snapshots.remove(old);
        }
    }

    /// Room for a snapshot of `len` tokens, by shard and layer: in VRAM, else
    /// in system memory. Several models keep theirs there and the pages are
    /// pinned, so an eighth of it stays free.
    fn snapshot_buffers(&self, len: usize) -> Option<Vec<Vec<(Buffer, Buffer)>>> {
        let mut kv = Vec::new();
        for sh in &self.shards {
            // Cross-attention caches hold the image, not the tokens: not kept
            // (nor the placeholders of layers that reuse another's cache).
            let sizes: Vec<u64> = sh
                .layers
                .iter()
                .flat_map(|l| [if l.cross.is_some() || l.kv_src.is_some() { 16 } else { (len * l.attn.head_dim * 2 * l.attn.n_head_kv) as u64 }; 2])
                .collect();
            let bufs = sh.dev.create_buffers(&sizes, MemoryKind::Device).ok().or_else(|| {
                let room = crate::stream_io::system_memory().is_none_or(|(total, free)| free >= sizes.iter().sum::<u64>() + total / 8);
                room.then(|| sh.dev.create_buffers(&sizes, MemoryKind::Host).ok()).flatten()
            })?;
            let mut it = bufs.into_iter();
            kv.push((0..sh.layers.len()).map(|_| (it.next().unwrap(), it.next().unwrap())).collect());
        }
        Some(kv)
    }

    /// Copies the first `tokens.len()` positions of every layer's cache into
    /// snapshot `i` (`save`) or back.
    fn copy_snapshot(&mut self, i: usize, save: bool) -> Result<()> {
        let snap = &self.snapshots[i];
        for (sh, kv) in self.shards.iter_mut().zip(&snap.kv) {
            sh.rec.begin()?;
            for (layer, (k, v)) in sh.layers.iter().zip(kv) {
                if layer.cross.is_some() || layer.kv_src.is_some() {
                    continue;
                }
                let row = (snap.tokens.len() * layer.attn.head_dim * 2) as u64;
                let stride = (layer.cache_len as usize * layer.attn.head_dim * 2) as u64;
                for h in 0..layer.attn.n_head_kv as u64 {
                    for (cache, saved) in [(&layer.k_cache, k), (&layer.v_cache, v)] {
                        let (c, s) = (cache.slice(h * stride, row), saved.slice(h * row, row));
                        if save { sh.rec.copy(c, s)? } else { sh.rec.copy(s, c)? }
                    }
                }
            }
            sh.rec.submit_and_wait()?;
        }
        Ok(())
    }

    /// Logits after the most recent `eval`.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Appends `tokens` to the context and returns the logits for the last one.
    pub fn eval(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.check_tokens(tokens)?;
        for part in self.cross_parts(tokens) {
            let tokens = &tokens[part];
            self.prepare_cross(tokens)?;
            self.prepare_images(tokens)?;
            for r in self.batches(tokens.len()) {
                let chunk = &tokens[r];
                let pos0 = self.cache.len();
                self.forward_batch(chunk, pos0, None)?;
                self.cache.extend_from_slice(chunk);
            }
        }
        Ok(&self.logits)
    }

    /// Appends `tokens` to the context and returns the `k` (1..=TOP_K_MAX)
    /// highest logits for the last one after `pen`, as (token, logit) best
    /// first (ties: lower token first). Selected on the GPU, so only the
    /// candidates cross to the host; `logits()` is not updated.
    pub fn eval_top(&mut self, tokens: &[u32], k: usize, pen: &Penalties) -> Result<&[(u32, f32)]> {
        self.check_tokens(tokens)?;
        ensure!((1..=TOP_K_MAX).contains(&k), "top-k of {k} is out of range (1..={TOP_K_MAX})");
        // Llama 3.2 Vision: the parts before the last group of images first.
        let mut parts = self.cross_parts(tokens);
        let last = parts.pop().context("eval of zero tokens")?;
        if !parts.is_empty() {
            self.eval(&tokens[..last.start])?;
        }
        let tokens = &tokens[last];
        self.prepare_cross(tokens)?;
        self.prepare_images(tokens)?;
        let n_pen = pen.counts.len();
        {
            let tb = self.shards.last_mut().unwrap().top.as_mut().unwrap();
            ensure!(n_pen as u64 * 8 <= tb.pen.size(), "too many penalized tokens ({n_pen})");
            let bytes: Vec<u8> = pen.counts.iter().flat_map(|&(t, c)| [t.to_le_bytes(), c.to_le_bytes()]).flatten().collect();
            tb.pen.write(0, &bytes)?;
        }
        let req = TopReq {
            k: k as u32,
            pen: PenaltyParams { n: n_pen as u32, repeat: pen.repeat, frequency: pen.frequency, presence: pen.presence },
        };
        let batches = self.batches(tokens.len());
        // Images whose tokens attend both ways need batches of their own.
        let own = self.images.as_ref().is_some_and(|q| !q.bidir_runs(self.cache.len(), tokens.len()).is_empty());
        let micro = if own { 0 } else { self.pipeline_chunk(tokens.len()) };
        if micro > 0 {
            self.forward_pipelined(tokens, micro, req)?;
        } else {
            let n_chunks = batches.len();
            for (i, r) in batches.into_iter().enumerate() {
                let chunk = &tokens[r];
                let pos0 = self.cache.len();
                self.forward_batch(chunk, pos0, (i + 1 == n_chunks).then_some(req))?;
                self.cache.extend_from_slice(chunk);
            }
        }
        let tb = self.shards.last().unwrap().top.as_ref().unwrap();
        let mut raw = vec![0u32; 2 * k];
        // SAFETY: plain u32 data viewed as bytes.
        tb.out.read(0, unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, raw.len() * 4) })?;
        let n_vocab = self.hp.n_vocab as u32;
        self.top.clear();
        self.top.extend(raw.chunks_exact(2).filter(|p| p[1] < n_vocab).map(|p| (p[1], f32::from_bits(p[0]))));
        Ok(&self.top)
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "eval of zero tokens");
        ensure!(
            self.cache.len() + tokens.len() <= self.n_ctx,
            "context is full ({} + {} tokens > {})",
            self.cache.len(),
            tokens.len(),
            self.n_ctx
        );
        let n_vocab = self.hp.n_vocab as u32;
        // Llama 3.2 Vision's image token lies past the output vocabulary, as
        // do the image placeholders of models with projectors.
        let image = self.image.as_ref().map(|i| i.token).or(self.images.as_ref().map(|_| IMAGE_EMBD));
        if let Some(&bad) = tokens.iter().find(|&&t| t >= n_vocab && Some(t) != image) {
            bail!("token id {bad} is out of range");
        }
        Ok(())
    }

    /// Whether the model takes images (Llama 3.2 Vision with its image
    /// encoder, or a model loaded with its projector: Qwen 3.5/3.6, Qwen 4,
    /// Gemma 3 and 4, LLaVA, Inkling 2).
    pub fn supports_images(&self) -> bool {
        self.image.is_some() || self.images.is_some()
    }

    /// The token that marks where the image goes in a prompt (`<|image|>`),
    /// for models that take images.
    pub fn image_token(&self) -> Option<u32> {
        self.image.as_ref().map(|i| i.token)
    }

    /// Sets the image (PNG, JPEG or WebP bytes) for the prompts that follow,
    /// or none: [`Model::set_images`] with that one image.
    pub fn set_image(&mut self, bytes: Option<&[u8]>) -> Result<()> {
        self.set_images(bytes.as_slice())
    }

    /// Llama 3.2 Vision's part of [`Model::set_images`]: image k is the one
    /// behind the k-th [`Model::image_token`] of the prompt, counted from
    /// its start (cached tokens included); the tokens from there to the next
    /// image token see it (see `cross.rs`). Images are decoded and prepared
    /// here; the encoder runs when their image token is evaluated (or a
    /// cached prefix with them is continued), and not again while the
    /// cross-attention caches hold them.
    fn set_cross_images(&mut self, images: &[&[u8]]) -> Result<()> {
        let Some(img) = self.image.as_mut() else {
            ensure!(images.is_empty(), "{} does not support images", self.info.name);
            return Ok(());
        };
        let mut old = std::mem::take(&mut img.given);
        let mut given = Vec::with_capacity(images.len());
        for bytes in images {
            let key = images::image_key(bytes);
            let prepared = match old.iter().position(|g| g.0 == key) {
                Some(i) => old.swap_remove(i).1,
                None => crate::vision::preprocess(bytes, &img.encoder.cfg)?,
            };
            given.push((key, prepared));
        }
        img.given = given;
        Ok(())
    }

    /// Llama 3.2 Vision: where to cut `tokens` (to follow the cache) so that
    /// no part spans two groups of images, as the cross-attention caches
    /// hold one group at a time: before each image token that starts a new
    /// group after an earlier one (see `cross.rs`). One part otherwise.
    fn cross_parts(&self, tokens: &[u32]) -> Vec<Range<usize>> {
        let Some(img) = &self.image else { return vec![0..tokens.len()] };
        let pos0 = self.cache.len();
        let mut prev = img.tags.iter().rev().find(|t| t.0 < pos0).map(|t| t.0);
        let mut cuts = vec![0];
        for (i, _) in tokens.iter().enumerate().filter(|&(_, &t)| t == img.token) {
            let p = pos0 + i;
            if i > 0 && prev.is_some_and(|q| q + 1 != p) {
                cuts.push(i);
            }
            prev = Some(p);
        }
        cuts.push(tokens.len());
        cuts.windows(2).map(|w| w[0]..w[1]).collect()
    }

    /// Before evaluating `tokens` after the cache (one part of
    /// [`Model::cross_parts`]): notes their image tokens' images, makes the
    /// cross-attention caches hold the group of images the tokens see
    /// (running the encoder for those they don't hold yet), and tells every
    /// device which positions see which of them.
    fn prepare_cross(&mut self, tokens: &[u32]) -> Result<()> {
        let pos0 = self.cache.len();
        let Some(img) = self.image.as_mut() else { return Ok(()) };
        img.tags.retain(|t| t.0 < pos0);
        for (i, _) in tokens.iter().enumerate().filter(|&(_, &t)| t == img.token) {
            let k = img.tags.len();
            let key = img.given.get(k).map(|g| g.0);
            let key = key.with_context(|| format!("the prompt has more image tokens than images ({})", img.given.len()))?;
            img.tags.push((pos0 + i, key));
        }
        // The last group: image tokens in a row, up to the last one.
        let mut first = img.tags.len();
        while first > 0 && (first == img.tags.len() || img.tags[first - 1].0 + 1 == img.tags[first].0) {
            first -= 1;
        }
        let group = img.tags[first..].to_vec();
        ensure!(group.first().is_none_or(|g| g.0 <= pos0 || first == 0), "a batch spans two groups of images");
        // The caches keep the images they hold that the group starts with.
        let keep = img.loaded.iter().zip(&group).take_while(|(l, g)| l.0 == g.1).count();
        img.loaded.truncate(keep);
        for &(_, key) in &group[keep..] {
            let img = self.image.as_mut().unwrap();
            let prepared = img.given.iter().find(|g| g.0 == key).map(|g| &g.1);
            let prepared = prepared.context("the cached prompt's image is not among the images given")?;
            let t = Instant::now();
            let states = {
                let _step = quiet::step();
                img.encoder.encode(&self.gguf, prepared)?
            };
            let t_enc = t.elapsed();
            let n_img = states.len() / self.hp.n_embd;
            let at: usize = img.loaded.iter().map(|l| l.1).sum();
            for sh in &mut self.shards {
                sh.load_cross(&self.hp, &states, n_img, at, self.n_batch)?;
            }
            self.image.as_mut().unwrap().loaded.push((key, n_img));
            if std::env::var_os("VKLLM_VERBOSE").is_some() {
                runlog::note!("image: {n_img} tokens, encoder {:.2}s, cross-attention keys {:.2}s", t_enc.as_secs_f64(), (t.elapsed() - t_enc).as_secs_f64());
            }
        }
        // Each image token's position on sees the group's images up to its own.
        let img = self.image.as_ref().unwrap();
        let mut len = 0;
        let seen: Vec<cross::Seen> = group
            .iter()
            .zip(&img.loaded)
            .enumerate()
            .map(|(j, (g, l))| {
                len += l.1;
                cross::Seen { from: g.0, to: group.get(j + 1).map_or(usize::MAX, |n| n.0), len }
            })
            .collect();
        for sh in &mut self.shards {
            sh.cross = seen.clone();
        }
        Ok(())
    }

    /// Mean-pooled, final-normed hidden states of `tokens` (not normalized),
    /// for `/api/embed`. Uses a fresh context.
    pub fn embed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "nothing to embed");
        ensure!(tokens.len() <= self.n_ctx, "input ({} tokens) exceeds the context length {}", tokens.len(), self.n_ctx);
        self.truncate(0);
        let e = self.hp.n_embd;
        let mut sum = vec![0f64; e];
        let mut rows = vec![0f32; self.n_batch * e];
        for chunk in tokens.chunks(self.n_batch) {
            let pos0 = self.cache.len();
            self.forward_mode(chunk, pos0, true, None, 0)?;
            self.cache.extend_from_slice(chunk);
            let out = self.shards.last().unwrap().hidden_out.as_ref().unwrap();
            out.read_f32(0, &mut rows[..chunk.len() * e])?;
            for r in rows[..chunk.len() * e].chunks_exact(e) {
                for (s, v) in sum.iter_mut().zip(r) {
                    *s += *v as f64;
                }
            }
        }
        Ok(sum.iter().map(|s| (*s / tokens.len() as f64) as f32).collect())
    }

    /// Prompt micro-batch size for pipelining across devices, or 0 for the
    /// plain path: with 2+ devices, a prompt longer than one micro-batch is
    /// cut into micro-batches of `VKLLM_PIPELINE_CHUNK` tokens (`0` turns
    /// pipelining off), at most `n_batch`. The default is 128 tokens, or 256
    /// for mixture-of-experts models. On four GTX 10/16 cards 128 beat 64, 96,
    /// 192 and 256 for dense models (the 8-bit matmul works in 128-token
    /// tiles); MoE models spread each micro-batch over many experts, so 256
    /// gives each expert twice the tokens per pass over its weights (pp1024
    /// +20 to +25% on qwen3-coder:30b, gpt-oss:20b and nemotron-cascade-2:30b,
    /// +3% on gemma4:26b).
    fn pipeline_chunk(&self, n_tokens: usize) -> usize {
        let chunk = place::pipeline_chunk_size(&self.hp, self.n_batch);
        // (Streamed experts: a device's commands need the CPU while they are
        // recorded. A draft model that reads several devices' layers takes one batch at a time.)
        if self.stream.is_some() || self.shards.iter().any(|s| !s.taps.is_empty()) || self.shards.len() < 2 || chunk == 0 || n_tokens <= chunk { 0 } else { chunk }
    }

    /// Embedding lookup on the host, straight into device 0's input buffer
    /// (Qwen 4: one copy per residual stream), for `tokens` at cache slots
    /// from `pos0`. Image placeholders ([`IMAGE_EMBD`]) take their row of the
    /// image's embeddings (unscaled).
    fn fill_input(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        let r = self.hp.n_resid();
        let input = &mut self.shards[0].io_in.mapped_mut().context("input buffer is not mapped")?[..tokens.len() * r * 4];
        if let Some(norm) = &self.embd_norm {
            // Inkling 2: the stream is the first of the hidden state's
            // stream-major rows; token embeddings are RMS-normed.
            let e = self.hp.n_embd;
            embed_rows(&self.gguf, &self.embd, self.images.as_ref(), self.hp.embd_scale, tokens, pos0, input, e)?;
            for (row, _) in input.chunks_exact_mut(e * 4).zip(tokens).filter(|(_, t)| **t != IMAGE_EMBD) {
                let v: Vec<f32> = row.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / e as f32 + self.hp.rms_eps).sqrt();
                for ((d, x), w) in row.chunks_exact_mut(4).zip(&v).zip(norm) {
                    d.copy_from_slice(&(x * inv * w).to_le_bytes());
                }
            }
        } else {
            embed_rows(&self.gguf, &self.embd, self.images.as_ref(), self.hp.embd_scale, tokens, pos0, input, r)?;
        }
        self.shards[0].io_in.flush(0, (tokens.len() * r * 4) as u64)
    }

    /// Runs a prompt as micro-batches of `micro` tokens pipelined across the
    /// devices: in each wave, device i works on micro-batch `wave - i`, so all
    /// devices compute at once instead of one after another. Ends with the
    /// top-k candidates of the last token. Devices keep their order per
    /// micro-batch, so every KV cache is written in position order.
    fn forward_pipelined(&mut self, tokens: &[u32], micro: usize, top: TopReq) -> Result<()> {
        let _step = quiet::step();
        let e = self.hp.n_resid();
        let n_shards = self.shards.len();
        let pos_start = self.cache.len();
        for sh in &mut self.shards {
            sh.bidir = false;
        }
        let chunks: Vec<&[u32]> = tokens.chunks(micro).collect();
        let m = chunks.len();
        for wave in 0..m + n_shards - 1 {
            let active: Vec<(usize, usize)> = (0..n_shards).filter_map(|i| wave.checked_sub(i).filter(|&j| j < m).map(|j| (i, j))).collect();
            for &(i, j) in &active {
                if i == 0 {
                    self.fill_input(chunks[j], pos_start + j * micro)?;
                }
                self.fill_positions(Some(i), pos_start + j * micro, chunks[j].len())?;
                if i + 1 == n_shards {
                    self.fill_nextn(chunks[j], pos_start + j * micro)?;
                }
                if self.shards[i].qwen4.as_ref().is_some_and(|q| q.ple_input().is_some()) {
                    self.fill_ple(tokens, pos_start, j * micro, chunks[j].len())?;
                }
                self.fill_per_layer(i, chunks[j], pos_start + j * micro)?;
                let pos0 = pos_start + j * micro;
                let last = i + 1 == n_shards;
                let req = (last && j + 1 == m).then_some(top);
                let shard = &mut self.shards[i];
                shard.rec.hold_splits = false;
                shard.record(&self.hp, chunks[j].len(), pos0, self.n_ctx, i == 0, last, false, req, 0)?;
                shard.rec.submit()?;
            }
            for &(i, _) in &active {
                self.shards[i].rec.wait()?;
            }
            // Hand each device's output to the next device for the next wave.
            for &(i, j) in &active {
                if i + 1 < n_shards {
                    let bytes = chunks[j].len() * e * 4;
                    let (done, rest) = self.shards.split_at_mut(i + 1);
                    let next = &mut rest[0];
                    done[i].io_out.read(0, &mut next.io_in.mapped_mut().context("input buffer is not mapped")?[..bytes])?;
                    next.io_in.flush(0, bytes as u64)?;
                }
            }
        }
        self.cache.extend_from_slice(tokens);
        if let Some((_, slots)) = self.ring {
            self.ring_floor = self.ring_floor.max(self.cache.len().saturating_sub(slots));
        }
        if let Some((_, rows)) = self.conv_ring {
            self.conv_floor = self.conv_floor.max(self.cache.len().saturating_sub(rows));
        }
        Ok(())
    }

    /// Most tokens [`Model::forward_batch`] takes: `n_batch`, or more with
    /// streamed experts (see [`Model::forward_wide`]). A draft model that
    /// reads several layers' states takes a normal batch's at a time.
    fn batch_max(&self) -> usize {
        let wide = |s: &Shard| s.wide.as_ref().filter(|_| s.taps.is_empty()).map_or(0, |b| b.size() as usize / 4 / self.hp.n_embd);
        self.shards.iter().map(wide).min().unwrap_or(0).max(self.n_batch)
    }

    /// Runs one batch (at most [`Model::batch_max`] tokens) at positions
    /// `pos0..`, ending in top-k candidates or all logits.
    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, top: Option<TopReq>) -> Result<()> {
        if tokens.len() <= self.n_batch {
            return self.forward_mode(tokens, pos0, false, top, 0);
        }
        let r = self.forward_wide(tokens, pos0, top);
        for sh in &mut self.shards {
            sh.piece = 0;
            if r.is_err() && sh.rec.is_recording() {
                let _ = sh.rec.submit_and_wait();
            }
        }
        if r.is_err() {
            // As in `forward_mode`: part of the cache may be overwritten.
            self.reset_cache();
        }
        r
    }

    /// Runs a batch of more than `n_batch` tokens with streamed experts:
    /// every layer takes all of it, in pieces of `n_batch`, before the next
    /// layer starts. A long prompt uses nearly every expert, so batch after
    /// batch would read nearly the whole model each time; this way, a layer's
    /// experts are read once for all the pieces, while the scratch buffers
    /// stay those of a normal batch.
    fn forward_wide(&mut self, tokens: &[u32], pos0: usize, top: Option<TopReq>) -> Result<()> {
        let _step = quiet::step();
        let (n, m, e) = (tokens.len(), self.n_batch, self.hp.n_embd);
        self.verify_len = 0;
        self.profile.clear();
        self.profile_steps = 0;
        self.profile_host = [0.0; 3];
        for sh in &mut self.shards {
            sh.bidir = false;
            sh.piece = m;
        }
        if let Some(s) = &self.stream {
            s.0.tick(n);
        }
        let row = (e * 4) as u64;
        // Moves a piece (first row, rows) between `wide` and a buffer the host sees.
        let hand = |sh: &mut Shard, at: usize, len: usize, into: bool| -> Result<()> {
            let (at, len) = (at as u64 * row, len as u64 * row);
            let wide = sh.wide.as_ref().context("no room for a long batch")?.slice(at, len);
            sh.rec.begin()?;
            if into { sh.rec.copy(sh.io_in.slice(0, len), wide)? } else { sh.rec.copy(wide, sh.io_out.slice(0, len))? }
            sh.rec.submit_and_wait()
        };
        let pieces: Vec<(usize, usize)> = (0..n).step_by(m).map(|a| (a, m.min(n - a))).collect();
        for &(at, len) in &pieces {
            self.fill_input(&tokens[at..at + len], pos0 + at)?;
            hand(&mut self.shards[0], at, len, true)?;
        }
        let n_shards = self.shards.len();
        for i in 0..n_shards {
            let last = i + 1 == n_shards;
            let (done, rest) = self.shards.split_at_mut(i + 1);
            let shard = &mut done[i];
            shard.rec.hold_splits = false;
            shard.record(&self.hp, n, pos0, self.n_ctx, i == 0, last, false, top, 0)?;
            shard.rec.submit_and_wait()?;
            if last {
                if top.is_none() {
                    shard.io_out.read_f32(0, &mut self.logits)?;
                }
                break;
            }
            for &(at, len) in &pieces {
                hand(shard, at, len, false)?;
                let bytes = len * e * 4;
                shard.io_out.read(0, &mut rest[0].io_in.mapped_mut().context("input buffer is not mapped")?[..bytes])?;
                rest[0].io_in.flush(0, bytes as u64)?;
                hand(&mut rest[0], at, len, true)?;
            }
        }
        if let Some((_, slots)) = self.ring {
            self.ring_floor = self.ring_floor.max((pos0 + n).saturating_sub(slots));
        }
        Ok(())
    }

    /// Runs one batch (at most `n_batch` tokens) at positions `pos0..`,
    /// ending in hidden states, top-k candidates or (neither) all logits.
    fn forward_mode(&mut self, tokens: &[u32], pos0: usize, hidden: bool, top: Option<TopReq>, snap: usize) -> Result<()> {
        let _step = quiet::step();
        let bidir = self.is_bidir_batch(tokens);
        for sh in &mut self.shards {
            sh.bidir = bidir;
        }
        self.fill_input(tokens, pos0)?;
        self.fill_positions(None, pos0, tokens.len())?;
        self.fill_nextn(tokens, pos0)?;
        self.fill_ple(tokens, pos0, 0, tokens.len())?;
        for i in 0..self.shards.len() {
            self.fill_per_layer(i, tokens, pos0)?;
        }
        // Only the batch just verified can have drafts rejected (`uncache`).
        self.verify_len = 0;
        let n = tokens.len();
        let e = self.hp.n_resid();
        let n_shards = self.shards.len();
        // Profile single-token steps; a prompt batch starts a new response.
        // $VKLLM_PROFILE_PROMPT: profile prompt batches too (they otherwise reset it).
        let prof_prompt = std::env::var_os("VKLLM_PROFILE_PROMPT").is_some();
        let decode = n == 1 || prof_prompt;
        if !decode {
            self.profile.clear();
            self.profile_steps = 0;
            self.profile_host = [0.0; 3];
        }
        let t_step = Instant::now();
        let mut profiled = false;
        let hp = &self.hp;
        let n_ctx = self.n_ctx;
        let mut t_rec = std::time::Duration::ZERO;
        let mut t_wait = std::time::Duration::ZERO;
        // Devices run one after another; each one's commands are recorded
        // while the previous device computes. With streamed experts they run
        // while they are recorded, so each device waits for its input.
        let ahead = self.stream.is_none();
        if let Some(s) = &self.stream {
            s.0.tick(n);
        }
        let t = Instant::now();
        if ahead {
            self.shards[0].record(hp, n, pos0, n_ctx, true, n_shards == 1, hidden, top, snap)?;
            t_rec += t.elapsed();
            self.shards[0].rec.submit()?;
        }
        for i in 0..n_shards {
            let last = i + 1 == n_shards;
            if !ahead {
                let t = Instant::now();
                let rec = &mut self.shards[i].rec;
                rec.hold_splits = false;
                let r = self.shards[i].record(hp, n, pos0, n_ctx, i == 0, last, hidden, top, snap);
                let rec = &mut self.shards[i].rec;
                if let Err(e) = r {
                    // A drive failed, say. Leave the device ready for the
                    // next request, which starts from an empty cache: this
                    // batch may have overwritten part of it.
                    if rec.is_recording() {
                        let _ = rec.submit_and_wait();
                    }
                    self.reset_cache();
                    return Err(e);
                }
                rec.submit()?;
                t_rec += t.elapsed();
            } else if !last {
                let t = Instant::now();
                // Its input arrives only after this device finishes, so
                // long steps' early parts must not be submitted while recording.
                self.shards[i + 1].rec.hold_splits = true;
                self.shards[i + 1].record(hp, n, pos0, n_ctx, false, i + 2 == n_shards, hidden, top, snap)?;
                t_rec += t.elapsed();
            }
            let t = Instant::now();
            self.shards[i].rec.wait()?;
            t_wait += t.elapsed();
            let (done, rest) = self.shards.split_at_mut(i + 1);
            let shard = &mut done[i];
            if decode {
                for (name, ns) in shard.rec.profile_results()? {
                    profiled = true;
                    match self.profile.iter_mut().find(|p| p.0 == i && p.1 == name) {
                        Some(p) => {
                            p.2 += ns;
                            p.3 += 1;
                        }
                        None => self.profile.push((i, name, ns, 1)),
                    }
                }
            }
            if last {
                if !hidden && top.is_none() {
                    shard.io_out.read_f32(0, &mut self.logits)?;
                }
            } else {
                // Hand the hidden state to the next device, then start it.
                let bytes = n * e * 4;
                let next = &mut rest[0];
                shard.io_out.read(0, &mut next.io_in.mapped_mut().context("input buffer is not mapped")?[..bytes])?;
                next.io_in.flush(0, bytes as u64)?;
                if ahead {
                    let t = Instant::now();
                    next.rec.submit()?;
                    t_wait += t.elapsed();
                }
            }
        }
        if decode {
            self.profile_host[0] += t_rec.as_nanos() as f64;
            self.profile_host[1] += t_wait.as_nanos() as f64;
        }
        if decode {
            self.profile_host[2] += t_step.elapsed().as_nanos() as f64;
        }
        if profiled {
            self.profile_steps += 1;
        }
        if let Some((_, slots)) = self.ring {
            self.ring_floor = self.ring_floor.max((pos0 + n).saturating_sub(slots));
        }
        if let Some((_, rows)) = self.conv_ring {
            self.conv_floor = self.conv_floor.max((pos0 + n).saturating_sub(rows));
        }
        self.inject_taps(n, pos0)
    }

    /// Splits each device's work into submissions of about `flops` (normally
    /// SUBMIT_FLOPS), so tests can exercise split steps on small models.
    #[doc(hidden)]
    pub fn set_submit_flops(&mut self, flops: u64) {
        for s in &mut self.shards {
            s.submit_flops = flops;
        }
    }

    /// Generated tokens the profile covers (single-token steps since the last prompt batch).
    pub fn profile_steps(&self) -> usize {
        self.profile_steps
    }

    /// Average host time per generated token (ms): recording commands,
    /// submitting and waiting for the GPUs, and the whole forward pass.
    pub fn profile_host(&self) -> [f64; 3] {
        let n = self.profile_steps.max(1) as f64;
        self.profile_host.map(|ns| ns / 1e6 / n)
    }

    /// Average GPU time per generated token on each shard, in `shards()` order (ms).
    pub fn profile_by_shard(&self) -> Vec<f64> {
        let n = self.profile_steps.max(1) as f64;
        let mut ms = vec![0.0; self.shards.len()];
        for p in &self.profile {
            ms[p.0] += p.2 / 1e6 / n;
        }
        ms
    }

    /// Average GPU time per generated token by kernel name (ms, dispatches),
    /// slowest first, on one shard or (`None`) all of them.
    pub fn profile_summary(&self, shard: Option<usize>) -> Vec<(String, f64, f64)> {
        let n = self.profile_steps.max(1) as f64;
        let mut agg: Vec<(String, f64, f64)> = Vec::new();
        for (i, name, ns, count) in &self.profile {
            if shard.is_some_and(|s| s != *i) {
                continue;
            }
            let (ms, c) = (ns / 1e6 / n, *count as f64 / n);
            match agg.iter_mut().find(|a| a.0 == *name) {
                Some(a) => {
                    a.1 += ms;
                    a.2 += c;
                }
                None => agg.push((name.clone(), ms, c)),
            }
        }
        agg.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        agg
    }
}

/// A shard's scratch buffers, sized for the widest layer, in the order
/// `Shard::create` allocates them, with the attention chunking they imply.
/// The planner counts the same sizes ([`ScratchLayout::device_bytes`]).
struct ScratchLayout {
    sizes: Vec<u64>,
    /// Queries per attention chunk (the scores buffer holds one chunk's).
    q_chunk: usize,
    /// Positions per split of single-query attention.
    split_len: usize,
    /// Offset of the (max, sum) pairs in the `part` buffer.
    ml_off: u64,
}

impl ScratchLayout {
    /// The layout for a context of `n_ctx`, batches of `n_batch`, on the last
    /// device or not, with the prediction head (`nextn`) or not, the 8-bit
    /// prompt path (`q8`) or not, and storage offsets aligned to `align`.
    fn new(hp: &HParams, n_ctx: usize, n_batch: usize, last: bool, nextn: bool, q8: bool, align: u64) -> ScratchLayout {
        let f = 4u64;
        // Gemma 4's MoE layers also run a dense MLP, which needs the dense gate/up scratch.
        let gemma4_moe = hp.arch == Arch::Gemma4 && hp.n_expert > 0;
        // Nemotron-H's shared expert also runs through the dense scratch.
        let dense_ffn = hp.n_expert == 0 || gemma4_moe || hp.n_ff_shexp > 0;
        let ffn_w = hp.n_ff.max(hp.n_ff_shexp) as u64;
        let nb = n_batch as u64;
        let qd = (hp.n_head * hp.head_dim) as u64;
        let kd = hp.layers.iter().map(|a| a.n_head_kv * a.head_dim).max().unwrap_or(0).max(hp.nextn_head_kv * hp.head_dim) as u64;
        let align = align.max(1);
        // Attention runs over query chunks; chunk boundaries must be bindable offsets.
        let row_aligned = hp.layers.iter().all(|a| (hp.n_head * a.head_dim) as u64 * f % align == 0);
        let q_chunk = if row_aligned {
            (SCORES_BUDGET / (hp.n_head as u64 * n_ctx as u64 * f)).clamp(1, nb) as usize
        } else {
            n_batch
        };
        let split_len = 256usize.max(n_ctx.div_ceil(64));
        let max_splits = n_ctx.div_ceil(split_len) as u64;
        let ml_off = (max_splits * qd * f).div_ceil(align) * align;
        let n_resid = hp.n_resid() as u64;
        let mut sizes = vec![
            nb * n_resid * f,                                     // x (Qwen 4: hc streams)
            nb * hp.n_embd as u64 * f,                            // cur
            nb * qd * f,                                          // q
            nb * kd * f,                                          // k
            nb * kd * f,                                          // v
            nb * qd * f,                                          // att
            (hp.n_head * (q_chunk * n_ctx).max(hp.n_cross_ctx * cross::cross_images())) as u64 * f, // scores (also one query's over the images)
            ml_off + max_splits * hp.n_head as u64 * 2 * f,       // part: split outputs, then (max, sum)
            if dense_ffn { nb * ffn_w * f } else { 16 },          // gate
            if dense_ffn && hp.arch != Arch::Ergo { nb * ffn_w * f } else { 16 }, // up
        ];
        let pairs = nb * hp.n_expert_used as u64;
        if hp.n_expert > 0 {
            // Gemma 4's (and Qwen 4's and 3.5's, if merged) fused gate/up rows produce both halves into `up`.
            // Ergo's have no gate, and leave `up` alone.
            let gated = hp.arch != Arch::Ergo;
            let up_rows = if gemma4_moe || matches!(hp.arch, Arch::Qwen4 | Arch::Qwen35 | Arch::Inkling2) { 2 } else { 1 };
            sizes.extend([
                nb * hp.n_expert as u64 * f,          // router logits
                pairs * 4,                            // expert ids
                pairs * f,                            // expert weights
                pairs * hp.n_ff_exp as u64 * f,       // expert gate
                if gated { pairs * hp.n_ff_exp as u64 * f * up_rows } else { 16 }, // expert up
                pairs * hp.n_embd as u64 * f,         // expert down
                (hp.n_expert as u64 + 1 + pairs) * 4, // pairs by expert
            ]);
        }
        if last {
            sizes.push(hp.n_vocab as u64 * f);
        }
        if q8 {
            let ssm_k = hp.ssm.map_or(0, |s| s.d_inner);
            // Expert down products quantize every pair's row.
            let exp_k = hp.n_expert_used * hp.n_ff_exp;
            // The multi-token prediction head's input rows are 2·n_embd wide.
            let nextn_k = if nextn { 2 * hp.n_embd } else { 0 };
            // Qwen 4: the stream mixers read all hc streams. Qwen 3.5 and 4:
            // the linear-attention output is value_dim wide.
            let q4_k = if hp.qwen4.is_some() { hp.n_resid() } else { 0 };
            let gdn_k = hp.delta.as_ref().map_or(0, |d| d.value_dim());
            // Inkling 2: the loop controllers read [x | message] rows.
            let ink_k = if hp.inkling.is_some() { 2 * hp.n_embd } else { 0 };
            let max_k = hp.n_embd.max(hp.n_head * hp.head_dim).max(hp.n_ff).max(hp.n_ff_shexp).max(ssm_k).max(exp_k).max(nextn_k).max(q4_k).max(gdn_k).max(ink_k) as u64;
            sizes.extend([nb * max_k, nb * max_k / 32 * 8]);
        }
        if let Some(s) = &hp.ssm {
            sizes.extend(hybrid::SsmAct::sizes(s, n_batch));
        }
        ScratchLayout { sizes, q_chunk, split_len, ml_off }
    }

    /// Every byte of VRAM a shard allocates besides its layers' weights,
    /// caches and recurrent states and (on the last device) the output
    /// weights and prediction head: these scratch buffers, the
    /// architecture's own scratch (Qwen 4, Qwen 3.5/3.6, Inkling 2), the
    /// top-k buffers on the last device and a 16-byte placeholder. (Gemma
    /// 4's per-layer embedding buffers grow with the layers, so they are
    /// counted with them.)
    fn device_bytes(hp: &HParams, n_ctx: usize, n_batch: usize, last: bool, nextn: bool, q8: bool, align: u64) -> u64 {
        let l = ScratchLayout::new(hp, n_ctx, n_batch, last, nextn, q8, align);
        let top = if last { 2 * topk_scratch_bytes(hp.n_vocab as u32, TOP_K_MAX as u32) } else { 0 };
        l.sizes.iter().sum::<u64>() + qwen4::scratch_bytes(hp, n_ctx, n_batch) + qwen35::scratch_bytes(hp, n_batch) + inkling::scratch_bytes(hp, n_batch) + top + 16
    }
}

impl Shard {
    #[allow(clippy::too_many_arguments)]
    fn create(
        dev: Device,
        gguf: &GgufFile,
        hp: &HParams,
        layers: Range<usize>,
        first: bool,
        last: bool,
        output_name: &str,
        rope: &RopeTables,
        n_ctx: usize,
        n_batch: usize,
        opts: &LoadOptions,
        layer_names: &dyn Fn(usize) -> Vec<String>,
        snaps: usize,
        stream: Option<&place::Streaming>,
    ) -> Result<Shard> {
        let info = dev.info().clone();
        gpu::trace::trace(|| format!("shard on device {} ({}): layers {layers:?}, last {last}", info.index, info.name));
        let limits = ChunkLimits::for_device(&dev)?;

        // Plan every weight tensor this device holds.
        let mut plans: Vec<Planned> = Vec::new();
        for l in layers.clone() {
            for name in layer_names(l) {
                // Qwen 4's Engram convolution is converted on the host (see qwen4::build).
                if name.ends_with(".ple_conv1d.weight") || stream.is_some_and(|s| s.layout.streams(l, &name)) {
                    continue;
                }
                plans.push(plan_tensor(tensor_info(gguf, &name)?, limits)?);
            }
        }
        // The multi-token prediction head goes with the output (`snaps`: it's loaded).
        let nextn = last && snaps > 0;
        if nextn {
            for name in mtp::tensor_names(gguf, hp.n_layer) {
                plans.push(plan_tensor(tensor_info(gguf, &name)?, limits)?);
            }
        }
        if last {
            // Qwen 4's final stream mixer stands in for the output norm.
            // Inkling 2's final depth mix and norm.
            let head: &[&str] = match hp.arch {
                Arch::Qwen4 => &qwen4::head_tensor_names(),
                Arch::Inkling2 => &inkling::head_tensor_names(),
                _ => &["output_norm.weight"],
            };
            for name in head {
                plans.push(plan_tensor(tensor_info(gguf, name)?, limits)?);
            }
            let mut out = plan_tensor(tensor_info(gguf, output_name)?, limits)?;
            out.name = "output.weight".into();
            // Inkling 2 pads the output matrix past the vocabulary: only its
            // first `n_vocab` rows are loaded.
            trim_rows(&mut out, hp.n_vocab as u32);
            plans.push(out);
        }
        // rope_freqs is folded into the rope table.
        plans.retain(|p| p.name != "rope_freqs.weight");
        for p in &plans {
            let float = matches!(p.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
            let is_matrix = p.chunks.iter().map(|c| c.1).sum::<u32>() > 1;
            // Mamba2's small per-channel and per-head tensors are read directly, not multiplied.
            let ssm_vector = p.name.contains(".ssm_") && !p.name.ends_with(".ssm_in.weight") && !p.name.ends_with(".ssm_out.weight");
            // So are Inkling 2's short-convolution taps.
            let ssm_vector = ssm_vector || (hp.arch == Arch::Inkling2 && p.name.ends_with("_conv.weight"));
            if is_matrix && float && p.k % 8 != 0 && !ssm_vector {
                bail!("tensor {} has a row length ({}) that isn't a multiple of 8", p.name, p.k);
            }
        }

        // Allocate weights (device memory, else host memory if allowed).
        let sizes: Vec<u64> = plans.iter().flat_map(|p| p.chunks.iter().map(|c| c.2)).collect();
        let weight_bytes: u64 = sizes.iter().sum();
        let mut host_weights = false;
        let mut bufs = match dev.create_buffers(&sizes, MemoryKind::Device) {
            Ok(b) => b,
            Err(e) if opts.allow_host_memory => {
                runlog::note!("warning: {e:#}; keeping this device's weights in system memory (slower)");
                host_weights = true;
                dev.create_buffers(&sizes, MemoryKind::Host)?
            }
            Err(e) => return Err(e),
        }
        .into_iter();

        let mut rec = dev.recorder()?;
        let mut staging: Option<Buffer> = None;
        let mut tensors: Vec<(String, Tensor)> = Vec::with_capacity(plans.len());
        let source = |p: &Planned| tensor_info(gguf, if p.name == "output.weight" { output_name } else { &p.name });
        let ahead = gguf.read_ahead(plans.iter().map(source).collect::<Result<Vec<_>>>()?);
        for p in plans {
            let src = source(&p)?;
            let row_bytes = src.row_bytes() as usize;
            let row_blocks = (p.k as usize) / p.ty.block_size();
            let mut chunks = Vec::new();
            for &(row0, rows, _) in &p.chunks {
                let mut buf = bufs.next().unwrap();
                let n_blocks = row_blocks * rows as usize;
                let (at, bb) = (row0 as usize * row_bytes, p.ty.block_bytes());
                gpu::trace::trace(|| format!("upload {} {} rows {row0}..{} ({:.1} MiB into a {:.1} MiB buffer)", p.name, p.ty.name(), row0 + rows, (rows as usize * row_bytes) as f64 / 1048576.0, buf.size() as f64 / 1048576.0));
                upload_with(&dev, &mut rec, &mut staging, p.ty, n_blocks, &mut |b0, nb| gguf.read_range(src, at + b0 * bb, nb * bb), &mut buf)
                    .with_context(|| format!("uploading {} (rows {row0}..{})", p.name, row0 + rows))?;
                chunks.push(Chunk { buf, row0, rows, d_off: repack::scale_offset_words(p.ty, n_blocks) });
            }
            tensors.push((p.name.clone(), Tensor { ty: p.ty, k: p.k, rows_per_expert: p.rows_per_expert, chunks, stream: None }));
            if let Some(a) = &ahead {
                a.used(gguf.file_bytes(src) as u64);
            }
        }
        drop((staging, ahead));
        // Weight types of the matrices, whose matrix-vector kernels get tuned below.
        let mut matrix_types: Vec<GgmlType> =
            tensors.iter().filter(|(_, t)| t.chunks.iter().map(|c| c.rows).sum::<u32>() > 1).map(|(_, t)| t.ty).collect();
        // Streamed experts: stand-ins for tensors whose weights come later.
        if let Some(s) = stream {
            matrix_types.extend(s.layout.matrix_types());
            for l in layers.clone() {
                tensors.extend(layer_names(l).into_iter().filter_map(|n| s.layout.tensor(l, &n).map(|t| (n, t))));
            }
        }
        fn take_t(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Option<Tensor> {
            let i = tensors.iter().position(|(n, _)| n == name)?;
            Some(tensors.swap_remove(i).1)
        }
        fn need_t(tensors: &mut Vec<(String, Tensor)>, name: &str) -> Result<Tensor> {
            take_t(tensors, name).with_context(|| format!("missing {name}"))
        }

        // KV cache: f16, [kv_head][position][dim] per layer (a placeholder for
        // Nemotron-H blocks without attention).
        let kv_sizes: Vec<u64> = layers
            .clone()
            .flat_map(|l| {
                let bytes = if hp.shares_kv(l) {
                    16
                } else if hp.has_attention(l) || hp.is_cross(l) {
                    (hp.attn(l).n_head_kv * rope.cache_lens[l] * hp.attn(l).head_dim * 2) as u64
                } else {
                    16
                };
                [bytes; 2]
            })
            .collect();
        let mut host_cache = false;
        let caches = match dev.create_buffers(&kv_sizes, MemoryKind::Device) {
            Ok(b) => b,
            Err(e) if opts.allow_host_memory => {
                // Read every token over PCIe, more of it as the context fills.
                runlog::note!("warning: {e:#}; keeping this device's KV cache in system memory (slower, more so as the context fills; a smaller --ctx avoids it)");
                host_cache = true;
                dev.create_buffers(&kv_sizes, MemoryKind::Host)?
            }
            Err(e) => return Err(e),
        };
        let mut caches = caches.into_iter();

        let n_local = layers.len();
        let mut layer_list = Vec::with_capacity(n_local);
        let (hybrid, state_bytes) = if hp.arch == Arch::NemotronH {
            hybrid::build(&dev, hp, layers.clone(), &mut tensors, &mut caches, opts.allow_host_memory, snaps)?
        } else {
            (Vec::new(), 0)
        };
        for l in layers.clone().filter(|_| !matches!(hp.arch, Arch::NemotronH | Arch::Qwen4 | Arch::Qwen35 | Arch::Inkling2)) {
            let w = |n: &str| format!("blk.{l}.{n}");
            if hp.is_cross(l) {
                let layer = cross::build(gguf, hp, l, &mut tensors, rope, &mut caches)?;
                layer_list.push(layer);
                continue;
            }
            let t = &mut tensors;
            let attn_norm = need_t(t, &w("attn_norm.weight"))?;
            let wq = need_t(t, &w("attn_q.weight"))?;
            // Gemma 4 E2B/E4B's last layers attend over an earlier layer's cache.
            let kv_src = if hp.shares_kv(l) {
                let src = hp.kv_source(l);
                ensure!(layers.contains(&src), "layer {l} reads the KV cache of layer {src}, which is on another device");
                Some(src - layers.start)
            } else {
                None
            };
            let wk = if kv_src.is_some() { None } else { Some(need_t(t, &w("attn_k.weight"))?) };
            let wv = if hp.attn(l).v_from_k || kv_src.is_some() { None } else { Some(need_t(t, &w("attn_v.weight"))?) };
            // Ollama's first gpt-oss conversion uses attn_out / attn_sinks.
            let wo = match take_t(t, &w("attn_output.weight")) {
                Some(x) => x,
                None => need_t(t, &w("attn_out.weight"))?,
            };
            // gpt-oss calls the pre-FFN norm post_attention_norm (Gemma has both).
            let ffn_norm = match take_t(t, &w("ffn_norm.weight")) {
                Some(t) => t,
                None => need_t(t, &w("post_attention_norm.weight"))?,
            };
            let ffn = if hp.n_expert > 0 && hp.arch == Arch::Gemma4 {
                Ffn::Gemma4Moe {
                    gate: need_t(t, &w("ffn_gate.weight"))?,
                    up: need_t(t, &w("ffn_up.weight"))?,
                    down: need_t(t, &w("ffn_down.weight"))?,
                    post_norm_1: need_t(t, &w("post_ffw_norm_1.weight"))?,
                    router: need_t(t, &w("ffn_gate_inp.weight"))?,
                    router_norm: need_t(t, &w("ffn_gate_inp.scale"))?,
                    pre_norm_2: need_t(t, &w("pre_ffw_norm_2.weight"))?,
                    gate_up_exps: need_t(t, &w("ffn_gate_up_exps.weight"))?,
                    down_exps: need_t(t, &w("ffn_down_exps.weight"))?,
                    down_scale: need_t(t, &w("ffn_down_exps.scale"))?,
                    post_norm_2: need_t(t, &w("post_ffw_norm_2.weight"))?,
                }
            } else if hp.arch == Arch::Ergo && l < hp.n_dense_lead {
                Ffn::Plain { up: need_t(t, &w("ffn_up.weight"))?, down: need_t(t, &w("ffn_down.weight"))? }
            } else if hp.arch == Arch::Ergo {
                Ffn::Ergo(Box::new(ergo::Moe::take(hp, l, t)?))
            } else if hp.n_expert > 0 {
                Ffn::Moe {
                    router: need_t(t, &w("ffn_gate_inp.weight"))?,
                    router_b: take_t(t, &w("ffn_gate_inp.bias")),
                    gate: need_t(t, &w("ffn_gate_exps.weight"))?,
                    up: need_t(t, &w("ffn_up_exps.weight"))?,
                    down: need_t(t, &w("ffn_down_exps.weight"))?,
                    gate_b: take_t(t, &w("ffn_gate_exps.bias")),
                    up_b: take_t(t, &w("ffn_up_exps.bias")),
                    down_b: take_t(t, &w("ffn_down_exps.bias")),
                }
            } else {
                Ffn::Dense { gate: need_t(t, &w("ffn_gate.weight"))?, up: need_t(t, &w("ffn_up.weight"))?, down: need_t(t, &w("ffn_down.weight"))? }
            };
            let ple = ple::layer(hp, l, t)?;
            let layer = Layer {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                ffn,
                bq: take_t(&mut tensors, &w("attn_q.bias")),
                bk: take_t(&mut tensors, &w("attn_k.bias")),
                bv: take_t(&mut tensors, &w("attn_v.bias")),
                bo: take_t(&mut tensors, &w("attn_output.bias")).or_else(|| take_t(&mut tensors, &w("attn_out.bias"))),
                q_norm: take_t(&mut tensors, &w("attn_q_norm.weight")),
                k_norm: take_t(&mut tensors, &w("attn_k_norm.weight")),
                sinks: take_t(&mut tensors, &w("attn_sinks.weight")).or_else(|| take_t(&mut tensors, &w("attn_sinks"))),
                window: hp.layer_window(l) as u32,
                attn: *hp.attn(l),
                rope: rope.of_layer[l],
                // A layer that reuses another's cache reads it at that one's length.
                cache_len: rope.cache_lens[hp.kv_source(l)] as u32,
                post_attn_norm: if hp.sandwich_norms { Some(need_t(&mut tensors, &w("post_attention_norm.weight"))?) } else { None },
                post_ffn_norm: if hp.sandwich_norms { Some(need_t(&mut tensors, &w("post_ffw_norm.weight"))?) } else { None },
                resid: if hp.arch == Arch::Ergo {
                    Some((need_t(&mut tensors, &w("attn_resid_scale.weight"))?, need_t(&mut tensors, &w("ffn_resid_scale.weight"))?))
                } else {
                    None
                },
                out_scale: match gguf.tensor(&w("layer_output_scale.weight")) {
                    Some(ti) => {
                        let mut v = vec![0f32; ti.n_elements() as usize];
                        gguf::dequant::dequantize(ti.ty, gguf.tensor_data(ti), &mut v)?;
                        ensure!(v.len() == 1, "{} should hold one value", ti.name);
                        take_t(&mut tensors, &w("layer_output_scale.weight"));
                        v[0]
                    }
                    None => 1.0,
                },
                cross: None,
                kv_src,
                ple,
                k_cache: caches.next().unwrap(),
                v_cache: caches.next().unwrap(),
            };
            let mut small = vec![
                &layer.bq,
                &layer.bk,
                &layer.bv,
                &layer.bo,
                &layer.q_norm,
                &layer.k_norm,
                &layer.sinks,
                &layer.post_attn_norm,
                &layer.post_ffn_norm,
            ];
            if let Ffn::Moe { router_b, gate_b, up_b, down_b, .. } = &layer.ffn {
                small.extend([router_b, gate_b, up_b, down_b]);
            }
            for b in small.into_iter().flatten().chain(layer.resid.iter().flat_map(|(a, b)| [a, b])) {
                ensure!(b.ty == GgmlType::F32, "bias/norm tensors must be F32");
            }
            if let Ffn::Gemma4Moe { post_norm_1, router_norm, pre_norm_2, down_scale, post_norm_2, gate_up_exps, .. } = &layer.ffn {
                for t in [post_norm_1, router_norm, pre_norm_2, down_scale, post_norm_2] {
                    ensure!(t.ty == GgmlType::F32, "Gemma 4 MoE norms and scales must be F32");
                }
                ensure!(
                    gate_up_exps.rows_per_expert as usize == 2 * hp.n_ff_exp,
                    "ffn_gate_up_exps holds {} rows per expert, expected {}",
                    gate_up_exps.rows_per_expert,
                    2 * hp.n_ff_exp
                );
            }
            ensure!(layer.attn_norm.ty == GgmlType::F32 && layer.ffn_norm.ty == GgmlType::F32, "norm weights must be F32");
            if matches!(hp.arch, Arch::Qwen3 | Arch::Qwen3Moe | Arch::Ergo) {
                ensure!(layer.q_norm.is_some() && layer.k_norm.is_some(), "layer {l} is missing q/k norms");
            }
            if let Some((name, _)) = tensors.iter().find(|(n, _)| n.starts_with(&w(""))) {
                runlog::note!("note: tensor {name} is not used");
            }
            layer_list.push(layer);
        }
        let mtp = if nextn { Some(mtp::build(&dev, hp, hp.n_layer, &mut tensors, rope, n_ctx, n_batch).context("loading the multi-token prediction head")?) } else { None };
        // (Inkling 2's head takes its own.)
        let output_norm = if last && hp.arch != Arch::Inkling2 { take_t(&mut tensors, "output_norm.weight") } else { None };
        let output = if last { take_t(&mut tensors, "output.weight") } else { None };
        let mut rope_tables = Vec::with_capacity(rope.tables.len());
        for t in rope.tables {
            let mut b = dev.create_buffer((t.0.len().max(4) * 4) as u64, MemoryKind::Host)?;
            b.write_f32(0, &t.0)?;
            rope_tables.push(b);
        }

        // Scratch buffers, sized for the widest layer (see `ScratchLayout`).
        let q8 = q8_enabled(&dev);
        let ScratchLayout { sizes, q_chunk, split_len, ml_off } = ScratchLayout::new(hp, n_ctx, n_batch, last, nextn, q8, info.min_storage_offset_alignment);
        let f = 4u64;
        let nb = n_batch as u64;
        let (qwen4, qwen4_state) = if hp.arch == Arch::Qwen4 {
            let (q, b) = qwen4::build(&dev, gguf, hp, layers.clone(), last, &mut tensors, &mut caches, rope, n_ctx, n_batch, q_chunk, opts.allow_host_memory)?;
            (Some(q), b)
        } else {
            (None, 0)
        };
        let (qwen35, qwen35_state) = if hp.arch == Arch::Qwen35 {
            let (q, b) = qwen35::build(&dev, hp, layers.clone(), &mut tensors, &mut caches, rope, n_batch, opts.allow_host_memory, snaps)?;
            (Some(q), b)
        } else {
            (None, 0)
        };
        let (inkling, inkling_state) = if hp.arch == Arch::Inkling2 {
            let (i, b) = inkling::build(&dev, hp, layers.clone(), last, &mut tensors, &mut caches, rope, n_batch, opts.allow_host_memory)?;
            (Some(i), b)
        } else {
            (None, 0)
        };
        let n_resid = hp.n_resid() as u64;
        let scratch_bytes: u64 = sizes.iter().sum::<u64>() + qwen4::scratch_bytes(hp, n_ctx, n_batch) + qwen35::scratch_bytes(hp, n_batch) + inkling::scratch_bytes(hp, n_batch);
        let mut host_scratch = false;
        let mut scratch = match dev.create_buffers(&sizes, MemoryKind::Device) {
            Ok(b) => b,
            Err(e) if opts.allow_host_memory => {
                runlog::note!("warning: {e:#}; keeping this device's scratch buffers in system memory (slower)");
                host_scratch = true;
                dev.create_buffers(&sizes, MemoryKind::Host)?
            }
            Err(e) => return Err(e),
        }
        .into_iter();
        let mut next = || scratch.next().unwrap();
        let mut act = Act {
            x: next(),
            cur: next(),
            q: next(),
            k: next(),
            v: next(),
            att: next(),
            scores: next(),
            part: next(),
            gate: next(),
            up: next(),
            // Same order as `sizes`: expert scratch, then logits.
            moe: if hp.n_expert > 0 {
                Some(MoeAct { router: next(), ids: next(), wts: next(), gate: next(), up: next(), down: next(), route: next(), bank: None })
            } else {
                None
            },
            logits: if last { Some(next()) } else { None },
            q8: if q8 { Some((next(), next())) } else { None },
            ssm: hp.ssm.map(|_| hybrid::SsmAct::new(&mut next)),
        };

        let io_in = dev.create_buffer(nb * n_resid * f, MemoryKind::Host)?;
        let out_len = if last { hp.n_vocab as u64 } else { nb * n_resid };
        let io_out = dev.create_buffer(out_len * f, MemoryKind::Readback)?;
        let dummy = dev.create_buffer(16, MemoryKind::Device)?;
        let hidden_out = if last { Some(dev.create_buffer(nb * hp.n_embd as u64 * f, MemoryKind::Readback)?) } else { None };
        let top = if last {
            let scratch = topk_scratch_bytes(hp.n_vocab as u32, TOP_K_MAX as u32);
            Some(TopBufs {
                a: dev.create_buffer(scratch, MemoryKind::Device)?,
                b: dev.create_buffer(scratch, MemoryKind::Device)?,
                pen: dev.create_buffer(n_ctx.max(1) as u64 * 8, MemoryKind::Host)?,
                out: dev.create_buffer(TOP_K_MAX as u64 * 8, MemoryKind::Readback)?,
            })
        } else {
            None
        };
        let ple = ple::build(&dev, gguf, hp, layers.clone(), first, n_batch).context("loading the per-layer embeddings")?;
        let ple_bytes = if ple.is_some() { ple::device_bytes(hp, layers.len(), n_batch) } else { 0 };

        let mut kernels = Kernels::new(&dev)?;
        {
            let _alone = quiet::measuring();
            gpu::trace::trace(|| "tuning matrix-vector kernels".into());
            kernels.tune(&dev, &matrix_types)?;
            gpu::trace::trace(|| "timing the 8-bit prompt path".into());
            kernels.tune_q8(&dev, &matrix_types)?;
        }
        gpu::trace::trace(|| format!("shard on device {} done", info.index));
        let mut gemv_layout: Vec<(GgmlType, u32)> = matrix_types.iter().map(|&t| (t, kernels.gemv_rows(t))).collect();
        gemv_layout.sort_by_key(|g| g.0.name());
        gemv_layout.dedup();
        if opts.profile && info.timestamps {
            rec.enable_profiling(4096)?;
        }
        // Streamed experts: room for long prompts' hidden states (the other
        // families' layers don't run in pieces).
        let rows = WIDE_BATCH.min(n_ctx);
        let pieces = stream.is_some() && rows > n_batch && !layer_list.is_empty() && ple.is_none() && mtp.is_none() && layer_list.iter().all(|l| l.cross.is_none() && l.kv_src.is_none());
        let wide = if pieces { Some(dev.create_buffer((rows * hp.n_embd) as u64 * f, MemoryKind::Device)?) } else { None };
        // The experts' slots get what VRAM is left, less what is still to come.
        let mut bank_bytes = 0;
        if let (Some(s), Some(m)) = (stream, act.moe.as_mut()) {
            let free: u64 = dev.heaps().iter().filter(|h| h.device_local).map(|h| h.available()).sum();
            let room = free.saturating_sub(s.headroom(&info, last)).min(opts.stream.vram.unwrap_or(u64::MAX));
            let bank = stream::Bank::new(&dev, &s.handle, layers.clone(), room, n_batch * hp.n_expert_used, hp.n_expert_used)?;
            bank_bytes = bank.bytes();
            m.bank = Some(bank);
        }
        Ok(Shard {
            rec,
            layers: layer_list,
            hybrid,
            qwen4,
            qwen35,
            inkling,
            ple,
            output_norm,
            output,
            act,
            io_in,
            io_out,
            hidden_out,
            top,
            mtp,
            spark: None,
            taps: Vec::new(),
            restore: None,
            dummy,
            rope_tables,
            rope_mscale: rope.tables[0].1,
            kernels,
            info: ShardInfo {
                device: info,
                layers,
                output: last,
                weight_bytes: weight_bytes + bank_bytes,
                cache_bytes: kv_sizes.iter().sum::<u64>() + state_bytes + qwen4_state + qwen35_state + inkling_state,
                scratch_bytes: scratch_bytes + ple_bytes,
                weights_in_host_memory: host_weights,
                cache_in_host_memory: host_cache,
                scratch_in_host_memory: host_scratch,
                gemv_layout,
            },
            q_chunk,
            split_len,
            ml_off,
            // Emulated 8-bit products ($VKLLM_INT8=1 without hardware support) run ~8x slower.
            submit_flops: if q8 && !dev.info().int8_dot.1 { SUBMIT_FLOPS / 8 } else { SUBMIT_FLOPS },
            cross: Vec::new(),
            bidir: false,
            wide,
            piece: 0,
            dev,
        })
    }
}

/// Blocks per staged upload piece: whole words of packed scales, fitting the
/// staging buffer in GPU layout (larger than the file's for widened formats).
fn staging_blocks(ty: GgmlType, n_blocks: usize) -> usize {
    let g = repack::scale_group(ty);
    let per_block = ty.block_bytes().max(repack::part_bytes(ty, 1).0 + repack::scale_size(ty));
    ((STAGING_BYTES / per_block).max(g) / g * g).min(n_blocks.max(1))
}

/// Copies one tensor chunk (file layout) into its GPU buffer in GPU layout:
/// directly when the buffer is host-visible, else through a staging buffer.
pub(crate) fn upload(dev: &Device, rec: &mut Recorder, staging: &mut Option<Buffer>, ty: GgmlType, src: &[u8], dst: &mut Buffer) -> Result<()> {
    let bb = ty.block_bytes();
    upload_with(dev, rec, staging, ty, src.len() / bb, &mut |b0, nb| Ok(Cow::Borrowed(&src[b0 * bb..(b0 + nb) * bb])), dst)
}

/// [`upload`] of `n_blocks` blocks that `read` delivers in pieces: given the
/// first block and how many, their bytes in the file's layout.
pub(crate) fn upload_with<'a>(
    dev: &Device,
    rec: &mut Recorder,
    staging: &mut Option<Buffer>,
    ty: GgmlType,
    n_blocks: usize,
    read: &mut dyn FnMut(usize, usize) -> Result<Cow<'a, [u8]>>,
    dst: &mut Buffer,
) -> Result<()> {
    let d_off = repack::scale_offset_words(ty, n_blocks) as u64 * 4;
    let body_per_block = repack::part_bytes(ty, 1).0 as u64;
    let per_piece = staging_blocks(ty, n_blocks);
    let direct = dst.is_mapped();
    if staging.is_none() && !direct {
        *staging = Some(dev.create_buffer(STAGING_BYTES as u64 + 4096, MemoryKind::Host)?);
    }
    let mut b0 = 0;
    while b0 < n_blocks {
        let nb = per_piece.min(n_blocks - b0);
        let (body_len, scale_len) = repack::part_bytes(ty, nb);
        let src = read(b0, nb)?;
        let bodies_at = b0 as u64 * body_per_block;
        let scales_at = d_off + b0 as u64 * repack::scale_size(ty) as u64;
        if direct {
            let mem = dst.mapped_mut().context("weight buffer is not mapped")?;
            if scale_len > 0 {
                let (bodies, scales) = mem.split_at_mut(d_off as usize);
                let at = (scales_at - d_off) as usize;
                repack::repack_parts(ty, &src, &mut scales[at..at + scale_len], &mut bodies[bodies_at as usize..][..body_len]);
            } else {
                repack::repack_parts(ty, &src, &mut [], &mut mem[bodies_at as usize..][..body_len]);
            }
            b0 += nb;
            continue;
        }
        let stage = staging.as_mut().unwrap();
        {
            let mem = stage.mapped_mut().context("staging buffer is not mapped")?;
            let (bodies, rest) = mem.split_at_mut(body_len);
            repack::repack_parts(ty, &src, &mut rest[..scale_len], bodies);
        }
        stage.flush(0, (body_len + scale_len) as u64)?;
        gpu::trace::trace(|| format!("  copy blocks {b0}..{} ({:.1} MiB) at offset {bodies_at}", b0 + nb, (body_len + scale_len) as f64 / 1048576.0));
        rec.begin()?;
        rec.copy(stage.slice(0, body_len as u64), dst.slice(bodies_at, body_len as u64))?;
        if scale_len > 0 {
            let len = (scale_len as u64).min(dst.size() - scales_at);
            rec.copy(stage.slice(body_len as u64, len), dst.slice(scales_at, len))?;
        }
        rec.submit_and_wait()?;
        b0 += nb;
    }
    if direct { dst.flush(0, dst.size()) } else { Ok(()) }
}

pub(crate) fn rows_threads(n: u64) -> [u32; 3] {
    if n <= 65535 { [n as u32, 1, 1] } else { [65535, n.div_ceil(65535) as u32, 1] }
}

impl Shard {
    fn sg(&self) -> u32 {
        self.dev.info().subgroup_size
    }

    /// Records `y (+)= W · x` over all of the tensor's row chunks.
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        rec: &mut Recorder,
        kernels: &Kernels,
        dummy: &Buffer,
        q8: Option<&(Buffer, Buffer)>,
        sg: u32,
        w: &Tensor,
        x: &Buffer,
        y: &Buffer,
        n: usize,
        y_stride: usize,
        bias: Option<&Tensor>,
        accumulate: bool,
    ) -> Result<()> {
        Self::matmul_at(rec, kernels, dummy, q8, sg, w, x, y, n, y_stride, 0, bias, accumulate)
    }

    /// [`Shard::matmul`] into the columns from `y_col` on of each output row
    /// (`y_stride` floats): Qwen 4 lays two projections of one input side by
    /// side, as its merged tensors would.
    #[allow(clippy::too_many_arguments)]
    fn matmul_at(
        rec: &mut Recorder,
        kernels: &Kernels,
        dummy: &Buffer,
        q8: Option<&(Buffer, Buffer)>,
        sg: u32,
        w: &Tensor,
        x: &Buffer,
        y: &Buffer,
        n: usize,
        y_stride: usize,
        y_col: usize,
        bias: Option<&Tensor>,
        accumulate: bool,
    ) -> Result<()> {
        let y_col = y_col as u32;
        let flags = if bias.is_some() { MAT_BIAS } else { 0 } | if accumulate { MAT_ACCUMULATE } else { 0 };
        let b = bias.map_or(dummy.whole(), |b| b.whole());
        // Prompts: 8-bit products where the format has them.
        if let (Some((xq, xs)), Some(kern)) = (q8, kernels.q8_for(w.ty, n as u32, w.k)) {
            let (nk, f) = ((n * w.k as usize) as u64, 4u64);
            let (xq, xs) = (xq.slice(0, nk), xs.slice(0, nk / 32 * 8));
            kernels.quantize_q8(rec, x.slice(0, nk * f), xq, xs, n as u32, w.k)?;
            for c in &w.chunks {
                let p = MatParams { m: c.rows, k: w.k, n: n as u32, d_off: c.d_off, y_off: y_col + c.row0, y_stride: y_stride as u32, flags, b_off: c.row0 };
                kernels.matmul_q8(rec, kern, c.buf.whole(), p, xq, xs, y.whole(), b)?;
            }
            return Ok(());
        }
        for c in &w.chunks {
            let p = MatParams {
                m: c.rows,
                k: w.k,
                n: n as u32,
                d_off: c.d_off,
                y_off: y_col + c.row0,
                y_stride: y_stride as u32,
                flags,
                b_off: c.row0,
            };
            kernels.matmul(rec, w.ty, c.buf.whole(), p, x.whole(), y.whole(), b, sg)?;
        }
        Ok(())
    }

    /// Records `f`, the products ([`Self::experts`]) of a batch of `n` tokens
    /// with the expert tensors `ws` and what lies between them, after the
    /// router wrote the experts to `m.ids`.
    ///
    /// First lists the batch's (token, slot) pairs by expert when any of the
    /// tensors takes the 8-bit expert products on this batch. For experts
    /// streamed from disk it also waits for the router and brings in the
    /// experts it chose (see [`stream::Bank::run`]); `f` is then recorded
    /// again for each part of them, if they don't all fit at once, so it must
    /// only write per pair and leave combining the pairs to its caller.
    #[allow(clippy::too_many_arguments)]
    fn with_experts(
        rec: &mut Recorder,
        k: &Kernels,
        q8: Option<&(Buffer, Buffer)>,
        m: &MoeAct,
        ws: &[&Tensor],
        (n, kx, n_expert): (usize, usize, usize),
        mut f: impl FnMut(&mut Recorder) -> Result<()>,
    ) -> Result<()> {
        let lists = q8.is_some() && ws.iter().any(|w| k.q8_id_for(w.ty, n as u32, w.k, n_expert).is_some());
        if let Some(s) = ws[0].stream {
            let bank = m.bank.as_ref().context("streamed experts without a bank")?;
            return bank.run(rec, &m.ids, s.layer as usize, n * kx, lists, &mut f);
        }
        if lists {
            k.moe_sort(rec, m.ids.whole(), m.route.whole(), (n * kx) as u32, n_expert as u32)?;
        }
        f(rec)
    }

    /// Records the expert products `y[p] = W[expert(p)] · x[p / x_div] (+ bias)`
    /// for the `n * kx` (token, slot) pairs of a batch of `n` tokens, over all
    /// of `w`'s chunks. Prompts take the 8-bit products of each expert's pairs
    /// at once where the format has them (inside [`Self::with_experts`]);
    /// otherwise each pair is a matrix-vector product. With `quantized`, the
    /// 8-bit copy of `x` from the previous call is reused. Returns whether
    /// that copy now holds `x`.
    #[allow(clippy::too_many_arguments)]
    fn experts(
        rec: &mut Recorder,
        k: &Kernels,
        dummy: &Buffer,
        q8: Option<&(Buffer, Buffer)>,
        sg: u32,
        m: &MoeAct,
        w: &Tensor,
        bias: Option<&Tensor>,
        x: &Buffer,
        y: &Buffer,
        (n, kx, n_expert): (usize, usize, usize),
        x_div: u32,
        quantized: bool,
    ) -> Result<bool> {
        let rpe = w.rows_per_expert.max(1);
        let pairs = (n * kx) as u32;
        // Streamed experts are found by slot, in the bank's chunks.
        let view = m.view(w)?;
        let chunks = view.as_ref().map_or(&w.chunks[..], |v| v.chunks);
        let b = match bias {
            Some(t) => m.view(t)?.map_or_else(|| t.whole(), |v| v.chunks[0].buf.whole()),
            None => dummy.whole(),
        };
        let mut again = false;
        if let (Some((xq, xs)), Some(kern)) = (q8, k.q8_id_for(w.ty, n as u32, w.k, n_expert)) {
            let nk = (pairs / x_div) as u64 * w.k as u64;
            let (xq, xs) = (xq.slice(0, nk), xs.slice(0, nk / 32 * 8));
            if !quantized {
                k.quantize_q8(rec, x.slice(0, nk * 4), xq, xs, pairs / x_div, w.k)?;
            }
            let (route, n_ids) = view.as_ref().map_or((m.route.whole(), n_expert as u32), |v| (v.route, v.n_slots));
            for c in chunks {
                if view.as_ref().is_some_and(|v| v.pairs(c.row0 / rpe, (c.row0 + c.rows) / rpe).1 == 0) {
                    continue;
                }
                let p = MatIdQ8Params {
                    m: rpe,
                    k: w.k,
                    n: n as u32,
                    d_off: c.d_off,
                    x_div,
                    e0: c.row0 / rpe,
                    flags: bias.is_some() as u32,
                    list_off: n_ids + 1,
                };
                k.matmul_id_q8(rec, kern, c.buf.whole(), p, xq, xs, y.whole(), b, route, c.rows / rpe, again)?;
                again = true;
            }
            return Ok(true);
        }
        // Chunks hold disjoint experts, so they need no barrier between them.
        for c in chunks {
            let mut p = MatIdParams {
                m: rpe,
                k: w.k,
                pairs,
                d_off: c.d_off,
                x_div,
                e0: c.row0 / rpe,
                e1: (c.row0 + c.rows) / rpe,
                flags: bias.is_some() as u32,
            };
            let mut ids = m.ids.whole();
            if let Some(v) = &view {
                // Only this chunk's pairs, from the bank's list.
                (p.e1, p.pairs) = v.pairs(p.e0, p.e1);
                p.flags |= 2;
                ids = v.ids;
                if p.pairs == 0 {
                    continue;
                }
            }
            k.matmul_id(rec, w.ty, c.buf.whole(), p, x.whole(), y.whole(), b, ids, sg, again)?;
            again = true;
        }
        Ok(false)
    }

    fn rms(rec: &mut Recorder, k: &Kernels, x: &Buffer, x_off: usize, w: &Tensor, y: &Buffer, rows: usize, n: usize, eps: f32) -> Result<()> {
        let p = RmsParams { n: n as u32, rows: rows as u32, x_off: x_off as u32, eps, add: 0 };
        rec.dispatch(&k.rms_norm, &[x.whole(), w.whole(), y.whole()], p.bytes(), rows_threads(rows as u64))
    }

    /// `y += rms_norm(x) * w` over `rows` rows of `n`.
    #[allow(clippy::too_many_arguments)]
    fn rms_add(rec: &mut Recorder, k: &Kernels, x: &Buffer, w: &Tensor, y: &Buffer, rows: usize, n: usize, eps: f32) -> Result<()> {
        let p = RmsParams { n: n as u32, rows: rows as u32, x_off: 0, eps, add: 1 };
        rec.dispatch(&k.rms_norm, &[x.whole(), w.whole(), y.whole()], p.bytes(), rows_threads(rows as u64))
    }

    /// Records the forward pass of this device's layers for `n` tokens at
    /// `pos0..`; Mamba2 blocks and Gated DeltaNet layers save their states
    /// after each of the first `snap` tokens (speculative decoding). On the last device, a loaded
    /// multi-token prediction head catches up on the batch (see `mtp`).
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        hp: &HParams,
        n: usize,
        pos0: usize,
        n_ctx: usize,
        first: bool,
        last: bool,
        hidden: bool,
        top: Option<TopReq>,
        snap: usize,
    ) -> Result<()> {
        let sg = self.sg();
        let q_chunk = self.q_chunk;
        let split_len = self.split_len;
        let ml_off = self.ml_off;
        let submit_flops = self.submit_flops;
        let rope_mscale = self.rope_mscale;
        let cross_seen = self.cross.clone();
        let bidir = self.bidir;
        let piece = self.piece;
        let Shard {
            rec, layers, hybrid, qwen4, qwen35, inkling, ple, output_norm, output, act, io_in, io_out, hidden_out, top: top_bufs, mtp, spark, taps, wide, restore, dummy, rope_tables, kernels: k, ..
        } = self;
        let q8 = act.q8.as_ref();
        let e = hp.n_embd;
        let f = 4u64;
        rec.begin()?;
        // Speculative decoding left work for this batch: the Mamba2 states
        // after the last accepted draft, and the head's carried-over state.
        if let Some(t) = restore.take() {
            hybrid::restore_states(rec, hybrid, t)?;
            if let Some(q) = qwen35.as_ref() {
                qwen35::restore_states(rec, q, t)?;
            }
        }
        if let Some(m) = mtp.as_mut() {
            m.record_seed(rec, e)?;
        }
        // The hidden state crossing devices (Qwen 4: all residual streams).
        let r = hp.n_resid();
        let wide = wide.as_ref().filter(|_| piece > 0);
        if wide.is_none() {
            rec.copy(io_in.slice(0, (n * r) as u64 * f), act.x.slice(0, (n * r) as u64 * f))?;
        }
        // Gemma 4 E2B/E4B: this device's layers' per-layer inputs, from the
        // input rows on the first device.
        if let Some(p) = ple.as_ref() {
            ensure!(first == p.x0_is_none(), "per-layer inputs set up for another device order");
            p.record_inputs(rec, k, dummy, q8, sg, &act.x, &act.cur, n, hp)?;
        }

        // Matmul FLOPs of one layer for this batch (active experts only), plus attention.
        let params = |t: &Tensor| t.params();
        let mat_params: u64 = layers.iter().map(|l| {
            let attn: u64 = [Some(&l.wq), l.wk.as_ref(), l.wv.as_ref(), Some(&l.wo)].iter().flatten().map(|t| params(t)).sum();
            let ffn = match &l.ffn {
                Ffn::Dense { gate, up, down } => params(gate) + params(up) + params(down),
                Ffn::Moe { gate, up, down, .. } => {
                    (params(gate) + params(up) + params(down)) / hp.n_expert as u64 * hp.n_expert_used as u64
                }
                Ffn::Gemma4Moe { gate, up, down, router, gate_up_exps, down_exps, .. } => {
                    params(gate) + params(up) + params(down) + params(router)
                        + (params(gate_up_exps) + params(down_exps)) / hp.n_expert as u64 * hp.n_expert_used as u64
                }
                Ffn::Plain { up, down } => params(up) + params(down),
                Ffn::Ergo(m) => m.params(hp),
            };
            attn + ffn
        }).max().unwrap_or(0);
        let layer_flops = {
            let m = if wide.is_some() { piece } else { n };
            2 * m as u64 * mat_params + 4 * (m * (pos0 + n) * hp.n_head * hp.head_dim) as u64
        };
        let mut pending_flops = 0u64;

        // Nemotron-H's blocks (`layers` is empty for it).
        if !hybrid.is_empty() {
            let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
            Self::record_hybrid(rec, &ctx, hp, hybrid, n, pos0, n_ctx, snap)?;
        }
        if let Some(q4) = qwen4.as_ref() {
            let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
            Self::record_qwen4(rec, &ctx, hp, q4, rope_tables, n, pos0, n_ctx)?;
        }
        if let Some(q35) = qwen35.as_ref() {
            let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
            Self::record_qwen35(rec, &ctx, hp, q35, rope_tables, n, pos0, n_ctx, snap)?;
        }
        if let Some(ink) = inkling.as_ref() {
            let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
            Self::record_inkling(rec, &ctx, hp, ink, n, pos0, n_ctx, spark.as_ref().map(|s| s.taps()))?;
            // The draft model takes every row's features (see `spark`).
            if let Some(sp) = spark.as_ref() {
                Self::record_inkling_head(rec, &ctx, hp, ink, n, 0, n)?;
                sp.record_inject(rec, k, dummy, sg, &act.cur, n, pos0)?;
            }
        }

        // Gemma 4 E2B/E4B: layers that reuse an earlier layer's cache write
        // nothing to the cache, so when only the last row's logits are wanted
        // they run on that row alone (as llama.cpp prunes them).
        let (mut rows, mut row0) = (n, 0);
        let (n_all, pos_all) = (n, pos0);
        // A batch in pieces: each layer runs all of them before the next one
        // does (`Model::forward_wide`).
        let pieces: Vec<(usize, usize)> = if wide.is_some() { (0..n).step_by(piece).map(|a| (a, piece.min(n - a))).collect() } else { vec![(0, n)] };
        // Swaps the piece in `act.x` for another.
        let swap = |rec: &mut Recorder, from: Option<(usize, usize)>, to: Option<(usize, usize)>| -> Result<()> {
            let Some(w) = wide else { return Ok(()) };
            let bytes = |(at, m): (usize, usize)| ((at * e) as u64 * f, (m * e) as u64 * f);
            if let Some((at, len)) = from.map(bytes) {
                rec.copy(act.x.slice(0, len), w.slice(at, len))?;
            }
            if let Some((at, len)) = to.map(bytes) {
                rec.copy(w.slice(at, len), act.x.slice(0, len))?;
            }
            Ok(())
        };
        let mut held = None;
        for ((li, layer), &(at, part)) in layers.iter().enumerate().flat_map(|l| pieces.iter().map(move |p| (l, p))) {
            if wide.is_some() {
                swap(rec, held.replace((at, part)), Some((at, part)))?;
                (rows, row0) = (part, at);
            }
            if let Some(b) = act.moe.as_ref().and_then(|m| m.bank.as_ref()) {
                b.set_after(n_all - at - part);
            }
            if (li > 0 || at > 0) && pending_flops + layer_flops > submit_flops {
                rec.split()?;
                pending_flops = 0;
            }
            pending_flops += layer_flops;
            for t in taps.iter().filter(|t| t.layer == li) {
                let bytes = (n * e) as u64 * f;
                rec.copy(act.x.slice(0, bytes), t.buf.slice(0, bytes))?;
            }
            if layer.kv_src.is_some() && last && !hidden && rows > 1 {
                row0 = n_all - 1;
                rows = 1;
                rec.copy(act.x.slice((row0 * e) as u64 * f, e as u64 * f), act.x.slice(0, e as u64 * f))?;
            }
            let (n, pos0) = (rows, pos_all + row0);
            if let Some(gates) = layer.cross {
                // Tokens from the first image token on see images; the rest pass.
                if cross_seen.first().is_some_and(|s| s.from < pos0 + n) {
                    let ctx = cross::Ctx { k, act, dummy, rope_tables, sg, split_len, ml_off };
                    Self::record_cross(rec, &ctx, hp, layer, gates, n, pos0, &cross_seen, n_ctx)?;
                }
                continue;
            }
            // This layer's head shape (Gemma 4's global layers differ).
            let hd = layer.attn.head_dim;
            let n_kv = layer.attn.n_head_kv;
            let qd = hp.n_head * hd;
            let kd = n_kv * hd;
            let n_rep = (hp.n_head / n_kv) as u32;
            let rep = attn_rep(hd);
            let rep_groups = n_rep.div_ceil(rep);
            let scale = hp.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
            Self::rms(rec, k, &act.x, 0, &layer.attn_norm, &act.cur, n, e, hp.rms_eps)?;
            Self::matmul(rec, k, dummy, q8, sg, &layer.wq, &act.cur, &act.q, n, qd, layer.bq.as_ref(), false)?;
            // A layer that reuses another's cache computes queries only.
            let (k_cache, v_cache) = match layer.kv_src {
                Some(s) => (&layers[s].k_cache, &layers[s].v_cache),
                None => (&layer.k_cache, &layer.v_cache),
            };
            let n_new = if layer.kv_src.is_some() { 0 } else { n_kv };
            if let Some(wk) = &layer.wk {
                Self::matmul(rec, k, dummy, q8, sg, wk, &act.cur, &act.k, n, kd, layer.bk.as_ref(), false)?;
            }
            // Without a value projection the values are the raw keys.
            let v_src = match &layer.wv {
                Some(wv) => {
                    Self::matmul(rec, k, dummy, q8, sg, wv, &act.cur, &act.v, n, kd, layer.bv.as_ref(), false)?;
                    &act.v
                }
                None => &act.k,
            };
            // Q/K norms (Qwen3, Gemma), RoPE, the value norm (Gemma 4) and the K/V cache write in one dispatch.
            let qp = QkRopeParams {
                n_tok: n as u32,
                n_head: hp.n_head as u32,
                n_kv: n_new as u32,
                head_dim: hd as u32,
                n_rot: layer.attn.n_rot as u32,
                pos0: pos0 as u32,
                mode: hp.rope_mode,
                mscale: rope_mscale,
                ctx: layer.cache_len,
                norm: layer.q_norm.is_some() as u32,
                eps: hp.rms_eps,
                vnorm: hp.v_norm as u32,
            };
            let (qn, kn) = match (&layer.q_norm, &layer.k_norm) {
                (Some(q), Some(k)) => (q.whole(), k.whole()),
                // Queries only: the key norm isn't read.
                (Some(q), None) if n_new == 0 => (q.whole(), q.whole()),
                _ => (dummy.whole(), dummy.whole()),
            };
            rec.dispatch(
                &k.qk_rope_store,
                &[
                    act.q.whole(),
                    act.k.whole(),
                    v_src.whole(),
                    k_cache.whole(),
                    v_cache.whole(),
                    rope_tables[layer.rope].whole(),
                    qn,
                    kn,
                ],
                qp.bytes(),
                rows_threads((n * (hp.n_head + n_new)) as u64),
            )?;

            // Prompts: attention straight from the cache, without a scores buffer.
            let flash = if n > 1 { k.flash_prefill_for(hd) } else { None };
            if let Some(kern) = flash {
                let p = FlashPrefillParams {
                    n_tok: n as u32,
                    n_head: hp.n_head as u32,
                    n_kv: n_kv as u32,
                    pos0: pos0 as u32,
                    ctx: layer.cache_len,
                    window: layer.window,
                    has_sink: layer.sinks.is_some() as u32,
                    scale,
                    ring: (layer.cache_len as usize != n_ctx) as u32,
                    kv_len: if bidir { (pos0 + n) as u32 } else { 0 },
                };
                let sinks = layer.sinks.as_ref().map_or(dummy.whole(), |t| t.whole());
                rec.dispatch(
                    kern,
                    &[act.q.slice(0, (n * qd) as u64 * f), k_cache.whole(), v_cache.whole(), act.att.slice(0, (n * qd) as u64 * f), sinks],
                    p.bytes(),
                    [(n as u32).div_ceil(64), hp.n_head as u32, 1],
                )?;
            }
            // One new token: attention in one pass (plus a merge of splits).
            let decode = match (&k.flash_decode, &k.flash_decode_rep4) {
                (Some((kern, merge)), _) if n == 1 && hd % 8 == 0 && rep == ATTN_REP => Some((kern, merge)),
                (Some((_, merge)), Some(kern)) if n == 1 && hd % 8 == 0 && hd <= crate::arch::MAX_HEAD_DIM => Some((kern, merge)),
                _ => None,
            };
            if let Some((kern, merge)) = decode {
                let p_end = pos0 + 1;
                let p_start = if layer.window > 0 { p_end.saturating_sub(layer.window as usize) } else { 0 };
                let vis = p_end - p_start;
                // Enough splits for ~64 workgroups, of at least 64 positions.
                let wgs = n_kv * rep_groups as usize;
                let max_splits = n_ctx.div_ceil(split_len);
                let len = vis.div_ceil(64usize.div_ceil(wgs)).max(64).div_ceil(64) * 64;
                let len = len.max(vis.div_ceil(max_splits));
                let splits = vis.div_ceil(len);
                let has_sink = layer.sinks.is_some() as u32;
                let p = FlashDecodeParams {
                    n_head: hp.n_head as u32,
                    n_kv: n_kv as u32,
                    head_dim: hd as u32,
                    ctx: layer.cache_len,
                    rep_groups,
                    p_start: p_start as u32,
                    p_end: p_end as u32,
                    split_len: len as u32,
                    splits: splits as u32,
                    has_sink,
                    scale,
                };
                let sinks = layer.sinks.as_ref().map_or(dummy.whole(), |t| t.whole());
                let att = act.att.slice(0, qd as u64 * f);
                let part = act.part.slice(0, (splits * qd) as u64 * f);
                let ml = act.part.slice(ml_off, (splits * hp.n_head * 2) as u64 * f);
                let out = if splits == 1 { att } else { part };
                rec.dispatch(
                    kern,
                    &[act.q.slice(0, qd as u64 * f), k_cache.whole(), v_cache.whole(), out, ml, sinks],
                    p.bytes(),
                    [splits as u32, n_kv as u32 * rep_groups, 1],
                )?;
                if splits > 1 {
                    let mp = FlashDecodeMergeParams { n_head: hp.n_head as u32, head_dim: hd as u32, splits: splits as u32, has_sink };
                    rec.dispatch(merge, &[part, ml, sinks, att], mp.bytes(), [hp.n_head as u32, 1, 1])?;
                }
            }
            // Otherwise in query chunks that fit the scores buffer.
            let mut t0 = if flash.is_some() || decode.is_some() { n } else { 0 };
            while t0 < n {
                let nt = q_chunk.min(n - t0);
                let p0 = pos0 + t0;
                let kv_len = if bidir { pos0 + n } else { p0 + nt };
                let q = act.q.slice((t0 * qd) as u64 * f, (nt * qd) as u64 * f);
                let att = act.att.slice((t0 * qd) as u64 * f, (nt * qd) as u64 * f);
                let mut ap = AttnParams {
                    n_tok: nt as u32,
                    n_head: hp.n_head as u32,
                    n_kv: n_kv as u32,
                    head_dim: hd as u32,
                    pos0: p0 as u32,
                    kv_len: kv_len as u32,
                    ctx: layer.cache_len,
                    rep_groups,
                    extra: scale.to_bits(),
                    window: layer.window,
                    bidir: bidir as u32,
                };
                let (scores_k, values_k) =
                    if rep == ATTN_REP { (&k.attn_scores, &k.attn_values) } else { (&k.attn_scores_rep4, &k.attn_values_rep4) };
                rec.dispatch(
                    scores_k,
                    &[q, k_cache.whole(), act.scores.whole()],
                    ap.bytes(),
                    [kv_len.div_ceil(64) as u32, n_kv as u32 * rep_groups, nt as u32],
                )?;
                let sp = SoftmaxParams {
                    n_head: hp.n_head as u32,
                    pos0: p0 as u32,
                    kv_len: kv_len as u32,
                    window: layer.window,
                    has_sink: layer.sinks.is_some() as u32,
                    bidir: bidir as u32,
                };
                let sinks = layer.sinks.as_ref().map_or(dummy.whole(), |t| t.whole());
                rec.dispatch(&k.softmax, &[act.scores.whole(), sinks], sp.bytes(), [hp.n_head as u32, nt as u32, 1])?;
                let splits = if nt == 1 { kv_len.div_ceil(split_len) } else { 1 };
                let groups = [splits as u32, n_kv as u32 * rep_groups, nt as u32];
                if splits > 1 {
                    ap.extra = split_len as u32;
                    rec.dispatch(values_k, &[act.scores.whole(), v_cache.whole(), act.part.whole()], ap.bytes(), groups)?;
                    let mp = MergeParams { n: qd as u32, splits: splits as u32 };
                    rec.dispatch(&k.attn_merge, &[act.part.whole(), att], mp.bytes(), groups_1d(qd as u64, 256))?;
                } else {
                    ap.extra = kv_len as u32;
                    rec.dispatch(values_k, &[act.scores.whole(), v_cache.whole(), att], ap.bytes(), groups)?;
                }
                t0 += nt;
            }

            match (&layer.post_attn_norm, &layer.resid) {
                (Some(pn), Some((attn_resid, ffn_resid))) => {
                    let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
                    Self::matmul(rec, k, dummy, q8, sg, &layer.wo, &act.att, &act.cur, n, e, None, false)?;
                    Self::rms_resid(rec, k, &act.cur, pn, attn_resid, &act.x, n, e, hp.rms_eps)?;
                    if layer_flops > submit_flops {
                        rec.split()?;
                    }
                    Self::rms(rec, k, &act.x, 0, &layer.ffn_norm, &act.cur, n, e, hp.rms_eps)?;
                    let out = match &layer.ffn {
                        Ffn::Plain { up, down } => {
                            Self::plain_ffn(rec, &ctx, up, down, n, e)?;
                            &act.cur
                        }
                        Ffn::Ergo(m) => {
                            Self::record_ergo_moe(rec, &ctx, hp, m, n)?;
                            &act.q
                        }
                        _ => unreachable!("Ergo's layers have its feed-forward networks"),
                    };
                    let pn = layer.post_ffn_norm.as_ref().context("Ergo layer without post_ffw_norm")?;
                    Self::rms_resid(rec, k, out, pn, ffn_resid, &act.x, n, e, hp.rms_eps)?;
                    continue;
                }
                // Gemma: x += norm(attention output).
                (Some(pn), None) => {
                    Self::matmul(rec, k, dummy, q8, sg, &layer.wo, &act.att, &act.cur, n, e, layer.bo.as_ref(), false)?;
                    Self::rms_add(rec, k, &act.cur, pn, &act.x, n, e, hp.rms_eps)?;
                }
                (None, _) => Self::matmul(rec, k, dummy, q8, sg, &layer.wo, &act.att, &act.x, n, e, layer.bo.as_ref(), true)?,
            }
            if layer_flops > submit_flops {
                // Very large layers: also split between attention and FFN.
                rec.split()?;
            }
            if let Ffn::Gemma4Moe { gate, up, down, post_norm_1, router, router_norm, pre_norm_2, gate_up_exps, down_exps, down_scale, post_norm_2 } = &layer.ffn {
                let m = act.moe.as_ref().unwrap();
                let ne = (n * e) as u64 * f;
                let kx = hp.n_expert_used;
                let pairs = (n * kx) as u32;
                // Dense MLP: att = norm₁(down(gelu(gate·h) * up·h)), h = norm(x).
                Self::rms(rec, k, &act.x, 0, &layer.ffn_norm, &act.cur, n, e, hp.rms_eps)?;
                Self::matmul(rec, k, dummy, q8, sg, gate, &act.cur, &act.gate, n, hp.n_ff, None, false)?;
                Self::matmul(rec, k, dummy, q8, sg, up, &act.cur, &act.up, n, hp.n_ff, None, false)?;
                let gp = GluParams { n: (n * hp.n_ff) as u32, mode: 1, alpha: 0.0, limit: 0.0 };
                rec.dispatch(&k.glu, &[act.gate.whole(), act.up.whole()], gp.bytes(), groups_1d((n * hp.n_ff) as u64, 256))?;
                Self::matmul(rec, k, dummy, q8, sg, down, &act.gate, &act.q, n, e, None, false)?;
                Self::rms(rec, k, &act.q, 0, post_norm_1, &act.att, n, e, hp.rms_eps)?;
                // Router: logits = W · (rms(x) * scale) / √n_embd, softmax, top k, renormalised.
                Self::rms(rec, k, &act.x, 0, router_norm, &act.cur, n, e, hp.rms_eps)?;
                Self::matmul(rec, k, dummy, q8, sg, router, &act.cur, &m.router, n, hp.n_expert, None, false)?;
                let sp = ScaleParams { n: (n * hp.n_expert) as u32, s: 1.0 / (e as f32).sqrt(), cap: 0.0 };
                rec.dispatch(&k.scale, &[m.router.slice(0, (n * hp.n_expert) as u64 * f)], sp.bytes(), groups_1d((n * hp.n_expert) as u64, 256))?;
                let rp = RouteParams { n_tok: n as u32, n_expert: hp.n_expert as u32, k: kx as u32, mode: 0, norm: 1 };
                rec.dispatch(&k.moe_route, &[m.router.whole(), m.ids.whole(), m.wts.whole()], rp.bytes(), [(n as u32).div_ceil(64), 1, 1])?;
                let wp = AddParams { n: pairs };
                rec.dispatch(&k.moe_wscale, &[m.wts.whole(), m.ids.whole(), down_scale.whole()], wp.bytes(), [pairs.div_ceil(64), 1, 1])?;
                // Experts on norm₂ₚᵣₑ(x): fused gate/up rows, GELU GLU, down.
                Self::rms(rec, k, &act.x, 0, pre_norm_2, &act.cur, n, e, hp.rms_eps)?;
                let sz = (n, kx, hp.n_expert);
                Self::with_experts(rec, k, q8, m, &[gate_up_exps, down_exps], sz, |rec| {
                    Self::experts(rec, k, dummy, q8, sg, m, gate_up_exps, None, &act.cur, &m.up, sz, kx as u32, false)?;
                    let gn = pairs as u64 * hp.n_ff_exp as u64;
                    let fp = GluFusedParams { n: gn as u32, half: hp.n_ff_exp as u32 };
                    rec.dispatch(&k.glu_fused, &[m.gate.whole(), m.up.whole()], fp.bytes(), groups_1d(gn, 256))?;
                    Self::experts(rec, k, dummy, q8, sg, m, down_exps, None, &m.gate, &m.down, sz, 1, false)?;
                    Ok(())
                })?;
                // q = Σ weights · expert outputs; att += norm₂(q); x += norm(att).
                rec.fill(act.q.slice(0, ne), 0)?;
                let cp = CombineParams { n_tok: n as u32, n: e as u32, k: kx as u32 };
                rec.dispatch(&k.moe_combine, &[act.q.whole(), m.down.whole(), m.wts.whole()], cp.bytes(), groups_1d((n * e) as u64, 256))?;
                Self::rms_add(rec, k, &act.q, post_norm_2, &act.att, n, e, hp.rms_eps)?;
                let pn = layer.post_ffn_norm.as_ref().context("Gemma 4 layer without post_ffw_norm")?;
                Self::rms_add(rec, k, &act.att, pn, &act.x, n, e, hp.rms_eps)?;
                if let (Some(p), Some(lp)) = (ple.as_ref(), layer.ple.as_ref()) {
                    p.record_layer(rec, k, dummy, q8, sg, lp, act, li, n, row0, hp)?;
                }
                if layer.out_scale != 1.0 {
                    let sp = ScaleParams { n: (n * e) as u32, s: layer.out_scale, cap: 0.0 };
                    rec.dispatch(&k.scale, &[act.x.slice(0, ne)], sp.bytes(), groups_1d((n * e) as u64, 256))?;
                }
                continue;
            }
            Self::rms(rec, k, &act.x, 0, &layer.ffn_norm, &act.cur, n, e, hp.rms_eps)?;
            let (mode, alpha, limit) = match hp.activation {
                crate::arch::Activation::SwiGlu => (0, 0.0, 0.0),
                crate::arch::Activation::GeGlu => (1, 0.0, 0.0),
                crate::arch::Activation::SwiGluOai { alpha, limit } => (2, alpha, limit),
                crate::arch::Activation::ReluSqr => (3, 0.0, 0.0),
            };
            match &layer.ffn {
                Ffn::Dense { gate, up, down } => {
                    Self::matmul(rec, k, dummy, q8, sg, gate, &act.cur, &act.gate, n, hp.n_ff, None, false)?;
                    Self::matmul(rec, k, dummy, q8, sg, up, &act.cur, &act.up, n, hp.n_ff, None, false)?;
                    let gp = GluParams { n: (n * hp.n_ff) as u32, mode, alpha, limit };
                    rec.dispatch(&k.glu, &[act.gate.whole(), act.up.whole()], gp.bytes(), groups_1d((n * hp.n_ff) as u64, 256))?;
                    match &layer.post_ffn_norm {
                        // Gemma: x += norm(FFN output).
                        Some(pn) => {
                            Self::matmul(rec, k, dummy, q8, sg, down, &act.gate, &act.cur, n, e, None, false)?;
                            Self::rms_add(rec, k, &act.cur, pn, &act.x, n, e, hp.rms_eps)?;
                        }
                        None => Self::matmul(rec, k, dummy, q8, sg, down, &act.gate, &act.x, n, e, None, true)?,
                    }
                }
                Ffn::Moe { router, router_b, gate, up, down, gate_b, up_b, down_b } => {
                    let m = act.moe.as_ref().unwrap();
                    let kx = hp.n_expert_used;
                    let pairs = (n * kx) as u32;
                    // Router logits → each token's experts and weights.
                    Self::matmul(rec, k, dummy, q8, sg, router, &act.cur, &m.router, n, hp.n_expert, router_b.as_ref(), false)?;
                    let (rmode, norm) = match hp.gating {
                        crate::arch::Gating::SoftmaxTopK { norm } => (0, norm as u32),
                        crate::arch::Gating::TopKSoftmax => (1, 0),
                        crate::arch::Gating::Sigmoid { .. } => bail!("sigmoid expert gating is only implemented for Nemotron-H's blocks"),
                    };
                    let rp = RouteParams { n_tok: n as u32, n_expert: hp.n_expert as u32, k: kx as u32, mode: rmode, norm };
                    rec.dispatch(&k.moe_route, &[m.router.whole(), m.ids.whole(), m.wts.whole()], rp.bytes(), [(n as u32).div_ceil(64), 1, 1])?;
                    // Expert products.
                    let sz = (n, kx, hp.n_expert);
                    Self::with_experts(rec, k, q8, m, &[gate, up, down], sz, |rec| {
                        let quantized = Self::experts(rec, k, dummy, q8, sg, m, gate, gate_b.as_ref(), &act.cur, &m.gate, sz, kx as u32, false)?;
                        Self::experts(rec, k, dummy, q8, sg, m, up, up_b.as_ref(), &act.cur, &m.up, sz, kx as u32, quantized && up.k == gate.k)?;
                        let gn = pairs as u64 * hp.n_ff_exp as u64;
                        let gp = GluParams { n: gn as u32, mode, alpha, limit };
                        rec.dispatch(&k.glu, &[m.gate.whole(), m.up.whole()], gp.bytes(), groups_1d(gn, 256))?;
                        Self::experts(rec, k, dummy, q8, sg, m, down, down_b.as_ref(), &m.gate, &m.down, sz, 1, false)?;
                        Ok(())
                    })?;
                    let cp = CombineParams { n_tok: n as u32, n: e as u32, k: kx as u32 };
                    rec.dispatch(&k.moe_combine, &[act.x.whole(), m.down.whole(), m.wts.whole()], cp.bytes(), groups_1d((n * e) as u64, 256))?;
                }
                Ffn::Gemma4Moe { .. } | Ffn::Plain { .. } | Ffn::Ergo(_) => unreachable!("handled above"),
            }
            if let (Some(p), Some(lp)) = (ple.as_ref(), layer.ple.as_ref()) {
                p.record_layer(rec, k, dummy, q8, sg, lp, act, li, n, row0, hp)?;
            }
            if layer.out_scale != 1.0 {
                let sp = ScaleParams { n: (n * e) as u32, s: layer.out_scale, cap: 0.0 };
                rec.dispatch(&k.scale, &[act.x.slice(0, (n * e) as u64 * f)], sp.bytes(), groups_1d((n * e) as u64, 256))?;
            }
        }

        if !last {
            swap(rec, held, None)?;
        }

        // The head needs every row's final-normed state.
        if let Some(m) = mtp.as_ref() {
            Self::rms(rec, k, &act.x, 0, output_norm.as_ref().unwrap(), m.hidden_rows(), n, e, hp.rms_eps)?;
        }
        // Qwen 4's final mixer and Inkling 2's final depth mix and norm write
        // the normed rows to act.cur themselves.
        let head = |rec: &mut Recorder, act: &Act, row0: usize, rows: usize| -> Result<()> {
            if let Some(ink) = inkling.as_ref() {
                let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
                return Self::record_inkling_head(rec, &ctx, hp, ink, n_all, row0, rows);
            }
            match (qwen4.as_ref(), output_norm.as_ref()) {
                (Some(q4), _) => {
                    let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
                    Self::record_qwen4_head(rec, &ctx, hp, q4, row0, rows)
                }
                (None, Some(on)) => Self::rms(rec, k, &act.x, row0 * e, on, &act.cur, rows, e, hp.rms_eps),
                (None, None) => bail!("this device has no output norm"),
            }
        };
        if last && hidden {
            head(rec, act, 0, n)?;
            let out = hidden_out.as_ref().unwrap();
            rec.copy(act.cur.slice(0, (n * e) as u64 * f), out.slice(0, (n * e) as u64 * f))?;
        } else if last {
            let (out, logits) = (output.as_ref().unwrap(), act.logits.as_ref().unwrap());
            head(rec, act, rows - 1, 1)?;
            Self::matmul(rec, k, dummy, q8, sg, out, &act.cur, logits, 1, hp.n_vocab, None, false)?;
            if hp.logit_softcap > 0.0 {
                let sp = ScaleParams { n: hp.n_vocab as u32, s: 1.0, cap: hp.logit_softcap };
                rec.dispatch(&k.scale, &[logits.whole()], sp.bytes(), groups_1d(hp.n_vocab as u64, 256))?;
            }
            match (top, top_bufs.as_ref()) {
                (Some(t), Some(tb)) => {
                    if t.pen.n > 0 {
                        rec.dispatch(&k.penalize, &[logits.whole(), tb.pen.whole()], t.pen.bytes(), groups_1d(t.pen.n as u64, 64))?;
                    }
                    let in_a = k.top_k(rec, logits.whole(), hp.n_vocab as u32, t.k, tb.a.whole(), tb.b.whole())?;
                    let src = if in_a { &tb.a } else { &tb.b };
                    let bytes = t.k as u64 * 8;
                    rec.copy(src.slice(0, bytes), tb.out.slice(0, bytes))?;
                }
                _ => rec.copy(logits.whole(), io_out.whole())?,
            }
        } else if wide.is_none() {
            rec.copy(act.x.slice(0, (n * r) as u64 * f), io_out.slice(0, (n * r) as u64 * f))?;
        }
        if let Some(m) = mtp.as_ref() {
            let ctx = hybrid::Ctx { k, act, dummy, sg, q_chunk, split_len, ml_off, submit_flops };
            let trunk = mtp::Trunk { q35: qwen35.as_ref(), rope_tables };
            m.record_catch_up(rec, &ctx, hp, &trunk, n, pos0, n_ctx)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn budget(n_layer: usize) -> Budget {
        Budget { layer_weights: vec![GB / 2; n_layer], layer_cache: vec![0; n_layer], output_weights: GB, output_room: 0, scratch: GB / 8 }
    }

    #[test]
    fn vram_fit_counts_each_device_with_a_margin() {
        // 4 layers of 0.5 GB + 0.25 GB of cache each, 0.125 GB scratch, 1 GB output.
        let mut b = budget(4);
        b.layer_cache = vec![GB / 4; 4];
        let free = [2 * GB, 3 * GB];
        // 2 layers: 1.5 + 0.125 = 1.625 ≤ 1.9; 2 layers + output: 2.625 ≤ 2.85.
        assert!(fits_vram(&[0..2, 2..4], &free, &b));
        // 3 layers on the first device: 2.375 > 1.9.
        assert!(!fits_vram(&[0..3, 3..4], &free, &b));
        // An empty range (an unused device) needs nothing, except the last
        // device, which holds the output whatever its layers.
        assert!(fits_vram(&[0..0, 0..4], &[0, 5 * GB], &b));
        assert!(!fits_vram(&[0..4, 4..4], &[5 * GB, GB / 2], &b));
    }

    #[test]
    fn speed_split_fills_fast_devices_first() {
        // gpt-oss-like: 24 layers of 0.5 GB; three equal 8 GB devices and a
        // faster 6 GB one last (holding the output).
        let free = [8 * GB, 8 * GB, 8 * GB, 6 * GB];
        let r = split_by_speed(24, &free, &[217.0, 216.0, 218.0, 280.0], &budget(24)).unwrap();
        let counts: Vec<usize> = r.iter().map(|r| r.len()).collect();
        assert_eq!(counts.iter().sum::<usize>(), 24);
        assert_eq!(r.last().unwrap().end, 24);
        // The fast device takes what fits in 85% of 6 GB after scratch and output.
        assert_eq!(counts[3], ((6.0 * 0.85 - 0.125 - 1.0) / 0.5) as usize);
        // Of the equally fast rest, only the two needed for what's left run.
        assert_eq!(counts[..3].iter().filter(|&&c| c > 0).count(), 2, "{counts:?}");
    }

    #[test]
    fn staged_pieces_fit_the_staging_buffer() {
        use gguf::GgmlType::*;
        for ty in [F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ4_NL, IQ4_XS, MXFP4, NVFP4, Q8_A] {
            let n = staging_blocks(ty, usize::MAX / 1024);
            let (body, scales) = repack::part_bytes(ty, n);
            assert!(body + scales <= STAGING_BYTES + 4096, "{ty:?}: {n} blocks, {body} + {scales} bytes");
        }
    }

    #[test]
    fn speed_split_uses_only_the_devices_it_needs() {
        // A small model fits on the fast output device alone.
        let small = Budget { layer_weights: vec![GB / 16; 16], layer_cache: vec![0; 16], output_weights: GB / 4, output_room: 0, scratch: GB / 8 };
        let r = split_by_speed(16, &[8 * GB, 8 * GB, 8 * GB, 6 * GB], &[217.0, 216.0, 218.0, 280.0], &small).unwrap();
        let counts: Vec<usize> = r.iter().map(|r| r.len()).collect();
        assert_eq!(counts, [0, 0, 0, 16]);
        assert_eq!(r[3], 0..16);
        // Equal devices: the output one first, then one more, not all of them.
        let r = split_by_speed(12, &[8 * GB; 4], &[200.0; 4], &budget(12)).unwrap();
        let counts: Vec<usize> = r.iter().map(|r| r.len()).collect();
        assert_eq!(counts.iter().sum::<usize>(), 12);
        assert_eq!(counts.iter().filter(|&&c| c > 0).count(), 2, "{counts:?}");
        assert!(counts[3] > 0);
        assert_eq!(r.last().unwrap().end, 12);
    }

    #[test]
    fn speed_split_fills_the_fast_device_and_gives_up_when_full() {
        let r = split_by_speed(24, &[8 * GB, 8 * GB], &[100.0, 300.0], &budget(24)).unwrap();
        assert_eq!(r[1].len(), ((8.0 * 0.85 - 0.125 - 1.0) / 0.5) as usize);
        assert_eq!(r[0].len() + r[1].len(), 24);
        // Doesn't fit at 85%: the caller falls back to the free-memory split.
        assert!(split_by_speed(24, &[4 * GB, 4 * GB], &[1.0, 2.0], &budget(24)).is_none());
    }

    #[test]
    fn image_encoder_room_moves_no_layers() {
        // Two equal devices sharing 40 layers: an image encoder on the output
        // device leaves the split as it is, while it fits.
        let plain = split_by_speed(40, &[16 * GB; 2], &[200.0; 2], &budget(40)).unwrap();
        let with = Budget { output_room: 3 * GB / 2, ..budget(40) };
        assert_eq!(split_by_speed(40, &[16 * GB; 2], &[200.0; 2], &with).unwrap(), plain);
        assert!(fits_vram(&plain, &[16 * GB; 2], &with));
        // When it doesn't fit beside the output device's share, fewer layers go there.
        let big = Budget { output_room: 4 * GB, ..budget(40) };
        let r = split_by_speed(40, &[16 * GB; 2], &[200.0; 2], &big).unwrap();
        assert!(r[1].len() < plain[1].len(), "{r:?} vs {plain:?}");
        assert!(fits_vram(&r, &[16 * GB; 2], &big));
    }
}
