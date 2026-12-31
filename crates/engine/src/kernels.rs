//! The compute kernels: pipelines for one device plus typed push constants
//! and dispatch helpers.

use std::collections::HashMap;

use anyhow::{Context, Result};
use gguf::GgmlType;
use gpu::{Access, BufferSlice, Device, Kernel, KernelDesc, MemoryKind, Recorder};

mod spirv {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}

/// Weight formats the matmul kernels run, some on another's (see [`kernel_type`]).
pub const GPU_TYPES: &[GgmlType] = &[
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ2_XXS,
    GgmlType::IQ4_NL,
    GgmlType::IQ4_XS,
    GgmlType::MXFP4,
    GgmlType::NVFP4,
    GgmlType::Q8_A,
];

/// The format whose kernels run weights of `ty`: IQ4_XS is uploaded as IQ4_NL
/// (see [`repack`](crate::repack)), every other format has its own.
pub fn kernel_type(ty: GgmlType) -> GgmlType {
    match ty {
        GgmlType::IQ4_XS => GgmlType::IQ4_NL,
        ty => ty,
    }
}

/// The [`GPU_TYPES`] with kernels of their own (see [`kernel_type`]).
pub fn kernel_types() -> impl Iterator<Item = GgmlType> {
    GPU_TYPES.iter().copied().filter(|&ty| kernel_type(ty) == ty)
}

/// Marker for `#[repr(C)]` push-constant structs made only of 4-byte fields.
///
/// # Safety
/// Implementors must be `repr(C)`, contain only `u32`/`f32` fields and no padding.
pub unsafe trait Push: Copy {
    /// The struct as push-constant bytes.
    fn bytes(&self) -> &[u8] {
        // SAFETY: guaranteed plain-old-data by the trait contract.
        unsafe { std::slice::from_raw_parts(self as *const Self as *const u8, size_of::<Self>()) }
    }
}

/// Declares a push-constant struct; fields mirror the `Params` struct of the
/// shader(s) named in its doc comment, in the same order.
macro_rules! push_struct {
    ($(#[$meta:meta])* $name:ident { $($field:ident : $ty:ty),* $(,)? }) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name { $(pub $field: $ty),* }
        unsafe impl Push for $name {}
    };
}

push_struct!(
    /// `mul_mat*`, `mul_mat_vec*`, `mul_mat_q8`: `Y[t][y_off + r]` (+)= row `r`
    /// of an `m`×`k` weight chunk · `X[t]` for `n` tokens. `d_off`: word offset
    /// of the packed scales in the chunk; `y_stride`: floats per output token;
    /// `flags`: [`MAT_BIAS`] | [`MAT_ACCUMULATE`]; `b_off`: first bias row.
    MatParams { m: u32, k: u32, n: u32, d_off: u32, y_off: u32, y_stride: u32, flags: u32, b_off: u32 });
push_struct!(
    /// `rms_norm`: `rows` rows of `n` floats from float offset `x_off`;
    /// `add` 1 adds the result into the output instead of overwriting it.
    RmsParams { n: u32, rows: u32, x_off: u32, eps: f32, add: u32 });
push_struct!(
    /// `rms_resid`: `rows` rows of `n` floats.
    RmsResidParams { n: u32, rows: u32, eps: f32 });
push_struct!(
    /// `rms_expert`: `pairs` rows of `n` floats; `list`: where the list of
    /// them starts in the ids (`u32::MAX`: all, in order).
    RmsExpertParams { n: u32, pairs: u32, eps: f32, list: u32 });
push_struct!(
    /// `rope`: `n_tok` tokens of `n_heads` heads at positions `pos0..`; `mode`
    /// 0 adjacent pairs, 1 NeoX halves; `mscale`: YaRN magnitude scale.
    RopeParams { n_tok: u32, n_heads: u32, head_dim: u32, n_rot: u32, pos0: u32, mode: u32, mscale: f32 });
push_struct!(
    /// `kv_store`: writes `n_tok` tokens' K and V at `pos0..` of a cache of
    /// `ctx` positions (position p in slot p % `ctx`).
    KvParams { n_tok: u32, n_kv: u32, head_dim: u32, pos0: u32, ctx: u32 });
push_struct!(
    /// `attn_scores` and `attn_values` for `n_tok` queries at `pos0..` over
    /// `kv_len` cached positions in a cache of `ctx` slots (position p in slot
    /// p % `ctx`); `rep_groups`: workgroups per KV head; `window`: sliding window (0: none);
    /// `bidir`: 1 when every query sees all `kv_len` positions (a batch of one
    /// image's tokens, which attend to each other both ways in Gemma 3 and 4).
    AttnParams {
    n_tok: u32, n_head: u32, n_kv: u32, head_dim: u32, pos0: u32, kv_len: u32, ctx: u32, rep_groups: u32,
    extra: u32, // attn_scores: scale (f32 bits); attn_values: split_len
    window: u32,
    bidir: u32,
});
push_struct!(
    /// `softmax` over scores of `kv_len` positions (causal from `pos0`, or
    /// with `bidir` all of them; windowed, optional sinks).
    SoftmaxParams { n_head: u32, pos0: u32, kv_len: u32, window: u32, has_sink: u32, bidir: u32 });
push_struct!(
    /// `attn_merge`: sums `splits` partial outputs of `n` floats.
    MergeParams { n: u32, splits: u32 });
push_struct!(
    /// `ple_mul` (Gemma 4 per-layer inputs): `G[t][j] = gelu(G[t][j]) *
    /// IN[off + t * stride + j]` for `n_tok` rows of `w`.
    PleMulParams { n_tok: u32, w: u32, stride: u32, off: u32 });
push_struct!(
    /// `audio_attn` (Gemma 4's audio encoder): each of `n` tokens attends
    /// to itself and the `ctx - 1` before it, with relative position terms
    /// and a soft cap (see the shader).
    AudioAttnParams { n: u32, n_head: u32, hd: u32, width: u32, ctx: u32, k_scale: f32, cap: f32 });
push_struct!(
    /// `glu_dwconv` (Gemma 4's audio encoder): sigmoid GLU of rows of `2c`,
    /// then a causal depthwise convolution `k` wide over `n` rows.
    GluDwconvParams { n: u32, c: u32, k: u32 });
push_struct!(
    /// `glu` over `n` values; `mode` 0 SwiGLU, 1 GELU (tanh) GLU, 2 gpt-oss
    /// (`alpha`, clamp `limit`), 3 ungated relu² (Nemotron-H).
    GluParams { n: u32, mode: u32, alpha: f32, limit: f32 });
push_struct!(
    /// `mul_mat_vec_id`: expert products for `pairs` (token, slot) pairs using
    /// experts `e0..e1` of this chunk (`m` rows each); token = pair / `x_div`.
    MatIdParams { m: u32, k: u32, pairs: u32, d_off: u32, x_div: u32, e0: u32, e1: u32, flags: u32 });
push_struct!(
    /// `mul_mat_id_q8`: the 8-bit products of experts `e0..` of a chunk (`m`
    /// rows each) with the pairs `moe_sort` listed for them, `n` at most per
    /// expert; pair p reads input row p / `x_div`; the list starts at
    /// `list_off` in the route buffer. `flags` 1: add the expert's bias.
    MatIdQ8Params { m: u32, k: u32, n: u32, d_off: u32, x_div: u32, e0: u32, flags: u32, list_off: u32 });
push_struct!(
    /// `moe_sort`: lists `pairs` pairs by their expert (of `n_expert`) for
    /// `mul_mat_id_q8`; the list starts at `list_off` in the route buffer.
    MoeSortParams { pairs: u32, n_expert: u32, list_off: u32 });
push_struct!(
    /// `moe_route`: top `k` of `n_expert` per token; `mode` 0 softmax then
    /// top-k (renormalised if `norm`), 1 top-k then softmax.
    RouteParams { n_tok: u32, n_expert: u32, k: u32, mode: u32, norm: u32 });
push_struct!(
    /// `moe_route_sigmoid`: Nemotron-H's and Inkling 2's routing (sigmoid
    /// weights, experts picked by weight plus a per-expert bias, then
    /// normalised if `norm`, dividing by their sum or `floor` if larger,
    /// and scaled).
    SigmoidRouteParams { n_tok: u32, n_expert: u32, k: u32, norm: u32, scale: f32, floor: f32 });
push_struct!(
    /// `ssm_conv`: Mamba2's causal convolution of `ch` channels over `n_tok`
    /// tokens, read at `in_off` within rows of `in_stride` floats. With
    /// `ssm_conv_snap`, the states after the first `snap` tokens also go to a
    /// snapshot buffer (the plain kernel ignores `snap`).
    SsmConvParams { n_tok: u32, ch: u32, d_conv: u32, in_stride: u32, in_off: u32, has_bias: u32, snap: u32 });
push_struct!(
    /// `ssm_scan`: Mamba2's selective scan. x, B and C sit in rows of
    /// `x_stride` floats (B at `b_off`, C at `c_off`); the time steps at
    /// `dt_off` in rows of `dt_stride` (the in-projection output). With the
    /// `_snap` kernels, the states after the first `snap` tokens also go to a
    /// snapshot buffer (the plain kernels ignore `snap`).
    SsmScanParams {
        n_tok: u32,
        d_inner: u32,
        head_dim: u32,
        d_state: u32,
        heads_per_group: u32,
        x_stride: u32,
        b_off: u32,
        c_off: u32,
        dt_stride: u32,
        dt_off: u32,
        snap: u32,
    });
push_struct!(
    /// `nextn_concat`: rows of [rms(embedding) · enorm ; rms(hidden) · hnorm]
    /// (`n` each) for Nemotron-H's multi-token prediction head. Embeddings
    /// from row `e_off`; hidden states from row `h_off`, the first row's from
    /// the carried-over state instead when `h_first` is 1.
    NextnConcatParams { n: u32, rows: u32, e_off: u32, h_off: u32, h_first: u32, eps: f32 });
push_struct!(
    /// `layer_norm`: mean-centred norm times weight (no bias) over `rows` rows
    /// of `n` from element `x_off`.
    LayerNormParams { n: u32, rows: u32, x_off: u32, eps: f32 });
push_struct!(
    /// `ssm_norm`: Mamba2's gate (silu of z, at the start of rows of
    /// `z_stride` floats) and RMS norm over groups of `group_len`.
    SsmNormParams { d_inner: u32, group_len: u32, z_stride: u32, eps: f32 });
push_struct!(
    /// `moe_combine`: adds the `k` weighted expert outputs (`n` floats) per token.
    CombineParams { n_tok: u32, n: u32, k: u32 });
push_struct!(
    /// `glu_fused`: `n` outputs from fused rows of `half` gate then `half` up values.
    GluFusedParams { n: u32, half: u32 });
push_struct!(
    /// `add` of `n` floats (also `moe_wscale` over `n` pairs).
    AddParams { n: u32 });
push_struct!(
    /// `penalize`: `n` (token, count) pairs with the three penalty strengths.
    PenaltyParams { n: u32, repeat: f32, frequency: f32, presence: f32 });
push_struct!(
    /// `topk`: best `k` of `n` values; `raw` 1 for logits, 0 for earlier (value, token) pairs.
    TopkParams { n: u32, k: u32, raw: u32 });
push_struct!(
    /// `scale`: multiplies `n` floats by `s`, or with `cap` > 0 softcaps them
    /// to `cap * tanh(x / cap)`.
    ScaleParams { n: u32, s: f32, cap: f32 });
push_struct!(
    /// `shexp_add`: adds a shared expert's output (`n_tok` rows of `n`) to
    /// the residual, gated per token by the sigmoid of `G[t * g_stride + g_off]`.
    ShexpAddParams { n_tok: u32, n: u32, g_stride: u32, g_off: u32 });
/// What `qk_rope_store` divides values by with `vnorm` 2, so that the f16
/// cache can hold ones of up to 16 million.
pub const V_SCALE: f32 = 256.0;
push_struct!(
    /// `qk_rope_store`: optional Q/K RMS norms (`norm`, `eps`), RoPE (as
    /// [`RopeParams`]), an optional weightless RMS norm of the values
    /// (`vnorm` 1; 2 divides them by [`V_SCALE`]) and the K/V cache write (position p in slot p % `ctx`), for `n_tok` tokens.
    QkRopeParams {
    n_tok: u32, n_head: u32, n_kv: u32, head_dim: u32, n_rot: u32, pos0: u32, mode: u32, mscale: f32, ctx: u32, norm: u32, eps: f32,
    vnorm: u32,
});
push_struct!(
    /// `qk_rope_store_mrope`: [`QkRopeParams`], then the M-RoPE sections (in
    /// rotated pairs) under which each pair takes one of a token's four
    /// positions (Qwen3-VL's interleaved layout; see qk_rope_store.wgsl).
    QkRopeMropeParams {
    n_tok: u32, n_head: u32, n_kv: u32, head_dim: u32, n_rot: u32, pos0: u32, mode: u32, mscale: f32, ctx: u32, norm: u32, eps: f32,
    vnorm: u32, sec0: u32, sec1: u32, sec2: u32, sec3: u32,
});
push_struct!(
    /// `quantize_q8`: `blocks` blocks of 32 floats.
    QuantizeParams { blocks: u32 });
push_struct!(
    /// `flash_decode`: one query over positions `p_start..p_end`, cut into
    /// `splits` splits of `split_len`.
    FlashDecodeParams {
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    ctx: u32,
    rep_groups: u32,
    p_start: u32,
    p_end: u32,
    split_len: u32,
    splits: u32,
    has_sink: u32,
    scale: f32,
});
push_struct!(
    /// `flash_decode_merge`: combines `splits` partial results per head.
    FlashDecodeMergeParams { n_head: u32, head_dim: u32, splits: u32, has_sink: u32 });
push_struct!(
    /// `flash_prefill[_d64|_d256]`: `n_tok` queries at `pos0..` against the
    /// cache, which holds `ctx` positions per head (a ring cache's slots).
    /// `window` 0 is full attention; `ring` 1 for a ring cache. With
    /// `kv_len` > 0, every query sees positions `0..kv_len` instead
    /// (cross-attention to image tokens).
    FlashPrefillParams { n_tok: u32, n_head: u32, n_kv: u32, pos0: u32, ctx: u32, window: u32, has_sink: u32, scale: f32, ring: u32, kv_len: u32 });

push_struct!(
    /// `swiglu` on fused gate/up rows (Qwen 4's `ffn_gate_up_exps`):
    /// `OUT[t][out_off + j] = silu(IN[t][in_off + j]) * IN[t][in_off + half + j]`.
    SplitGluParams { n_tok: u32, half: u32, in_stride: u32, in_off: u32, out_stride: u32, out_off: u32 });
push_struct!(
    /// `ink_mix`: Inkling 2's depth mixing of `ns` states (`slot` floats
    /// apart) by `nq` queries for tokens `t0..t0 + rows`, rows of `n` floats.
    InkMixParams { n: u32, ns: u32, nq: u32, slot: u32, t0: u32, rows: u32 });
push_struct!(
    /// `spark_mix`: for tokens `t0..t0 + rows`, the sum of `ns` states
    /// (`slot` floats apart, rows of `n`) weighted by W, RMS-normed (`eps`)
    /// and scaled; output row r, or with `ring` > 0 slot `(pos0 + t) % ring`.
    SparkMixParams { n: u32, ns: u32, slot: u32, t0: u32, rows: u32, ring: u32, pos0: u32, eps: f32 });
push_struct!(
    /// `spark_gather`: `n` BF16 values of the table row whose number is
    /// u32 `idx_off` of the index buffer, as floats from `dst_off`.
    SparkGatherParams { n: u32, idx_off: u32, dst_off: u32 });
push_struct!(
    /// `spark_gate`: the Markov head's state update over `n` values (state at `s_off`).
    SparkGateParams { n: u32, s_off: u32 });
push_struct!(
    /// `ink_cat_norm`: two rows of `n` floats per token, each RMS-normed, side by side.
    InkCatNormParams { n: u32, n_tok: u32 });
push_struct!(
    /// `ink_ctrl` (`n` values) and `ink_gate` (`n` values).
    InkEwParams { n: u32 });
push_struct!(
    /// `ink_conv`: Inkling 2's short convolution of `ch` channels with a
    /// history ring of `ring` rows of `stride` floats, its channels from
    /// column `c_off`; `head_ch` > 0 adds the per-head dynamic taps; `add`
    /// adds the result into the output.
    InkConvParams { n_tok: u32, ch: u32, pos0: u32, ring: u32, stride: u32, c_off: u32, taps: u32, head_ch: u32, add: u32, scale: f32 });
push_struct!(
    /// `ink_qkv`: Inkling 2's query, key and relative-feature caps, value
    /// norm and cache stores, for `n_tok` tokens at `pos0..` (see the shader).
    InkQkvParams {
        n_tok: u32,
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        n_rel: u32,
        pos0: u32,
        ctx: u32,
        full: u32,
        qk_clip: f32,
        rel_clip: f32,
        eps: f32,
        log_floor: f32,
        log_alpha: f32,
    });
push_struct!(
    /// `ink_softmax`: attention softmax with Inkling 2's relative-position
    /// bias (rows of `n_rel` per distance up to `extent`) and per-token sinks.
    InkSoftmaxParams { n_head: u32, pos0: u32, kv_len: u32, window: u32, n_rel: u32, extent: u32, t0: u32 });
push_struct!(
    /// `ink_situ`: SITU on fused gate/up rows of `pairs` expert pairs of `ff`.
    InkSituParams { pairs: u32, ff: u32, beta: f32, lb: f32, scaled: u32 });
push_struct!(
    /// `hc_norm`: `rows` rows of `n` floats from float offset `x_off`, each
    /// RMS-normed and multiplied by weight row `row % period`.
    HcNormParams { n: u32, rows: u32, x_off: u32, period: u32, eps: f32 });
push_struct!(
    /// `hc_split`: `LO[t][i] = silu(D[t * d_stride + i] * inv)` for `i < lr`.
    HcSplitParams { n_tok: u32, lr: u32, d_stride: u32, inv: f32 });
push_struct!(
    /// `hc_pre`: `Y[t][c] = inv * Σ_s XN[t][s][c] · sigmoid(G[t][s][c])` over `hc` streams of `n`.
    HcPreParams { n_tok: u32, n: u32, hc: u32, inv: f32 });
push_struct!(
    /// `hc_post`: adds a sub-block output (plus, with `has_shared`, a
    /// sigmoid-gated shared expert output) to each of `hc` streams of `n`,
    /// weighted by `2 · sigmoid(D[t * d_stride + d_off + s] · inv)`.
    HcPostParams { n_tok: u32, n: u32, hc: u32, d_stride: u32, d_off: u32, inv: f32, has_shared: u32 });
push_struct!(
    /// `attn_gate`: mode 0 copies the queries out of per-head [query | gate]
    /// rows; mode 1 multiplies the attention output by the gate's sigmoid.
    AttnGateParams { n_tok: u32, n_head: u32, hd: u32, mode: u32 });
push_struct!(
    /// `gdn_prep`: L2 norms of `n_k` query and key heads of `hd` in rows of
    /// `x_stride`, and beta / decay of `n_v` heads.
    GdnPrepParams { n_tok: u32, n_k: u32, hd: u32, x_stride: u32, n_v: u32, eps: f32 });
push_struct!(
    /// `gdn_scan`: the Gated DeltaNet recurrence of `n_v` value heads (query
    /// and key head `h % n_k`) of `hd`, output scaled by `scale`;
    /// `gdn_scan_snap` also saves the state after each of the first `snap`
    /// tokens (ignored by `gdn_scan`).
    GdnScanParams { n_tok: u32, n_v: u32, n_k: u32, hd: u32, x_stride: u32, scale: f32, snap: u32 });
push_struct!(
    /// `gdn_norm`: RMS norm per head of `hd` times weight, gated by
    /// `sigmoid(z)`, or with `silu` (1) by `silu(z)`, of
    /// `z = Z[t * z_stride + z_off + ..]`.
    GdnNormParams { n_tok: u32, n_head: u32, hd: u32, z_stride: u32, z_off: u32, eps: f32, silu: u32 });
push_struct!(
    /// `ple_gate`: Qwen 4's Engram gate over `hc` streams of `n`.
    PleGateParams { n_tok: u32, n: u32, hc: u32, eps: f32 });
push_struct!(
    /// `ple_conv`: depthwise causal convolution of `k_len` taps dilated by
    /// `dil` over `ch` channels, added to the residual with the gated values.
    PleConvParams { n_tok: u32, ch: u32, k_len: u32, dil: u32 });
push_struct!(
    /// `qsa_pool`: mode 0 pools, norms and rotates the keys of blocks
    /// `b0 + workgroup` (`block` positions of `dim`, rotary size `n_rot`);
    /// mode 1 keeps this call's last raw keys for the next calls.
    QsaPoolParams { b0: u32, n_tok: u32, pos0: u32, dim: u32, n_rot: u32, block: u32, eps: f32, mode: u32 });
push_struct!(
    /// `qsa_pool_mrope`: [`QsaPoolParams`] (mode 0), then the M-RoPE
    /// sections under which each block's pooled key is rotated by its first
    /// member's positions (see qsa_pool.wgsl).
    QsaPoolMropeParams {
    b0: u32, n_tok: u32, pos0: u32, dim: u32, n_rot: u32, block: u32, eps: f32, mode: u32, sec0: u32, sec1: u32, sec2: u32, sec3: u32,
});
push_struct!(
    /// `rope_mrope`: [`RopeParams`], then the M-RoPE sections under which
    /// each pair takes one of a token's four positions (see rope.wgsl).
    RopeMropeParams { n_tok: u32, n_heads: u32, head_dim: u32, n_rot: u32, pos0: u32, mode: u32, mscale: f32, sec0: u32, sec1: u32, sec2: u32, sec3: u32 });
push_struct!(
    /// `qsa_score`: indexer scores of `n_tok` tokens at `pos0..` over
    /// `n_blocks` block keys (`n_head` heads of `dim`), scaled by `scale`.
    QsaScoreParams { n_tok: u32, pos0: u32, n_head: u32, dim: u32, n_blocks: u32, block: u32, scale: f32 });
push_struct!(
    /// `qsa_select`: each token's score threshold for its `top` best blocks.
    QsaSelectParams { n_tok: u32, pos0: u32, n_blocks: u32, block: u32, top: u32 });
push_struct!(
    /// `qsa_mask`: drops the positions of unpicked blocks from the attention
    /// scores of `n_tok` tokens at `pos0..` (`n_head` heads, `kv_len` positions).
    QsaMaskParams { n_tok: u32, n_head: u32, pos0: u32, kv_len: u32, n_blocks: u32, block: u32 });

/// Output tile of mul_mat (BM x BN in the shader).
pub const GEMM_ROWS: u32 = 128;
/// Output tile of mul_mat along tokens (BN in the shader).
pub const GEMM_TOKENS: u32 = 128;
/// Largest batch run with mul_mat_small's 32-token tiles by default.
pub const SMALL_TOKENS: u32 = 32;
/// Rows each subgroup of the matrix-vector kernels can compute (NR in the
/// shaders); build.rs compiles one variant per value.
pub const GEMV_ROWS: &[u32] = &[1, 2, 4];
/// Whether prompts on `dev` use the 8-bit products: where the integer dot
/// product is accelerated, unless $VKLLM_INT8 says 0 (off) or 1 (on where supported).
pub fn q8_enabled(dev: &Device) -> bool {
    q8_enabled_for(dev.info())
}

/// [`q8_enabled`] for a device that isn't open.
pub fn q8_enabled_for(info: &gpu::DeviceInfo) -> bool {
    let (supported, accelerated) = info.int8_dot;
    supported
        && match std::env::var("VKLLM_INT8").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => accelerated,
        }
}

/// Rows of one `mul_mat_q8` workgroup's tile (BM in the shader, which
/// tools/gen_mul_mat_q8.py generates).
pub const Q8_TILE_ROWS: u32 = 64;
/// Tokens of one `mul_mat_q8` workgroup's tile (BN in the shader).
pub const Q8_TILE_TOKENS: u32 = 128;
/// Most experts `moe_sort` can list (MAX_EXPERTS in the shader); models with
/// more keep the per-pair expert products.
pub const MOE_SORT_MAX_EXPERTS: usize = 1024;
/// Weight formats with an 8-bit decoder for mul_mat_q8 (IQ4_XS uses IQ4_NL's,
/// see [`kernel_type`]).
pub const Q8_TYPES: &[GgmlType] = &[GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::IQ4_NL, GgmlType::MXFP4, GgmlType::NVFP4, GgmlType::Q8_A];
/// [`MatParams::flags`] bit: add the bias buffer.
pub const MAT_BIAS: u32 = 1;
/// [`MatParams::flags`] bit: add into Y instead of overwriting it.
pub const MAT_ACCUMULATE: u32 = 2;
/// Candidates one top-k workgroup sorts (CHUNK in the shader); also the
/// largest k it can keep.
pub const TOPK_CHUNK: u32 = 2048;
/// Query heads per KV head handled by one attention workgroup (REP in the
/// shaders) for heads up to [`ATTN_REP_WIDE_DIM`] wide.
pub const ATTN_REP: u32 = 8;
/// Batches of up to this many tokens use `mul_mat_vec_mt` (MT in the shader).
pub const MT_TOKENS: u32 = 8;
/// Rows per subgroup of `mul_mat_vec_mt` (each input load serves this many rows).
pub const MT_ROWS: u32 = 2;
/// Widest head for [`ATTN_REP`] heads per workgroup; wider heads (up to 512)
/// use the `_rep4` kernels, with 4.
pub const ATTN_REP_WIDE_DIM: usize = 256;

/// Query heads per attention workgroup for heads `head_dim` wide.
pub fn attn_rep(head_dim: usize) -> u32 {
    if head_dim > ATTN_REP_WIDE_DIM { 4 } else { ATTN_REP }
}

/// Every compute pipeline the LLM forward pass uses on one device, with the
/// per-device choices made at load: matrix-vector rows per subgroup
/// ([`Kernels::tune`]), the small-batch cut-off, whether 8-bit prompt
/// products are used, and whether the flash attention kernels exist.
pub struct Kernels {
    /// Matrix-vector kernels computing more than one row per subgroup
    /// (rows, mul_mat_vec, mul_mat_vec_id) for the weight types where they
    /// are faster; used for products with at least `wide_min_groups`
    /// workgroups, smaller ones run the one-row kernels.
    wide: HashMap<GgmlType, (u32, Kernel, Kernel)>,
    wide_min_groups: u32,
    /// Rows fixed by $VKLLM_GEMV_ROWS or a test (no tuning).
    forced: bool,
    /// One row per subgroup.
    pub mul_mat_vec: HashMap<GgmlType, Kernel>,
    /// 128×128-tiled matmul per weight format, for prompt batches.
    pub mul_mat: HashMap<GgmlType, Kernel>,
    /// 32-token tiles, for batches of up to `small_tokens` tokens.
    pub mul_mat_small: HashMap<GgmlType, Kernel>,
    /// Matrix-vector products for 2..=MT_TOKENS tokens, reading weights once.
    pub mul_mat_vec_mt: HashMap<GgmlType, Kernel>,
    /// Largest batch run on `mul_mat_small` (default [`SMALL_TOKENS`],
    /// $VKLLM_SMALL_MATMUL; 0: never). Also the batch size above which the
    /// 8-bit products apply.
    pub small_tokens: u32,
    /// Expert matrix-vector products per (token, slot) pair (one row per subgroup).
    pub mul_mat_vec_id: HashMap<GgmlType, Kernel>,
    /// 8-bit integer matrix products for prompts (formats in Q8_TYPES), on
    /// devices with the integer dot product; `use_q8` turns them on
    /// (default: where the dot product is accelerated; $VKLLM_INT8=0|1).
    pub mul_mat_q8: HashMap<GgmlType, Kernel>,
    /// 8-bit expert products for prompts: each expert's (token, slot) pairs
    /// at once, as listed by `moe_sort` (formats in Q8_TYPES).
    pub mul_mat_id_q8: HashMap<GgmlType, Kernel>,
    /// Lists a batch's (token, slot) pairs by expert for `mul_mat_id_q8`.
    pub moe_sort: Kernel,
    /// Quantizes activations to int8 blocks of 32 for `mul_mat_q8`.
    pub quantize_q8: Option<Kernel>,
    /// Whether prompts use the 8-bit products (see [`q8_enabled`]).
    pub use_q8: bool,
    /// Router logits → each token's experts and weights.
    pub moe_route: Kernel,
    /// Weighted sum of the experts' outputs into the residual.
    pub moe_combine: Kernel,
    /// GELU GLU over fused gate/up expert rows (Gemma 4).
    pub glu_fused: Kernel,
    /// Expert weights times per-expert output scales (Gemma 4).
    pub moe_wscale: Kernel,
    /// Nemotron-H's sigmoid routing with a selection bias.
    pub moe_route_sigmoid: Kernel,
    /// Qwen 3.5/3.6's sigmoid-gated shared expert, added to the residual ([`ShexpAddParams`]).
    pub shexp_add: Kernel,
    /// Mamba2's causal convolution (with bias and SiLU) and its state.
    /// Also Gated DeltaNet's (no bias, SiLU).
    pub ssm_conv: Kernel,
    /// `ssm_conv` that also saves the state after each of the first tokens
    /// (verification batches of speculative decoding).
    pub ssm_conv_snap: Kernel,
    /// Mamba2's selective scan and its state.
    pub ssm_scan: Kernel,
    /// `ssm_scan` that also saves state snapshots (see `ssm_conv_snap`).
    pub ssm_scan_snap: Kernel,
    /// `ssm_scan` for four rows of a head per subgroup (head_dim a multiple
    /// of 4, d_state at most four times the subgroup size): faster on prompts.
    pub ssm_scan_r4: Kernel,
    /// `ssm_scan_r4` that also saves state snapshots (see `ssm_conv_snap`).
    pub ssm_scan_r4_snap: Kernel,
    /// Mamba2's gated, grouped RMS norm.
    pub ssm_norm: Kernel,
    /// Input rows of Nemotron-H's multi-token prediction head.
    pub nextn_concat: Kernel,
    /// LayerNorm times weight (Nemotron-H's multi-token prediction head).
    pub layer_norm: Kernel,
    /// RMS norm times weight.
    pub rms_norm: Kernel,
    /// RMS norm times weight, added to an output that is scaled per channel
    /// first (Ergo's residuals; [`RmsResidParams`]).
    pub rms_resid: Kernel,
    /// RMS norm of each expert's output with that expert's weights (Ergo;
    /// [`RmsExpertParams`]).
    pub rms_expert: Kernel,
    /// Standalone RoPE (the forward pass uses `qk_rope_store`).
    pub rope: Kernel,
    /// Standalone K/V cache write (the forward pass uses `qk_rope_store`).
    pub kv_store: Kernel,
    /// Q·Kᵀ scores from the cache (three-kernel attention path).
    pub attn_scores: Kernel,
    /// `attn_scores` with 4 heads per workgroup, for heads wider than 256.
    pub attn_scores_rep4: Kernel,
    /// Causal / windowed softmax over scores, with optional sinks.
    pub softmax: Kernel,
    /// Softmaxed scores × V, optionally split over positions.
    pub attn_values: Kernel,
    /// `attn_values` with 4 heads per workgroup, for heads wider than 256.
    pub attn_values_rep4: Kernel,
    /// Sums the position splits of `attn_values`.
    pub attn_merge: Kernel,
    /// SwiGLU (or GELU GLU, or gpt-oss's clamped variant) of gate and up, in
    /// place; mode 3 is Nemotron-H's ungated relu².
    pub glu: Kernel,
    /// Gemma 4's per-layer input gate ([`PleMulParams`]).
    pub ple_mul: Kernel,
    /// Element-wise add.
    pub add: Kernel,
    /// Element-wise scale or softcap.
    pub scale: Kernel,
    /// Repetition / frequency / presence penalties on the logits.
    pub penalize: Kernel,
    /// One round of top-k selection over chunks of [`TOPK_CHUNK`] logits.
    pub topk: Kernel,
    /// Q/K norms, RoPE and the cache write in one pass.
    pub qk_rope_store: Kernel,
    /// Prompt attention straight from the KV cache, for 128-, 64- and
    /// 256-wide heads (in that order); None when $VKLLM_FLASH_ATTN=0.
    pub flash_prefill: Option<(Kernel, Kernel, Kernel)>,
    /// Single-token attention and its merge of splits ($VKLLM_FLASH_DECODE=0: off).
    pub flash_decode: Option<(Kernel, Kernel)>,
    /// `flash_decode` with 4 heads per workgroup, for heads wider than 256.
    pub flash_decode_rep4: Option<Kernel>,
}

fn spirv_words(name: &str) -> Result<Vec<u32>> {
    let bytes = spirv::SPIRV.iter().find(|(n, _)| *n == name).with_context(|| format!("no kernel {name}"))?.1;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

pub(crate) fn make(dev: &Device, name: &str, bindings: &[Access], push: usize) -> Result<Kernel> {
    let words = spirv_words(name)?;
    dev.create_kernel(&KernelDesc { name, spirv: &words, bindings, push_constant_bytes: push as u32 })
}

/// The kernels of Qwen 4 (`qwen4exp`), built when one of its shards loads
/// (see `model/qwen4.rs` and the shaders of the same names). Qwen 3.5 and
/// 3.6 (`model/qwen35.rs`) use the Gated DeltaNet (`gdn_*`) and gated
/// attention (`attn_gate`) kernels among them, and `swiglu` for fused
/// expert gate/up rows.
pub struct Qwen4Kernels {
    /// Per-stream RMS norm of the hyper-connection streams ([`HcNormParams`]).
    pub hc_norm: Kernel,
    /// The mixer's low-rank SiLU input ([`HcSplitParams`]).
    pub hc_split: Kernel,
    /// The mixer's gated mean over the streams ([`HcPreParams`]).
    pub hc_pre: Kernel,
    /// Adds a sub-block's output to every stream ([`HcPostParams`]).
    pub hc_post: Kernel,
    /// Gated attention's query split and output gate ([`AttnGateParams`]).
    pub attn_gate: Kernel,
    /// Gated DeltaNet q/k L2 norms, beta and decay ([`GdnPrepParams`]).
    pub gdn_prep: Kernel,
    /// The Gated DeltaNet recurrence ([`GdnScanParams`]).
    pub gdn_scan: Kernel,
    /// `gdn_scan` that also saves state snapshots for speculative decoding.
    pub gdn_scan_snap: Kernel,
    /// Gated DeltaNet's per-head norm and `sigmoid(z)` or `silu(z)` gate ([`GdnNormParams`]).
    pub gdn_norm: Kernel,
    /// The Engram gate per stream ([`PleGateParams`]).
    pub ple_gate: Kernel,
    /// The Engram convolution, added to the streams ([`PleConvParams`]).
    pub ple_conv: Kernel,
    /// QSA's pooled block keys ([`QsaPoolParams`]).
    pub qsa_pool: Kernel,
    /// QSA's indexer scores per block ([`QsaScoreParams`]).
    pub qsa_score: Kernel,
    /// QSA's per-query score threshold ([`QsaSelectParams`]).
    pub qsa_select: Kernel,
    /// QSA's mask of unpicked blocks ([`QsaMaskParams`]).
    pub qsa_mask: Kernel,
    /// SwiGLU on fused gate/up expert rows ([`SplitGluParams`]).
    pub swiglu: Kernel,
    /// `qk_rope_store` with each token's M-RoPE positions from a buffer
    /// ([`QkRopeMropeParams`]): Qwen 3.5/3.6 and Qwen 4 prompts with images.
    pub qk_rope_mrope: Kernel,
    /// `rope` with each token's M-RoPE positions from a buffer
    /// ([`RopeMropeParams`]): Qwen 4's QSA indexer queries after an image.
    pub rope_mrope: Kernel,
    /// `qsa_pool` (mode 0) rotating each block by its first member's M-RoPE
    /// positions ([`QsaPoolMropeParams`]): Qwen 4 prompts with images.
    pub qsa_pool_mrope: Kernel,
}

impl Qwen4Kernels {
    /// Builds the pipelines on `dev`.
    pub fn new(dev: &Device) -> Result<Self> {
        use Access::*;
        Ok(Qwen4Kernels {
            hc_norm: make(dev, "hc_norm", &[Read, Read, Write], size_of::<HcNormParams>())?,
            hc_split: make(dev, "hc_split", &[Read, Write], size_of::<HcSplitParams>())?,
            hc_pre: make(dev, "hc_pre", &[Read, Read, Write], size_of::<HcPreParams>())?,
            hc_post: make(dev, "hc_post", &[ReadWrite, Read, Read, Read, Read], size_of::<HcPostParams>())?,
            attn_gate: make(dev, "attn_gate", &[ReadWrite, Read], size_of::<AttnGateParams>())?,
            gdn_prep: make(dev, "gdn_prep", &[ReadWrite, ReadWrite, Read, Read], size_of::<GdnPrepParams>())?,
            gdn_scan: make(dev, "gdn_scan", &[Read, Read, ReadWrite, Write], size_of::<GdnScanParams>())?,
            gdn_scan_snap: make(dev, "gdn_scan_snap", &[Read, Read, ReadWrite, Write, Write], size_of::<GdnScanParams>())?,
            gdn_norm: make(dev, "gdn_norm", &[ReadWrite, Read, Read], size_of::<GdnNormParams>())?,
            ple_gate: make(dev, "ple_gate", &[Read, Read, Read, Read, Read, Write], size_of::<PleGateParams>())?,
            ple_conv: make(dev, "ple_conv", &[Read, Read, ReadWrite, Read, ReadWrite], size_of::<PleConvParams>())?,
            qsa_pool: make(dev, "qsa_pool", &[Read, ReadWrite, Read, Read, ReadWrite], size_of::<QsaPoolParams>())?,
            qsa_score: make(dev, "qsa_score", &[Read, Read, Write], size_of::<QsaScoreParams>())?,
            qsa_select: make(dev, "qsa_select", &[Read, Write], size_of::<QsaSelectParams>())?,
            qsa_mask: make(dev, "qsa_mask", &[ReadWrite, Read, Read], size_of::<QsaMaskParams>())?,
            swiglu: make(dev, "swiglu", &[Read, Write], size_of::<SplitGluParams>())?,
            qk_rope_mrope: make(
                dev,
                "qk_rope_store_mrope",
                &[ReadWrite, Read, Read, ReadWrite, ReadWrite, Read, Read, Read, Read],
                size_of::<QkRopeMropeParams>(),
            )?,
            rope_mrope: make(dev, "rope_mrope", &[ReadWrite, Read, Read], size_of::<RopeMropeParams>())?,
            qsa_pool_mrope: make(dev, "qsa_pool_mrope", &[Read, ReadWrite, Read, Read, ReadWrite, Read], size_of::<QsaPoolMropeParams>())?,
        })
    }
}

/// The kernels of Inkling 2 (`inkling2`, `inkling2_loop`), built when one
/// of its shards loads (see `model/inkling.rs` and the `ink_*` shaders).
pub struct InklingKernels {
    /// Attention over the depth ([`InkMixParams`]).
    pub mix: Kernel,
    /// The loop controllers' normed input pair ([`InkCatNormParams`]).
    pub cat_norm: Kernel,
    /// The loop controllers' gated mix of input and message ([`InkEwParams`]).
    pub ctrl: Kernel,
    /// Short causal convolutions with a history ring ([`InkConvParams`]).
    pub conv: Kernel,
    /// Query, key and relative-feature caps, value norm, cache stores ([`InkQkvParams`]).
    pub qkv: Kernel,
    /// Softmax with the relative-position bias and sinks ([`InkSoftmaxParams`]).
    pub softmax: Kernel,
    /// The experts' SITU activation ([`InkSituParams`]).
    pub situ: Kernel,
    /// The attention output's sigmoid gate ([`InkEwParams`]).
    pub gate: Kernel,
}

impl InklingKernels {
    /// Builds the pipelines on `dev`.
    pub fn new(dev: &Device) -> Result<Self> {
        use Access::*;
        Ok(InklingKernels {
            mix: make(dev, "ink_mix", &[Read, Read, Write], size_of::<InkMixParams>())?,
            cat_norm: make(dev, "ink_cat_norm", &[Read, Read, Write], size_of::<InkCatNormParams>())?,
            ctrl: make(dev, "ink_ctrl", &[Read, Read, Read, Read, Write], size_of::<InkEwParams>())?,
            conv: make(dev, "ink_conv", &[Read, Read, Read, ReadWrite, ReadWrite], size_of::<InkConvParams>())?,
            qkv: make(dev, "ink_qkv", &[ReadWrite, Read, Read, ReadWrite, ReadWrite, Read, ReadWrite, Read], size_of::<InkQkvParams>())?,
            softmax: make(dev, "ink_softmax", &[ReadWrite, Read, Read, Read], size_of::<InkSoftmaxParams>())?,
            situ: make(dev, "ink_situ", &[Read, Write, Read, Read], size_of::<InkSituParams>())?,
            gate: make(dev, "ink_gate", &[ReadWrite, Read], size_of::<InkEwParams>())?,
        })
    }
}

/// The kernels of the DSpark draft model (GGUF arch `dflash` with a Markov
/// head, Inkling 2's draft; see `model/spark.rs` and the `spark_*` shaders),
/// built when it loads.
pub struct SparkKernels {
    /// The weighted, normed sum of the main model's hidden states ([`SparkMixParams`]).
    pub mix: Kernel,
    /// A BF16 table row picked by a token on the GPU ([`SparkGatherParams`]).
    pub gather: Kernel,
    /// The Markov head's recurrent step ([`SparkGateParams`]).
    pub gate: Kernel,
}

impl SparkKernels {
    /// Builds the pipelines on `dev`.
    pub fn new(dev: &Device) -> Result<Self> {
        use Access::*;
        Ok(SparkKernels {
            mix: make(dev, "spark_mix", &[Read, Read, Read, Write], size_of::<SparkMixParams>())?,
            gather: make(dev, "spark_gather", &[Read, Read, Write], size_of::<SparkGatherParams>())?,
            gate: make(dev, "spark_gate", &[Read, ReadWrite, Write], size_of::<SparkGateParams>())?,
        })
    }
}

/// Splits a 1-D dispatch of `groups` workgroups over x and y to stay within limits.
pub fn groups_1d(threads: u64, wg: u64) -> [u32; 3] {
    let groups = threads.div_ceil(wg).max(1);
    if groups <= 65535 {
        [groups as u32, 1, 1]
    } else {
        [65535, groups.div_ceil(65535) as u32, 1]
    }
}

impl Kernels {
    /// The kernels with one-row matrix-vector kernels, which `tune` can
    /// replace per weight type; $VKLLM_GEMV_ROWS fixes the row count instead.
    pub fn new(dev: &Device) -> Result<Self> {
        let rows = match std::env::var("VKLLM_GEMV_ROWS") {
            Ok(v) => Some(v.trim().parse().ok().filter(|r| GEMV_ROWS.contains(r)).with_context(|| {
                format!("VKLLM_GEMV_ROWS={v}: expected one of {GEMV_ROWS:?}")
            })?),
            Err(_) => None,
        };
        let mut k = Self::base(dev)?;
        if let Some(rows) = rows {
            k.forced = true;
            k.set_rows(dev, rows)?;
        }
        Ok(k)
    }

    /// Kernels computing `rows` rows per subgroup for every product, however
    /// small (for tests).
    pub fn with_gemv_rows(dev: &Device, rows: u32) -> Result<Self> {
        let mut k = Self::base(dev)?;
        k.forced = true;
        k.wide_min_groups = 0;
        k.set_rows(dev, rows)?;
        Ok(k)
    }

    /// Rows per subgroup the matrix-vector kernels of `ty` use on large products.
    pub fn gemv_rows(&self, ty: GgmlType) -> u32 {
        self.wide.get(&kernel_type(ty)).map_or(1, |w| w.0)
    }

    fn set_rows(&mut self, dev: &Device, rows: u32) -> Result<()> {
        anyhow::ensure!(GEMV_ROWS.contains(&rows), "no matrix-vector kernels with {rows} rows per subgroup");
        for ty in kernel_types() {
            if rows == 1 {
                self.wide.remove(&ty);
            } else {
                let w = wide_kernels(dev, ty, rows)?;
                self.wide.insert(ty, (rows, w.0, w.1));
            }
        }
        Ok(())
    }

    /// Times the matrix-vector kernels of each of `types` at every row count
    /// on this device and keeps the fastest. Needs GPU timestamps; without
    /// them, or with $VKLLM_GEMV_ROWS set, it changes nothing.
    pub fn tune(&mut self, dev: &Device, types: &[GgmlType]) -> Result<()> {
        if self.forced || !dev.info().timestamps {
            return Ok(());
        }
        let mut types: Vec<GgmlType> = types.iter().copied().filter(|t| GPU_TYPES.contains(t)).map(kernel_type).collect();
        types.sort_by_key(|t| t.name());
        types.dedup();
        // About 24 MB of weights per product: large enough to stream from
        // memory, quick to run (well under a millisecond on most GPUs).
        let k = 4096u32;
        let shape = |ty: GgmlType| {
            let m = ((24u64 << 20) / ty.row_bytes(k as u64)).max(64) as u32;
            let nb = m as usize * k as usize / ty.block_size();
            (m, nb, crate::repack::gpu_bytes(ty, nb) as u64)
        };
        let Some(w_bytes) = types.iter().map(|&t| shape(t).2).max() else { return Ok(()) };
        let max_m = types.iter().map(|&t| shape(t).0).max().unwrap_or(0) as u64;
        // Skip tuning rather than fail a load that fills the device.
        let Ok(w) = dev.create_buffer(w_bytes, MemoryKind::Device) else { return Ok(()) };
        let Ok(x) = dev.create_buffer(k as u64 * 4, MemoryKind::Device) else { return Ok(()) };
        let Ok(y) = dev.create_buffer(max_m * 4, MemoryKind::Device) else { return Ok(()) };
        let sg = dev.info().subgroup_size;
        for ty in types {
            let variants: Vec<(u32, (Kernel, Kernel))> =
                GEMV_ROWS[1..].iter().map(|&r| Ok((r, wide_kernels(dev, ty, r)?))).collect::<Result<_>>()?;
            let n_var = variants.len() + 1;
            let (m, nb, _) = shape(ty);
            let p = MatParams { m, k, n: 1, d_off: crate::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m, flags: 0, b_off: 0 };
            let rounds = 6;
            let mut rec = dev.recorder()?;
            rec.enable_profiling(rounds * n_var as u32)?;
            rec.begin()?;
            // Any bit pattern will do; a fixed one avoids NaN and infinity in the floats.
            rec.fill(w.whole(), 0x3c003c00)?;
            rec.fill(x.whole(), 0)?;
            for _ in 0..rounds {
                gemv_dispatch(&mut rec, &self.mul_mat_vec[&ty], 1, w.whole(), p, x.whole(), y.whole(), x.whole(), sg)?;
                for (r, (kv, _)) in &variants {
                    gemv_dispatch(&mut rec, kv, *r, w.whole(), p, x.whole(), y.whole(), x.whole(), sg)?;
                }
            }
            rec.submit_and_wait()?;
            let times = rec.profile_results()?;
            drop(rec);
            // Best of the rounds per variant; dispatches alternate: base, then `variants`.
            let mut best = vec![f64::MAX; n_var];
            for (i, (_, ns)) in times.iter().enumerate() {
                best[i % n_var] = best[i % n_var].min(*ns);
            }
            let pick = (0..best.len()).min_by(|&a, &b| best[a].total_cmp(&best[b])).unwrap_or(0);
            // A variant must win clearly; otherwise one row is simplest and wastes nothing on small products.
            if pick > 0 && best[pick] < best[0] * 0.97 {
                let (r, kv) = variants.into_iter().nth(pick - 1).unwrap();
                self.wide.insert(ty, (r, kv.0, kv.1));
            } else {
                self.wide.remove(&ty);
            }
        }
        Ok(())
    }

    /// Where the 8-bit prompt path is on by default, times it (quantize +
    /// `mul_mat_q8`) against the float `mul_mat` on a 2048×4096 product of
    /// 512 tokens in one of `types` (Q4_K if present), best of 3, and turns it
    /// off unless it is at least 3% faster, for devices that report the dot
    /// product as accelerated yet run it slowly. (On a GTX 1070 the 8-bit path
    /// ran 2.4× slower than the float one until `mul_mat_q8` got its smaller
    /// per-thread tile; it now runs about twice as fast.) Skipped with
    /// $VKLLM_INT8 set or without GPU timestamps.
    pub fn tune_q8(&mut self, dev: &Device, types: &[GgmlType]) -> Result<()> {
        if !self.use_q8 || std::env::var_os("VKLLM_INT8").is_some() || !dev.info().timestamps {
            return Ok(());
        }
        let Some(ty) = [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1]
            .into_iter()
            .find(|t| types.contains(t) && self.mul_mat_q8.contains_key(t) && self.mul_mat.contains_key(t))
        else {
            return Ok(());
        };
        let (m, k, n) = (2048u32, 4096u32, 512u32);
        let nb = m as usize * k as usize / ty.block_size();
        let mk = |bytes: u64| dev.create_buffer(bytes, MemoryKind::Device);
        // Skip tuning rather than fail a load that fills the device.
        let (Ok(w), Ok(x), Ok(y), Ok(xq), Ok(xs)) = (
            mk(crate::repack::gpu_bytes(ty, nb) as u64),
            mk(n as u64 * k as u64 * 4),
            mk(n as u64 * m as u64 * 4),
            mk(n as u64 * k as u64),
            mk(n as u64 * (k / 32) as u64 * 8),
        ) else {
            return Ok(());
        };
        let p = MatParams { m, k, n, d_off: crate::repack::scale_offset_words(ty, nb), y_off: 0, y_stride: m, flags: 0, b_off: 0 };
        let sg = dev.info().subgroup_size;
        let rounds = 3;
        let mut rec = dev.recorder()?;
        rec.enable_profiling(rounds * 3)?;
        rec.begin()?;
        rec.fill(w.whole(), 0x3c003c00)?;
        rec.fill(x.whole(), 0)?;
        let q8 = &self.mul_mat_q8[&ty];
        for _ in 0..rounds {
            self.matmul(&mut rec, ty, w.whole(), p, x.whole(), y.whole(), x.whole(), sg)?;
            self.quantize_q8(&mut rec, x.whole(), xq.whole(), xs.whole(), n, k)?;
            self.matmul_q8(&mut rec, q8, w.whole(), p, xq.whole(), xs.whole(), y.whole(), x.whole())?;
        }
        rec.submit_and_wait()?;
        let t: Vec<f64> = rec.profile_results()?.into_iter().map(|r| r.1).collect();
        drop(rec);
        if t.len() != rounds as usize * 3 {
            return Ok(());
        }
        let float = t.chunks(3).map(|c| c[0]).fold(f64::MAX, f64::min);
        let int8 = t.chunks(3).map(|c| c[1] + c[2]).fold(f64::MAX, f64::min);
        if int8 >= float * 0.97 {
            self.use_q8 = false;
        }
        Ok(())
    }

    fn base(dev: &Device) -> Result<Self> {
        use Access::*;
        let mat = [Read, Read, ReadWrite, Read];
        let mut mul_mat_vec = HashMap::new();
        let mut mul_mat = HashMap::new();
        let mut mul_mat_vec_id = HashMap::new();
        let mut mul_mat_small = HashMap::new();
        let mut mul_mat_vec_mt = HashMap::new();
        for ty in kernel_types() {
            let suffix = ty.name().to_ascii_lowercase();
            mul_mat_vec.insert(ty, make(dev, &format!("mul_mat_vec_{suffix}"), &mat, size_of::<MatParams>())?);
            mul_mat.insert(ty, make(dev, &format!("mul_mat_{suffix}"), &mat, size_of::<MatParams>())?);
            mul_mat_small.insert(ty, make(dev, &format!("mul_mat_small_{suffix}"), &mat, size_of::<MatParams>())?);
            let name = match MT_ROWS {
                1 => format!("mul_mat_vec_mt_{suffix}"),
                r => format!("mul_mat_vec_mt_{suffix}_r{r}"),
            };
            mul_mat_vec_mt.insert(ty, make(dev, &name, &mat, size_of::<MatParams>())?);
            mul_mat_vec_id.insert(
                ty,
                make(dev, &format!("mul_mat_vec_id_{suffix}"), &[Read, Read, Write, Read, Read], size_of::<MatIdParams>())?,
            );
        }
        let mut mul_mat_q8 = HashMap::new();
        let mut mul_mat_id_q8 = HashMap::new();
        let mut quantize_q8 = None;
        let (int8, accelerated) = dev.info().int8_dot;
        if int8 {
            for &ty in Q8_TYPES {
                let suffix = ty.name().to_ascii_lowercase();
                mul_mat_q8.insert(ty, make(dev, &format!("mul_mat_q8_{suffix}"), &[Read, Read, ReadWrite, Read, Read], size_of::<MatParams>())?);
                mul_mat_id_q8.insert(
                    ty,
                    make(dev, &format!("mul_mat_id_q8_{suffix}"), &[Read, Read, ReadWrite, Read, Read, Read], size_of::<MatIdQ8Params>())?,
                );
            }
            quantize_q8 = Some(make(dev, "quantize_q8", &[Read, Write, Write], size_of::<QuantizeParams>())?);
        }
        let use_q8 = q8_enabled(dev);
        let _ = accelerated;
        let k = Kernels {
            mul_mat_q8,
            mul_mat_id_q8,
            moe_sort: make(dev, "moe_sort", &[Read, Write], size_of::<MoeSortParams>())?,
            quantize_q8,
            use_q8,
            wide: HashMap::new(),
            wide_min_groups: 64,
            forced: false,
            mul_mat_vec,
            mul_mat,
            mul_mat_small,
            mul_mat_vec_mt,
            // $VKLLM_SMALL_MATMUL overrides (0 turns the small tiles off).
            small_tokens: std::env::var("VKLLM_SMALL_MATMUL").ok().and_then(|v| v.parse().ok()).unwrap_or(SMALL_TOKENS),
            mul_mat_vec_id,
            moe_route: make(dev, "moe_route", &[Read, Write, Write], size_of::<RouteParams>())?,
            moe_combine: make(dev, "moe_combine", &[ReadWrite, Read, Read], size_of::<CombineParams>())?,
            glu_fused: make(dev, "glu_fused", &[Write, Read], size_of::<GluFusedParams>())?,
            moe_wscale: make(dev, "moe_wscale", &[ReadWrite, Read, Read], size_of::<AddParams>())?,
            moe_route_sigmoid: make(dev, "moe_route_sigmoid", &[Read, Read, Write, Write], size_of::<SigmoidRouteParams>())?,
            shexp_add: make(dev, "shexp_add", &[ReadWrite, Read, Read], size_of::<ShexpAddParams>())?,
            ssm_conv: make(dev, "ssm_conv", &[Read, Read, Read, ReadWrite, Write], size_of::<SsmConvParams>())?,
            ssm_conv_snap: make(dev, "ssm_conv_snap", &[Read, Read, Read, ReadWrite, Write, Write], size_of::<SsmConvParams>())?,
            ssm_scan: make(dev, "ssm_scan", &[Read, Read, Read, Read, Read, ReadWrite, Write], size_of::<SsmScanParams>())?,
            ssm_scan_snap: make(dev, "ssm_scan_snap", &[Read, Read, Read, Read, Read, ReadWrite, Write, Write], size_of::<SsmScanParams>())?,
            ssm_scan_r4: make(dev, "ssm_scan_r4", &[Read, Read, Read, Read, Read, ReadWrite, Write], size_of::<SsmScanParams>())?,
            ssm_scan_r4_snap: make(dev, "ssm_scan_r4_snap", &[Read, Read, Read, Read, Read, ReadWrite, Write, Write], size_of::<SsmScanParams>())?,
            nextn_concat: make(dev, "nextn_concat", &[Read, Read, Read, Read, Read, Write], size_of::<NextnConcatParams>())?,
            layer_norm: make(dev, "layer_norm", &[Read, Read, Write], size_of::<LayerNormParams>())?,
            ssm_norm: make(dev, "ssm_norm", &[ReadWrite, Read, Read], size_of::<SsmNormParams>())?,
            rms_norm: make(dev, "rms_norm", &[Read, Read, Write], size_of::<RmsParams>())?,
            rms_resid: make(dev, "rms_resid", &[Read, Read, Read, ReadWrite], size_of::<RmsResidParams>())?,
            rms_expert: make(dev, "rms_expert", &[ReadWrite, Read, Read], size_of::<RmsExpertParams>())?,
            rope: make(dev, "rope", &[ReadWrite, Read], size_of::<RopeParams>())?,
            kv_store: make(dev, "kv_store", &[Read, Read, Write, Write], size_of::<KvParams>())?,
            attn_scores: make(dev, "attn_scores", &[Read, Read, Write], size_of::<AttnParams>())?,
            attn_scores_rep4: make(dev, "attn_scores_rep4", &[Read, Read, Write], size_of::<AttnParams>())?,
            softmax: make(dev, "softmax", &[ReadWrite, Read], size_of::<SoftmaxParams>())?,
            attn_values: make(dev, "attn_values", &[Read, Read, Write], size_of::<AttnParams>())?,
            attn_values_rep4: make(dev, "attn_values_rep4", &[Read, Read, Write], size_of::<AttnParams>())?,
            attn_merge: make(dev, "attn_merge", &[Read, Write], size_of::<MergeParams>())?,
            glu: make(dev, "glu", &[ReadWrite, Read], size_of::<GluParams>())?,
            ple_mul: make(dev, "ple_mul", &[ReadWrite, Read], size_of::<PleMulParams>())?,
            add: make(dev, "add", &[ReadWrite, Read], size_of::<AddParams>())?,
            scale: make(dev, "scale", &[ReadWrite], size_of::<ScaleParams>())?,
            penalize: make(dev, "penalize", &[ReadWrite, Read], size_of::<PenaltyParams>())?,
            topk: make(dev, "topk", &[Read, Write], size_of::<TopkParams>())?,
            qk_rope_store: make(dev, "qk_rope_store", &[ReadWrite, Read, Read, ReadWrite, ReadWrite, Read, Read, Read], size_of::<QkRopeParams>())?,
            flash_prefill: if std::env::var("VKLLM_FLASH_ATTN").is_ok_and(|v| v == "0") {
                None
            } else {
                let fp = [Read, Read, Read, Write, Read];
                Some((
                    make(dev, "flash_prefill", &fp, size_of::<FlashPrefillParams>())?,
                    make(dev, "flash_prefill_d64", &fp, size_of::<FlashPrefillParams>())?,
                    make(dev, "flash_prefill_d256", &fp, size_of::<FlashPrefillParams>())?,
                ))
            },
            flash_decode: if std::env::var("VKLLM_FLASH_DECODE").is_ok_and(|v| v == "0") {
                None
            } else {
                Some((
                    make(dev, "flash_decode", &[Read, Read, Read, Write, Write, Read], size_of::<FlashDecodeParams>())?,
                    make(dev, "flash_decode_merge", &[Read, Read, Read, Write], size_of::<FlashDecodeMergeParams>())?,
                ))
            },
            flash_decode_rep4: if std::env::var("VKLLM_FLASH_DECODE").is_ok_and(|v| v == "0") {
                None
            } else {
                Some(make(dev, "flash_decode_rep4", &[Read, Read, Read, Write, Write, Read], size_of::<FlashDecodeParams>())?)
            },
        };
        dev.save_pipeline_cache();
        Ok(k)
    }

    /// Records expert matmuls for `p.pairs` (token, slot) pairs with one weight
    /// chunk: the batch's first ones, or with flag 2 those listed in `ids`
    /// from `p.e1` on. `after_chunk`: an earlier chunk of the same tensor was just
    /// recorded into the same `y`; the chunks write different pairs, so this
    /// one needs no barrier after it (a barrier per chunk cost generation
    /// about 3% on gemma4:26b and gpt-oss:20b with 64 MiB chunks, four GPUs).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_id(
        &self,
        rec: &mut Recorder,
        ty: GgmlType,
        w: BufferSlice,
        p: MatIdParams,
        x: BufferSlice,
        y: BufferSlice,
        bias: BufferSlice,
        ids: BufferSlice,
        subgroup_size: u32,
        after_chunk: bool,
    ) -> Result<()> {
        let (k, rows) = match self.wide_for(ty, p.m, subgroup_size) {
            Some(w) => (&w.2, w.0),
            None => (&self.mul_mat_vec_id[&kernel_type(ty)], 1),
        };
        let groups = p.m.div_ceil(subgroups_per_wg(subgroup_size) * rows).min(65535);
        anyhow::ensure!(p.pairs <= 65535, "too many expert pairs in one batch");
        let bindings = [w, x, y, bias, ids];
        if after_chunk {
            rec.dispatch_disjoint(k, &bindings, p.bytes(), [groups, p.pairs, 1])
        } else {
            rec.dispatch(k, &bindings, p.bytes(), [groups, p.pairs, 1])
        }
    }

    /// Records `Y[t] (+)= W · X[t] (+ bias)` for `n` tokens with one weight chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &self,
        rec: &mut Recorder,
        ty: GgmlType,
        w: BufferSlice,
        p: MatParams,
        x: BufferSlice,
        y: BufferSlice,
        bias: BufferSlice,
        subgroup_size: u32,
    ) -> Result<()> {
        if rec.is_profiling() && std::env::var_os("VKLLM_PROFILE_SHAPES").is_some() {
            rec.label_suffix = Some(format!("{}x{}x{}", p.m, p.k, p.n));
        }
        let ty = kernel_type(ty);
        if p.n == 1 {
            match self.wide_for(ty, p.m, subgroup_size) {
                Some(wk) => gemv_dispatch(rec, &wk.1, wk.0, w, p, x, y, bias, subgroup_size),
                None => gemv_dispatch(rec, &self.mul_mat_vec[&ty], 1, w, p, x, y, bias, subgroup_size),
            }
        } else if p.n <= MT_TOKENS {
            // A few tokens (speculative-decoding verify batches): weights read once.
            gemv_dispatch(rec, &self.mul_mat_vec_mt[&ty], MT_ROWS, w, p, x, y, bias, subgroup_size)
        } else if p.n <= self.small_tokens {
            let k = &self.mul_mat_small[&ty];
            rec.dispatch(k, &[w, x, y, bias], p.bytes(), [p.m.div_ceil(GEMM_ROWS), p.n.div_ceil(32), 1])
        } else {
            let k = &self.mul_mat[&ty];
            rec.dispatch(k, &[w, x, y, bias], p.bytes(), [p.m.div_ceil(GEMM_ROWS), p.n.div_ceil(GEMM_TOKENS), 1])
        }
    }

    /// The 8-bit product kernel for `ty` if it should be used for a batch of
    /// `n` tokens (prompts; short batches stay on the float kernels).
    pub fn q8_for(&self, ty: GgmlType, n: u32, k: u32) -> Option<&Kernel> {
        if !self.use_q8 || n <= self.small_tokens || k % 32 != 0 {
            return None;
        }
        self.mul_mat_q8.get(&kernel_type(ty))
    }

    /// The 8-bit expert product kernel for `ty` if it should be used for a
    /// batch of `n` tokens with `n_expert` experts (see [`Self::q8_for`]).
    pub fn q8_id_for(&self, ty: GgmlType, n: u32, k: u32, n_expert: usize) -> Option<&Kernel> {
        if n_expert > MOE_SORT_MAX_EXPERTS {
            return None;
        }
        self.q8_for(ty, n, k).and(self.mul_mat_id_q8.get(&kernel_type(ty)))
    }

    /// Lists `pairs` (token, slot) pairs by expert (`ids` gives each pair's)
    /// into `route` for `matmul_id_q8`: `n_expert + 1` offsets, then the list.
    pub fn moe_sort(&self, rec: &mut Recorder, ids: BufferSlice, route: BufferSlice, pairs: u32, n_expert: u32) -> Result<()> {
        let p = MoeSortParams { pairs, n_expert, list_off: n_expert + 1 };
        rec.dispatch(&self.moe_sort, &[ids, route], p.bytes(), [1, 1, 1])
    }

    /// `Y[p] (+ B[e]) = W[e] · X[p / x_div]` for the pairs of experts
    /// `p.e0 .. p.e0 + experts` (one weight chunk) with X quantized by
    /// `quantize_q8`, after `moe_sort` (kernel from `q8_id_for`). Chunks hold
    /// disjoint experts: `after_chunk` records no barrier before this one.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_id_q8(
        &self,
        rec: &mut Recorder,
        kern: &Kernel,
        w: BufferSlice,
        p: MatIdQ8Params,
        xq: BufferSlice,
        xs: BufferSlice,
        y: BufferSlice,
        bias: BufferSlice,
        route: BufferSlice,
        experts: u32,
        after_chunk: bool,
    ) -> Result<()> {
        let groups = [p.m.div_ceil(Q8_TILE_ROWS), p.n.div_ceil(Q8_TILE_TOKENS), experts];
        let bindings = [w, xq, y, bias, xs, route];
        if after_chunk {
            rec.dispatch_disjoint(kern, &bindings, p.bytes(), groups)
        } else {
            rec.dispatch(kern, &bindings, p.bytes(), groups)
        }
    }

    /// Quantizes `n` rows of `k` floats (k a multiple of 32) for `matmul_q8`:
    /// `xq` gets n * k bytes, `xs` n * k / 32 pairs of floats.
    pub fn quantize_q8(&self, rec: &mut Recorder, x: BufferSlice, xq: BufferSlice, xs: BufferSlice, n: u32, k: u32) -> Result<()> {
        let kern = self.quantize_q8.as_ref().context("no 8-bit kernels on this device")?;
        let blocks = n * k / 32;
        rec.dispatch(kern, &[x, xq, xs], QuantizeParams { blocks }.bytes(), groups_1d(blocks as u64, 256))
    }

    /// `Y (+)= W · X` with X quantized by `quantize_q8` (kernel from `q8_for`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8(&self, rec: &mut Recorder, kern: &Kernel, w: BufferSlice, p: MatParams, xq: BufferSlice, xs: BufferSlice, y: BufferSlice, bias: BufferSlice) -> Result<()> {
        rec.dispatch(kern, &[w, xq, y, bias, xs], p.bytes(), [p.m.div_ceil(Q8_TILE_ROWS), p.n.div_ceil(Q8_TILE_TOKENS), 1])
    }

    /// The prompt attention kernel for `head_dim` (64, 128 or 256), if there is one.
    pub fn flash_prefill_for(&self, head_dim: usize) -> Option<&Kernel> {
        let (k128, k64, k256) = self.flash_prefill.as_ref()?;
        match head_dim {
            128 => Some(k128),
            64 => Some(k64),
            256 => Some(k256),
            _ => None,
        }
    }

    /// Records the selection of the `k` (<= TOPK_CHUNK) highest of `n` f32
    /// logits, ping-ponging between `a` and `b` (each at least
    /// `topk_scratch_bytes(n, k)`). Returns whether `a` (else `b`) ends up
    /// holding the k (value bits, token) pairs, best first.
    pub fn top_k(&self, rec: &mut Recorder, logits: BufferSlice, n: u32, k: u32, a: BufferSlice, b: BufferSlice) -> Result<bool> {
        anyhow::ensure!((1..=TOPK_CHUNK).contains(&k), "top-k of {k} is out of range");
        let mut n = n;
        let mut src = logits;
        let mut raw = 1;
        let mut in_a = false;
        loop {
            let chunks = n.div_ceil(TOPK_CHUNK);
            let dst = if in_a { b } else { a };
            let p = TopkParams { n, k: k.min(n), raw };
            rec.dispatch(&self.topk, &[src, dst], p.bytes(), [chunks, 1, 1])?;
            in_a = !in_a;
            if chunks == 1 {
                return Ok(in_a);
            }
            n = chunks * k.min(n);
            src = dst;
            raw = 0;
        }
    }

    /// The multi-row kernels for `ty`, if it has them and a product of `m`
    /// rows gives them enough workgroups.
    fn wide_for(&self, ty: GgmlType, m: u32, subgroup_size: u32) -> Option<&(u32, Kernel, Kernel)> {
        self.wide.get(&kernel_type(ty)).filter(|w| m.div_ceil(subgroups_per_wg(subgroup_size) * w.0) >= self.wide_min_groups)
    }
}

fn subgroups_per_wg(subgroup_size: u32) -> u32 {
    (128 / subgroup_size.clamp(1, 128)).max(1)
}

/// mul_mat_vec and mul_mat_vec_id computing `rows` rows per subgroup.
fn wide_kernels(dev: &Device, ty: GgmlType, rows: u32) -> Result<(Kernel, Kernel)> {
    use Access::*;
    let suffix = ty.name().to_ascii_lowercase();
    Ok((
        make(dev, &format!("mul_mat_vec_{suffix}_r{rows}"), &[Read, Read, ReadWrite, Read], size_of::<MatParams>())?,
        make(dev, &format!("mul_mat_vec_id_{suffix}_r{rows}"), &[Read, Read, Write, Read, Read], size_of::<MatIdParams>())?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn gemv_dispatch(
    rec: &mut Recorder,
    k: &Kernel,
    rows: u32,
    w: BufferSlice,
    p: MatParams,
    x: BufferSlice,
    y: BufferSlice,
    bias: BufferSlice,
    subgroup_size: u32,
) -> Result<()> {
    let groups = p.m.div_ceil(subgroups_per_wg(subgroup_size) * rows).min(65535);
    rec.dispatch(k, &[w, x, y, bias], p.bytes(), [groups, 1, 1])
}

/// The device's memory read rate for the matrix-vector kernels (bytes/s):
/// the best of a few F16 products over 32 MB, at 1 and 4 rows per subgroup.
/// `None` without GPU timestamps.
pub fn read_bandwidth(dev: &Device) -> Result<Option<f64>> {
    use Access::*;
    if !dev.info().timestamps {
        return Ok(None);
    }
    let ty = GgmlType::F16;
    let k = 4096u32;
    let m = (32u32 << 20) / (k * 2);
    let mv = make(dev, "mul_mat_vec_f16", &[Read, Read, ReadWrite, Read], size_of::<MatParams>())?;
    let (mv4, _) = wide_kernels(dev, ty, 4)?;
    let w = dev.create_buffer(m as u64 * k as u64 * 2, MemoryKind::Device)?;
    let x = dev.create_buffer(k as u64 * 4, MemoryKind::Device)?;
    let y = dev.create_buffer(m as u64 * 4, MemoryKind::Device)?;
    let p = MatParams { m, k, n: 1, d_off: 0, y_off: 0, y_stride: m, flags: 0, b_off: 0 };
    let sg = dev.info().subgroup_size;
    let rounds = 6;
    let mut rec = dev.recorder()?;
    rec.enable_profiling(rounds * 2)?;
    rec.begin()?;
    rec.fill(w.whole(), 0x3c003c00)?;
    rec.fill(x.whole(), 0)?;
    for _ in 0..rounds {
        gemv_dispatch(&mut rec, &mv, 1, w.whole(), p, x.whole(), y.whole(), x.whole(), sg)?;
        gemv_dispatch(&mut rec, &mv4, 4, w.whole(), p, x.whole(), y.whole(), x.whole(), sg)?;
    }
    rec.submit_and_wait()?;
    let best = rec.profile_results()?.iter().map(|r| r.1).fold(f64::MAX, f64::min);
    Ok((best > 0.0 && best < f64::MAX).then(|| w.size() as f64 / (best * 1e-9)))
}

/// Bytes each of the two top-k scratch buffers needs for `n` logits.
pub fn topk_scratch_bytes(n: u32, k: u32) -> u64 {
    n.div_ceil(TOPK_CHUNK) as u64 * k as u64 * 8
}
