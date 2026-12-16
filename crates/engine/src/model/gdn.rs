//! Gated DeltaNet linear attention, the token mixer of three layers in four
//! of Qwen 3.5/3.6 (`qwen35.rs`) and Qwen 4 (`qwen4.rs`), following
//! llama.cpp's `src/models/qwen35.cpp`, `qwen4exp.cpp` and
//! `delta-net-base.cpp` (ggml's `gated_delta_net`), checked against
//! Transformers' `Qwen3_5GatedDeltaNet`.
//!
//! For each token, from the layer's normed input `x`:
//!
//! 1. one projection gives q, k and v (`attn_qkv`) and another the output
//!    gate z (`attn_gate`), or one merged projection gives all four
//!    (`attn_qkv_gate`); one gives beta and alpha per value head
//!    (`ssm_beta` and `ssm_alpha`, or merged `ssm_beta_alpha`);
//! 2. `ssm_conv` runs a causal depthwise convolution of `d_conv` taps over
//!    the q, k and v channels (no bias), then SiLU, keeping the last
//!    `d_conv - 1` inputs per channel as state;
//! 3. `gdn_prep` L2-normalises every q and k head and turns beta into
//!    `sigmoid(beta)` and alpha into the decay `g = softplus(alpha +
//!    dt_bias) · A` (`ssm_a` holds `A = -exp(A_log)`);
//! 4. `gdn_scan` runs the delta rule per value head h, with query/key head
//!    `h % n_k_head` (the converters tile the value heads so): the
//!    `head_dim × head_dim` state `S *= exp(g)`, `S += k ⊗ (v − S·k) · beta`,
//!    output `y = S·q / √head_dim`;
//! 5. `gdn_norm` RMS-norms every output head with `ssm_norm` (one head
//!    wide) and gates it by `silu(z)` (Qwen 3.5/3.6) or `sigmoid(z)`
//!    (Qwen 4), see [`OutGate`];
//! 6. `ssm_out` projects back to `n_embd`.
//!
//! The convolution history and the scan state only move forward, so a
//! model with these layers can't rewind its cache (see `Model::truncate`);
//! a step at position 0 zeroes them first. For speculative decoding with a
//! multi-token prediction head (`mtp.rs`), a layer built with snapshots also
//! saves both states after each of the first rows of a verification batch
//! (`ssm_conv_snap`, `gdn_scan_snap`), and [`restore_states`] copies the
//! state after the last accepted row back when drafts are rejected.

use anyhow::{Result, ensure};
use gguf::GgmlType;
use gpu::{Buffer, Device, MemoryKind, Recorder};

use super::hybrid::Ctx;
use super::{Shard, Tensor, need_tensor as need, take_tensor as take, tensor_rows as rows};
use crate::arch::DeltaNet as Shape;
use crate::kernels::*;

/// Widest head `gdn_scan` keeps in registers: 16 values per lane, with
/// subgroups of at least 8 lanes.
const MAX_HEAD: usize = 128;
/// Widest convolution `ssm_conv` handles.
const MAX_CONV: usize = 8;

/// What gates the normed output of the recurrence (`gdn_norm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutGate {
    /// `silu(z)`: Qwen 3.5 and 3.6 (`Qwen3_5RMSNormGated`).
    Silu,
    /// `sigmoid(z)`: Qwen 4.
    Sigmoid,
}

/// A Gated DeltaNet layer's weights and recurrent state.
pub(super) struct DeltaNet {
    /// `attn_qkv_gate` (q, k, v, then z rows), or `attn_qkv` with `z` apart.
    qkvz: Tensor,
    z: Option<Tensor>,
    /// `ssm_beta_alpha` (beta, then alpha rows), or `ssm_beta` with `alpha` apart.
    ba: Tensor,
    alpha: Option<Tensor>,
    /// `ssm_conv1d`: `d_conv` taps per q/k/v channel (F32).
    conv_w: Tensor,
    /// Per value head: the decay's bias and `A = -exp(A_log)` (F32).
    dt_bias: Tensor,
    a: Tensor,
    /// The gated norm's weight, one head wide (F32).
    norm: Tensor,
    out: Tensor,
    /// The last `d_conv - 1` inputs per channel, `[channel][tap]` f32.
    conv_state: Buffer,
    /// `[value head][value dim][key dim]` f32.
    state: Buffer,
    /// Both states after each of the first rows of the last verification
    /// batch, `[snapshot][..]` like `conv_state` and `state` (16-byte
    /// placeholders without snapshots).
    snap_conv: Buffer,
    snap_state: Buffer,
}

/// The batch scratch a Gated DeltaNet layer works in (see [`scratch_sizes`]).
pub(super) struct Bufs<'a> {
    /// `[token][q, k, v, z]`: the projections, `conv_channels + value_dim` per token.
    pub qkvz: &'a Buffer,
    /// `[token][q, k, v]`: the convolved (then normed) channels.
    pub conv: &'a Buffer,
    /// `[token][beta | alpha]` per value head (then `[beta | decay]`).
    pub ba: &'a Buffer,
    /// `[token][value head][head_dim]`: the recurrence output, normed and gated in place.
    pub y: &'a Buffer,
}

/// Bytes of recurrent state of one layer: the convolution history and the
/// scan state, both f32, with `snaps` snapshots of them (see the module docs).
pub(super) fn state_bytes(d: &Shape, snaps: usize) -> u64 {
    4 * (d.conv_state_len() + d.state_len()) as u64 * (1 + snaps as u64)
}

/// Sizes of the [`Bufs`] buffers for batches of `n_batch` tokens, in field order.
pub(super) fn scratch_sizes(d: &Shape, n_batch: usize) -> [u64; 4] {
    let (nb, f) = (n_batch as u64, 4u64);
    [
        nb * (d.conv_channels() + d.value_dim()) as u64 * f, // qkvz
        nb * d.conv_channels() as u64 * f,                   // conv
        nb * 2 * d.n_v_head as u64 * f,                      // ba
        nb * d.value_dim() as u64 * f,                       // y
    ]
}

/// Checks that the kernels handle the shape.
pub(super) fn check_shape(d: &Shape) -> Result<()> {
    ensure!(d.head_dim <= MAX_HEAD, "Gated DeltaNet heads of {} are not supported (at most {MAX_HEAD})", d.head_dim);
    ensure!(d.d_conv <= MAX_CONV, "Gated DeltaNet convolution of width {} is not supported (at most {MAX_CONV})", d.d_conv);
    Ok(())
}

/// Takes layer `l`'s Gated DeltaNet tensors from the uploaded `tensors`,
/// checks their shapes against `d`, and allocates its state with room for
/// `snaps` snapshots (device memory, else host memory if allowed). Returns
/// the layer and the bytes of state allocated.
pub(super) fn build(dev: &Device, d: &Shape, l: usize, tensors: &mut Vec<(String, Tensor)>, allow_host_memory: bool, snaps: usize) -> Result<(DeltaNet, u64)> {
    let w = |n: &str| format!("blk.{l}.{n}");
    let f = 4u64;
    let (conv, scan) = (d.conv_state_len() as u64 * f, d.state_len() as u64 * f);
    let sizes = [conv, scan, (conv * snaps as u64).max(16), (scan * snaps as u64).max(16)];
    let mut st = dev.create_buffers(&sizes, MemoryKind::Device).or_else(|e| if allow_host_memory { dev.create_buffers(&sizes, MemoryKind::Host) } else { Err(e) })?;
    let snap_state = st.pop().unwrap();
    let snap_conv = st.pop().unwrap();
    let state = st.pop().unwrap();
    let conv_state = st.pop().unwrap();
    let (qkvz, z) = match take(tensors, &w("attn_qkv_gate.weight")) {
        Some(t) => (t, None),
        None => (need(tensors, &w("attn_qkv.weight"))?, Some(need(tensors, &w("attn_gate.weight"))?)),
    };
    let (ba, alpha) = match take(tensors, &w("ssm_beta_alpha.weight")) {
        Some(t) => (t, None),
        None => (need(tensors, &w("ssm_beta.weight"))?, Some(need(tensors, &w("ssm_alpha.weight"))?)),
    };
    let m = DeltaNet {
        qkvz,
        z,
        ba,
        alpha,
        conv_w: need(tensors, &w("ssm_conv1d.weight"))?,
        dt_bias: need(tensors, &w("ssm_dt.bias"))?,
        a: need(tensors, &w("ssm_a"))?,
        norm: need(tensors, &w("ssm_norm.weight"))?,
        out: need(tensors, &w("ssm_out.weight"))?,
        conv_state,
        state,
        snap_conv,
        snap_state,
    };
    for t in [&m.conv_w, &m.dt_bias, &m.a, &m.norm] {
        ensure!(t.ty == GgmlType::F32, "layer {l}: linear-attention convolution, decay and norm tensors must be F32");
    }
    let qkvz_rows = rows(&m.qkvz) + m.z.as_ref().map_or(0, rows);
    ensure!(qkvz_rows == d.conv_channels() + d.value_dim(), "layer {l}: q/k/v/z projections have {qkvz_rows} rows");
    let ba_rows = rows(&m.ba) + m.alpha.as_ref().map_or(0, rows);
    ensure!(ba_rows == 2 * d.n_v_head, "layer {l}: beta/alpha projections have {ba_rows} rows");
    ensure!(m.conv_w.k as usize == d.d_conv && rows(&m.conv_w) == d.conv_channels(), "layer {l}: ssm_conv1d is {}x{}", rows(&m.conv_w), m.conv_w.k);
    ensure!(m.norm.k as usize == d.head_dim, "layer {l}: ssm_norm should be one head wide");
    ensure!(m.out.k as usize == d.value_dim(), "layer {l}: ssm_out reads {} values, expected {}", m.out.k, d.value_dim());
    Ok((m, (conv + scan) * (1 + snaps as u64)))
}

/// Records copying the layer's snapshot `t` (its states after row `t` of
/// the last verification batch) back into its states.
pub(super) fn restore_states(rec: &mut Recorder, m: &DeltaNet, t: usize) -> Result<()> {
    for (state, snaps) in [(&m.conv_state, &m.snap_conv), (&m.state, &m.snap_state)] {
        let len = state.size();
        ensure!(snaps.size() >= (t as u64 + 1) * len, "no Gated DeltaNet state snapshot {t}");
        rec.copy(snaps.slice(t as u64 * len, len), state.whole())?;
    }
    Ok(())
}

/// Weight elements a token multiplies through in the layer (for splitting
/// submissions by work).
pub(super) fn params(m: &DeltaNet) -> u64 {
    let p = |t: &Tensor| rows(t) as u64 * t.k as u64;
    let po = |t: &Option<Tensor>| t.as_ref().map_or(0, p);
    p(&m.qkvz) + po(&m.z) + p(&m.ba) + po(&m.alpha) + p(&m.out)
}

impl Shard {
    /// Records a Gated DeltaNet layer for `n` tokens at `pos0..` reading the
    /// normed input `c.act.cur`: its output projection goes to `out` (added
    /// to what is there with `accumulate`, which makes it the residual add).
    /// `k4` supplies the `gdn_*` kernels. A step at position 0 starts from
    /// zeroed states. The states after each of the first `snap` tokens also
    /// go to the layer's snapshots (at most as many as [`build`] made room for).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_delta_net(
        rec: &mut Recorder,
        c: &Ctx,
        k4: &Qwen4Kernels,
        d: &Shape,
        eps: f32,
        s: &Bufs,
        m: &DeltaNet,
        gate: OutGate,
        n: usize,
        pos0: usize,
        out: &Buffer,
        accumulate: bool,
        snap: usize,
    ) -> Result<()> {
        let (k, act, dummy, sg) = (c.k, c.act, c.dummy, c.sg);
        let q8 = act.q8.as_ref();
        let ch = d.conv_channels();
        let stride = ch + d.value_dim();
        let nv = d.n_v_head;
        let e = out_width(m);
        if pos0 == 0 {
            rec.fill(m.conv_state.whole(), 0)?;
            rec.fill(m.state.whole(), 0)?;
        }
        Self::matmul_at(rec, k, dummy, q8, sg, &m.qkvz, &act.cur, s.qkvz, n, stride, 0, None, false)?;
        if let Some(z) = &m.z {
            Self::matmul_at(rec, k, dummy, q8, sg, z, &act.cur, s.qkvz, n, stride, ch, None, false)?;
        }
        Self::matmul_at(rec, k, dummy, q8, sg, &m.ba, &act.cur, s.ba, n, 2 * nv, 0, None, false)?;
        if let Some(alpha) = &m.alpha {
            Self::matmul_at(rec, k, dummy, q8, sg, alpha, &act.cur, s.ba, n, 2 * nv, nv, None, false)?;
        }
        let snap = snap.min(n);
        ensure!(
            snap == 0 || m.snap_state.size() >= snap as u64 * m.state.size(),
            "no room for {snap} Gated DeltaNet state snapshots"
        );
        let cp = SsmConvParams { n_tok: n as u32, ch: ch as u32, d_conv: d.d_conv as u32, in_stride: stride as u32, in_off: 0, has_bias: 0, snap: snap as u32 };
        let conv_in = [s.qkvz.whole(), m.conv_w.whole(), dummy.whole(), m.conv_state.whole(), s.conv.whole()];
        if snap > 0 {
            let b = [conv_in[0], conv_in[1], conv_in[2], conv_in[3], conv_in[4], m.snap_conv.whole()];
            rec.dispatch(&k.ssm_conv_snap, &b, cp.bytes(), groups_1d(ch as u64, 256))?;
        } else {
            rec.dispatch(&k.ssm_conv, &conv_in, cp.bytes(), groups_1d(ch as u64, 256))?;
        }
        let pp = GdnPrepParams { n_tok: n as u32, n_k: d.n_k_head as u32, hd: d.head_dim as u32, x_stride: ch as u32, n_v: nv as u32, eps };
        rec.dispatch(&k4.gdn_prep, &[s.conv.whole(), s.ba.whole(), m.dt_bias.whole(), m.a.whole()], pp.bytes(), [2 * d.n_k_head as u32 + 1, n as u32, 1])?;
        let sp = GdnScanParams {
            n_tok: n as u32,
            n_v: nv as u32,
            n_k: d.n_k_head as u32,
            hd: d.head_dim as u32,
            x_stride: ch as u32,
            scale: 1.0 / (d.head_dim as f32).sqrt(),
            snap: snap as u32,
        };
        // One state row per subgroup; the kernel strides over rows, so fewer
        // workgroups than rows (or another subgroup size) still cover them.
        let rows_per_wg = (128 / sg.max(1) as usize).max(1);
        let groups = [d.value_dim().div_ceil(rows_per_wg).min(65535) as u32, 1, 1];
        let scan = [s.conv.whole(), s.ba.whole(), m.state.whole(), s.y.whole()];
        if snap > 0 {
            let b = [scan[0], scan[1], scan[2], scan[3], m.snap_state.whole()];
            rec.dispatch(&k4.gdn_scan_snap, &b, sp.bytes(), groups)?;
        } else {
            rec.dispatch(&k4.gdn_scan, &scan, sp.bytes(), groups)?;
        }
        let np = GdnNormParams {
            n_tok: n as u32,
            n_head: nv as u32,
            hd: d.head_dim as u32,
            z_stride: stride as u32,
            z_off: ch as u32,
            eps,
            silu: (gate == OutGate::Silu) as u32,
        };
        rec.dispatch(&k4.gdn_norm, &[s.y.whole(), s.qkvz.whole(), m.norm.whole()], np.bytes(), [nv as u32, n as u32, 1])?;
        Self::matmul(rec, k, dummy, q8, sg, &m.out, s.y, out, n, e, None, accumulate)
    }
}

/// Rows of the output projection: the model's width.
fn out_width(m: &DeltaNet) -> usize {
    rows(&m.out)
}
