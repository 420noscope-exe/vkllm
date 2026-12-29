//! GPU building blocks for diffusion models: the kernels beyond the LLM set
//! (attention without a scores buffer, adaLN, gated residuals, table RoPE,
//! SwiGLU on fused projections, channels-last convolution and GroupNorm) and
//! device-resident weights.

use anyhow::{Context, Result};
use gguf::GgmlType;
use gpu::{Access, Buffer, BufferSlice, Device, Kernel, MemoryKind, Recorder};

use super::tensors::{HostMatrix, ModelFiles};
use crate::kernels::{Kernels, MAT_ACCUMULATE, MAT_BIAS, MatParams, Push, groups_1d, make};
use crate::model::{rows_threads, upload};

/// Declares a push-constant struct; fields mirror the `Params` struct of the
/// shader named in its doc comment, in the same order.
macro_rules! push_struct {
    ($(#[$meta:meta])* $name:ident { $($field:ident : $ty:ty),* $(,)? }) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name { $(pub $field: $ty),* }
        // SAFETY: repr(C), only 4-byte fields.
        unsafe impl Push for $name {}
    };
}

push_struct!(
    /// Push constants of `flash_attn[_d80]`. `causal`: 0 none, 1 causal
    /// (keys below `valid`), 2 tiled padding (see flash_attn.wgsl: `tile`,
    /// `tile_valid`, `tiles`).
    FlashParams {
    n_q: u32, n_kv: u32, n_head: u32, n_head_kv: u32, q_stride: u32, kv_stride: u32, o_stride: u32, causal: u32, valid: u32,
    scale: f32, q0: u32, tile: u32, tile_valid: u32, tiles: u32,
});
push_struct!(
    /// Push constants of `ln_mod` (LayerNorm with adaLN scale/shift).
    LnModParams { n: u32, rows: u32, scale_off: u32, shift_off: u32, eps: f32 });
push_struct!(
    /// Push constants of `gate_add` (gated residual add).
    GateAddParams { n_tok: u32, n: u32, y_stride: u32, y_off: u32, g_off: u32 });
push_struct!(
    /// Push constants of `rope_tab` (RoPE from a sin/cos table).
    RopeTabParams { n_tok: u32, n_head: u32, head_dim: u32, stride: u32, off: u32, sin_off: u32 });
push_struct!(
    /// Push constants of `swiglu` on a fused gate/up projection.
    SwigluParams { n_tok: u32, half: u32, in_stride: u32, in_off: u32, out_stride: u32, out_off: u32 });
push_struct!(
    /// Push constants of `softmax_rows`.
    SoftmaxRowsParams { n: u32, rows: u32, scale: f32 });
push_struct!(
    /// Push constants of `ew` (element-wise ops by `mode`).
    EwParams { n: u32, mode: u32, a: f32, b: f32 });
push_struct!(
    /// Push constants of `group_norm` (partial sums).
    GnParams { hw: u32, c: u32, groups: u32, chunk: u32, chunks: u32, mode: u32, finish: u32, eps: f32 });
push_struct!(
    /// Push constants of `group_norm_apply`.
    GnApplyParams { n: u32, c: u32, groups: u32, silu: u32 });
push_struct!(
    /// Push constants of `conv2d` (channels-last, optional fused upsampling).
    ConvParams { m: u32, k: u32, n: u32, cin: u32, w_out: u32, h_out: u32, ksize: u32, up: u32, n0: u32 });

/// Pixels per GroupNorm partial sum.
const GN_CHUNK: u32 = 4096;
/// Work per queue submission (and the most one dispatch may do): drivers
/// reset GPUs whose jobs run for seconds (amdgpu after a few), and a slow
/// integrated GPU does ~0.3 TFLOP/s.
pub const SUBMIT_FLOPS: f64 = 1e11;

/// Head widths [`Ops::attention`] has kernels for.
pub const ATTENTION_HEADS: [usize; 4] = [128, 80, 72, 64];

/// The diffusion kernels and helpers on one device, plus the LLM
/// [`Kernels`] for matmuls, RMS norm and adds. Splits recorded work into
/// submissions of at most [`SUBMIT_FLOPS`] (see [`Ops::spend`]).
pub struct Ops {
    /// The device everything runs on.
    pub dev: Device,
    /// The LLM kernels (matmuls, RMS norm, add, ...).
    pub k: Kernels,
    flash: Kernel,
    flash_d80: Kernel,
    flash_d72: Kernel,
    flash_d64: Kernel,
    ln_mod: Kernel,
    gate_add: Kernel,
    rope_tab: Kernel,
    swiglu: Kernel,
    ew: Kernel,
    gn: Kernel,
    gn_apply: Kernel,
    conv: Kernel,
    softmax_rows: Kernel,
    /// Bound where a kernel takes an unused buffer.
    pub dummy: Buffer,
    staging: Option<Buffer>,
    /// Work recorded since the last submission.
    pending: std::cell::Cell<f64>,
    /// $VKLLM_IMAGE_SYNC: wait for each piece of work, timing it.
    sync: bool,
    /// Under `sync`: (submissions, total ms, slowest ms, its GFLOP) since the last report.
    timing: std::cell::Cell<(usize, f64, f64, f64)>,
    /// Activations quantized for the 8-bit products (int8, then scales),
    /// grown as needed.
    q8: std::cell::RefCell<Option<(Buffer, Buffer)>>,
    /// $VKLLM_INT8_IMAGES == "1" (any other value or unset: off): matrix
    /// products use the 8-bit kernels where `Kernels::q8_for` offers one, so
    /// only if the 8-bit path is on for the device (`kernels::q8_enabled`:
    /// accelerated dot product, or $VKLLM_INT8=1 where it is emulated, which
    /// is ~8x slower; $VKLLM_INT8=0 wins). Off by default: images use the
    /// float matmuls. Checked 2026-11-29: no visible regression (mean SSIM
    /// 0.92 vs float).
    q8_images: bool,
    /// Under `sync`: what is being recorded, named in errors.
    stage: std::cell::RefCell<String>,
    /// Bytes of weights uploaded into device memory and, when that was
    /// full, into host memory (see [`Ops::upload_mat`]).
    pub weight_bytes: std::cell::Cell<(u64, u64)>,
}

/// A weight matrix on the device: `m` rows of `k` in format `ty`, with an
/// optional f32 bias.
pub struct Mat {
    /// Weight format.
    pub ty: GgmlType,
    /// Rows (outputs).
    pub m: usize,
    /// Columns (inputs).
    pub k: usize,
    /// Weights in GPU layout.
    pub buf: Buffer,
    /// f32 bias of `m` values.
    pub bias: Option<Buffer>,
}

struct Shape {
    m: usize,
    k: usize,
}

/// f32 slice helper: `n` floats from float offset `off`.
pub fn fs(b: &Buffer, off: usize, n: usize) -> BufferSlice<'_> {
    b.slice(off as u64 * 4, n as u64 * 4)
}

impl Ops {
    /// Creates the pipelines; reads $VKLLM_IMAGE_SYNC and $VKLLM_INT8_IMAGES.
    pub fn new(dev: &Device) -> Result<Ops> {
        use Access::*;
        Ok(Ops {
            k: Kernels::new(dev)?,
            flash: make(dev, "flash_attn", &[Read, Read, Read, Write], size_of::<FlashParams>())?,
            flash_d80: make(dev, "flash_attn_d80", &[Read, Read, Read, Write], size_of::<FlashParams>())?,
            flash_d72: make(dev, "flash_attn_d72", &[Read, Read, Read, Write], size_of::<FlashParams>())?,
            flash_d64: make(dev, "flash_attn_d64", &[Read, Read, Read, Write], size_of::<FlashParams>())?,
            ln_mod: make(dev, "ln_mod", &[Read, Read, Write], size_of::<LnModParams>())?,
            gate_add: make(dev, "gate_add", &[ReadWrite, Read, Read], size_of::<GateAddParams>())?,
            rope_tab: make(dev, "rope_tab", &[ReadWrite, Read], size_of::<RopeTabParams>())?,
            swiglu: make(dev, "swiglu", &[Read, Write], size_of::<SwigluParams>())?,
            ew: make(dev, "ew", &[ReadWrite, Read], size_of::<EwParams>())?,
            gn: make(dev, "group_norm", &[Read, ReadWrite, ReadWrite], size_of::<GnParams>())?,
            gn_apply: make(dev, "group_norm_apply", &[ReadWrite, Read, Read], size_of::<GnApplyParams>())?,
            conv: make(dev, "conv2d", &[Read, Read, Write, Read], size_of::<ConvParams>())?,
            softmax_rows: make(dev, "softmax_rows", &[ReadWrite], size_of::<SoftmaxRowsParams>())?,
            dummy: dev.create_buffer(256, MemoryKind::Device)?,
            staging: None,
            pending: std::cell::Cell::new(0.0),
            sync: std::env::var_os("VKLLM_IMAGE_SYNC").is_some(),
            timing: std::cell::Cell::new((0, 0.0, 0.0, 0.0)),
            stage: std::cell::RefCell::new(String::new()),
            q8: std::cell::RefCell::new(None),
            q8_images: std::env::var("VKLLM_INT8_IMAGES").is_ok_and(|v| v == "1"),
            weight_bytes: std::cell::Cell::new((0, 0)),
            dev: dev.clone(),
        })
    }

    /// Accounts for `flops` of work about to be recorded, first submitting
    /// what is pending if that would exceed SUBMIT_FLOPS.
    pub fn spend(&self, rec: &mut Recorder, flops: f64) -> Result<()> {
        let flops = flops * self.slowdown();
        if self.sync && self.pending.get() > 0.0 {
            let t = std::time::Instant::now();
            rec.submit_and_wait().with_context(|| format!("GPU work failed in {}", self.stage.borrow()))?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (n, total, max, gf) = self.timing.get();
            let slowest = if ms > max { (ms, self.pending.get() / 1e9) } else { (max, gf) };
            self.timing.set((n + 1, total + ms, slowest.0, slowest.1));
            self.pending.set(0.0);
            rec.begin()?;
        }
        if self.pending.get() > 0.0 && self.pending.get() + flops > SUBMIT_FLOPS {
            rec.split()?;
            self.pending.set(0.0);
        }
        self.pending.set(self.pending.get() + flops);
        Ok(())
    }

    /// Under $VKLLM_IMAGE_SYNC, prints the timing of the work since the last report.
    pub fn report(&self, what: &str) {
        if self.sync {
            let (n, total, max, gf) = self.timing.replace((0, 0.0, 0.0, 0.0));
            runlog::note!("{what}: {n} submissions, {total:.0} ms, slowest {max:.0} ms ({gf:.1} GFLOP)");
        }
    }

    /// Under $VKLLM_IMAGE_SYNC, finishes the work recorded so far (naming
    /// the current stage if it fails) and names what is recorded next.
    pub fn stage(&self, rec: &mut Recorder, next: impl FnOnce() -> String) -> Result<()> {
        if self.sync {
            rec.submit_and_wait().with_context(|| format!("GPU work failed in {}", self.stage.borrow()))?;
            self.pending.set(0.0);
            rec.begin()?;
            *self.stage.borrow_mut() = next();
        }
        Ok(())
    }

    /// Under $VKLLM_IMAGE_SYNC, names what is recorded next (while not recording).
    pub fn set_stage(&self, next: impl FnOnce() -> String) {
        if self.sync {
            *self.stage.borrow_mut() = next();
        }
    }

    /// Starts recording (with an empty budget).
    pub fn begin(&self, rec: &mut Recorder) -> Result<()> {
        self.pending.set(0.0);
        rec.begin()
    }

    /// A device buffer of `floats` f32 values (at least one).
    pub fn buffer(&self, floats: usize) -> Result<Buffer> {
        self.dev.create_buffer((floats.max(1) * 4) as u64, MemoryKind::Device)
    }

    /// Uploads a weight matrix (and bias) into device memory, or into host
    /// memory the GPU reads over the bus when the device is full (slow on a
    /// discrete GPU, the same memory on an integrated one).
    pub fn upload_mat(&mut self, rec: &mut Recorder, w: &HostMatrix, bias: Option<&[f32]>) -> Result<Mat> {
        let size = crate::repack::gpu_bytes(w.ty, w.data.len() / w.ty.block_bytes()).max(4) as u64;
        let (dev_bytes, host_bytes) = self.weight_bytes.get();
        let mut buf = match self.dev.create_buffer(size, MemoryKind::Device) {
            Ok(b) => {
                self.weight_bytes.set((dev_bytes + size, host_bytes));
                b
            }
            Err(e) => {
                let b = self.dev.create_buffer(size, MemoryKind::Host).map_err(|_| e)?;
                self.weight_bytes.set((dev_bytes, host_bytes + size));
                b
            }
        };
        upload(&self.dev, rec, &mut self.staging, w.ty, &w.data, &mut buf)?;
        let bias = match bias {
            Some(b) => Some(self.upload_f32(rec, b)?),
            None => None,
        };
        Ok(Mat { ty: w.ty, m: w.m, k: w.k, buf, bias })
    }

    /// Loads the linear layer `name` (`name.weight`, optional `name.bias`;
    /// see [`ModelFiles::linear`] for the formats).
    pub fn load_mat(&mut self, rec: &mut Recorder, files: &ModelFiles, name: &str) -> Result<Mat> {
        let w = files.linear(name).with_context(|| name.to_owned())?;
        let bias_name = format!("{name}.bias");
        let bias = if files.has(&bias_name) { Some(files.f32(&bias_name)?) } else { None };
        self.upload_mat(rec, &w, bias.as_deref())
    }

    /// Uploads the vector tensor `name` (a norm weight, a bias, ...) as f32.
    pub fn norm_vec(&mut self, rec: &mut Recorder, files: &ModelFiles, name: &str) -> Result<Buffer> {
        let v = files.f32(name)?;
        self.upload_f32(rec, &v)
    }

    /// Uploads floats into a new device buffer.
    pub fn upload_f32(&mut self, rec: &mut Recorder, v: &[f32]) -> Result<Buffer> {
        let mut buf = self.buffer(v.len())?;
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        upload(&self.dev, rec, &mut self.staging, GgmlType::F32, &bytes, &mut buf)?;
        Ok(buf)
    }

    /// Writes f32 data into an existing device buffer at float offset `off`.
    pub fn write(&mut self, rec: &mut Recorder, dst: &Buffer, off: usize, v: &[f32]) -> Result<()> {
        let tmp = self.upload_f32(rec, v)?;
        rec.begin()?;
        rec.copy(fs(&tmp, 0, v.len()), fs(dst, off, v.len()))?;
        rec.submit_and_wait()
    }

    /// Reads `n` floats at float offset `off`.
    pub fn read(&self, rec: &mut Recorder, src: &Buffer, off: usize, n: usize) -> Result<Vec<f32>> {
        let rb = self.dev.create_buffer((n * 4) as u64, MemoryKind::Readback)?;
        rec.begin()?;
        rec.copy(fs(src, off, n), rb.whole())?;
        rec.submit_and_wait().with_context(|| format!("GPU work failed in {}", self.stage.borrow()))?;
        let mut out = vec![0f32; n];
        rb.read_f32(0, &mut out)?;
        Ok(out)
    }

    /// `Y[t][y_off..y_off + m] (+)= W · X[t] (+ bias)` for `n` tokens; X rows
    /// are contiguous (`w.k` floats each), Y rows `y_stride` apart.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(&self, rec: &mut Recorder, w: &Mat, x: BufferSlice, y: BufferSlice, n: usize, y_stride: usize, y_off: usize, acc: bool) -> Result<()> {
        // The float formats' matrix kernels read rows in blocks of 8 (`QK` in
        // quant/f32.wgsl), so other row lengths would read past each row (the
        // image encoders pad theirs; `conv` has no such limit).
        anyhow::ensure!(w.ty.block_size() > 1 || w.k % 8 == 0, "matrix rows of {} values: float rows must be a multiple of 8", w.k);
        let bias = w.bias.as_ref().map(|b| b.whole());
        self.matmul_raw(rec, w.ty, w.buf.whole(), w.m, w.k, bias, x, y, n, y_stride, y_off, acc)
    }

    /// [`Ops::matmul`] with any buffer as the weights (e.g. activations as an
    /// f32 matrix of `m` rows of `k`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_raw(
        &self,
        rec: &mut Recorder,
        ty: GgmlType,
        wbuf: BufferSlice,
        m: usize,
        k: usize,
        bias: Option<BufferSlice>,
        x: BufferSlice,
        y: BufferSlice,
        n: usize,
        y_stride: usize,
        y_off: usize,
        acc: bool,
    ) -> Result<()> {
        let w = Shape { m, k };
        let flags = if bias.is_some() { MAT_BIAS } else { 0 } | if acc { MAT_ACCUMULATE } else { 0 };
        let bias = bias.unwrap_or(self.dummy.whole());
        // Token chunks (multiples of the 128-token tile) small enough for one submission.
        let per_tok = 2.0 * (w.m * w.k) as f64;
        let chunk = if n == 1 { 1 } else { (((SUBMIT_FLOPS / (per_tok * self.slowdown())) as usize) / 128 * 128).max(128) };
        let mut t0 = 0;
        while t0 < n {
            let nt = chunk.min(n - t0);
            self.spend(rec, per_tok * nt as f64)?;
            let d_off = crate::repack::scale_offset_words(ty, w.m * w.k / ty.block_size());
            let p = MatParams { m: w.m as u32, k: w.k as u32, n: nt as u32, d_off, y_off: y_off as u32, y_stride: y_stride as u32, flags, b_off: 0 };
            let xs = x.sub((t0 * w.k * 4) as u64, (nt * w.k * 4) as u64);
            let ys = y.sub((t0 * y_stride * 4) as u64, y.size() - (t0 * y_stride * 4) as u64);
            // 8-bit products for images only with $VKLLM_INT8_IMAGES=1 (see `q8_images`).
            let q8 = if self.q8_images { self.k.q8_for(ty, nt as u32, w.k as u32) } else { None };
            match q8 {
                Some(kern) => {
                    let nk = (nt * w.k) as u64;
                    self.reserve_q8(rec, nk)?;
                    let q8 = self.q8.borrow();
                    let (qb, sb) = q8.as_ref().unwrap();
                    let (qs, ss) = (qb.slice(0, nk), sb.slice(0, nk / 32 * 8));
                    self.k.quantize_q8(rec, xs, qs, ss, nt as u32, w.k as u32)?;
                    self.k.matmul_q8(rec, kern, wbuf, p, qs, ss, ys, bias)?;
                }
                None => self.k.matmul(rec, ty, wbuf, p, xs, ys, bias, self.dev.info().subgroup_size)?,
            }
            t0 += nt;
        }
        Ok(())
    }

    /// How much slower than float products work runs: emulated 8-bit
    /// products ($VKLLM_INT8=1 without hardware support) are ~10x slower.
    fn slowdown(&self) -> f64 {
        if self.q8_images && self.k.use_q8 && !self.dev.info().int8_dot.1 { 16.0 } else { 1.0 }
    }

    /// Makes the 8-bit activation scratch hold `values` values. Growing it
    /// first finishes the recorded work, which may still use the old buffers.
    fn reserve_q8(&self, rec: &mut Recorder, values: u64) -> Result<()> {
        if self.q8.borrow().as_ref().is_some_and(|(q, _)| q.size() >= values) {
            return Ok(());
        }
        rec.submit_and_wait()?;
        self.pending.set(0.0);
        rec.begin()?;
        let values = values.next_multiple_of(1 << 20);
        let q = self.dev.create_buffer(values, MemoryKind::Device)?;
        let s = self.dev.create_buffer(values / 32 * 8, MemoryKind::Device)?;
        *self.q8.borrow_mut() = Some((q, s));
        Ok(())
    }

    /// Attention over `[token][head][dim]` layouts with heads 128, 80, 72 or
    /// 64 wide ([`ATTENTION_HEADS`]; see flash_attn.wgsl).
    #[allow(clippy::too_many_arguments)]
    pub fn attention(&self, rec: &mut Recorder, q: BufferSlice, k: BufferSlice, v: BufferSlice, o: BufferSlice, p: FlashParams, head_dim: usize) -> Result<()> {
        let kern = match head_dim {
            128 => &self.flash,
            80 => &self.flash_d80,
            72 => &self.flash_d72,
            64 => &self.flash_d64,
            _ => anyhow::bail!("no attention kernel for head size {head_dim}"),
        };
        let qb = 64u32;
        // Query chunks small enough for one submission.
        let per_q = 4.0 * (p.n_kv as usize * head_dim * p.n_head as usize) as f64;
        let chunk = (((SUBMIT_FLOPS / per_q) as u32) / qb * qb).max(qb);
        let mut p = p;
        let mut q0 = 0;
        while q0 < p.n_q {
            let nq = chunk.min(p.n_q - q0);
            self.spend(rec, per_q * nq as f64)?;
            p.q0 = q0;
            rec.dispatch(kern, &[q, k, v, o], p.bytes(), [nq.div_ceil(qb), p.n_head, 1])?;
            q0 += nq;
        }
        Ok(())
    }

    /// Y = LayerNorm(X) * (1 + MOD[scale_off..]) + MOD[shift_off..], rows of `n` (eps 1e-6).
    #[allow(clippy::too_many_arguments)]
    pub fn ln_mod(&self, rec: &mut Recorder, x: BufferSlice, m: BufferSlice, y: BufferSlice, rows: usize, n: usize, scale_off: usize, shift_off: usize) -> Result<()> {
        self.ln_mod_eps(rec, x, m, y, rows, n, scale_off, shift_off, 1e-6)
    }

    /// [`Ops::ln_mod`] with epsilon `eps`. A LayerNorm with weight w and bias
    /// b is MOD = `[w - 1 | b]`, `scale_off` 0 and `shift_off` n.
    #[allow(clippy::too_many_arguments)]
    pub fn ln_mod_eps(&self, rec: &mut Recorder, x: BufferSlice, m: BufferSlice, y: BufferSlice, rows: usize, n: usize, scale_off: usize, shift_off: usize, eps: f32) -> Result<()> {
        let p = LnModParams { n: n as u32, rows: rows as u32, scale_off: scale_off as u32, shift_off: shift_off as u32, eps };
        rec.dispatch(&self.ln_mod, &[x, m, y], p.bytes(), rows_threads(rows as u64))
    }

    /// `X[t][..n] += MOD[g_off..] * Y[t * y_stride + y_off..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_add(&self, rec: &mut Recorder, x: BufferSlice, y: BufferSlice, m: BufferSlice, n_tok: usize, n: usize, y_stride: usize, y_off: usize, g_off: usize) -> Result<()> {
        let p = GateAddParams { n_tok: n_tok as u32, n: n as u32, y_stride: y_stride as u32, y_off: y_off as u32, g_off: g_off as u32 };
        rec.dispatch(&self.gate_add, &[x, y, m], p.bytes(), groups_1d((n_tok * n) as u64, 256))
    }

    /// Rotates adjacent pairs of every head with the angle table `tab`
    /// (cos for `n_tok` tokens, then sin).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&self, rec: &mut Recorder, x: BufferSlice, tab: BufferSlice, n_tok: usize, n_head: usize, head_dim: usize, stride: usize, off: usize, tab_tokens: usize) -> Result<()> {
        let p = RopeTabParams {
            n_tok: n_tok as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            stride: stride as u32,
            off: off as u32,
            sin_off: (tab_tokens * head_dim / 2) as u32,
        };
        rec.dispatch(&self.rope_tab, &[x, tab], p.bytes(), groups_1d((n_tok * n_head * head_dim / 2) as u64, 256))
    }

    /// `out = silu(gate) * up` for `n_tok` rows whose first `half` values are the
    /// gate and next `half` the up projection (`in_stride` floats per input row,
    /// `out_stride` per output row from `out_off`).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(&self, rec: &mut Recorder, input: BufferSlice, out: BufferSlice, n_tok: usize, half: usize, in_stride: usize, out_stride: usize, out_off: usize) -> Result<()> {
        let p = SwigluParams {
            n_tok: n_tok as u32,
            half: half as u32,
            in_stride: in_stride as u32,
            in_off: 0,
            out_stride: out_stride as u32,
            out_off: out_off as u32,
        };
        rec.dispatch(&self.swiglu, &[input, out], p.bytes(), groups_1d((n_tok * half) as u64, 256))
    }

    /// In-place softmax of `rows` rows of `n` (after scaling by `scale`).
    pub fn softmax_rows(&self, rec: &mut Recorder, x: BufferSlice, rows: usize, n: usize, scale: f32) -> Result<()> {
        let p = SoftmaxRowsParams { n: n as u32, rows: rows as u32, scale };
        rec.dispatch(&self.softmax_rows, &[x], p.bytes(), rows_threads(rows as u64))
    }

    /// In-place SiLU of `n` floats.
    pub fn silu(&self, rec: &mut Recorder, x: BufferSlice, n: usize) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 0, a: 0.0, b: 0.0 };
        rec.dispatch(&self.ew, &[x, self.dummy.whole()], p.bytes(), groups_1d(n as u64, 256))
    }

    /// In-place GELU (exact, erf form) of `n` floats.
    pub fn gelu(&self, rec: &mut Recorder, x: BufferSlice, n: usize) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 4, a: 0.0, b: 0.0 };
        rec.dispatch(&self.ew, &[x, self.dummy.whole()], p.bytes(), groups_1d(n as u64, 256))
    }

    /// In-place GELU, tanh approximation (`gelu_pytorch_tanh`), of `n` floats.
    pub fn gelu_tanh(&self, rec: &mut Recorder, x: BufferSlice, n: usize) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 5, a: 0.0, b: 0.0 };
        rec.dispatch(&self.ew, &[x, self.dummy.whole()], p.bytes(), groups_1d(n as u64, 256))
    }

    /// In-place quick GELU, `x·σ(1.702x)` (CLIP's `quick_gelu`), of `n` floats.
    pub fn gelu_quick(&self, rec: &mut Recorder, x: BufferSlice, n: usize) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 6, a: 0.0, b: 0.0 };
        rec.dispatch(&self.ew, &[x, self.dummy.whole()], p.bytes(), groups_1d(n as u64, 256))
    }

    /// In-place clamp of `n` floats to `[lo, hi]`.
    pub fn clamp(&self, rec: &mut Recorder, x: BufferSlice, n: usize, lo: f32, hi: f32) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 7, a: lo, b: hi };
        rec.dispatch(&self.ew, &[x, self.dummy.whole()], p.bytes(), groups_1d(n as u64, 256))
    }

    /// In-place ReLU of `n` floats.
    pub fn relu(&self, rec: &mut Recorder, x: BufferSlice, n: usize) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 8, a: 0.0, b: 0.0 };
        rec.dispatch(&self.ew, &[x, self.dummy.whole()], p.bytes(), groups_1d(n as u64, 256))
    }

    /// X += a * Y.
    pub fn axpy(&self, rec: &mut Recorder, x: BufferSlice, y: BufferSlice, n: usize, a: f32) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 1, a, b: 0.0 };
        rec.dispatch(&self.ew, &[x, y], p.bytes(), groups_1d(n as u64, 256))
    }

    /// X = a * X + b.
    pub fn affine(&self, rec: &mut Recorder, x: BufferSlice, n: usize, a: f32, b: f32) -> Result<()> {
        let p = EwParams { n: n as u32, mode: 2, a, b };
        rec.dispatch(&self.ew, &[x, self.dummy.whole()], p.bytes(), groups_1d(n as u64, 256))
    }

    /// GroupNorm (eps 1e-6) of channels-last `X[hw][c]` in place, with
    /// gamma/beta in `gb` (`[gamma | beta]`), then SiLU if `silu`.
    /// `stats` needs 2 * groups floats, `part` groups * ceil(hw / 4096).
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm(&self, rec: &mut Recorder, x: &Buffer, gb: &Buffer, stats: &Buffer, part: &Buffer, hw: usize, c: usize, groups: usize, silu: bool) -> Result<()> {
        let chunks = (hw as u32).div_ceil(GN_CHUNK);
        let n = hw * c;
        let mut p = GnParams { hw: hw as u32, c: c as u32, groups: groups as u32, chunk: GN_CHUNK, chunks, mode: 0, finish: 0, eps: 1e-6 };
        let xs = fs(x, 0, n);
        for pass in 0..2 {
            p.mode = pass;
            rec.dispatch(&self.gn, &[xs, stats.whole(), part.whole()], p.bytes(), [chunks, groups as u32, 1])?;
            p.mode = 2;
            p.finish = pass;
            rec.dispatch(&self.gn, &[xs, stats.whole(), part.whole()], p.bytes(), [groups as u32, 1, 1])?;
        }
        let ap = GnApplyParams { n: n as u32, c: c as u32, groups: groups as u32, silu: silu as u32 };
        rec.dispatch(&self.gn_apply, &[xs, stats.whole(), gb.whole()], ap.bytes(), groups_1d(n as u64, 256))
    }

    /// Convolution of channels-last X (h_in x w_in x cin) into Y; weights
    /// `[cout][tap][cin]` f32 with bias. `up` upsamples the input 2x first.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(&self, rec: &mut Recorder, w: &Mat, x: BufferSlice, y: BufferSlice, h_in: usize, w_in: usize, cin: usize, ksize: usize, up: bool) -> Result<()> {
        let (h_out, w_out) = if up { (2 * h_in, 2 * w_in) } else { (h_in, w_in) };
        let n = h_out * w_out;
        let mut p = ConvParams {
            m: w.m as u32,
            k: (ksize * ksize * cin) as u32,
            n: n as u32,
            cin: cin as u32,
            w_out: w_out as u32,
            h_out: h_out as u32,
            ksize: ksize as u32,
            up: up as u32,
            n0: 0,
        };
        let bias = w.bias.as_ref().expect("convolutions have a bias");
        // Pixel chunks (multiples of the 128-pixel tile) small enough for one submission.
        let per_px = 2.0 * (w.m * ksize * ksize * cin) as f64;
        let chunk = (((SUBMIT_FLOPS / per_px) as usize) / 128 * 128).max(128);
        let mut n0 = 0;
        while n0 < n {
            let np = chunk.min(n - n0);
            self.spend(rec, per_px * np as f64)?;
            p.n0 = n0 as u32;
            rec.dispatch(&self.conv, &[w.buf.whole(), x, y, bias.whole()], p.bytes(), [(w.m as u32).div_ceil(128), (np as u32).div_ceil(128), 1])?;
            n0 += np;
        }
        Ok(())
    }

    /// `x += y` over `n` floats.
    pub fn add(&self, rec: &mut Recorder, x: BufferSlice, y: BufferSlice, n: usize) -> Result<()> {
        let p = crate::kernels::AddParams { n: n as u32 };
        rec.dispatch(&self.k.add, &[x, y], p.bytes(), groups_1d(n as u64, 256))
    }

    /// RMS norm of `rows` rows of `n` floats from `x` into `y`, times `w`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(&self, rec: &mut Recorder, x: BufferSlice, w: BufferSlice, y: BufferSlice, rows: usize, n: usize, eps: f32) -> Result<()> {
        let p = crate::kernels::RmsParams { n: n as u32, rows: rows as u32, x_off: 0, eps, add: 0 };
        rec.dispatch(&self.k.rms_norm, &[x, w, y], p.bytes(), rows_threads(rows as u64))
    }

    /// Like [`Ops::rms_norm`], but adds the result into `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_add(&self, rec: &mut Recorder, x: BufferSlice, w: BufferSlice, y: BufferSlice, rows: usize, n: usize, eps: f32) -> Result<()> {
        let p = crate::kernels::RmsParams { n: n as u32, rows: rows as u32, x_off: 0, eps, add: 1 };
        rec.dispatch(&self.k.rms_norm, &[x, w, y], p.bytes(), rows_threads(rows as u64))
    }
}
