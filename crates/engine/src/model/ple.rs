//! Gemma 4 E2B/E4B per-layer embeddings, following llama.cpp's
//! `src/models/gemma4.cpp` (`build_inp_per_layer`, `project_per_layer_inputs`
//! and the end of each layer).
//!
//! Every layer l has an extra input per token, `w` = `n_embd_per_layer`
//! (256) wide:
//!
//! `inp[l] = rms_norm(P_l · x0; eps · n_embd) · norm / √2 + T[token][l] · √w / √2`
//!
//! where x0 is the token's input embedding (scaled by √n_embd; an image's
//! embedding row as it is), `P_l` rows `l·w..` of `per_layer_model_proj`,
//! `norm` is `per_layer_proj_norm` and `T` the `per_layer_token_embd` table
//! (2.3 GB for E4B), read on the host from the memory-mapped file: row 0
//! (the padding token) for positions that hold an image's embeddings, as
//! llama.cpp does for embedding batches. Hugging Face scales the projection
//! by 1/√n_embd before the norm; llama.cpp folds that into the epsilon.
//!
//! After the layer's feed-forward residual, `x += post_norm(proj · (gelu(inp_gate · x) * inp[l]))`
//! (`inp_gate`: n_embd → w, `proj`: w → n_embd), then the layer's output scale.
//!
//! Each device computes the inputs of its own layers at the start of its
//! pass: the first device from its input rows, the others from a copy of
//! x0 the host writes next to the table rows.

use super::*;

/// One layer's weights for its per-layer input.
pub(super) struct LayerPle {
    /// `inp_gate`: n_embd → w.
    pub gate: Tensor,
    /// `proj`: w → n_embd.
    pub proj: Tensor,
    /// `post_norm`, on the projection before it is added.
    pub post_norm: Tensor,
}

/// A device's per-layer inputs.
pub(super) struct PerLayer {
    /// The rows of `per_layer_model_proj` for this device's layers: n_embd → n_local·w.
    proj: Tensor,
    /// `per_layer_proj_norm` / √2.
    norm: Tensor,
    /// Host: x0, `[token][n_embd]` (devices after the first).
    x0: Option<Buffer>,
    /// Host: the table rows of this device's layers, `[token][layer][w]`, times √w / √2.
    tab: Buffer,
    /// The projections, `[token][layer][w]`.
    projected: Buffer,
    /// The inputs, `[token][layer][w]`.
    pub inp: Buffer,
    /// First layer of this device.
    l0: usize,
    n_local: usize,
    w: usize,
}

/// Takes layer `l`'s per-layer input weights out of `tensors`, if the model has them.
pub(super) fn layer(hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>) -> Result<Option<LayerPle>> {
    if hp.n_embd_per_layer == 0 {
        return Ok(None);
    }
    let w = |n: &str| format!("blk.{l}.{n}");
    let p = LayerPle {
        gate: need_tensor(tensors, &w("inp_gate.weight"))?,
        proj: need_tensor(tensors, &w("proj.weight"))?,
        post_norm: need_tensor(tensors, &w("post_norm.weight"))?,
    };
    let (we, e) = (hp.n_embd_per_layer, hp.n_embd);
    ensure!(
        p.gate.k as usize == e && tensor_rows(&p.gate) == we && p.proj.k as usize == we && tensor_rows(&p.proj) == e,
        "layer {l}: unexpected per-layer input shapes"
    );
    ensure!(p.post_norm.ty == GgmlType::F32, "layer {l}: post_norm must be F32");
    Ok(Some(p))
}

/// Uploads one tensor (all of `t`, which may be a row range of a file
/// tensor) to `dev`, in row chunks within the binding limit.
fn upload_info(dev: &Device, gguf: &GgufFile, t: &TensorInfo) -> Result<Tensor> {
    let p = plan_tensor(t, ChunkLimits::for_device(dev)?)?;
    let sizes: Vec<u64> = p.chunks.iter().map(|c| c.2).collect();
    let mut bufs = dev.create_buffers(&sizes, MemoryKind::Device)?.into_iter();
    let mut rec = dev.recorder()?;
    let mut staging = None;
    let data = gguf.tensor_data(t);
    let row_bytes = t.row_bytes() as usize;
    let row_blocks = p.k as usize / p.ty.block_size();
    let mut chunks = Vec::new();
    for &(row0, rows, _) in &p.chunks {
        let mut buf = bufs.next().unwrap();
        let s = &data[row0 as usize * row_bytes..(row0 + rows) as usize * row_bytes];
        upload(dev, &mut rec, &mut staging, p.ty, s, &mut buf).with_context(|| format!("uploading {}", t.name))?;
        chunks.push(Chunk { buf, row0, rows, d_off: repack::scale_offset_words(p.ty, row_blocks * rows as usize) });
    }
    Ok(Tensor { ty: p.ty, k: p.k, rows_per_expert: 0, chunks, stream: None })
}

/// The per-layer inputs of the device holding `layers`, if the model has them.
pub(super) fn build(dev: &Device, gguf: &GgufFile, hp: &HParams, layers: Range<usize>, first: bool, n_batch: usize) -> Result<Option<PerLayer>> {
    let w = hp.n_embd_per_layer;
    if w == 0 || layers.is_empty() {
        return Ok(None);
    }
    let (e, n_local) = (hp.n_embd, layers.len());
    let all = tensor_info(gguf, "per_layer_model_proj.weight")?;
    ensure!(
        all.row_len() as usize == e && all.n_rows() as usize == hp.n_layer * w,
        "per_layer_model_proj is {:?}, expected [{e}, {}]",
        all.dims,
        hp.n_layer * w
    );
    let mut mine = all.clone();
    mine.dims[1] = (n_local * w) as u64;
    mine.offset += (layers.start * w) as u64 * all.row_bytes();
    let proj = upload_info(dev, gguf, &mine)?;

    let nt = tensor_info(gguf, "per_layer_proj_norm.weight")?;
    ensure!(nt.n_elements() as usize == w, "per_layer_proj_norm holds {} values, expected {w}", nt.n_elements());
    let mut v = vec![0f32; w];
    gguf::dequant::dequantize(nt.ty, gguf.tensor_data(nt), &mut v)?;
    let bytes: Vec<u8> = v.iter().flat_map(|x| (x / 2f32.sqrt()).to_le_bytes()).collect();
    let mut nbuf = dev.create_buffer(bytes.len() as u64, MemoryKind::Device)?;
    upload(dev, &mut dev.recorder()?, &mut None, GgmlType::F32, &bytes, &mut nbuf)?;
    let norm = Tensor { ty: GgmlType::F32, k: w as u32, rows_per_expert: 0, chunks: vec![Chunk { buf: nbuf, row0: 0, rows: 1, d_off: 0 }], stream: None };

    let table = tensor_info(gguf, "per_layer_token_embd.weight")?;
    ensure!(
        table.row_len() as usize == hp.n_layer * w && table.n_rows() as usize == hp.n_vocab,
        "per_layer_token_embd is {:?}, expected [{}, {}]",
        table.dims,
        hp.n_layer * w,
        hp.n_vocab
    );
    ensure!(gguf::dequant::supported(table.ty) && w % table.ty.block_size() == 0, "per_layer_token_embd type {} is not supported", table.ty);

    let f = 4u64;
    let rows = (n_batch * n_local * w) as u64 * f;
    let x0 = if first { None } else { Some(dev.create_buffer(n_batch as u64 * e as u64 * f, MemoryKind::Host)?) };
    Ok(Some(PerLayer {
        proj,
        norm,
        x0,
        tab: dev.create_buffer(rows, MemoryKind::Host)?,
        projected: dev.create_buffer(rows, MemoryKind::Device)?,
        inp: dev.create_buffer(rows, MemoryKind::Device)?,
        l0: layers.start,
        n_local,
        w,
    }))
}

/// Bytes of device memory [`build`] takes for `n_local` layers.
pub(super) fn device_bytes(hp: &HParams, n_local: usize, n_batch: usize) -> u64 {
    let w = hp.n_embd_per_layer;
    if w == 0 {
        return 0;
    }
    // The projection rows (BF16 in Ollama's files), and two [token][layer][w] buffers.
    (n_local * w * hp.n_embd * 2 + 2 * n_batch * n_local * w * 4) as u64
}

impl PerLayer {
    /// Host x0 buffer (devices after the first).
    pub(super) fn x0_mut(&mut self) -> Option<&mut Buffer> {
        self.x0.as_mut()
    }

    /// Whether this device reads x0 from its input rows (the first device).
    pub(super) fn x0_is_none(&self) -> bool {
        self.x0.is_none()
    }

    /// Records the inputs of this device's layers for `n` tokens; `x` holds
    /// their input rows on the first device (`scratch`, n·n_embd floats, takes
    /// the host's copy on the others).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_inputs(
        &self,
        rec: &mut Recorder,
        k: &Kernels,
        dummy: &Buffer,
        q8: Option<&(Buffer, Buffer)>,
        sg: u32,
        x: &Buffer,
        scratch: &Buffer,
        n: usize,
        hp: &HParams,
    ) -> Result<()> {
        let f = 4u64;
        let e = hp.n_embd;
        let src = match &self.x0 {
            Some(h) => {
                let b = (n * e) as u64 * f;
                rec.copy(h.slice(0, b), scratch.slice(0, b))?;
                scratch
            }
            None => x,
        };
        let width = self.n_local * self.w;
        Shard::matmul(rec, k, dummy, q8, sg, &self.proj, src, &self.projected, n, width, None, false)?;
        let b = (n * width) as u64 * f;
        rec.copy(self.tab.slice(0, b), self.inp.slice(0, b))?;
        Shard::rms_add(rec, k, &self.projected, &self.norm, &self.inp, n * self.n_local, self.w, hp.rms_eps * e as f32)
    }

    /// Records `x += post_norm(proj · (gelu(gate · x) * inp[li]))` for local
    /// layer `li` over `n` rows of `x`, which are rows `row0..` of the batch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_layer(
        &self,
        rec: &mut Recorder,
        k: &Kernels,
        dummy: &Buffer,
        q8: Option<&(Buffer, Buffer)>,
        sg: u32,
        p: &LayerPle,
        act: &Act,
        li: usize,
        n: usize,
        row0: usize,
        hp: &HParams,
    ) -> Result<()> {
        let (w, e) = (self.w, hp.n_embd);
        Shard::matmul(rec, k, dummy, q8, sg, &p.gate, &act.x, &act.gate, n, w, None, false)?;
        let stride = self.n_local * w;
        let mp = PleMulParams { n_tok: n as u32, w: w as u32, stride: stride as u32, off: (row0 * stride + li * w) as u32 };
        rec.dispatch(&k.ple_mul, &[act.gate.whole(), self.inp.whole()], mp.bytes(), groups_1d((n * w) as u64, 256))?;
        Shard::matmul(rec, k, dummy, q8, sg, &p.proj, &act.gate, &act.cur, n, e, None, false)?;
        Shard::rms_add(rec, k, &act.cur, &p.post_norm, &act.x, n, e, hp.rms_eps)
    }
}

impl Model {
    /// Writes device `i`'s per-layer input rows for `tokens` at cache slots
    /// from `pos0` (and, on devices after the first, their x0 rows).
    pub(super) fn fill_per_layer(&mut self, i: usize, tokens: &[u32], pos0: usize) -> Result<()> {
        let Some(pl) = self.shards[i].ple.as_ref() else { return Ok(()) };
        let (l0, n_local, w) = (pl.l0, pl.n_local, pl.w);
        let table = tensor_info(&self.gguf, "per_layer_token_embd.weight")?.clone();
        let data = self.gguf.tensor_data(&table);
        let (rb, bs, bb) = (table.row_bytes() as usize, table.ty.block_size(), table.ty.block_bytes());
        let (from, to) = (l0 * w / bs * bb, (l0 + n_local) * w / bs * bb);
        let scale = (w as f32).sqrt() / 2f32.sqrt();
        let width = n_local * w;
        let n = tokens.len();
        let pl = self.shards[i].ple.as_mut().unwrap();
        let out = &mut pl.tab.mapped_mut().context("per-layer table buffer is not mapped")?[..n * width * 4];
        let fill = |t: usize, dst: &mut [u8]| -> Result<()> {
            // Image and audio positions read the padding token's row.
            let tok = if tokens[t] == IMAGE_EMBD { 0 } else { tokens[t] as usize };
            let mut v = vec![0f32; width];
            gguf::dequant::dequantize(table.ty, &data[tok * rb + from..tok * rb + to], &mut v)?;
            for (d, x) in dst.chunks_exact_mut(4).zip(&v) {
                d.copy_from_slice(&(x * scale).to_le_bytes());
            }
            Ok(())
        };
        // A prompt's rows are scattered over the table: read them on several
        // threads so that reads from disk overlap.
        let threads = std::thread::available_parallelism().map_or(4, |c| c.get()).min(16);
        let per = n.div_ceil(threads).max(32);
        std::thread::scope(|sc| -> Result<()> {
            let jobs: Vec<_> = out
                .chunks_mut(per * width * 4)
                .enumerate()
                .map(|(j, part)| {
                    let fill = &fill;
                    sc.spawn(move || -> Result<()> {
                        for (r, dst) in part.chunks_exact_mut(width * 4).enumerate() {
                            fill(j * per + r, dst)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for j in jobs {
                j.join().map_err(|_| anyhow::anyhow!("a per-layer table reader thread panicked"))??;
            }
            Ok(())
        })?;
        pl.tab.flush(0, (n * width * 4) as u64)?;
        if i > 0 {
            let e = self.hp.n_embd;
            let x0 = self.shards[i].ple.as_mut().unwrap().x0_mut().context("no x0 buffer")?;
            let mem = &mut x0.mapped_mut().context("x0 buffer is not mapped")?[..n * e * 4];
            embed_rows(&self.gguf, &self.embd, self.images.as_ref(), self.hp.embd_scale, tokens, pos0, mem, e)?;
            x0.flush(0, (n * e * 4) as u64)?;
        }
        Ok(())
    }
}
