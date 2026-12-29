//! Speculative decoding with Gemma 4's multi-token-prediction draft model
//! (GGUF arch `gemma4-assistant`, shipped by Ollama as the manifest's
//! `image.draft` layer), following llama.cpp's `gemma4-assistant.cpp` and the
//! `draft_mtp` path of `common/speculative.cpp`.
//!
//! The draft model is small (4 layers, 1024 wide and ~470M parameters for
//! 26B and 31B, 256 wide for E4B) and has no key/value projections: its
//! sliding-window layers attend over the main model's last sliding-window
//! layer's cache, its global layer over the main model's last global
//! layer's cache (for E2B/E4B, whose last layers reuse earlier layers'
//! caches, the layers that hold those), so it lives on the main model's last
//! device. One draft step takes the main model's token embedding of the
//! previous token (× √n_embd of the main model) concatenated with a hidden
//! state (the main model's final-normed hidden state for the first step, the
//! draft's own projected state `h_next` after that), projects it to the
//! draft's width, runs the 4 layers with queries rotated at one fixed
//! position (the position the first drafted token will take; every draft
//! step reuses it), and picks the next token from its own tied embedding (no
//! softcap). `h_next = post_projection(output_norm(x))`.
//!
//! The main model then runs the previous token plus the drafts in one batch;
//! each row's candidates are sampled as usual, drafts are accepted while
//! they equal the main model's own pick at the row before, and the cache is
//! cut back past the first rejected one (see `generate`).

use super::*;

/// Most tokens drafted per step.
pub const MAX_DRAFT: usize = 8;

/// Floats from one verified row's logits to the next: the vocabulary,
/// rounded up so each row starts at a binding offset any device allows.
pub(super) fn logits_stride(n_vocab: usize) -> usize {
    n_vocab.next_multiple_of(64)
}

/// VRAM to keep free on the last device for the draft model at `path` (see
/// [`LoadOptions::draft`]): its weights, ~5% for layout, and its buffers
/// (64 MiB, or a DSpark draft's KV cache and scratch for a context of
/// `n_ctx` and batches of `n_batch`); 0 for `None`.
pub(super) fn reserve_bytes(path: Option<&std::path::Path>, n_ctx: usize, n_batch: usize) -> u64 {
    let Some(p) = path else { return 0 };
    let Ok(m) = std::fs::metadata(p) else { return 0 };
    let buffers = GgufFile::open(p).ok().and_then(|g| spark::buffer_bytes(&g, n_ctx, n_batch)).unwrap_or(64 << 20);
    m.len() + m.len() / 20 + buffers
}

/// Whether the draft model at `path` is a DSpark draft (GGUF arch
/// `dflash`), which reads the main model's states from layers across the
/// model, so that it runs only with every layer on the last device.
pub(super) fn is_spark(path: Option<&std::path::Path>) -> bool {
    path.and_then(|p| GgufFile::open(p).ok()).is_some_and(|g| g.get_str("general.architecture") == Some("dflash"))
}

struct DraftLayer {
    attn_norm: Tensor,
    wq: Tensor,
    q_norm: Tensor,
    wo: Tensor,
    post_attn_norm: Tensor,
    ffn_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    post_ffn_norm: Tensor,
    out_scale: f32,
    /// Index of the main model's layer (on the last shard) whose cache it reads.
    src: usize,
    head_dim: usize,
    n_kv: usize,
}

pub(crate) struct Draft {
    layers: Vec<DraftLayer>,
    pre_proj: Tensor,
    post_proj: Tensor,
    out_norm: Tensor,
    /// The draft's own token embedding, used as its (tied) output head.
    head: Tensor,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    /// Width of the main model (and of `h`).
    backbone: usize,
    eps: f32,
    /// [main embedding × √backbone ; h], written by the host and the GPU.
    xh: Buffer,
    x: Buffer,
    cur: Buffer,
    q: Buffer,
    att: Buffer,
    part: Buffer,
    ml_off: u64,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    /// Logits of the main model's rows when verifying drafts.
    vlogits: Buffer,
    h: Buffer,
    top_a: Buffer,
    top_b: Buffer,
    /// Per verified row: the TOP_K_MAX best (value bits, token) pairs.
    top_out: Buffer,
    split_len: usize,
}

/// Uploads the named tensors of `gguf` to `dev` (whole tensors, row chunks
/// within the binding limit), as `Shard::create` does for the main model.
pub(super) fn load_tensors(dev: &Device, gguf: &GgufFile, names: &[String]) -> Result<Vec<(String, Tensor)>> {
    let limits = ChunkLimits::for_device(dev)?;
    let plans: Vec<Planned> = names.iter().map(|n| plan_tensor(tensor_info(gguf, n)?, limits)).collect::<Result<_>>()?;
    let sizes: Vec<u64> = plans.iter().flat_map(|p| p.chunks.iter().map(|c| c.2)).collect();
    let mut bufs = dev.create_buffers(&sizes, MemoryKind::Device)?.into_iter();
    let mut rec = dev.recorder()?;
    let mut staging: Option<Buffer> = None;
    let mut out = Vec::with_capacity(plans.len());
    for p in plans {
        let src = tensor_info(gguf, &p.name)?;
        let data = gguf.tensor_data(src);
        let row_bytes = src.row_bytes() as usize;
        let row_blocks = (p.k as usize) / p.ty.block_size();
        let mut chunks = Vec::new();
        for &(row0, rows, _) in &p.chunks {
            let mut buf = bufs.next().unwrap();
            let s = &data[row0 as usize * row_bytes..(row0 + rows) as usize * row_bytes];
            upload(dev, &mut rec, &mut staging, p.ty, s, &mut buf).with_context(|| format!("uploading {}", p.name))?;
            chunks.push(Chunk { buf, row0, rows, d_off: repack::scale_offset_words(p.ty, row_blocks * rows as usize) });
        }
        out.push((p.name.clone(), Tensor { ty: p.ty, k: p.k, rows_per_expert: p.rows_per_expert, chunks, stream: None }));
    }
    Ok(out)
}

impl Draft {
    /// The logits of the last draft step.
    pub(super) fn logits(&self) -> &Buffer {
        &self.logits
    }
}

impl Model {
    /// Whether a draft model (Gemma 4's, or a DSpark one, see `spark`) or a
    /// multi-token prediction head (Nemotron 3.5's and Qwen 3.5/3.6's, see
    /// `mtp`) is loaded for speculative decoding.
    pub fn has_draft(&self) -> bool {
        self.draft.is_some() || self.has_nextn() || self.has_spark()
    }

    /// Most tokens that can be drafted per step: [`MAX_DRAFT`],
    /// [`MTP_MAX_DRAFT`] with a multi-token prediction head, or a DSpark
    /// block's (7 for Inkling 2, 8 for Ergo).
    pub fn max_draft(&self) -> usize {
        match self.shards.last().and_then(|s| s.spark.as_ref()) {
            Some(sp) => sp.max_draft(),
            None if self.has_nextn() => MTP_MAX_DRAFT,
            None => MAX_DRAFT,
        }
    }

    /// Loads a draft model onto the last device: Gemma 4's
    /// (`gemma4-assistant` GGUF), or Inkling 2's or Ergo's (`dflash`, see `spark`).
    pub fn load_draft(&mut self, path: &std::path::Path) -> Result<()> {
        ensure!(self.draft_room, "it doesn't fit beside the model in VRAM, so no room was kept for it");
        let gguf = GgufFile::open(path)?;
        let arch = gguf.get_str("general.architecture").unwrap_or_default().to_owned();
        runlog::record!("loading the draft model ({arch})");
        if arch == "dflash" {
            return self.load_spark(&gguf);
        }
        ensure!(arch == "gemma4-assistant", "draft model architecture is {arch}, expected gemma4-assistant or dflash");
        ensure!(self.hp.arch == Arch::Gemma4, "the gemma4-assistant draft needs a Gemma 4 model");
        let key = |k: &str| format!("gemma4-assistant.{k}");
        let u = |k: &str| gguf.get_u64(&key(k)).with_context(|| format!("draft model is missing {}", key(k))).map(|v| v as usize);
        let n_layer = u("block_count")?;
        let n_embd = u("embedding_length")?;
        let n_ff = u("feed_forward_length")?;
        let n_head = u("attention.head_count")?;
        let backbone = u("embedding_length_out")?;
        ensure!(backbone == self.hp.n_embd, "draft model is for a {backbone}-wide model, this one is {}", self.hp.n_embd);
        let eps = gguf.get_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let swa: Vec<bool> = match gguf.get_array(&key("attention.sliding_window_pattern")) {
            Some(gguf::Array::Bool(v)) => v.clone(),
            _ => bail!("draft model has no sliding_window_pattern"),
        };
        ensure!(swa.len() == n_layer, "bad draft sliding_window_pattern");

        // The main model's last sliding-window and last global layers, on the
        // last device; for E2B/E4B, whose last layers reuse earlier layers'
        // caches, the layers that hold those caches (as llama.cpp maps them).
        let main_n = self.hp.n_layer;
        let last_swa = (0..main_n).rev().find(|&l| self.hp.attn(l).window > 0).context("main model has no sliding-window layer")?;
        let last_global = (0..main_n).rev().find(|&l| self.hp.attn(l).window == 0).context("main model has no global layer")?;
        let (last_swa, last_global) = (self.hp.kv_source(last_swa), self.hp.kv_source(last_global));
        let shard = self.shards.last_mut().unwrap();
        let first = shard.info.layers.start;
        ensure!(
            last_swa >= first && last_global >= first,
            "the draft model reads layers {last_swa} and {last_global}, which aren't on the last device (it holds {first}..)"
        );

        let dev = shard.dev.clone();
        let mut names = vec![
            "nextn.pre_projection.weight".to_owned(),
            "nextn.post_projection.weight".to_owned(),
            "output_norm.weight".to_owned(),
            "token_embd.weight".to_owned(),
        ];
        let per = [
            "attn_norm.weight", "attn_q.weight", "attn_q_norm.weight", "attn_output.weight", "post_attention_norm.weight",
            "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "post_ffw_norm.weight",
        ];
        for l in 0..n_layer {
            names.extend(per.iter().map(|n| format!("blk.{l}.{n}")));
        }
        let mut tensors = load_tensors(&dev, &gguf, &names)?;
        let mut take = |name: &str| -> Result<Tensor> {
            let i = tensors.iter().position(|(n, _)| n == name).with_context(|| format!("draft is missing {name}"))?;
            Ok(tensors.swap_remove(i).1)
        };
        let mut layers = Vec::with_capacity(n_layer);
        let mut max_q = 0;
        for l in 0..n_layer {
            let w = |n: &str| format!("blk.{l}.{n}");
            let src = if swa[l] { last_swa } else { last_global };
            let a = self.hp.attn(src);
            let wq = take(&w("attn_q.weight"))?;
            let q_rows: u32 = wq.chunks.iter().map(|c| c.rows).sum();
            ensure!(q_rows as usize == n_head * a.head_dim, "draft layer {l}: {q_rows} query rows, expected {} heads of {}", n_head, a.head_dim);
            ensure!(n_head % a.n_head_kv == 0, "draft has {n_head} query heads, not a multiple of the {} key/value heads it reads", a.n_head_kv);
            max_q = max_q.max(q_rows as usize);
            let out_scale = match gguf.tensor(&w("layer_output_scale.weight")) {
                Some(ti) => {
                    let mut v = vec![0f32; ti.n_elements() as usize];
                    gguf::dequant::dequantize(ti.ty, gguf.tensor_data(ti), &mut v)?;
                    v[0]
                }
                None => 1.0,
            };
            layers.push(DraftLayer {
                attn_norm: take(&w("attn_norm.weight"))?,
                wq,
                q_norm: take(&w("attn_q_norm.weight"))?,
                wo: take(&w("attn_output.weight"))?,
                post_attn_norm: take(&w("post_attention_norm.weight"))?,
                ffn_norm: take(&w("ffn_norm.weight"))?,
                gate: take(&w("ffn_gate.weight"))?,
                up: take(&w("ffn_up.weight"))?,
                down: take(&w("ffn_down.weight"))?,
                post_ffn_norm: take(&w("post_ffw_norm.weight"))?,
                out_scale,
                src: src - first,
                head_dim: a.head_dim,
                n_kv: a.n_head_kv,
            });
        }
        let pre_proj = take("nextn.pre_projection.weight")?;
        let post_proj = take("nextn.post_projection.weight")?;
        let out_norm = take("output_norm.weight")?;
        let head = take("token_embd.weight")?;
        ensure!(pre_proj.k as usize == 2 * backbone, "draft pre-projection reads {} values, expected {}", pre_proj.k, 2 * backbone);

        let f = 4u64;
        let n_vocab = self.hp.n_vocab as u64;
        let split_len = 256usize.max(self.n_ctx.div_ceil(64));
        let max_splits = self.n_ctx.div_ceil(split_len) as u64;
        let align = dev.info().min_storage_offset_alignment;
        let ml_off = (max_splits * max_q as u64 * f).div_ceil(align) * align;
        let rows = (MAX_DRAFT + 1) as u64;
        let sizes = [
            2 * backbone as u64 * f,                       // xh
            n_embd as u64 * f,                             // x
            n_embd as u64 * f,                             // cur
            max_q as u64 * f,                              // q
            max_q as u64 * f,                              // att
            ml_off + max_splits * n_head as u64 * 2 * f,   // part
            n_ff as u64 * f,                               // gate
            n_ff as u64 * f,                               // up
            n_vocab * f,                                   // logits
            rows * logits_stride(n_vocab as usize) as u64 * f, // vlogits
            backbone as u64 * f,                           // h
        ];
        let mut b = dev.create_buffers(&sizes[1..], MemoryKind::Device)?.into_iter();
        let xh = dev.create_buffer(sizes[0], MemoryKind::Host)?;
        let topk = topk_scratch_bytes(self.hp.n_vocab as u32, TOP_K_MAX as u32);
        self.draft = Some(Draft {
            layers,
            pre_proj,
            post_proj,
            out_norm,
            head,
            n_embd,
            n_ff,
            n_head,
            backbone,
            eps,
            xh,
            x: b.next().unwrap(),
            cur: b.next().unwrap(),
            q: b.next().unwrap(),
            att: b.next().unwrap(),
            part: b.next().unwrap(),
            ml_off,
            gate: b.next().unwrap(),
            up: b.next().unwrap(),
            logits: b.next().unwrap(),
            vlogits: b.next().unwrap(),
            h: b.next().unwrap(),
            top_a: dev.create_buffer(topk, MemoryKind::Device)?,
            top_b: dev.create_buffer(topk, MemoryKind::Device)?,
            top_out: dev.create_buffer(rows * TOP_K_MAX as u64 * 8, MemoryKind::Readback)?,
            split_len,
        });
        Ok(())
    }

    /// Runs `tokens` (at most `MAX_DRAFT + 1`) through the main model at the
    /// end of the cache and returns each row's `k` best (token, logit) pairs
    /// (no penalties), keeping the final-normed hidden states on the last
    /// device for [`Model::draft_seed`].
    pub fn verify_rows(&mut self, tokens: &[u32], k: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        self.check_tokens(tokens)?;
        let n = tokens.len();
        ensure!(n <= MAX_DRAFT + 1 && n <= self.n_batch, "too many rows to verify ({n})");
        ensure!(!self.has_spark() || n <= spark::MAX_ROWS, "too many rows to verify ({n})");
        ensure!((1..=TOP_K_MAX).contains(&k), "top-k of {k} is out of range");
        if self.has_nextn() {
            return self.nextn_verify(tokens, k);
        }
        let pos0 = self.cache.len();
        self.forward_mode(tokens, pos0, true, None, 0)?;
        self.cache.extend_from_slice(tokens);
        let _step = quiet::step();
        let n_vocab = self.hp.n_vocab;
        let softcap = self.hp.logit_softcap;
        let e = self.hp.n_embd;
        let d = self.draft.as_ref();
        let sh = self.shards.last_mut().unwrap();
        let sg = sh.sg();
        let Shard { rec, act, output, dummy, kernels: kr, spark, top, .. } = sh;
        // The logits and top-k scratch: the draft model's, or the DSpark
        // draft's rows with the shard's top-k scratch.
        let (vlogits, top_a, top_b, top_out) = match (d, spark.as_ref(), top.as_ref()) {
            (Some(d), _, _) => (&d.vlogits, &d.top_a, &d.top_b, &d.top_out),
            (None, Some(sp), Some(tb)) => (&sp.vlogits, &tb.a, &tb.b, &sp.vtop_out),
            _ => bail!("no draft model"),
        };
        let out = output.as_ref().unwrap();
        rec.begin()?;
        // act.cur holds the n final-normed rows (forward_mode with `hidden`).
        let stride = logits_stride(n_vocab);
        Shard::matmul(rec, kr, dummy, None, sg, out, &act.cur, vlogits, n, stride, None, false)?;
        if softcap > 0.0 {
            let sp = ScaleParams { n: (n * stride) as u32, s: 1.0, cap: softcap };
            rec.dispatch(&kr.scale, &[vlogits.slice(0, (n * stride) as u64 * 4)], sp.bytes(), groups_1d((n * stride) as u64, 256))?;
        }
        let bytes = k as u64 * 8;
        for r in 0..n {
            let row = vlogits.slice((r * stride) as u64 * 4, n_vocab as u64 * 4);
            let in_a = kr.top_k(rec, row, n_vocab as u32, k as u32, top_a.whole(), top_b.whole())?;
            let src = if in_a { top_a } else { top_b };
            rec.copy(src.slice(0, bytes), top_out.slice(r as u64 * bytes, bytes))?;
        }
        rec.submit_and_wait()?;
        let _ = e;
        let mut raw = vec![0u32; 2 * k * n];
        // SAFETY: plain u32 data viewed as bytes.
        top_out.read(0, unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, raw.len() * 4) })?;
        Ok(raw
            .chunks_exact(2 * k)
            .map(|row| row.chunks_exact(2).filter(|p| p[1] < n_vocab as u32).map(|p| (p[1], f32::from_bits(p[0]))).collect())
            .collect())
    }

    /// Starts drafting from row `row` of the last `verify_rows` batch: its
    /// final-normed hidden state becomes the draft model's `h`.
    pub fn draft_seed(&mut self, row: usize) -> Result<()> {
        if self.has_nextn() {
            return self.nextn_seed(row);
        }
        // The DSpark draft reads the main model's states from its own cache.
        if self.has_spark() {
            return Ok(());
        }
        let e = self.hp.n_embd as u64 * 4;
        let d = self.draft.as_ref().context("no draft model")?;
        let sh = self.shards.last_mut().unwrap();
        sh.rec.begin()?;
        sh.rec.copy(sh.act.cur.slice(row as u64 * e, e), d.xh.slice(e, e))?;
        sh.rec.submit_and_wait()
    }

    /// One draft step: the token after `tok`, given the current `h`, with
    /// queries at position `pos` (the cache length when the round started);
    /// leaves the draft's `h_next` as the next `h`.
    pub fn draft_next(&mut self, tok: u32, pos: usize) -> Result<u32> {
        if self.has_nextn() {
            return self.nextn_next(tok, pos);
        }
        ensure!(!self.has_spark(), "the DSpark draft drafts a block at a time (draft_block)");
        let _step = quiet::step();
        let be = self.hp.n_embd;
        // Main model's embedding of `tok`, scaled as its input is.
        {
            let data = self.gguf.tensor_data(&self.embd);
            let rb = self.embd.row_bytes() as usize;
            gguf::dequant::dequantize(self.embd.ty, &data[tok as usize * rb..(tok as usize + 1) * rb], &mut self.embd_row)?;
            let d = self.draft.as_mut().context("no draft model")?;
            let sc = (be as f32).sqrt();
            let v: Vec<f32> = self.embd_row.iter().map(|x| x * sc).collect();
            d.xh.write_f32(0, &v)?;
        }
        let hp_rope = self.hp.rope_mode;
        let d = self.draft.as_ref().unwrap();
        let sh = self.shards.last_mut().unwrap();
        let sg = sh.sg();
        let mscale = sh.rope_mscale;
        let Shard { rec, layers: main_layers, dummy, kernels: kr, rope_tables, .. } = sh;
        let f = 4u64;
        let (e, ff) = (d.n_embd, d.n_ff);
        rec.begin()?;
        Shard::matmul(rec, kr, dummy, None, sg, &d.pre_proj, &d.xh, &d.x, 1, e, None, false)?;
        for l in &d.layers {
            let ml = &main_layers[l.src];
            let (hd, n_kv) = (l.head_dim, l.n_kv);
            let qd = d.n_head * hd;
            Shard::rms(rec, kr, &d.x, 0, &l.attn_norm, &d.cur, 1, e, d.eps)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.wq, &d.cur, &d.q, 1, qd, None, false)?;
            // Query norm and RoPE only (no keys: the cache is the main model's).
            let qp = QkRopeParams {
                n_tok: 1,
                n_head: d.n_head as u32,
                n_kv: 0,
                head_dim: hd as u32,
                n_rot: ml.attn.n_rot as u32,
                pos0: pos as u32,
                mode: hp_rope,
                mscale,
                ctx: ml.cache_len,
                norm: 1,
                eps: d.eps,
                vnorm: 0,
            };
            rec.dispatch(
                &kr.qk_rope_store,
                &[d.q.whole(), d.att.whole(), d.att.whole(), dummy.whole(), dummy.whole(), rope_tables[ml.rope].whole(), l.q_norm.whole(), l.q_norm.whole()],
                qp.bytes(),
                rows_threads(d.n_head as u64),
            )?;
            // Attention over the main model's cache, positions before `pos`.
            let n_rep = (d.n_head / n_kv) as u32;
            let rep = attn_rep(hd);
            let rep_groups = n_rep.div_ceil(rep);
            let (kern, merge) = match (&kr.flash_decode, &kr.flash_decode_rep4) {
                (Some((kern, merge)), _) if rep == ATTN_REP => (kern, merge),
                (Some((_, merge)), Some(kern)) => (kern, merge),
                _ => bail!("the draft model needs the flash decode kernels"),
            };
            // A query at `pos` sees keys less than a window behind it
            // (`pos − p < window`), as in the main model.
            let p_end = pos;
            let p_start = if ml.window > 0 { (pos + 1).saturating_sub(ml.window as usize) } else { 0 };
            let vis = (p_end - p_start).max(1);
            let wgs = n_kv * rep_groups as usize;
            let max_splits = self.n_ctx.div_ceil(d.split_len);
            let len = vis.div_ceil(64usize.div_ceil(wgs)).max(64).div_ceil(64) * 64;
            let len = len.max(vis.div_ceil(max_splits));
            let splits = vis.div_ceil(len);
            let p = FlashDecodeParams {
                n_head: d.n_head as u32,
                n_kv: n_kv as u32,
                head_dim: hd as u32,
                ctx: ml.cache_len,
                rep_groups,
                p_start: p_start as u32,
                p_end: p_end as u32,
                split_len: len as u32,
                splits: splits as u32,
                has_sink: 0,
                scale: 1.0,
            };
            let att = d.att.slice(0, qd as u64 * f);
            let part = d.part.slice(0, (splits * qd) as u64 * f);
            let mlb = d.part.slice(d.ml_off, (splits * d.n_head * 2) as u64 * f);
            let out = if splits == 1 { att } else { part };
            rec.dispatch(kern, &[d.q.slice(0, qd as u64 * f), ml.k_cache.whole(), ml.v_cache.whole(), out, mlb, dummy.whole()], p.bytes(), [splits as u32, n_kv as u32 * rep_groups, 1])?;
            if splits > 1 {
                let mp = FlashDecodeMergeParams { n_head: d.n_head as u32, head_dim: hd as u32, splits: splits as u32, has_sink: 0 };
                rec.dispatch(merge, &[part, mlb, dummy.whole(), att], mp.bytes(), [d.n_head as u32, 1, 1])?;
            }
            // x += norm(attn · Wo)
            Shard::matmul(rec, kr, dummy, None, sg, &l.wo, &d.att, &d.cur, 1, e, None, false)?;
            Shard::rms_add(rec, kr, &d.cur, &l.post_attn_norm, &d.x, 1, e, d.eps)?;
            // x += norm(down(gelu(gate · h) * up · h)), h = norm(x)
            Shard::rms(rec, kr, &d.x, 0, &l.ffn_norm, &d.cur, 1, e, d.eps)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.gate, &d.cur, &d.gate, 1, ff, None, false)?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.up, &d.cur, &d.up, 1, ff, None, false)?;
            let gp = GluParams { n: ff as u32, mode: 1, alpha: 0.0, limit: 0.0 };
            rec.dispatch(&kr.glu, &[d.gate.whole(), d.up.whole()], gp.bytes(), groups_1d(ff as u64, 256))?;
            Shard::matmul(rec, kr, dummy, None, sg, &l.down, &d.gate, &d.cur, 1, e, None, false)?;
            Shard::rms_add(rec, kr, &d.cur, &l.post_ffn_norm, &d.x, 1, e, d.eps)?;
            if l.out_scale != 1.0 {
                let sp = ScaleParams { n: e as u32, s: l.out_scale, cap: 0.0 };
                rec.dispatch(&kr.scale, &[d.x.slice(0, e as u64 * f)], sp.bytes(), groups_1d(e as u64, 256))?;
            }
        }
        // Output: the draft's own tied head (no softcap), and h_next.
        Shard::rms(rec, kr, &d.x, 0, &d.out_norm, &d.cur, 1, e, d.eps)?;
        let n_vocab = self.hp.n_vocab;
        Shard::matmul(rec, kr, dummy, None, sg, &d.head, &d.cur, &d.logits, 1, n_vocab, None, false)?;
        let in_a = kr.top_k(rec, d.logits.whole(), n_vocab as u32, 1, d.top_a.whole(), d.top_b.whole())?;
        let src = if in_a { &d.top_a } else { &d.top_b };
        rec.copy(src.slice(0, 8), d.top_out.slice(0, 8))?;
        Shard::matmul(rec, kr, dummy, None, sg, &d.post_proj, &d.cur, &d.h, 1, d.backbone, None, false)?;
        let hb = d.backbone as u64 * f;
        rec.copy(d.h.slice(0, hb), d.xh.slice(hb, hb))?;
        rec.submit_and_wait()?;
        let mut pair = [0u32; 2];
        // SAFETY: plain u32 data viewed as bytes.
        d.top_out.read(0, unsafe { std::slice::from_raw_parts_mut(pair.as_mut_ptr() as *mut u8, 8) })?;
        Ok(pair[1])
    }

    /// Drafts `n` tokens to follow `tok` (the sampled token after the cache,
    /// which the cache doesn't hold yet): a DSpark block, or `n`
    /// [`Model::draft_next`] steps.
    pub fn draft_block(&mut self, tok: u32, n: usize) -> Result<Vec<u32>> {
        if self.has_spark() {
            return self.spark_draft(tok, n);
        }
        let pos = self.cache.len();
        let mut out = Vec::with_capacity(n);
        let mut t = tok;
        for _ in 0..n {
            t = self.draft_next(t, pos)?;
            out.push(t);
        }
        Ok(out)
    }

    /// Drops the last `n` tokens of the cache (rejected drafts of the last
    /// [`Model::verify_rows`] batch). Their cache entries are simply
    /// overwritten later; Mamba2 states (with a multi-token prediction head)
    /// go back to their snapshot after the last kept row, before the next batch.
    pub fn uncache(&mut self, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if self.recurrent {
            ensure!(self.has_nextn() && n < self.verify_len, "can't step back {n} tokens of a recurrent state");
            let t = self.verify_len - 1 - n;
            for sh in &mut self.shards {
                sh.restore = Some(t);
            }
            self.verify_len -= n;
            self.nextn_seed(t)?;
        }
        let keep = self.cache.len().saturating_sub(n);
        self.cache.truncate(keep);
        Ok(())
    }
}
