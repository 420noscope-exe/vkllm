//! Speculative decoding with a model's built-in multi-token prediction
//! ("NextN", MTP) head: Nemotron 3.5's, following llama.cpp's
//! `nemotron-h-moe.cpp` (`graph_mtp`) and Ollama's MLX runner (`mtp.go`),
//! and Qwen 3.5/3.6's, following llama.cpp's `qwen35.cpp` and
//! `qwen35moe.cpp` (`graph_mtp`) and its `draft-mtp` driver
//! (`common/speculative.cpp`).
//!
//! The head is one extra block stored after the trunk (`blk.{n_layer}`,
//! `nextn_predict_layers = 1`). It predicts the token after next: from the
//! trunk's final-normed hidden state `h` of position p and the embedding of
//! the token at p + 1,
//!
//! ```text
//! x  = eh_proj · [rms(embd(token)) · enorm ; rms(h) · hnorm]
//! x += attention(rms(x) · attn_norm)              (its own KV cache)
//! x += ffn(rms(x) · post_attention_norm)          (as the trunk's)
//! h' = norm(x) · shared_head_norm
//! logits = output · h'                            (the trunk's output matrix)
//! ```
//!
//! Nemotron's attention has no RoPE, its feed-forward is the trunk's
//! mixture of experts plus shared expert, and its last norm is a
//! mean-centred layer norm (no bias). Qwen's block is a gated full-attention
//! block like the trunk's ([`qwen35::build_nextn`]: per-head q/k norms,
//! sigmoid output gate, the trunk's RoPE) with the trunk's feed-forward
//! (experts plus gated shared expert for `qwen35moe`, the MLP for `qwen35`),
//! and its last norm is an RMS norm. A pair's row is rotated by the
//! position of the token in it (p + 1), as llama.cpp places it: always from
//! a position buffer (`pos`), so text pairs and those of image tokens, whose
//! "token embedding" is their row of the image's embeddings, agree.
//!
//! Its KV cache holds one entry per pair: slot p for the pair of the hidden
//! state of position p and the token at p + 1 (as in training; the first
//! token has no pair). The head lives on the last device, beside the output
//! matrix, and its cache is kept in step with the trunk's: every batch the
//! trunk runs (prompt, single tokens, verification) also runs the head over
//! the batch's new pairs ("catch-up", without the output matrix), and the
//! last row's hidden state waits in `pending` for the next token.
//!
//! A draft round starts from `pending` and the token just sampled (slot
//! `len - 1`), then feeds the head's own output state `h'` and its drafted
//! token back in for each further draft (slots `len`, `len + 1`, …). The
//! trunk then verifies the token and its drafts in one batch (see
//! `generate`); since its recurrent states (Mamba2's, or Gated DeltaNet's)
//! can't step back, that batch also saves the states after each row
//! (`hybrid.rs`, `gdn.rs`), and rejecting drafts restores the state after
//! the last accepted row. Pairs of rejected drafts in the head's cache are
//! overwritten by the next batch.

use super::*;

/// Most tokens drafted per step with a multi-token prediction head: each
/// Mamba2 block and Gated DeltaNet layer keeps this many state snapshots.
/// The head was trained to predict one token ahead, so later drafts are
/// accepted less and less often.
pub const MTP_MAX_DRAFT: usize = 4;

/// Which multi-token prediction heads a load brings in
/// ([`LoadOptions::nextn`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nextn {
    /// None: the model runs as if it had no head.
    Off,
    /// The heads that pay for themselves on the test machine's Tesla P40s:
    /// Qwen 3.5/3.6's (qwen3.6:35b generated greedy code 37% and sampled
    /// prose 5% faster with Ollama's 2 drafts, for 2% of prompt speed), not
    /// Nemotron 3.5's (verifying drafts cost about as much as they saved:
    /// at best 3% faster at temperature 0, 4% or more slower at temperature
    /// 1, and keeping its cache up to date cost 8% of prompt speed).
    Auto,
    /// Any head vkllm runs (Nemotron 3.5's, Qwen 3.5/3.6's).
    On,
}

/// The heads `run` and `serve` load, from `$VKLLM_DRAFT`: [`Nextn::Off`] for
/// `0`, [`Nextn::On`] for 1 or more drafts, else [`Nextn::Auto`].
pub fn nextn_from_env() -> Nextn {
    match std::env::var("VKLLM_DRAFT").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(0) => Nextn::Off,
        Some(_) => Nextn::On,
        None => Nextn::Auto,
    }
}

/// The head's block.
enum Body {
    /// Nemotron 3.5: attention, then the mixture of experts.
    Nemotron([hybrid::Block; 2]),
    /// Qwen 3.5/3.6: a gated full-attention block with the trunk's feed-forward.
    Qwen35(qwen35::Block),
}

/// What a Qwen 3.5 head borrows from its shard: the trunk's scratch and
/// kernels, and the RoPE tables.
pub(super) struct Trunk<'a> {
    pub q35: Option<&'a qwen35::Qwen35>,
    pub rope_tables: &'a [Buffer],
}

/// The multi-token prediction head and its buffers, on the last device.
pub(super) struct Mtp {
    enorm: Tensor,
    hnorm: Tensor,
    eh_proj: Tensor,
    head_norm: Tensor,
    body: Body,
    /// Rotary positions of the rows the head runs next (Qwen: `[row][4]`
    /// `u32`, see `Model::fill_nextn`), written here (host memory) and
    /// copied to `pos` (device memory) before the head runs.
    pos_host: Buffer,
    pos: Buffer,
    /// The trunk's final-normed hidden states of the last batch (`n_batch` rows).
    h: Buffer,
    /// The hidden state of the last cached token, which pairs with the next token.
    pending: Buffer,
    /// The head's own output state `h'` of the last draft step.
    chain: Buffer,
    /// Token embeddings of the head's rows, written by the host (`n_batch` rows).
    e: Buffer,
    /// [rms(embedding) · enorm ; rms(h) · hnorm] rows (`n_batch` × 2·n_embd).
    cat: Buffer,
    /// Logits of the rows being verified, and their best candidates.
    vlogits: Buffer,
    top_a: Buffer,
    top_b: Buffer,
    top_out: Buffer,
    /// Row of `h` to copy into `pending` before the head's next use (after
    /// rejected drafts the last kept row isn't the batch's last).
    pub(super) seed_row: Option<usize>,
    /// Draft steps since the last seed.
    step: usize,
}

/// Names of the head's tensors (`blk.{l}.*` of the block after the trunk).
pub(super) fn tensor_names(gguf: &GgufFile, l: usize) -> Vec<String> {
    let prefix = format!("blk.{l}.");
    gguf.tensors.iter().filter(|t| t.name.starts_with(&prefix)).map(|t| t.name.clone()).collect()
}

/// Bytes of the head's buffers (besides its weights): its KV cache for
/// `n_ctx` positions, the per-batch rows and the verification logits.
pub(super) fn buffer_bytes(hp: &HParams, n_ctx: usize, n_batch: usize) -> u64 {
    let (e, f) = (hp.n_embd as u64, 4u64);
    let kv = 2 * (hp.nextn_head_kv * hp.head_dim * n_ctx * 2) as u64;
    let rows = (MTP_MAX_DRAFT + 1) as u64;
    let pos = 2 * n_batch as u64 * 16;
    kv + n_batch as u64 * e * f * 4 + 2 * e * f + rows * hp.n_vocab as u64 * f + 2 * topk_scratch_bytes(hp.n_vocab as u32, TOP_K_MAX as u32) + pos
}

/// Builds the head of block `l` from the uploaded `tensors` on `dev`
/// (`rope`: the trunk's RoPE tables, which Qwen's block shares).
pub(super) fn build(dev: &Device, hp: &HParams, l: usize, tensors: &mut Vec<(String, Tensor)>, rope: &RopeTables, n_ctx: usize, n_batch: usize) -> Result<Mtp> {
    let mut take = |n: &str| -> Result<Tensor> {
        let name = format!("blk.{l}.{n}");
        let i = tensors.iter().position(|(t, _)| *t == name).with_context(|| format!("missing {name}"))?;
        Ok(tensors.swap_remove(i).1)
    };
    let enorm = take("nextn.enorm.weight")?;
    let hnorm = take("nextn.hnorm.weight")?;
    let eh_proj = take("nextn.eh_proj.weight")?;
    let head_norm = take("nextn.shared_head_norm.weight")?;
    for t in [&enorm, &hnorm, &head_norm] {
        ensure!(t.ty == GgmlType::F32, "multi-token prediction norms must be F32");
    }
    ensure!(eh_proj.k as usize == 2 * hp.n_embd, "nextn.eh_proj reads {} values, expected {}", eh_proj.k, 2 * hp.n_embd);
    for name in ["nextn.embed_tokens.weight", "nextn.shared_head_head.weight"] {
        ensure!(!tensors.iter().any(|(t, _)| *t == format!("blk.{l}.{name}")), "multi-token prediction heads with their own {name} are not supported yet");
    }
    let (kv, e, f) = ((hp.nextn_head_kv * hp.head_dim * n_ctx * 2) as u64, hp.n_embd as u64, 4u64);
    let mut caches = dev.create_buffers(&[kv, kv], MemoryKind::Device)?.into_iter();
    let (k_cache, v_cache) = (caches.next().unwrap(), caches.next().unwrap());
    let body = match hp.arch {
        Arch::NemotronH => Body::Nemotron(hybrid::build_nextn(hp, l, tensors, k_cache, v_cache)?),
        Arch::Qwen35 => Body::Qwen35(qwen35::build_nextn(hp, l, tensors, rope, k_cache, v_cache)?),
        a => bail!("{a:?} models' multi-token prediction heads are not supported"),
    };
    if let Some((name, _)) = tensors.iter().find(|(n, _)| n.starts_with(&format!("blk.{l}."))) {
        runlog::note!("note: tensor {name} is not used");
    }
    let nb = n_batch as u64;
    let rows = (MTP_MAX_DRAFT + 1) as u64;
    let n_vocab = hp.n_vocab as u64;
    let mut b = dev.create_buffers(&[nb * e * f, e * f, e * f, nb * 2 * e * f, rows * n_vocab * f], MemoryKind::Device)?.into_iter();
    let topk = topk_scratch_bytes(hp.n_vocab as u32, TOP_K_MAX as u32);
    let pos = dev.create_buffer(nb * 16, MemoryKind::Device).or_else(|_| dev.create_buffer(nb * 16, MemoryKind::Host))?;
    Ok(Mtp {
        enorm,
        hnorm,
        eh_proj,
        head_norm,
        body,
        pos_host: dev.create_buffer(nb * 16, MemoryKind::Host)?,
        pos,
        h: b.next().unwrap(),
        pending: b.next().unwrap(),
        chain: b.next().unwrap(),
        cat: b.next().unwrap(),
        vlogits: b.next().unwrap(),
        e: dev.create_buffer(nb * e * f, MemoryKind::Host)?,
        top_a: dev.create_buffer(topk, MemoryKind::Device)?,
        top_b: dev.create_buffer(topk, MemoryKind::Device)?,
        top_out: dev.create_buffer(rows * TOP_K_MAX as u64 * 8, MemoryKind::Readback)?,
        seed_row: None,
        step: 0,
    })
}

impl Mtp {
    /// The buffer the trunk's last device writes its final-normed rows to.
    pub(super) fn hidden_rows(&self) -> &Buffer {
        &self.h
    }

    /// Whether the head's rows need rotary positions ([`Mtp::write_positions`]).
    pub(super) fn wants_positions(&self) -> bool {
        matches!(self.body, Body::Qwen35(_))
    }

    /// Writes the rotary positions of the rows the head runs next.
    pub(super) fn write_positions(&mut self, pos: &[[u32; 4]]) -> Result<()> {
        let bytes: Vec<u8> = pos.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        ensure!(bytes.len() as u64 <= self.pos_host.size(), "too many rows for the head's positions");
        self.pos_host.write(0, &bytes)
    }

    /// Records the copy of a waiting seed row into `pending`.
    pub(super) fn record_seed(&mut self, rec: &mut Recorder, n_embd: usize) -> Result<()> {
        if let Some(r) = self.seed_row.take() {
            let row = n_embd as u64 * 4;
            rec.copy(self.h.slice(r as u64 * row, row), self.pending.whole())?;
        }
        Ok(())
    }

    /// Records the head over `m` rows at cache slots `slot0..` (input in
    /// `cat`, output left in `act.x`; Qwen: rotary positions in `pos_host`).
    #[allow(clippy::too_many_arguments)]
    fn record_rows(&self, rec: &mut Recorder, c: &hybrid::Ctx, hp: &HParams, t: &Trunk, m: usize, slot0: usize, n_ctx: usize) -> Result<()> {
        let q8 = c.act.q8.as_ref();
        Shard::matmul(rec, c.k, c.dummy, q8, c.sg, &self.eh_proj, &self.cat, &c.act.x, m, hp.n_embd, None, false)?;
        match &self.body {
            Body::Nemotron(blocks) => Shard::record_hybrid(rec, c, hp, blocks, m, slot0, n_ctx, 0),
            Body::Qwen35(b) => {
                let q = t.q35.context("the prediction block needs its device's Qwen 3.5 layers")?;
                rec.copy(self.pos_host.slice(0, m as u64 * 16), self.pos.slice(0, m as u64 * 16))?;
                Shard::record_qwen35_nextn(rec, c, hp, q, b, t.rope_tables, Some(&self.pos), m, slot0, n_ctx)
            }
        }
    }

    /// Records the head's last norm of row 0 of `act.x` into `chain`.
    fn record_head_norm(&self, rec: &mut Recorder, k: &Kernels, hp: &HParams, act: &Act) -> Result<()> {
        let e = hp.n_embd;
        match self.body {
            Body::Nemotron(_) => {
                let lp = LayerNormParams { n: e as u32, rows: 1, x_off: 0, eps: hp.norm_eps };
                rec.dispatch(&k.layer_norm, &[act.x.whole(), self.head_norm.whole(), self.chain.whole()], lp.bytes(), [1, 1, 1])
            }
            Body::Qwen35(_) => Shard::rms(rec, k, &act.x, 0, &self.head_norm, &self.chain, 1, e, hp.rms_eps),
        }
    }

    /// Records the head's input rows: embeddings from row `e_off` of `e`,
    /// hidden states from `h` (the first from `h_first` instead, if given).
    fn record_concat(&self, rec: &mut Recorder, k: &Kernels, hp: &HParams, m: usize, e_off: usize, h_first: Option<&Buffer>) -> Result<()> {
        let p = NextnConcatParams {
            n: hp.n_embd as u32,
            rows: m as u32,
            e_off: e_off as u32,
            h_off: 0,
            h_first: h_first.is_some() as u32,
            eps: hp.rms_eps,
        };
        let first = h_first.unwrap_or(&self.pending);
        rec.dispatch(
            &k.nextn_concat,
            &[self.e.whole(), self.h.whole(), first.whole(), self.enorm.whole(), self.hnorm.whole(), self.cat.whole()],
            p.bytes(),
            [m as u32, 2, 1],
        )
    }

    /// Records the catch-up after the trunk ran `n` tokens at `pos0..` (their
    /// final-normed rows in `h`, their embeddings in `e`, Qwen: the rotary
    /// positions of the pairs' tokens in `pos_host`): the head runs over the
    /// batch's pairs (the first token pairs with `pending`, unless it is at
    /// position 0), and the last row's state becomes `pending`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_catch_up(&self, rec: &mut Recorder, c: &hybrid::Ctx, hp: &HParams, t: &Trunk, n: usize, pos0: usize, n_ctx: usize) -> Result<()> {
        let (m, slot0, e_off, first) = if pos0 == 0 { (n - 1, 0, 1, None) } else { (n, pos0 - 1, 0, Some(&self.pending)) };
        if m > 0 {
            self.record_concat(rec, c.k, hp, m, e_off, first)?;
            self.record_rows(rec, c, hp, t, m, slot0, n_ctx)?;
        }
        let row = hp.n_embd as u64 * 4;
        rec.copy(self.h.slice((n - 1) as u64 * row, row), self.pending.whole())
    }
}

impl Model {
    /// Whether the model's multi-token prediction head is loaded.
    pub fn has_nextn(&self) -> bool {
        self.shards.last().is_some_and(|s| s.mtp.is_some())
    }

    /// The logits of the last draft step ([`Model::draft_next`]) of the
    /// multi-token prediction head or the draft model, read back from the
    /// device: for comparing them with a reference.
    pub fn draft_logits(&mut self) -> Result<Vec<f32>> {
        ensure!(self.has_nextn() || self.has_draft(), "no multi-token prediction head or draft model");
        ensure!(!self.has_spark(), "the DSpark draft's logits are read with draft_block_logits");
        let n_vocab = self.hp.n_vocab;
        let draft = self.draft.as_ref().map(|d| d.logits());
        let sh = self.shards.last_mut().unwrap();
        let logits = match draft {
            Some(l) => l,
            None => sh.act.logits.as_ref().context("no logits buffer")?,
        };
        let bytes = n_vocab as u64 * 4;
        sh.rec.begin()?;
        sh.rec.copy(logits.slice(0, bytes), sh.io_out.slice(0, bytes))?;
        sh.rec.submit_and_wait()?;
        let mut v = vec![0f32; n_vocab];
        sh.io_out.read_f32(0, &mut v)?;
        Ok(v)
    }

    /// Writes the token embeddings of `tokens` (the batch the last device
    /// is about to run, at cache slots from `pos0`) for the multi-token
    /// prediction head: image placeholders ([`IMAGE_EMBD`]) take their row
    /// of the image's embeddings, as llama.cpp's driver gives them. For a
    /// head that needs them, the rotary positions of the tokens of the rows
    /// it runs next go with them: the batch's tokens from slot 1 when the
    /// batch starts the cache (the first token has no pair), else all of
    /// them.
    pub(super) fn fill_nextn(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        let e = self.hp.n_embd;
        let Some(m) = self.shards.last_mut().and_then(|s| s.mtp.as_mut()) else { return Ok(()) };
        let data = self.gguf.tensor_data(&self.embd);
        let rb = self.embd.row_bytes() as usize;
        let out = m.e.mapped_mut().context("embedding buffer is not mapped")?;
        for (t, &tok) in tokens.iter().enumerate() {
            let src: &[f32] = if tok == IMAGE_EMBD {
                let row = self.images.as_ref().and_then(|q| q.row(pos0 + t));
                row.with_context(|| format!("no image embedding for position {}", pos0 + t))?
            } else {
                let row = &data[tok as usize * rb..(tok as usize + 1) * rb];
                gguf::dequant::dequantize(self.embd.ty, row, &mut self.embd_row)?;
                &self.embd_row
            };
            ensure!(src.len() == e, "an embedding row of {} values, expected {e}", src.len());
            for (d, v) in out[t * e * 4..(t + 1) * e * 4].chunks_exact_mut(4).zip(src) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        m.e.flush(0, (tokens.len() * e * 4) as u64)?;
        let first = if pos0 == 0 { 1 } else { pos0 };
        self.fill_nextn_positions(first, pos0 + tokens.len() - first)
    }

    /// [`Model::verify_rows`] with the multi-token prediction head: the trunk
    /// runs `tokens` (saving its Mamba2 states after each row but the last),
    /// and each row's candidates come from its final-normed state.
    pub(super) fn nextn_verify(&mut self, tokens: &[u32], k: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let n = tokens.len();
        ensure!(n <= MTP_MAX_DRAFT + 1, "too many rows to verify ({n}, at most {})", MTP_MAX_DRAFT + 1);
        let pos0 = self.cache.len();
        self.forward_mode(tokens, pos0, true, None, n - 1)?;
        self.cache.extend_from_slice(tokens);
        self.verify_len = n;
        let _step = crate::quiet::step();
        let n_vocab = self.hp.n_vocab;
        let sh = self.shards.last_mut().unwrap();
        let sg = sh.sg();
        let Shard { rec, output, dummy, kernels: kr, mtp, .. } = sh;
        let m = mtp.as_ref().context("no multi-token prediction head")?;
        let out = output.as_ref().unwrap();
        rec.begin()?;
        Shard::matmul(rec, kr, dummy, None, sg, out, &m.h, &m.vlogits, n, n_vocab, None, false)?;
        let bytes = k as u64 * 8;
        for r in 0..n {
            let row = m.vlogits.slice((r * n_vocab) as u64 * 4, n_vocab as u64 * 4);
            let in_a = kr.top_k(rec, row, n_vocab as u32, k as u32, m.top_a.whole(), m.top_b.whole())?;
            let src = if in_a { &m.top_a } else { &m.top_b };
            rec.copy(src.slice(0, bytes), m.top_out.slice(r as u64 * bytes, bytes))?;
        }
        rec.submit_and_wait()?;
        let mut raw = vec![0u32; 2 * k * n];
        // SAFETY: plain u32 data viewed as bytes.
        m.top_out.read(0, unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, raw.len() * 4) })?;
        Ok(raw
            .chunks_exact(2 * k)
            .map(|row| row.chunks_exact(2).filter(|p| p[1] < n_vocab as u32).map(|p| (p[1], f32::from_bits(p[0]))).collect())
            .collect())
    }

    /// [`Model::draft_seed`]: drafting starts from row `row` of the last
    /// verification batch (copied into `pending` before the head runs next).
    pub(super) fn nextn_seed(&mut self, row: usize) -> Result<()> {
        let m = self.shards.last_mut().and_then(|s| s.mtp.as_mut()).context("no multi-token prediction head")?;
        m.seed_row = Some(row);
        m.step = 0;
        Ok(())
    }

    /// [`Model::draft_next`] with the head: the token after `tok`, which
    /// will sit at position `pos + step` (`pos`: the cache length when the
    /// round started). The first step pairs `tok` with `pending`, later ones
    /// with the head's own previous output state.
    pub(super) fn nextn_next(&mut self, tok: u32, pos: usize) -> Result<u32> {
        let _step = crate::quiet::step();
        ensure!(pos > 0, "nothing to draft from");
        let step = self.shards.last().and_then(|s| s.mtp.as_ref()).context("no multi-token prediction head")?.step;
        // The pair at slot `pos - 1 + step` holds the token at `pos + step`.
        self.fill_nextn(&[tok], pos + step)?;
        let hp = &self.hp;
        let n_ctx = self.n_ctx;
        let sh = self.shards.last_mut().unwrap();
        let sg = sh.sg();
        let Shard { rec, act, output, dummy, kernels: kr, mtp, top, q_chunk, split_len, ml_off, submit_flops, qwen35, rope_tables, .. } = sh;
        let m = mtp.as_mut().context("no multi-token prediction head")?;
        let slot = pos - 1 + m.step;
        ensure!(slot + 1 < n_ctx, "context is full");
        let e = hp.n_embd;
        rec.begin()?;
        m.record_seed(rec, e)?;
        let first = if m.step == 0 { &m.pending } else { &m.chain };
        m.record_concat(rec, kr, hp, 1, 0, Some(first))?;
        let ctx = hybrid::Ctx { k: kr, act, dummy, sg, q_chunk: *q_chunk, split_len: *split_len, ml_off: *ml_off, submit_flops: *submit_flops };
        let trunk = Trunk { q35: qwen35.as_ref(), rope_tables };
        m.record_rows(rec, &ctx, hp, &trunk, 1, slot, n_ctx)?;
        m.record_head_norm(rec, kr, hp, act)?;
        let (out, logits, tb) = (output.as_ref().unwrap(), act.logits.as_ref().unwrap(), top.as_ref().unwrap());
        Shard::matmul(rec, kr, dummy, None, sg, out, &m.chain, logits, 1, hp.n_vocab, None, false)?;
        let in_a = kr.top_k(rec, logits.whole(), hp.n_vocab as u32, 1, tb.a.whole(), tb.b.whole())?;
        let src = if in_a { &tb.a } else { &tb.b };
        rec.copy(src.slice(0, 8), m.top_out.slice(0, 8))?;
        rec.submit_and_wait()?;
        m.step += 1;
        let mut pair = [0u32; 2];
        // SAFETY: plain u32 data viewed as bytes.
        m.top_out.read(0, unsafe { std::slice::from_raw_parts_mut(pair.as_mut_ptr() as *mut u8, 8) })?;
        Ok(pair[1])
    }
}
