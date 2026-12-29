//! Images in prompts for the families that take them through a projector
//! (Qwen 3.5/3.6 and Qwen 4, Gemma 3 and 4, LLaVA, Inkling 2): the image encoder beside
//! the text model, and where each image sits in the token sequence. (Llama
//! 3.2 Vision's cross-attention images are `cross.rs`.) Gemma 4 E2B/E4B's
//! projector also holds an audio encoder ([`crate::gemma_audio`]): sound
//! files go in the same list as images (as Ollama sends them, told apart by
//! their first bytes), each a run of placeholders like an image's, between
//! `<|audio>` and `<audio|>`, its 30-second segments one after another;
//! audio tokens are causal.
//!
//! A prompt holds an image as a run of [`IMAGE_EMBD`] placeholders, one per
//! image token, between the family's wrap tokens, as llama.cpp's `mtmd` lays
//! them out ([`crate::prompt::encode_prompt`] builds them from Ollama's
//! `[img-N]` tags): `<|vision_start|>` … `<|vision_end|>` (Qwen),
//! `<start_of_image>` … `<end_of_image>` (Gemma 3), `<|image>` … `<image|>`
//! (Gemma 4), none (LLaVA; Inkling 2, whose renderer frames the tag as an
//! image message, `<|content_image|>[img-N]<|end_message|>`). The k-th run of a prompt is the k-th image given
//! to [`Model::set_images`]. Where a placeholder goes into the model, its row
//! of the image's embeddings takes the place of a token embedding
//! (`fill_input`, unscaled). Embeddings are kept per image (by a hash of its
//! bytes) while the image stays in the list, so the images of a
//! conversation, sent again with every turn, are encoded once.
//!
//! Qwen's positions (multi-axis rotary positions, "M-RoPE"; llama.cpp's
//! `mtmd_image_tokens_get_decoder_pos` and `mtmd_helper_eval_chunk_single`,
//! transformers' `Qwen3VLModel.get_rope_index`): text tokens have one position
//! on every axis, counting up. An image that starts at position `p` (the
//! token after `<|vision_start|>`) gives its token `i` of a grid `nx` wide the
//! temporal position `p`, height `p + i / nx` and width `p + i % nx`, and the
//! text after it continues at `p + max(nx, ny)`, not `p + nx · ny`. So after
//! an image a token's position is no longer its cache slot: such batches run
//! the attention layers' M-RoPE kernel with each token's positions
//! (`fill_positions`; `Qwen35::pos`, `Qwen4::pos`; Qwen 4's QSA indexer and
//! pooled block keys too). The cache, causal masking, QSA's blocks and the
//! linear-attention layers still go by slot, as in llama.cpp. The other
//! families' image tokens take plain positions (their slots).
//!
//! Gemma's image tokens attend to each other both ways (llama.cpp's
//! `mtmd_decode_use_non_causal`: Gemma 3 and Gemma 4 except its E2B/E4B
//! sizes): each image's placeholders are evaluated as a batch of their own
//! (`batches`), in which every token sees the whole image (the shards'
//! `bidir`; still within a sliding window). An image's placeholders must
//! then fit one batch, and a cached prefix is only kept up to the start of
//! an image it would cut (`prefix_cap`).
//!
//! Image runs in the cache are listed in `spans`, which follow the cache when
//! it is cut back. Qwen 3.5's and 4's recurrent states can't step back, so the
//! cache is only ever extended or started over, and no saved snapshots (see
//! `reuse_prefix`) are needed.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use gguf::GgufFile;
use gpu::Device;

use super::Model;
use crate::arch::HParams;
use crate::clip_vision::{ClipImage, ClipVision};
use crate::gemma_audio::{GemmaAudio, GemmaAudioClip};
use crate::gemma_vision::{GemmaImage, GemmaKind, GemmaVision};
use crate::inkling_vision::{InklingImage, InklingVision};
use crate::qwen_vision::{QwenImage, QwenVision};
use crate::tokenizer::Tokenizer;

/// Stands for one image embedding in a token sequence: each image given to
/// [`Model::set_images`] is a run of [`Model::image_len`] of these, in
/// order. Outside every vocabulary.
pub const IMAGE_EMBD: u32 = u32::MAX;

/// The image encoders.
pub(super) enum Encoder {
    /// Qwen 3.5/3.6 and Qwen 4 ([`crate::qwen_vision`]).
    Qwen(QwenVision),
    /// Gemma 3 and 4 ([`crate::gemma_vision`]).
    Gemma(GemmaVision),
    /// LLaVA ([`crate::clip_vision`]).
    Clip(ClipVision),
    /// Inkling 2 ([`crate::inkling_vision`]).
    Inkling(InklingVision),
}

/// An image decoded and resized for its encoder (or a sound file decoded
/// for the audio encoder).
enum Prepared {
    Qwen(QwenImage),
    Gemma(GemmaImage),
    Clip(ClipImage),
    Inkling(InklingImage),
    Audio(GemmaAudioClip),
}

/// Which encoder a projector file holds, if one this crate runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectorKind {
    Qwen,
    Gemma(GemmaKind),
    Clip,
    Inkling,
}

/// The image encoder the projector file `f` holds, if this crate runs it.
pub fn projector_kind(f: &GgufFile) -> Option<ProjectorKind> {
    if crate::qwen_vision::is_projector(f) {
        Some(ProjectorKind::Qwen)
    } else if crate::clip_vision::is_projector(f) {
        Some(ProjectorKind::Clip)
    } else if crate::inkling_vision::is_projector(f) {
        Some(ProjectorKind::Inkling)
    } else {
        crate::gemma_vision::projector_kind(f).map(ProjectorKind::Gemma)
    }
}

/// Device memory for the encoders in `f` (see [`projector_kind`]; and the
/// audio encoder, if it holds one).
pub fn gpu_bytes(f: &GgufFile) -> Result<u64> {
    let audio = if crate::gemma_audio::is_projector(f) { crate::gemma_audio::gpu_bytes(f)? } else { 0 };
    Ok(audio
        + match projector_kind(f) {
            Some(ProjectorKind::Qwen) => crate::qwen_vision::gpu_bytes(f)?,
            Some(ProjectorKind::Gemma(_)) => crate::gemma_vision::gpu_bytes(f)?,
            Some(ProjectorKind::Clip) => crate::clip_vision::gpu_bytes(f)?,
            Some(ProjectorKind::Inkling) => crate::inkling_vision::gpu_bytes(f)?,
            None => 0,
        })
}

impl Encoder {
    /// Decodes and resizes an image; also its token grid (columns, rows).
    fn prepare(&self, bytes: &[u8]) -> Result<(Prepared, usize, usize)> {
        Ok(match self {
            Encoder::Qwen(e) => {
                let img = crate::qwen_vision::preprocess(bytes, &e.cfg)?;
                let (nx, ny) = img.grid();
                (Prepared::Qwen(img), nx, ny)
            }
            Encoder::Gemma(e) => {
                let img = crate::gemma_vision::preprocess(bytes, &e.cfg)?;
                let (nx, ny) = img.grid();
                (Prepared::Gemma(img), nx, ny)
            }
            Encoder::Clip(e) => {
                let img = crate::clip_vision::preprocess(bytes, &e.cfg)?;
                let (nx, ny) = img.grid();
                (Prepared::Clip(img), nx, ny)
            }
            Encoder::Inkling(e) => {
                let img = crate::inkling_vision::preprocess(bytes, &e.cfg)?;
                let (nx, ny) = img.grid();
                (Prepared::Inkling(img), nx, ny)
            }
        })
    }

    /// The embeddings of a prepared image, row by row.
    fn encode(&mut self, img: &Prepared) -> Result<Vec<f32>> {
        let _step = crate::quiet::step();
        match (self, img) {
            (Encoder::Qwen(e), Prepared::Qwen(i)) => e.encode(i),
            (Encoder::Gemma(e), Prepared::Gemma(i)) => e.encode(i),
            (Encoder::Clip(e), Prepared::Clip(i)) => e.encode(i),
            (Encoder::Inkling(e), Prepared::Inkling(i)) => e.encode(i),
            _ => bail!("the image was prepared for another encoder"),
        }
    }
}

/// An image of the list: its token grid, and either the prepared pixels or,
/// once encoded, the embeddings (`n_embd` floats per token, row by row).
/// Sound files are entries too, one row of tokens.
struct Entry {
    nx: usize,
    ny: usize,
    audio: bool,
    prepared: Option<Prepared>,
    embd: Option<Vec<f32>>,
}

/// A run of image placeholders in the cache: from slot `start`, `len`
/// tokens of the image `key`, `nx` wide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Span {
    start: usize,
    len: usize,
    nx: usize,
    key: u64,
}

impl Span {
    /// Positions the image advances the text by: `max(nx, ny)`.
    fn advance(&self) -> usize {
        self.nx.max(self.len / self.nx)
    }
}

/// The encoder, the images of the prompts that follow, and the image runs
/// in the cache.
pub(super) struct Images {
    encoder: Encoder,
    /// Gemma 4 E2B/E4B's audio encoder, and the tokens around a sound file's
    /// placeholders.
    audio: Option<(GemmaAudio, (u32, u32))>,
    /// The tokens before and after an image's placeholders, if any.
    wrap: Option<(u32, u32)>,
    /// Image tokens take M-RoPE positions (Qwen).
    mrope: bool,
    /// An image's tokens attend to each other both ways (Gemma).
    pub(super) bidir: bool,
    /// Keys of the images given by [`Model::set_images`], in order.
    order: Vec<u64>,
    entries: HashMap<u64, Entry>,
    spans: Vec<Span>,
}

impl Images {
    /// Loads the encoder in `f` (see [`projector_kind`]) onto `dev` for a
    /// text model of `hp` with the vocabulary `tok`, which must hold the
    /// family's wrap tokens.
    pub(super) fn load(dev: &Device, f: &GgufFile, hp: &HParams, tok: &Tokenizer) -> Result<Images> {
        let id = |t: &str| tok.token_id(t).with_context(|| format!("the vocabulary has no {t} token"));
        let kind = projector_kind(f).context("not an image projector this build runs")?;
        let (encoder, wrap, mrope, bidir) = match kind {
            ProjectorKind::Qwen => {
                let e = QwenVision::load(dev, f).context("loading the image encoder")?;
                crate::qwen_vision::check_fits(&e.cfg, hp.n_embd)?;
                (Encoder::Qwen(e), Some((id("<|vision_start|>")?, id("<|vision_end|>")?)), true, false)
            }
            ProjectorKind::Gemma(g) => {
                let e = GemmaVision::load(dev, f).context("loading the image encoder")?;
                crate::gemma_vision::check_fits(&e.cfg, hp.n_embd)?;
                let wrap = match g {
                    GemmaKind::Gemma3 => (id("<start_of_image>")?, id("<end_of_image>")?),
                    _ => (id("<|image>")?, id("<image|>")?),
                };
                // llama.cpp: Gemma 4 E2B and E4B (1536 and 2560 wide) stay causal.
                let bidir = g != GemmaKind::Gemma4 || !matches!(e.cfg.n_out, 1536 | 2560);
                (Encoder::Gemma(e), Some(wrap), false, bidir)
            }
            ProjectorKind::Clip => {
                let e = ClipVision::load(dev, f).context("loading the image encoder")?;
                crate::clip_vision::check_fits(&e.cfg, hp.n_embd)?;
                (Encoder::Clip(e), None, false, false)
            }
            ProjectorKind::Inkling => {
                let e = InklingVision::load(dev, f).context("loading the image encoder")?;
                crate::inkling_vision::check_fits(&e.cfg, hp.n_embd)?;
                (Encoder::Inkling(e), None, false, false)
            }
        };
        let audio = if crate::gemma_audio::is_projector(f) {
            let a = GemmaAudio::load(dev, f).context("loading the audio encoder")?;
            crate::gemma_audio::check_fits(&a.cfg, hp.n_embd)?;
            // Audio tokens are causal; images that attend both ways would need
            // runs of either kind told apart.
            ensure!(!bidir, "audio beside images that attend both ways is not supported");
            Some((a, (id("<|audio>")?, id("<audio|>")?)))
        } else {
            None
        };
        Ok(Images { encoder, audio, wrap, mrope, bidir, order: Vec::new(), entries: HashMap::new(), spans: Vec::new() })
    }

    /// Forgets image runs at or after slot `n`.
    pub(super) fn truncate(&mut self, n: usize) {
        self.spans.retain(|s| s.start < n);
    }

    /// How much of a cached prefix of `n` tokens may be kept for the
    /// current images (see [`prefix_cap`]); with images that attend both
    /// ways, also not into an image.
    pub(super) fn prefix_cap(&self, n: usize) -> usize {
        self.cap_with(&self.spans, n)
    }

    /// [`Images::prefix_cap`] for a cache that holds the image runs `spans`
    /// (a saved snapshot's).
    pub(super) fn cap_with(&self, spans: &[Span], n: usize) -> usize {
        let n = prefix_cap(spans, &self.order, n);
        match spans.iter().find(|s| self.bidir && s.start < n && n < s.start + s.len) {
            Some(s) => s.start,
            None => n,
        }
    }

    /// The image runs in the cache, for keeping it aside.
    pub(super) fn spans(&self) -> Vec<Span> {
        self.spans.clone()
    }

    /// After a saved cache comes back, cut to `n` tokens: its image runs.
    pub(super) fn set_spans(&mut self, spans: &[Span], n: usize) {
        self.spans = spans.iter().filter(|s| s.start < n).copied().collect();
    }

    /// The embedding row for the placeholder at cache slot `slot`.
    pub(super) fn row(&self, slot: usize) -> Option<&[f32]> {
        let s = self.spans.iter().rev().find(|s| s.start <= slot && slot < s.start + s.len)?;
        let e = self.entries.get(&s.key)?.embd.as_ref()?;
        let w = e.len() / s.len;
        Some(&e[(slot - s.start) * w..(slot - s.start + 1) * w])
    }

    /// The image runs (that attend both ways) among cache slots
    /// `pos0..pos0 + n`, as ranges of those slots.
    pub(super) fn bidir_runs(&self, pos0: usize, n: usize) -> Vec<std::ops::Range<usize>> {
        if !self.bidir {
            return Vec::new();
        }
        self.spans.iter().filter(|s| s.start < pos0 + n && s.start + s.len > pos0).map(|s| s.start..s.start + s.len).collect()
    }
}

/// How much of a cached prefix of `n` tokens holding the image runs `spans`
/// may be kept for a prompt whose images are `order`: up to the first run
/// that shows another image than the prompt's at that place.
fn prefix_cap(spans: &[Span], order: &[u64], n: usize) -> usize {
    spans.iter().enumerate().take_while(|(_, s)| s.start < n).find(|&(k, s)| order.get(k) != Some(&s.key)).map_or(n, |(_, s)| s.start)
}

/// Rotary positions for the cache slots `pos0..pos0 + n` given the image
/// runs `spans` (`[temporal, height, width, extra]` each; see the module
/// docs), or `None` when every one equals its slot (no image before or among
/// them).
fn positions(spans: &[Span], pos0: usize, n: usize) -> Option<Vec<[u32; 4]>> {
    if spans.first().is_none_or(|s| s.start >= pos0 + n) {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    let (mut shift, mut si) = (0usize, 0usize);
    for slot in pos0..pos0 + n {
        while let Some(s) = spans.get(si).filter(|s| s.start + s.len <= slot) {
            shift += s.len - s.advance();
            si += 1;
        }
        match spans.get(si).filter(|s| s.start <= slot) {
            Some(s) => {
                let (p0, i) = ((s.start - shift) as u32, slot - s.start);
                out.push([p0, p0 + (i / s.nx) as u32, p0 + (i % s.nx) as u32, 0]);
            }
            None => out.push([(slot - shift) as u32; 4]),
        }
    }
    Some(out)
}

/// A hash of an image's bytes, by which it is known.
pub(super) fn image_key(bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

impl Model {
    /// Whether prompts place images with Ollama's `[img-N]` tags (Qwen
    /// 3.5/3.6, Qwen 4, Gemma 3 and 4, LLaVA, Inkling 2 with their image encoders; see
    /// [`Model::set_images`]), rather than with `<|image|>` tokens (Llama 3.2
    /// Vision; see [`Model::image_token`]). Either takes any number of images.
    pub fn image_tags(&self) -> bool {
        self.images.is_some()
    }

    /// Sets the images (PNG, JPEG or WebP bytes) for the prompts that follow,
    /// in the order their `[img-N]` tags number them: a prompt holds image k
    /// as the k-th run of [`IMAGE_EMBD`] placeholders ([`Model::image_len`]
    /// of them; [`crate::prompt::encode_prompt`] lays them out). Images are
    /// decoded and resized here; the encoder runs when their placeholders are
    /// evaluated, once per image while it stays in the list.
    ///
    /// Llama 3.2 Vision: image k is the one behind the prompt's k-th
    /// `<|image|>` token instead (see `cross.rs` for which tokens see which
    /// images).
    pub fn set_images(&mut self, images: &[&[u8]]) -> Result<()> {
        if !self.supports_audio() && images.iter().any(|b| crate::gemma_audio::is_audio(b)) {
            bail!("this model does not take audio");
        }
        let Some(q) = self.images.as_mut() else {
            return self.set_cross_images(images);
        };
        let keys: Vec<u64> = images.iter().map(|b| image_key(b)).collect();
        for (bytes, &key) in images.iter().zip(&keys) {
            if !q.entries.contains_key(&key) {
                let entry = match q.audio.as_ref() {
                    Some((a, _)) if crate::gemma_audio::is_audio(bytes) => {
                        let clip = crate::gemma_audio::preprocess(bytes, a.cfg.n_mel).context("reading the audio")?;
                        Entry { nx: clip.n_tokens(), ny: 1, audio: true, prepared: Some(Prepared::Audio(clip)), embd: None }
                    }
                    _ => {
                        let (img, nx, ny) = q.encoder.prepare(bytes)?;
                        Entry { nx, ny, audio: false, prepared: Some(img), embd: None }
                    }
                };
                q.entries.insert(key, entry);
            }
        }
        q.entries.retain(|k, _| keys.contains(k));
        q.order = keys;
        Ok(())
    }

    /// How many placeholder tokens image `i` of [`Model::set_images`] takes.
    pub fn image_len(&self, i: usize) -> Option<usize> {
        let q = self.images.as_ref()?;
        q.order.get(i).and_then(|k| q.entries.get(k)).map(|e| e.nx * e.ny)
    }

    /// The tokens that open and close an image's placeholders
    /// (`<|vision_start|>` and `<|vision_end|>` for Qwen; see the module
    /// docs), for models with [`Model::image_tags`] whose images have them.
    pub fn image_wrap(&self) -> Option<(u32, u32)> {
        self.images.as_ref().and_then(|q| q.wrap)
    }

    /// The tokens around the placeholders of entry `i` of
    /// [`Model::set_images`]: [`Model::image_wrap`] for an image,
    /// `<|audio>` and `<audio|>` for a sound file.
    pub fn media_wrap(&self, i: usize) -> Option<(u32, u32)> {
        let q = self.images.as_ref()?;
        match q.order.get(i).and_then(|k| q.entries.get(k)) {
            Some(e) if e.audio => q.audio.as_ref().map(|a| a.1),
            _ => q.wrap,
        }
    }

    /// Whether the model takes sound files among its images (Gemma 4 E2B
    /// and E4B with their projector; see [`crate::gemma_audio`]).
    pub fn supports_audio(&self) -> bool {
        self.images.as_ref().is_some_and(|q| q.audio.is_some())
    }

    /// Before evaluating `tokens` after the cache: matches their runs of
    /// [`IMAGE_EMBD`] to the images given (continuing a run the cache ends
    /// in), notes them as image runs, and runs the encoder on images whose
    /// embeddings aren't at hand yet.
    pub(super) fn prepare_images(&mut self, tokens: &[u32]) -> Result<()> {
        let pos0 = self.cache.len();
        let n_embd = self.hp.n_embd;
        let n_batch = self.n_batch;
        let Some(q) = self.images.as_mut() else { return Ok(()) };
        // Runs noted for a batch that didn't finish.
        q.truncate(pos0);
        let mut t = 0;
        while t < tokens.len() {
            if tokens[t] != IMAGE_EMBD {
                t += 1;
                continue;
            }
            let slot = pos0 + t;
            let (start, len) = match q.spans.last().filter(|s| slot < s.start + s.len) {
                // The rest of an image the cache holds the start of.
                Some(s) => {
                    ensure!(!q.bidir, "an image's tokens must be evaluated together");
                    (s.start, s.len)
                }
                None => {
                    let k = q.spans.len();
                    let key = *q.order.get(k).with_context(|| {
                        format!("the prompt holds more images than the {} given", q.order.len())
                    })?;
                    let e = q.entries.get_mut(&key).context("image vanished")?;
                    let len = e.nx * e.ny;
                    ensure!(
                        !q.bidir || len <= n_batch,
                        "image {k} takes {len} tokens, more than a batch of {n_batch}: raise the batch size"
                    );
                    if e.embd.is_none() {
                        let img = e.prepared.take().context("image vanished")?;
                        let t0 = Instant::now();
                        let embd = match &img {
                            Prepared::Audio(clip) => {
                                let _step = crate::quiet::step();
                                q.audio.as_mut().context("no audio encoder")?.0.encode(clip)?
                            }
                            _ => q.encoder.encode(&img)?,
                        };
                        ensure!(embd.len() == len * n_embd, "the encoder returned {} values, expected {}", embd.len(), len * n_embd);
                        if std::env::var_os("VKLLM_VERBOSE").is_some() {
                            let what = if e.audio { "audio" } else { "image" };
                            runlog::note!("{what} {k}: {}x{} tokens, encoder {:.2}s", e.nx, e.ny, t0.elapsed().as_secs_f64());
                        }
                        e.embd = Some(embd);
                    }
                    q.spans.push(Span { start: slot, len, nx: e.nx, key });
                    (slot, len)
                }
            };
            let end = (start + len - pos0).min(tokens.len());
            ensure!(
                tokens[t..end].iter().all(|&x| x == IMAGE_EMBD),
                "image {} takes {len} placeholder tokens; the prompt has fewer",
                q.spans.len() - 1
            );
            ensure!(!q.bidir || end - t == len, "image {} takes {len} placeholder tokens; the prompt has fewer", q.spans.len() - 1);
            t = end;
        }
        Ok(())
    }

    /// Where `n` tokens after the cache are cut into batches: at most
    /// [`Model::batch_max`] each, and with images that attend both ways each image's
    /// placeholders a batch of their own (see the module docs). Ranges of
    /// the tokens, in order.
    pub(super) fn batches(&self, n: usize) -> Vec<std::ops::Range<usize>> {
        let pos0 = self.cache.len();
        let runs = self.images.as_ref().map_or(Vec::new(), |q| q.bidir_runs(pos0, n));
        let mut out = Vec::new();
        let mut t = 0;
        let most = self.batch_max();
        let plain = |out: &mut Vec<std::ops::Range<usize>>, from: usize, to: usize| {
            let mut a = from;
            while a < to {
                let b = (a + most).min(to);
                out.push(a..b);
                a = b;
            }
        };
        for r in runs {
            let (a, b) = (r.start.max(pos0) - pos0, (r.end - pos0).min(n));
            plain(&mut out, t, a);
            out.push(a..b);
            t = b;
        }
        plain(&mut out, t, n);
        out
    }

    /// Whether a batch of `tokens` is one image that attends both ways
    /// (see [`Model::batches`]).
    pub(super) fn is_bidir_batch(&self, tokens: &[u32]) -> bool {
        tokens.len() > 1 && self.images.as_ref().is_some_and(|q| q.bidir) && tokens.iter().all(|&t| t == IMAGE_EMBD)
    }

    /// Writes the rotary positions of the tokens at cache slots
    /// `first..first + n` for the multi-token prediction head's next rows
    /// (see `mtp.rs`), if it needs them: the slots themselves for text before
    /// any image.
    pub(super) fn fill_nextn_positions(&mut self, first: usize, n: usize) -> Result<()> {
        let Some(m) = self.shards.last_mut().and_then(|s| s.mtp.as_mut()).filter(|m| m.wants_positions()) else { return Ok(()) };
        let spans = self.images.as_ref().map_or(&[][..], |q| &q.spans[..]);
        let pos = positions(spans, first, n).unwrap_or_else(|| (first..first + n).map(|p| [p as u32; 4]).collect());
        m.write_positions(&pos)
    }

    /// Writes the rotary positions of slots `pos0..pos0 + n` into the Qwen 3.5
    /// or Qwen 4 layers of shard `shard` (every shard with `None`) and turns
    /// their M-RoPE kernels on, or off where positions are the slots. For Qwen
    /// 4 also the positions of the first member of each QSA block the batch
    /// completes (blocks `pos0 / block..(pos0 + n) / block`), by which the
    /// block's pooled key turns.
    pub(super) fn fill_positions(&mut self, shard: Option<usize>, pos0: usize, n: usize) -> Result<()> {
        let Some(q) = self.images.as_ref().filter(|q| q.mrope) else { return Ok(()) };
        let le = |p: &[[u32; 4]]| -> Vec<u8> { p.iter().flatten().flat_map(|v| v.to_le_bytes()).collect() };
        let bytes: Option<Vec<u8>> = positions(&q.spans, pos0, n).map(|p| le(&p));
        let block = self.hp.qwen4.as_ref().and_then(|s| s.indexer.as_ref()).map(|ix| ix.block);
        let pool: Option<Vec<u8>> = match (block, &bytes) {
            (Some(b), Some(_)) => {
                let firsts: Vec<[u32; 4]> =
                    (pos0 / b..(pos0 + n) / b).map(|blk| positions(&q.spans, blk * b, 1).map_or([(blk * b) as u32; 4], |p| p[0])).collect();
                Some(le(&firsts))
            }
            _ => None,
        };
        for (i, sh) in self.shards.iter_mut().enumerate() {
            if shard.is_some_and(|s| s != i) {
                continue;
            }
            if let Some(qs) = sh.qwen35.as_mut() {
                qs.use_pos = bytes.is_some();
                if let Some(b) = &bytes {
                    qs.pos_host.write(0, b)?;
                }
            }
            if let Some(q4) = sh.qwen4.as_mut() {
                q4.use_pos = bytes.is_some();
                if let Some(b) = &bytes {
                    q4.pos_host.write(0, b)?;
                }
                if let Some(p) = pool.as_ref().filter(|p| !p.is_empty()) {
                    q4.pool_host.write(0, p)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llama.cpp's layout: `<|vision_start|>` at 3, a 4×2 image from 4, text after.
    #[test]
    fn positions_follow_llama_cpp() {
        let spans = [Span { start: 4, len: 8, nx: 4, key: 1 }];
        let all = positions(&spans, 0, 14).unwrap();
        assert_eq!(&all[..4], &[[0; 4], [1; 4], [2; 4], [3; 4]]);
        assert_eq!(all[4], [4, 4, 4, 0]);
        assert_eq!(all[7], [4, 4, 7, 0]);
        assert_eq!(all[8], [4, 5, 4, 0]);
        assert_eq!(all[11], [4, 5, 7, 0]);
        // Text after the image continues at 4 + max(4, 2) = 8.
        assert_eq!(&all[12..], &[[8; 4], [9; 4]]);
        // Batches starting anywhere agree with the whole.
        for pos0 in 1..14 {
            assert_eq!(positions(&spans, pos0, 14 - pos0).unwrap(), all[pos0..]);
        }
        // Before the image, positions are the slots.
        assert_eq!(positions(&spans, 0, 4), None);
        // A tall image (2×3) advances by its height; two images add up.
        let two = [Span { start: 1, len: 6, nx: 2, key: 1 }, Span { start: 9, len: 4, nx: 2, key: 2 }];
        let p = positions(&two, 0, 15).unwrap();
        assert_eq!(p[6], [1, 3, 2, 0]);
        assert_eq!(&p[7..9], &[[4; 4], [5; 4]]);
        assert_eq!(p[9], [6, 6, 6, 0]);
        assert_eq!(p[12], [6, 7, 7, 0]);
        assert_eq!(&p[13..], &[[8; 4], [9; 4]]);
    }

    #[test]
    fn prefix_stops_at_another_image() {
        let span = |start, key| Span { start, len: 4, nx: 2, key };
        let spans = [span(2, 10), span(10, 20)];
        assert_eq!(prefix_cap(&spans, &[10, 20], 30), 30);
        assert_eq!(prefix_cap(&spans, &[10, 21], 30), 10);
        assert_eq!(prefix_cap(&spans, &[11, 20], 30), 2);
        assert_eq!(prefix_cap(&spans, &[10], 30), 10);
        assert_eq!(prefix_cap(&spans, &[10], 9), 9);
        assert_eq!(prefix_cap(&spans, &[], 2), 2);
    }
}
