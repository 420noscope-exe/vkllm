//! Qwen 3.5/3.6 with images: the image encoder ([`crate::qwen_vision`]) beside
//! the text model, and where each image sits in the token sequence.
//!
//! A prompt holds an image as a run of [`IMAGE_EMBD`] placeholders, one per
//! merged image token, between `<|vision_start|>` and `<|vision_end|>` (as
//! llama.cpp's `mtmd` lays out Qwen3-VL images; [`crate::prompt::encode`]
//! builds them from Ollama's `[img-N]` tags). The k-th run of a prompt is the
//! k-th image given to [`Model::set_images`]. Where a placeholder goes into
//! the model, its row of the image's embeddings takes the place of a token
//! embedding (`fill_input`). Embeddings are kept per image (by a hash of its
//! bytes) while the image stays in the list, so the images of a conversation,
//! sent again with every turn, are encoded once.
//!
//! Positions (multi-axis rotary positions, "M-RoPE"; llama.cpp's
//! `mtmd_image_tokens_get_decoder_pos` and `mtmd_helper_eval_chunk_single`,
//! transformers' `Qwen3VLModel.get_rope_index`): text tokens have one position
//! on every axis, counting up. An image that starts at position `p` (the
//! token after `<|vision_start|>`) gives its token `i` of a grid `nx` wide the
//! temporal position `p`, height `p + i / nx` and width `p + i % nx`, and the
//! text after it continues at `p + max(nx, ny)`, not `p + nx · ny`. So after
//! an image a token's position is no longer its cache slot: such batches run
//! the attention layers' M-RoPE kernel with each token's positions
//! (`fill_positions`; `Qwen35::pos`). The cache, causal masking and the
//! linear-attention layers still go by slot, as in llama.cpp.
//!
//! Image runs in the cache are listed in `spans`, which follow the cache when
//! it is cut back. Qwen 3.5's linear-attention states can't step back, so the
//! cache is only ever extended or started over, and no saved snapshots (see
//! `reuse_prefix`) are needed.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use anyhow::{Context, Result, ensure};

use super::Model;
use crate::qwen_vision::{QwenImage, QwenVision};

/// Stands for one image embedding in a token sequence (Qwen 3.5/3.6): each
/// image given to [`Model::set_images`] is a run of [`Model::image_len`] of
/// these, in order. Outside every vocabulary.
pub const IMAGE_EMBD: u32 = u32::MAX;

/// An image of the list: its token grid, and either the prepared pixels or,
/// once encoded, the embeddings (`n_embd` floats per token, row by row).
struct Entry {
    nx: usize,
    ny: usize,
    prepared: Option<QwenImage>,
    embd: Option<Vec<f32>>,
}

/// A run of image placeholders in the cache: from slot `start`, `len`
/// tokens of the image `key`, `nx` wide.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Span {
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
pub(super) struct QwenImages {
    encoder: QwenVision,
    /// `<|vision_start|>` and `<|vision_end|>`.
    wrap: (u32, u32),
    /// Keys of the images given by [`Model::set_images`], in order.
    order: Vec<u64>,
    entries: HashMap<u64, Entry>,
    spans: Vec<Span>,
}

impl QwenImages {
    pub(super) fn new(encoder: QwenVision, wrap: (u32, u32)) -> QwenImages {
        QwenImages { encoder, wrap, order: Vec::new(), entries: HashMap::new(), spans: Vec::new() }
    }

    /// Forgets image runs at or after slot `n`.
    pub(super) fn truncate(&mut self, n: usize) {
        self.spans.retain(|s| s.start < n);
    }

    /// How much of a cached prefix of `n` tokens may be kept for the
    /// current images (see [`prefix_cap`]).
    pub(super) fn prefix_cap(&self, n: usize) -> usize {
        prefix_cap(&self.spans, &self.order, n)
    }

    /// The embedding row for the placeholder at cache slot `slot`.
    pub(super) fn row(&self, slot: usize) -> Option<&[f32]> {
        let s = self.spans.iter().rev().find(|s| s.start <= slot && slot < s.start + s.len)?;
        let e = self.entries.get(&s.key)?.embd.as_ref()?;
        let w = e.len() / s.len;
        Some(&e[(slot - s.start) * w..(slot - s.start + 1) * w])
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
fn image_key(bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

impl Model {
    /// Whether prompts place images with Ollama's `[img-N]` tags, any number
    /// of them (Qwen 3.5/3.6 with their image encoder; see
    /// [`Model::set_images`]), rather than with one `<|image|>` token (Llama
    /// 3.2 Vision; see [`Model::set_image`]).
    pub fn image_tags(&self) -> bool {
        self.qwen_images.is_some()
    }

    /// Sets the images (PNG, JPEG or WebP bytes) for the prompts that follow,
    /// in the order their `[img-N]` tags number them (Qwen 3.5/3.6): a
    /// prompt holds image k as the k-th run of [`IMAGE_EMBD`] placeholders
    /// ([`Model::image_len`] of them; [`crate::prompt::encode`] lays them
    /// out). Images are decoded and resized here; the encoder runs when their
    /// placeholders are evaluated, once per image while it stays in the list.
    pub fn set_images(&mut self, images: &[&[u8]]) -> Result<()> {
        let Some(q) = self.qwen_images.as_mut() else {
            ensure!(images.len() <= 1, "{} takes one image per conversation", self.info.name);
            return self.set_image(images.first().copied());
        };
        let keys: Vec<u64> = images.iter().map(|b| image_key(b)).collect();
        for (bytes, &key) in images.iter().zip(&keys) {
            if !q.entries.contains_key(&key) {
                let img = crate::qwen_vision::preprocess(bytes, &q.encoder.cfg)?;
                let (nx, ny) = img.grid();
                q.entries.insert(key, Entry { nx, ny, prepared: Some(img), embd: None });
            }
        }
        q.entries.retain(|k, _| keys.contains(k));
        q.order = keys;
        Ok(())
    }

    /// How many placeholder tokens image `i` of [`Model::set_images`] takes.
    pub fn image_len(&self, i: usize) -> Option<usize> {
        let q = self.qwen_images.as_ref()?;
        q.order.get(i).and_then(|k| q.entries.get(k)).map(|e| e.nx * e.ny)
    }

    /// The tokens that open and close an image's placeholders
    /// (`<|vision_start|>`, `<|vision_end|>`), for models with
    /// [`Model::image_tags`].
    pub fn image_wrap(&self) -> Option<(u32, u32)> {
        self.qwen_images.as_ref().map(|q| q.wrap)
    }

    /// Before evaluating `tokens` after the cache: matches their runs of
    /// [`IMAGE_EMBD`] to the images given (continuing a run the cache ends
    /// in), notes them as image runs, and runs the encoder on images whose
    /// embeddings aren't at hand yet.
    pub(super) fn prepare_images(&mut self, tokens: &[u32]) -> Result<()> {
        let pos0 = self.cache.len();
        let n_embd = self.hp.n_embd;
        let Some(q) = self.qwen_images.as_mut() else { return Ok(()) };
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
                Some(s) => (s.start, s.len),
                None => {
                    let k = q.spans.len();
                    let key = *q.order.get(k).with_context(|| {
                        format!("the prompt holds more images than the {} given", q.order.len())
                    })?;
                    let e = q.entries.get_mut(&key).context("image vanished")?;
                    let len = e.nx * e.ny;
                    if e.embd.is_none() {
                        let img = e.prepared.take().context("image vanished")?;
                        let t0 = Instant::now();
                        let embd = q.encoder.encode(&img)?;
                        ensure!(embd.len() == len * n_embd, "the image encoder returned {} values, expected {}", embd.len(), len * n_embd);
                        if std::env::var_os("VKLLM_VERBOSE").is_some() {
                            eprintln!("image {k}: {}x{} tokens, encoder {:.2}s", e.nx, e.ny, t0.elapsed().as_secs_f64());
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
            t = end;
        }
        Ok(())
    }

    /// Writes the rotary positions of the tokens at cache slots
    /// `first..first + n` for the multi-token prediction head's next rows
    /// (see `mtp.rs`), if it needs them: the slots themselves for text before
    /// any image.
    pub(super) fn fill_nextn_positions(&mut self, first: usize, n: usize) -> Result<()> {
        let Some(m) = self.shards.last_mut().and_then(|s| s.mtp.as_mut()).filter(|m| m.wants_positions()) else { return Ok(()) };
        let spans = self.qwen_images.as_ref().map_or(&[][..], |q| &q.spans[..]);
        let pos = positions(spans, first, n).unwrap_or_else(|| (first..first + n).map(|p| [p as u32; 4]).collect());
        m.write_positions(&pos)
    }

    /// Writes the rotary positions of slots `pos0..pos0 + n` into the Qwen 3.5
    /// layers of shard `shard` (every shard with `None`) and turns their
    /// M-RoPE kernel on, or off where positions are the slots.
    pub(super) fn fill_positions(&mut self, shard: Option<usize>, pos0: usize, n: usize) -> Result<()> {
        let Some(q) = self.qwen_images.as_ref() else { return Ok(()) };
        let pos = positions(&q.spans, pos0, n);
        let bytes: Option<Vec<u8>> = pos.map(|p| p.iter().flatten().flat_map(|v| v.to_le_bytes()).collect());
        for (i, sh) in self.shards.iter_mut().enumerate() {
            if shard.is_some_and(|s| s != i) {
                continue;
            }
            let Some(qs) = sh.qwen35.as_mut() else { continue };
            qs.use_pos = bytes.is_some();
            if let Some(b) = &bytes {
                qs.pos_host.write(0, b)?;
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
