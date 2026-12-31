//! GPU weight layouts.
//!
//! Shaders read weights as 32-bit words. Formats whose blocks are a multiple
//! of 4 bytes are uploaded unchanged. The rest (Q4_0, Q5_0, Q8_0, IQ2_XXS, IQ4_NL,
//! Q3_K each carry one 2-byte f16 scale, MXFP4 a 1-byte exponent, that breaks the
//! alignment) are split into the aligned block bodies followed by all the
//! scales packed into words. This adds no padding, so VRAM use matches the
//! file size.
//!
//! Q4_K is widened instead (144 → 160 bytes per block): its f16 d and dmin
//! and twelve bytes of packed 6-bit scales and mins become eight words, the
//! f16 pair (d·scale, dmin·min) of each 32-element sub-block, so the decoder
//! does no bit shuffling or scale multiplies (see `widen_q4_k`). Q6_K is
//! widened the same way (210 → 224 bytes): its sixteen int8 scales and f16 d
//! become sixteen f16 products d·scale (see `widen_q6_k`).

use gguf::GgmlType;

/// (offset, size) of the scale in the original block, for formats we split.
fn split_scale(ty: GgmlType) -> Option<(usize, usize)> {
    match ty {
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ2_XXS | GgmlType::IQ4_NL => Some((0, 2)),
        GgmlType::Q3_K => Some((108, 2)),
        GgmlType::MXFP4 => Some((0, 1)),
        _ => None,
    }
}

/// GPU block size, for formats whose blocks are rewritten in place.
fn widened(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::Q4_K => Some(160),
        GgmlType::Q6_K => Some(224),
        _ => None,
    }
}

/// One block of a widened format (see [`widened`]).
fn widen(ty: GgmlType, src: &[u8], dst: &mut [u8]) {
    match ty {
        GgmlType::Q4_K => widen_q4_k(src, dst),
        GgmlType::Q6_K => widen_q6_k(src, dst),
        _ => unreachable!("{ty:?} is not widened"),
    }
}

/// One Q6_K block in the widened layout (210 → 224 bytes): the 128 bytes of
/// low nibbles and 64 of high bits as in the file, then the sixteen
/// d·scale products as f16, so the decoders read one value per 16 elements
/// instead of a signed byte and a separately stored f16 d.
fn widen_q6_k(src: &[u8], dst: &mut [u8]) {
    let d = half::f16::from_le_bytes([src[208], src[209]]).to_f32();
    dst[..192].copy_from_slice(&src[..192]);
    for i in 0..16 {
        let v = half::f16::from_f32(d * src[192 + i] as i8 as f32).to_le_bytes();
        dst[192 + 2 * i..194 + 2 * i].copy_from_slice(&v);
    }
}

/// One Q4_K block in the widened layout: one word per 32-element sub-block s
/// holding the f16 pair (d·scale_s, dmin·min_s), then the 128 bytes of nibbles.
/// The decoders then need no scale unpacking or multiplies (the matrix-vector
/// kernels are instruction-bound on GTX 10-series cards). The products are
/// rounded to f16 (≤ 2⁻¹¹ relative, far below the 4-bit quantization step).
fn widen_q4_k(src: &[u8], dst: &mut [u8]) {
    let d = half::f16::from_le_bytes([src[0], src[1]]).to_f32();
    let dmin = half::f16::from_le_bytes([src[2], src[3]]).to_f32();
    for s in 0..8 {
        let (sc, m) = gguf::dequant::scale_min_k4(s, &src[4..16]);
        let a = half::f16::from_f32(d * sc as f32).to_le_bytes();
        let b = half::f16::from_f32(dmin * m as f32).to_le_bytes();
        dst[4 * s..4 * s + 4].copy_from_slice(&[a[0], a[1], b[0], b[1]]);
    }
    dst[32..160].copy_from_slice(&src[16..144]);
}

/// Bytes of the split-out scale per block (0 if the format isn't split).
pub fn scale_size(ty: GgmlType) -> usize {
    split_scale(ty).map_or(0, |(_, size)| size)
}

/// Blocks whose scales fill exactly one word: pieces of an upload must start
/// at a multiple of this.
pub fn scale_group(ty: GgmlType) -> usize {
    split_scale(ty).map_or(1, |(_, size)| 4 / size)
}

/// Bytes of the GPU layout for `n_blocks` blocks.
pub fn gpu_bytes(ty: GgmlType, n_blocks: usize) -> usize {
    let (body, scales) = part_bytes(ty, n_blocks);
    (body + scales).div_ceil(4) * 4
}

/// Word offset of the scale region (`P.d_off` in the shaders).
pub fn scale_offset_words(ty: GgmlType, n_blocks: usize) -> u32 {
    match split_scale(ty) {
        Some((_, size)) => (n_blocks * (ty.block_bytes() - size) / 4) as u32,
        None => 0,
    }
}

/// Converts `src` (whole blocks in file layout) into `dst` (`gpu_bytes` long).
pub fn repack(ty: GgmlType, src: &[u8], dst: &mut [u8]) {
    let n_blocks = src.len() / ty.block_bytes();
    assert_eq!(dst.len(), gpu_bytes(ty, n_blocks));
    let (body_len, scale_len) = part_bytes(ty, n_blocks);
    let (bodies, rest) = dst.split_at_mut(body_len);
    rest.fill(0);
    if split_scale(ty).is_some() {
        repack_parts(ty, src, &mut rest[..scale_len], bodies);
    } else {
        repack_parts(ty, src, &mut [], bodies);
    }
}

/// Bytes of block bodies and of scales for `n_blocks` blocks (scales is 0
/// for formats uploaded unchanged).
pub fn part_bytes(ty: GgmlType, n_blocks: usize) -> (usize, usize) {
    match split_scale(ty) {
        Some((_, size)) => (n_blocks * (ty.block_bytes() - size), (n_blocks * size).div_ceil(4) * 4),
        None => (n_blocks * widened(ty).unwrap_or(ty.block_bytes()), 0),
    }
}

/// Writes the bodies and scales of `src`'s blocks to separate slices
/// (sized by [`part_bytes`]), so a tensor can be uploaded piece by piece.
/// Pieces of split formats must start at a multiple of [`scale_group`].
pub fn repack_parts(ty: GgmlType, src: &[u8], scales: &mut [u8], bodies: &mut [u8]) {
    let bb = ty.block_bytes();
    let n_blocks = src.len() / bb;
    assert_eq!(src.len(), n_blocks * bb);
    let (nb_body, nb_scale) = part_bytes(ty, n_blocks);
    assert!(bodies.len() >= nb_body && scales.len() >= nb_scale);
    let Some((d_at, ds)) = split_scale(ty) else {
        let Some(gb) = widened(ty) else {
            bodies[..src.len()].copy_from_slice(src);
            bodies[src.len()..].fill(0);
            return;
        };
        let threads = if src.len() > (8 << 20) { std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) } else { 1 };
        let per = n_blocks.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (sc, dc) in src.chunks(per * bb).zip(bodies[..nb_body].chunks_mut(per * gb)) {
                s.spawn(move || {
                    for (b, o) in sc.chunks_exact(bb).zip(dc.chunks_exact_mut(gb)) {
                        widen(ty, b, o);
                    }
                });
            }
        });
        bodies[nb_body..].fill(0);
        return;
    };
    let body = bb - ds;
    let group = 4 / ds;
    // Large tensors: spread the shuffle over a few threads.
    let threads = if src.len() > (8 << 20) { std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) } else { 1 };
    // Chunks are whole words of scales so threads never share a word.
    let per = n_blocks.div_ceil(threads).max(1).div_ceil(group) * group;
    std::thread::scope(|s| {
        let mut src_rest = src;
        let mut body_rest = &mut bodies[..nb_body];
        let mut scale_rest = &mut scales[..nb_scale];
        while !src_rest.is_empty() {
            let nb = per.min(src_rest.len() / bb);
            let (src_chunk, s_next) = src_rest.split_at(nb * bb);
            let (body_chunk, b_next) = std::mem::take(&mut body_rest).split_at_mut(nb * body);
            let scale_len = ((nb * ds).div_ceil(4) * 4).min(scale_rest.len());
            let (scale_chunk, sc_next) = std::mem::take(&mut scale_rest).split_at_mut(scale_len);
            src_rest = s_next;
            body_rest = b_next;
            scale_rest = sc_next;
            s.spawn(move || {
                scale_chunk.fill(0);
                for (i, blk) in src_chunk.chunks_exact(bb).enumerate() {
                    let b = &mut body_chunk[i * body..(i + 1) * body];
                    b[..d_at].copy_from_slice(&blk[..d_at]);
                    b[d_at..].copy_from_slice(&blk[d_at + ds..]);
                    scale_chunk[i * ds..(i + 1) * ds].copy_from_slice(&blk[d_at..d_at + ds]);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_widened_layout() {
        let ty = GgmlType::Q4_K;
        let src: Vec<u8> = (0..144 * 3).map(|i| (i * 37 + 11) as u8).collect();
        let mut dst = vec![0u8; gpu_bytes(ty, 3)];
        assert_eq!(dst.len(), 160 * 3);
        repack(ty, &src, &mut dst);
        let h = |b: &[u8], i: usize| half::f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
        for b in 0..3 {
            let (s, d) = (&src[b * 144..(b + 1) * 144], &dst[b * 160..(b + 1) * 160]);
            for sb in 0..8 {
                let (sc, m) = gguf::dequant::scale_min_k4(sb, &s[4..16]);
                // The products, rounded to f16 (bit-compared so NaN/inf from the arbitrary test bytes match too).
                let r = |v: f32| half::f16::from_f32(v).to_bits();
                let bits = |i: usize| u16::from_le_bytes([d[i], d[i + 1]]);
                assert_eq!(bits(4 * sb), r(h(s, 0) * sc as f32));
                assert_eq!(bits(4 * sb + 2), r(h(s, 2) * m as f32));
            }
            assert_eq!(d[32..], s[16..]);
        }
    }

    #[test]
    fn q8_0_split_layout() {
        let ty = GgmlType::Q8_0;
        let mut src = vec![0u8; 34 * 3];
        for b in 0..3 {
            src[b * 34] = 0xA0 + b as u8; // scale bytes
            src[b * 34 + 1] = 0xB0 + b as u8;
            for j in 0..32 {
                src[b * 34 + 2 + j] = (b * 32 + j) as u8;
            }
        }
        let mut dst = vec![0xFFu8; gpu_bytes(ty, 3)];
        repack(ty, &src, &mut dst);
        assert_eq!(dst.len(), 96 + 8);
        assert_eq!(&dst[0..4], &[0, 1, 2, 3]);
        assert_eq!(&dst[64..68], &[64, 65, 66, 67]);
        let d = scale_offset_words(ty, 3) as usize * 4;
        assert_eq!(&dst[d..d + 8], &[0xA0, 0xB0, 0xA1, 0xB1, 0xA2, 0xB2, 0, 0]);
    }
}
