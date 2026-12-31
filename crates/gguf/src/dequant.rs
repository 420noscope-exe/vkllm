//! CPU dequantization (reference implementation of the ggml block formats).
//!
//! Inference never runs here; this is used for the token-embedding row lookup
//! (one row per token, like llama.cpp keeps its input layer on the host), as a
//! reference to test the GPU kernels against, and by the debug CPU forward pass.

use anyhow::{Result, bail};
use half::f16;

use crate::GgmlType;
use crate::iq2::{IQ2_LEVELS, IQ2_XXS_GRID};

#[inline]
fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[i], b[i + 1]])).to_f32()
}

/// Can [`dequantize`] decode this type?
pub fn supported(ty: GgmlType) -> bool {
    use GgmlType::*;
    matches!(ty, F32 | F16 | BF16 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ2_XXS | IQ4_NL | IQ4_XS | MXFP4 | NVFP4 | Q8_A)
}

/// Decodes `out.len()` elements from `src` (which must hold exactly that many).
pub fn dequantize(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let n = out.len();
    if n % ty.block_size() != 0 || src.len() != ty.row_bytes(n as u64) as usize {
        bail!("dequantize: {} elements don't match {} bytes of {ty}", n, src.len());
    }
    let bs = ty.block_bytes();
    let blocks = src.chunks_exact(bs);
    match ty {
        GgmlType::F32 => {
            for (o, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes(b.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (o, b) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16_at(b, 0);
            }
        }
        GgmlType::BF16 => {
            for (o, b) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        GgmlType::Q4_0 => {
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let d = f16_at(b, 0);
                for j in 0..16 {
                    let q = b[2 + j];
                    y[j] = ((q & 0xF) as i32 - 8) as f32 * d;
                    y[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let (d, m) = (f16_at(b, 0), f16_at(b, 2));
                for j in 0..16 {
                    let q = b[4 + j];
                    y[j] = (q & 0xF) as f32 * d + m;
                    y[j + 16] = (q >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let d = f16_at(b, 0);
                let qh = u32::from_le_bytes(b[2..6].try_into().unwrap());
                for j in 0..16 {
                    let q = b[6 + j];
                    let h0 = ((qh >> j) & 1) << 4;
                    let h1 = ((qh >> (j + 16)) & 1) << 4;
                    y[j] = (((q & 0xF) as u32 | h0) as i32 - 16) as f32 * d;
                    y[j + 16] = (((q >> 4) as u32 | h1) as i32 - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let (d, m) = (f16_at(b, 0), f16_at(b, 2));
                let qh = u32::from_le_bytes(b[4..8].try_into().unwrap());
                for j in 0..16 {
                    let q = b[8 + j];
                    let h0 = ((qh >> j) & 1) << 4;
                    let h1 = ((qh >> (j + 16)) & 1) << 4;
                    y[j] = ((q & 0xF) as u32 | h0) as f32 * d + m;
                    y[j + 16] = ((q >> 4) as u32 | h1) as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let d = f16_at(b, 0);
                for j in 0..32 {
                    y[j] = b[2 + j] as i8 as f32 * d;
                }
            }
        }
        GgmlType::Q2_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(blocks) {
                let scales = &b[0..16];
                let qs = &b[16..80];
                let (d, dmin) = (f16_at(b, 80), f16_at(b, 82));
                let mut is = 0;
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for j in 0..4 {
                        let shift = 2 * j;
                        for half in 0..2 {
                            let sc = scales[is];
                            is += 1;
                            let dl = d * (sc & 0xF) as f32;
                            let ml = dmin * (sc >> 4) as f32;
                            for l in 0..16 {
                                let v = (q[half * 16 + l] >> shift) & 3;
                                y[n * 128 + j * 32 + half * 16 + l] = dl * v as f32 - ml;
                            }
                        }
                    }
                }
            }
        }
        GgmlType::Q3_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(blocks) {
                let hm = &b[0..32];
                let qs = &b[32..96];
                let sc = q3k_scales(&b[96..108]);
                let d = f16_at(b, 108);
                let mut is = 0;
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for j in 0..4 {
                        let shift = 2 * j;
                        let m = 1u8 << (4 * n + j);
                        for half in 0..2 {
                            let dl = d * (sc[is] as i32 - 32) as f32;
                            is += 1;
                            for l in 0..16 {
                                let li = half * 16 + l;
                                let v = ((q[li] >> shift) & 3) as i32 - if hm[li] & m != 0 { 0 } else { 4 };
                                y[n * 128 + j * 32 + li] = dl * v as f32;
                            }
                        }
                    }
                }
            }
        }
        GgmlType::Q4_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(blocks) {
                let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                let scales = &b[4..16];
                let qs = &b[16..144];
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, scales);
                    let (s2, m2) = scale_min_k4(2 * j + 1, scales);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    let q = &qs[j * 32..j * 32 + 32];
                    for l in 0..32 {
                        y[j * 64 + l] = d1 * (q[l] & 0xF) as f32 - m1;
                        y[j * 64 + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
                    }
                }
            }
        }
        GgmlType::Q5_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(blocks) {
                let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                let scales = &b[4..16];
                let qh = &b[16..48];
                let qs = &b[48..176];
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, scales);
                    let (s2, m2) = scale_min_k4(2 * j + 1, scales);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    let q = &qs[j * 32..j * 32 + 32];
                    let (u1, u2) = (1u8 << (2 * j), 1u8 << (2 * j + 1));
                    for l in 0..32 {
                        let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                        let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[j * 64 + l] = d1 * ((q[l] & 0xF) + h1) as f32 - m1;
                        y[j * 64 + 32 + l] = d2 * ((q[l] >> 4) + h2) as f32 - m2;
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(blocks) {
                let d = f16_at(b, 208);
                for n in 0..2 {
                    let ql = &b[n * 64..n * 64 + 64];
                    let qh = &b[128 + n * 32..128 + n * 32 + 32];
                    let sc = &b[192 + n * 8..192 + n * 8 + 8];
                    let y = &mut y[n * 128..n * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::IQ2_XXS => {
            for (y, b) in out.chunks_exact_mut(256).zip(blocks) {
                let d = f16_at(b, 0);
                for (y, g) in y.chunks_exact_mut(32).zip(b[2..].chunks_exact(8)) {
                    let bits = u32::from_le_bytes(g[4..8].try_into().unwrap());
                    let db = d * (0.5 + (bits >> 28) as f32) * 0.25;
                    for (l, y) in y.chunks_exact_mut(8).enumerate() {
                        let entry = IQ2_XXS_GRID[g[l] as usize];
                        let signs = iq_signs(bits >> (7 * l));
                        for (j, y) in y.iter_mut().enumerate() {
                            let v = db * IQ2_LEVELS[(entry >> (2 * j) & 3) as usize] as f32;
                            *y = if signs >> j & 1 != 0 { -v } else { v };
                        }
                    }
                }
            }
        }
        GgmlType::IQ4_NL => {
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let d = f16_at(b, 0);
                for j in 0..16 {
                    let q = b[2 + j];
                    y[j] = IQ4_NL_VALUES[(q & 0xF) as usize] as f32 * d;
                    y[j + 16] = IQ4_NL_VALUES[(q >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::IQ4_XS => {
            for (y, b) in out.chunks_exact_mut(256).zip(blocks) {
                let d = f16_at(b, 0);
                for (s, (y, q)) in y.chunks_exact_mut(32).zip(b[8..].chunks_exact(16)).enumerate() {
                    let d = d * iq4_xs_scale(s, b) as f32;
                    for j in 0..16 {
                        y[j] = IQ4_NL_VALUES[(q[j] & 0xF) as usize] as f32 * d;
                        y[j + 16] = IQ4_NL_VALUES[(q[j] >> 4) as usize] as f32 * d;
                    }
                }
            }
        }
        GgmlType::MXFP4 => {
            const KV: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.];
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let d = e8m0_half(b[0]);
                for j in 0..16 {
                    let q = b[1 + j];
                    y[j] = KV[(q & 0xF) as usize] * d;
                    y[j + 16] = KV[(q >> 4) as usize] * d;
                }
            }
        }
        GgmlType::NVFP4 => {
            const KV: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.];
            for (y, b) in out.chunks_exact_mut(64).zip(blocks) {
                for s in 0..4 {
                    let d = ue4m3_half(b[s]);
                    let (q, y) = (&b[4 + 8 * s..12 + 8 * s], &mut y[16 * s..16 * s + 16]);
                    for j in 0..8 {
                        y[j] = KV[(q[j] & 0xF) as usize] * d;
                        y[j + 8] = KV[(q[j] >> 4) as usize] * d;
                    }
                }
            }
        }
        GgmlType::Q8_A => {
            for (y, b) in out.chunks_exact_mut(32).zip(blocks) {
                let (d, m) = (f16_at(b, 0), f16_at(b, 2));
                for (j, v) in y.iter_mut().enumerate() {
                    *v = b[4 + j] as i8 as f32 * d + m;
                }
            }
        }
        other => bail!("dequantize: {other} is not supported"),
    }
    Ok(())
}

/// The eight sign bits (1: negative) in the low 7 bits of `x`: the eighth
/// makes their number even (ggml's `ksigns_iq2xs`).
#[inline]
pub fn iq_signs(x: u32) -> u32 {
    let x = x & 127;
    x | (x.count_ones() & 1) << 7
}

/// IQ4_NL's 16 non-linear levels (ggml's `kvalues_iq4nl`): a 4-bit code
/// stands for this value times the block's f16 scale.
pub const IQ4_NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The signed 6-bit scale (-32..=31) of the 32 weights of sub-block `s`
/// (0..8) of an IQ4_XS block: its low four bits are nibble `s` of bytes 4..8,
/// its high two are bits 2s and 2s + 1 of the 16-bit word at byte 2. Times
/// the block's f16 scale (bytes 0..2) it is the sub-block's scale, for codes
/// that mean the same as IQ4_NL's.
#[inline]
pub fn iq4_xs_scale(s: usize, block: &[u8]) -> i32 {
    let low = block[4 + s / 2] >> (4 * (s % 2)) & 0xF;
    let high = u16::from_le_bytes([block[2], block[3]]) >> (2 * s) & 3;
    (low as i32 | (high as i32) << 4) - 32
}

/// ggml's `ggml_ue4m3_to_fp32`: half the value of an unsigned E4M3 byte
/// (the FP4 table holds doubled values), 0 for the codes 0 and 0x7F (NaN).
/// The sign bit is ignored, as in ggml.
#[inline]
pub fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let (e, m) = ((x >> 3) & 0xf, x & 7);
    let raw = if e == 0 { m as f32 * (2f32).powi(-9) } else { (1.0 + m as f32 / 8.0) * (2f32).powi(e as i32 - 7) };
    raw * 0.5
}

/// ggml's GGML_E8M0_TO_FP32_HALF: 2^(e - 128).
#[inline]
pub fn e8m0_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 })
}

/// 6-bit scale and min `j` (0..8) of a Q4_K/Q5_K block.
#[inline]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// The sixteen 6-bit (unsigned, offset by 32) scales of a Q3_K block.
pub fn q3k_scales(s: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        let (g, b) = (i / 4, i % 4);
        let low = match g {
            0 => s[b] & 0xF,
            1 => s[4 + b] & 0xF,
            2 => s[b] >> 4,
            _ => s[4 + b] >> 4,
        };
        let high = (s[8 + b] >> (2 * g)) & 3;
        *o = low | (high << 4);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_roundtrip_values() {
        // d = 1.0, quants 0..15 repeated → values -8..7.
        let mut block = vec![0u8; 18];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        for j in 0..16 {
            block[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let mut out = [0f32; 32];
        dequantize(GgmlType::Q4_0, &block, &mut out).unwrap();
        assert_eq!(out[0], -8.0);
        assert_eq!(out[15], 7.0);
        assert_eq!(out[16], 7.0);
        assert_eq!(out[31], -8.0);
    }

    #[test]
    fn iq2_xxs_matches_ggml() {
        // Two pseudo-random blocks; the hash and values are what ggml's
        // dequantize_row_iq2_xxs gives for them.
        let mut b = [0u8; 132];
        let mut x = 0x1234_5678u32;
        for v in b.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (x >> 24) as u8;
        }
        (b[0], b[1], b[66], b[67]) = (0, 0x3c, 0x9a, 0xb1);
        let mut y = [0f32; 512];
        dequantize(GgmlType::IQ2_XXS, &b, &mut y).unwrap();
        assert_eq!(y[..6], [17.0, -17.0, 17.0, -53.125, 17.0, -53.125]);
        let hash = y.iter().fold(1469598103934665603u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(1099511628211));
        assert_eq!(hash, 13175755408869575219);
    }

    #[test]
    fn iq4_xs_matches_ggml() {
        // As above, with what ggml's dequantize_row_iq4_xs gives.
        let mut b = [0u8; 272];
        let mut x = 0x1234_5678u32;
        for v in b.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (x >> 24) as u8;
        }
        (b[0], b[1], b[136], b[137]) = (0, 0x3c, 0x9a, 0xb1);
        let mut y = [0f32; 512];
        dequantize(GgmlType::IQ4_XS, &b, &mut y).unwrap();
        assert_eq!(y[..6], [264.0, 1248.0, 1524.0, 120.0, 780.0, 588.0]);
        let hash = y.iter().fold(1469598103934665603u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(1099511628211));
        assert_eq!(hash, 12480660319181825903);
    }

    #[test]
    fn q3k_scale_unpacking_matches_ggml() {
        // Reproduce ggml's kmask-based unpacking and compare on pseudo-random input.
        let mut s = [0u8; 12];
        let mut x = 0x1234_5678u32;
        for b in s.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (x >> 24) as u8;
        }
        let mut aux = [0u32; 4];
        for i in 0..3 {
            aux[i] = u32::from_le_bytes(s[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
        aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
        aux[0] = (aux[0] & k2) | ((tmp & k1) << 4);
        aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
        let expect: Vec<u8> = aux.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(q3k_scales(&s).to_vec(), expect);
    }
}
