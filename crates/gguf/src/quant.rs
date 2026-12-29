//! Storing 16- and 32-bit weights as 8-bit ones (`Q8_0`), the one conversion
//! the program does itself (see [`crate::GgufFile::store_as_q8_0`]).

use anyhow::Result;
use half::f16;

use crate::{GgmlType, dequant};

/// Weights per `Q8_0` block.
const BLOCK: usize = 32;
/// Bytes per `Q8_0` block: a 16-bit scale and 32 signed bytes.
const BLOCK_BYTES: usize = 34;
/// Weights converted at a time, and the least worth a thread of its own.
const PIECE: usize = 1 << 20;

/// `x` (a multiple of 32 weights) in ggml's `Q8_0` format, rounded as its
/// reference quantizer does: the largest of 32 weights becomes ±127.
pub fn q8_0(x: &[f32], out: &mut [u8]) {
    assert!(x.len().is_multiple_of(BLOCK) && out.len() == x.len() / BLOCK * BLOCK_BYTES);
    for (x, o) in x.chunks_exact(BLOCK).zip(out.chunks_exact_mut(BLOCK_BYTES)) {
        let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = max / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        o[..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for (o, v) in o[2..].iter_mut().zip(x) {
            *o = (v * id).round() as i8 as u8;
        }
    }
}

/// `src`, weights of type `ty` (`F32`, `F16` or `BF16`), as `Q8_0`, on
/// several threads when there are many.
pub fn to_q8_0(ty: GgmlType, src: &[u8]) -> Result<Vec<u8>> {
    let n = src.len() / ty.block_bytes();
    let mut out = vec![0u8; n / BLOCK * BLOCK_BYTES];
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(8).min(n.div_ceil(PIECE)).max(1);
    let share = n.div_ceil(threads).next_multiple_of(BLOCK);
    let convert = |src: &[u8], out: &mut [u8]| -> Result<()> {
        let mut x = vec![0f32; PIECE.min(src.len() / ty.block_bytes())];
        for (src, out) in src.chunks(PIECE * ty.block_bytes()).zip(out.chunks_mut(PIECE / BLOCK * BLOCK_BYTES)) {
            let x = &mut x[..src.len() / ty.block_bytes()];
            dequant::dequantize(ty, src, x)?;
            q8_0(x, out);
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let parts = src.chunks(share * ty.block_bytes()).zip(out.chunks_mut(share / BLOCK * BLOCK_BYTES));
        let jobs: Vec<_> = parts.map(|(src, out)| s.spawn(move || convert(src, out))).collect();
        jobs.into_iter().try_for_each(|j| j.join().expect("a conversion thread panicked"))
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_the_nearest_of_255_steps() {
        let n = 3 * PIECE + 5 * BLOCK;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7919 % 10007) as f32 / 5000.0 - 1.0) * (1.0 + (i / 32 % 9) as f32)).collect();
        for ty in [GgmlType::F32, GgmlType::BF16, GgmlType::F16] {
            let src: Vec<u8> = match ty {
                GgmlType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
                GgmlType::BF16 => x.iter().flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes()).collect(),
                _ => x.iter().flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes()).collect(),
            };
            let (mut want, mut got) = (vec![0f32; n], vec![0f32; n]);
            dequant::dequantize(ty, &src, &mut want).unwrap();
            let q = to_q8_0(ty, &src).unwrap();
            dequant::dequantize(GgmlType::Q8_0, &q, &mut got).unwrap();
            for (w, g) in want.chunks(BLOCK).zip(got.chunks(BLOCK)) {
                let max = w.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(w.iter().zip(g).all(|(a, b)| (a - b).abs() <= max / 254.0 * 1.12), "{ty}: {w:?} {g:?}");
            }
        }
        // All zeros stay zeros.
        assert!(to_q8_0(GgmlType::F32, &[0u8; 128]).unwrap().iter().all(|&b| b == 0));
    }
}
