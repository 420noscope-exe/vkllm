//!include quant_common
// Q3_K (repacked, 27 words): 8 words high-bit mask, 16 words 2-bit quants,
// 3 words of packed 6-bit scales; f16 scales at P.d_off.
// Element n*128 + j*32 + l: bits 2j of byte n*32 + l, high bit (4n + j) of hmask[l];
// value = (q - (high ? 0 : 4)) * d * (scale - 32), scale index n*8 + 2j + l/16.
const QK: u32 = 256u;
const UNITS: u32 = 32u;

// The 6-bit scale s (0..16) from 12 packed bytes at word o.
fn q3_scale(o: u32, s: u32) -> f32 {
    let g = s / 4u;
    let b = s % 4u;
    let src = byte_at(o, b + select(0u, 4u, (g & 1u) == 1u));
    let low = select(src & 0xfu, src >> 4u, g >= 2u);
    let high = (byte_at(o, 8u + b) >> (2u * g)) & 3u;
    return f32(i32(low | (high << 4u)) - 32);
}

fn q3_vals(w: u32, hm: u32, n: u32, j: u32) -> vec4<f32> {
    return crumbs(w, 2u * j) - 4.0 + byte_bits(hm, 4u * n + j) * 4.0;
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 27u;
    let d = dscale(gb);
    let n = u / 16u;
    let j0 = 2u * ((u / 8u) % 2u);
    let i = u % 8u;
    let w = W[o + 8u + n * 8u + i];
    let hm = W[o + i];
    let si = n * 8u + j0 * 2u + i / 4u;
    let a = q3_vals(w, hm, n, j0) * (d * q3_scale(o + 24u, si));
    let b = q3_vals(w, hm, n, j0 + 1u) * (d * q3_scale(o + 24u, si + 2u));
    let e0 = n * 128u + j0 * 32u + 4u * i;
    return Unit(a, b, e0, e0 + 32u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 27u;
    let n = e / 128u;
    let j = (e % 128u) / 32u;
    let i = (e % 32u) / 4u;
    let w = W[o + 8u + n * 8u + i];
    let hm = W[o + i];
    return q3_vals(w, hm, n, j) * (dscale(gb) * q3_scale(o + 24u, n * 8u + j * 2u + i / 4u));
}
