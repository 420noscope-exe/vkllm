//!include quant_common
// MXFP4 (repacked): 4 words of 4-bit e2m1 values per block; the 8-bit E8M0
// block exponents follow at word P.d_off, four per word.
// Byte j holds element j (low nibble) and j + 16 (high nibble).
const QK: u32 = 32u;
const UNITS: u32 = 4u;

// An e2m1 code (sign, 2-bit exponent, 1-bit mantissa) moved under an f16's
// sign, low exponent and top mantissa bits is the code's value times 2^-14
// (0.5 becomes an f16 subnormal); mx_scale puts the 2^14 back. Each mask
// below picks two codes, one per f16 half, so a word of eight codes takes
// four integer-op pairs and four unpacks. Decoding through float exponents
// costs several times more, and conversions and exp2 run at a quarter of the
// rate of other arithmetic on older GPUs.

// Codes in the low nibbles of bytes 0 and 2, 1 and 3 (elements 0 2, 1 3 of the run).
fn e2m1_lo(w: u32) -> vec4<f32> {
    let a = unpack2x16float(((w & 0x00070007u) << 9u) | ((w & 0x00080008u) << 12u));
    let b = unpack2x16float(((w & 0x07000700u) << 1u) | ((w & 0x08000800u) << 4u));
    return vec4<f32>(a.x, b.x, a.y, b.y);
}

// Codes in the high nibbles.
fn e2m1_hi(w: u32) -> vec4<f32> {
    let a = unpack2x16float(((w & 0x00700070u) << 5u) | ((w & 0x00800080u) << 8u));
    let b = unpack2x16float(((w & 0x70007000u) >> 3u) | (w & 0x80008000u));
    return vec4<f32>(a.x, b.x, a.y, b.y);
}

// The block's E8M0 exponent e as 2^(e-127), times the 2^14 left out above.
// (Exponents past 240 would overflow; no real weights come near them.)
fn mx_scale(gb: u32) -> f32 {
    let e = (W[P.d_off + gb / 4u] >> (8u * (gb % 4u))) & 0xffu;
    return bitcast<f32>(min(e + 14u, 254u) << 23u);
}

fn load8(gb: u32, u: u32) -> Unit {
    let w = W[gb * 4u + u];
    let d = mx_scale(gb);
    return Unit(e2m1_lo(w) * d, e2m1_hi(w) * d, 4u * u, 16u + 4u * u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    // Shifting a word right by 4 brings the high nibbles down to the low ones.
    let w = W[gb * 4u + (e & 15u) / 4u] >> select(0u, 4u, e >= 16u);
    return e2m1_lo(w) * mx_scale(gb);
}
