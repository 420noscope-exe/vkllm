//!include quant_common
// NVFP4 (uploaded unchanged, 9 words per 64-element block): word 0 holds the
// four unsigned E4M3 scales of the 16-element sub-blocks, words 1..8 the
// e2m1 codes. Sub-block s is bytes 8s..8s+7 of the codes: byte j holds
// element 16s + j (low nibble) and 16s + 8 + j (high nibble).
// weight = e2m1 * E4M3 (ggml's doubled table times half the scale). The
// per-tensor or per-expert `.scale` is applied by the caller.
const QK: u32 = 64u;
const UNITS: u32 = 8u;

// An e2m1 code (sign, 2-bit exponent, 1-bit mantissa) moved under an f16's
// sign, low exponent and top mantissa bits is the code's value times 2^-14
// (0.5 becomes an f16 subnormal); nv_scale puts the 2^14 back (see mxfp4.wgsl).
fn e2m1_lo(w: u32) -> vec4<f32> {
    let a = unpack2x16float(((w & 0x00070007u) << 9u) | ((w & 0x00080008u) << 12u));
    let b = unpack2x16float(((w & 0x07000700u) << 1u) | ((w & 0x08000800u) << 4u));
    return vec4<f32>(a.x, b.x, a.y, b.y);
}

fn e2m1_hi(w: u32) -> vec4<f32> {
    let a = unpack2x16float(((w & 0x00700070u) << 5u) | ((w & 0x00800080u) << 8u));
    let b = unpack2x16float(((w & 0x70007000u) >> 3u) | (w & 0x80008000u));
    return vec4<f32>(a.x, b.x, a.y, b.y);
}

// Sub-block s's unsigned E4M3 scale times 2^14 (the sign bit is ignored and
// 0x7F, NaN, reads as 0, as in ggml). Normal codes map straight onto an f32's
// exponent and top mantissa bits; subnormal ones are m * 2^-9.
fn nv_scale(gb: u32, s: u32) -> f32 {
    let x = (W[gb * 9u] >> (8u * s)) & 0x7fu;
    let normal = bitcast<f32>((x << 20u) + (134u << 23u));
    let v = select(normal, f32(x & 7u) * 32.0, x < 8u);
    return select(v, 0.0, x == 0x7fu);
}

fn load8(gb: u32, u: u32) -> Unit {
    let w = W[gb * 9u + 1u + u];
    let s = u / 2u;
    let d = nv_scale(gb, s);
    let e = 16u * s + 4u * (u % 2u);
    return Unit(e2m1_lo(w) * d, e2m1_hi(w) * d, e, e + 8u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let s = e / 16u;
    let r = e % 16u;
    let w = W[gb * 9u + 1u + 2u * s + (r & 7u) / 4u] >> select(0u, 4u, r >= 8u);
    return e2m1_lo(w) * nv_scale(gb, s);
}
