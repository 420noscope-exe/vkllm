//!include quant_common
// Q4_K (widened on upload, 40 words): 8 words, the f16 pair (d·scale, dmin·min)
// of sub-blocks 0..7, then 32 words of nibbles. 64-element chunk j uses 32 bytes:
// low nibbles are sub-block 2j, high nibbles 2j+1. weight = D·q − M.
const QK: u32 = 256u;
const UNITS: u32 = 32u;

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 40u;
    let j = u / 8u;
    let i = u % 8u;
    let w = W[o + 8u + j * 8u + i];
    let s1 = unpack2x16float(W[o + 2u * j]);
    let s2 = unpack2x16float(W[o + 2u * j + 1u]);
    let a = nib_lo(w) * s1.x - s1.y;
    let b = nib_hi(w) * s2.x - s2.y;
    let e0 = 64u * j + 4u * i;
    return Unit(a, b, e0, e0 + 32u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 40u;
    let j = e / 64u;
    let hi = (e % 64u) >= 32u;
    let w = W[o + 8u + j * 8u + (e % 32u) / 4u];
    let s = unpack2x16float(W[o + 2u * j + select(0u, 1u, hi)]);
    return select(nib_lo(w), nib_hi(w), hi) * s.x - s.y;
}
