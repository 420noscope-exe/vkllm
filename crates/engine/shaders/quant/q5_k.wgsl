//!include quant_common
// Q5_K (native, 44 words): [d | dmin], 12 scale bytes, 8 words of high bits, 32 words of nibbles.
// High bit for chunk j: bit 2j (low nibbles) / 2j+1 (high nibbles) of byte l.
const QK: u32 = 256u;
const UNITS: u32 = 32u;

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 44u;
    let dm = unpack2x16float(W[o]);
    let j = u / 8u;
    let i = u % 8u;
    let w = W[o + 12u + j * 8u + i];
    let h = W[o + 4u + i];
    let sm = k4_pair(o + 1u, j);
    let s1 = sm.xy;
    let s2 = sm.zw;
    let a = (nib_lo(w) + byte_bits(h, 2u * j) * 16.0) * (dm.x * s1.x) - dm.y * s1.y;
    let b = (nib_hi(w) + byte_bits(h, 2u * j + 1u) * 16.0) * (dm.x * s2.x) - dm.y * s2.y;
    let e0 = 64u * j + 4u * i;
    return Unit(a, b, e0, e0 + 32u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 44u;
    let dm = unpack2x16float(W[o]);
    let j = e / 64u;
    let hi = (e % 64u) >= 32u;
    let i = (e % 32u) / 4u;
    let w = W[o + 12u + j * 8u + i];
    let sb = 2u * j + select(0u, 1u, hi);
    let s = scale_min_k4(o + 1u, sb);
    let q = select(nib_lo(w), nib_hi(w), hi) + byte_bits(W[o + 4u + i], sb) * 16.0;
    return q * (dm.x * s.x) - dm.y * s.y;
}
