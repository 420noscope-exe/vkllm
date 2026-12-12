//!include quant_common
// Q2_K (native, 21 words): 16 scale bytes (low nibble scale, high nibble min),
// 16 words of 2-bit quants, [d | dmin].
// Element n*128 + j*32 + l is bits 2j of byte n*32 + l, scale byte n*8 + 2j + l/16.
const QK: u32 = 256u;
const UNITS: u32 = 32u;

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 21u;
    let dm = unpack2x16float(W[o + 20u]);
    let n = u / 16u;
    let j0 = 2u * ((u / 8u) % 2u);
    let i = u % 8u;
    let w = W[o + 4u + n * 8u + i];
    let sa = byte_at(o, n * 8u + j0 * 2u + i / 4u);
    let sb = byte_at(o, n * 8u + j0 * 2u + 2u + i / 4u);
    let a = crumbs(w, 2u * j0) * (dm.x * f32(sa & 0xfu)) - dm.y * f32(sa >> 4u);
    let b = crumbs(w, 2u * j0 + 2u) * (dm.x * f32(sb & 0xfu)) - dm.y * f32(sb >> 4u);
    let e0 = n * 128u + j0 * 32u + 4u * i;
    return Unit(a, b, e0, e0 + 32u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 21u;
    let dm = unpack2x16float(W[o + 20u]);
    let n = e / 128u;
    let j = (e % 128u) / 32u;
    let i = (e % 32u) / 4u;
    let w = W[o + 4u + n * 8u + i];
    let s = byte_at(o, n * 8u + j * 2u + i / 4u);
    return crumbs(w, 2u * j) * (dm.x * f32(s & 0xfu)) - dm.y * f32(s >> 4u);
}
