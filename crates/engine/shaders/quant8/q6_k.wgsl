//!include quant8_common
// Q6_K (widened, 56 words): 32 words low nibbles (ql), 16 words 2-bit highs
// (qh), 8 words of f16 scale products d·sc. Sub-block s = 4n + g
// (n: 128-element half, g: 32-element group) is elements n*128 + g*32 + l:
// ql word n*16 + (g % 2)*8 + l/4 (low nibbles for g < 2, else high), qh word
// n*8 + l/4 at bit 2g, scale n*8 + l/16 + 2g. weight = (q - 32) * d * sc,
// kept as the signed byte q - 32.
const QK: u32 = 256u;
// Separate scales for the two 16-element halves of a sub-block.
const Q8_SPLIT: bool = true;
// No offset: q8_scale's b is 0.
const Q8_OFFSET: bool = false;

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 56u;
    let n = s / 4u;
    let g = s % 4u;
    let lo = o + n * 16u + (g % 2u) * 8u + 4u * h;
    let hi = o + 32u + n * 8u + 4u * h;
    let shl = 4u * (g / 2u);
    let shh = 2u * g;
    var out: vec4<u32>;
    for (var i = 0u; i < 4u; i++) {
        let q = ((W[lo + i] >> shl) & 0x0f0f0f0fu) | (((W[hi + i] >> shh) & 0x03030303u) << 4u);
        // q - 32 as a signed byte: flip bit 5, then copy it into bits 6 and 7.
        let v = q ^ 0x20202020u;
        out[i] = v | (((v >> 5u) & 0x01010101u) * 0xc0u);
    }
    return out;
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    // Products si and si + 1 (si even) share one word.
    let si = (s / 4u) * 8u + 2u * (s % 4u);
    let p = unpack2x16float(W[gb * 56u + 48u + si / 2u]);
    return vec3<f32>(p.x, p.y, 0.0);
}
