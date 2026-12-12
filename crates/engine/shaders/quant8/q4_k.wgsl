//!include quant8_common
// Q4_K (widened on upload, 40 words): 8 words, the f16 pair (d·scale, dmin·min)
// of sub-blocks 0..7, then 32 words of nibbles: 64-element chunk j has
// sub-block 2j in the low nibbles of its 8 words and 2j+1 in the high ones.
// weight = D * q - M.
const QK: u32 = 256u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// q8_scale has an offset b (weight = a * q + b).
const Q8_OFFSET: bool = true;

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 40u + 8u + (s / 2u) * 8u + 4u * h;
    let sh = 4u * (s % 2u);
    let m = 0x0f0f0f0fu;
    return vec4<u32>((W[o] >> sh) & m, (W[o + 1u] >> sh) & m, (W[o + 2u] >> sh) & m, (W[o + 3u] >> sh) & m);
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let dm = unpack2x16float(W[gb * 40u + s]);
    return vec3<f32>(dm.x, dm.x, -dm.y);
}
