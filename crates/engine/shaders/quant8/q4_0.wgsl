//!include quant8_common
// Q4_0 (repacked): byte j of the 4 words holds element j (low nibble) and j + 16
// (high nibble); weight = (q - 8) * d, kept as q (0..15) with offset -8d.
const QK: u32 = 32u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// q8_scale has an offset b (weight = a * q + b).
const Q8_OFFSET: bool = true;

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 4u;
    let sh = 4u * h;
    let m = 0x0f0f0f0fu;
    return vec4<u32>((W[o] >> sh) & m, (W[o + 1u] >> sh) & m, (W[o + 2u] >> sh) & m, (W[o + 3u] >> sh) & m);
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let d = dscale(gb);
    return vec3<f32>(d, d, -8.0 * d);
}
