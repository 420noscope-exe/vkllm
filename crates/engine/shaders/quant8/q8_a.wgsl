//!include quant8_common
// Q8_A (native, 9 words): [d | m] then 8 words of signed bytes; weight = q * d + m.
const QK: u32 = 32u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// q8_scale has an offset b (weight = a * q + b).
const Q8_OFFSET: bool = true;

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 9u + 1u + 4u * h;
    return vec4<u32>(W[o], W[o + 1u], W[o + 2u], W[o + 3u]);
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let dm = unpack2x16float(W[gb * 9u]);
    return vec3<f32>(dm.x, dm.x, dm.y);
}
