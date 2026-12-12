//!include quant8_common
// Q8_0 (repacked): 8 words of int8 per block, f16 scales at P.d_off.
const QK: u32 = 32u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// No offset: q8_scale's b is 0.
const Q8_OFFSET: bool = false;

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 8u + 4u * h;
    return vec4<u32>(W[o], W[o + 1u], W[o + 2u], W[o + 3u]);
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let d = dscale(gb);
    return vec3<f32>(d, d, 0.0);
}
