//!include quant8_common
// Q4_1 (native, 5 words): [d | m] then 4 words of nibbles, byte j holding
// element j (low nibble) and j + 16 (high); weight = q * d + m.
const QK: u32 = 32u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// q8_scale has an offset b (weight = a * q + b).
const Q8_OFFSET: bool = true;

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 5u + 1u;
    let sh = 4u * h;
    let m = 0x0f0f0f0fu;
    return vec4<u32>((W[o] >> sh) & m, (W[o + 1u] >> sh) & m, (W[o + 2u] >> sh) & m, (W[o + 3u] >> sh) & m);
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let dm = unpack2x16float(W[gb * 5u]);
    return vec3<f32>(dm.x, dm.x, dm.y);
}
