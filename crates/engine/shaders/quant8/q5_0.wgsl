//!include quant8_common
// Q5_0 (repacked, 5 words): [high bits] then 4 words of nibbles, byte j of
// which holds element j (low nibble) and j + 16 (high nibble); bit j of the
// high-bit word is the 5th bit of element j. weight = (q - 16) * d, kept as
// q (0..31) with offset -16d.
const QK: u32 = 32u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// q8_scale has an offset b (weight = a * q + b).
const Q8_OFFSET: bool = true;

// Four bits of `qh` from bit `s` as bit 4 of each byte.
fn q5_high(qh: u32, s: u32) -> u32 {
    let x = (qh >> s) & 0xfu;
    return ((x & 1u) | ((x & 2u) << 7u) | ((x & 4u) << 14u) | ((x & 8u) << 21u)) << 4u;
}

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 5u;
    let qh = W[o];
    let sh = 4u * h;
    let m = 0x0f0f0f0fu;
    let b = 16u * h;
    return vec4<u32>(
        ((W[o + 1u] >> sh) & m) | q5_high(qh, b),
        ((W[o + 2u] >> sh) & m) | q5_high(qh, b + 4u),
        ((W[o + 3u] >> sh) & m) | q5_high(qh, b + 8u),
        ((W[o + 4u] >> sh) & m) | q5_high(qh, b + 12u),
    );
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let d = dscale(gb);
    return vec3<f32>(d, d, -16.0 * d);
}
