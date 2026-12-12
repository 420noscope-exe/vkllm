//!include quant8_common
// Q5_1 (native, 6 words): [d | m], [high bits], then 4 words of nibbles, byte
// j of which holds element j (low nibble) and j + 16 (high nibble); bit j of
// the high-bit word is the 5th bit of element j. weight = q * d + m.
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
    let o = gb * 6u;
    let qh = W[o + 1u];
    let sh = 4u * h;
    let m = 0x0f0f0f0fu;
    let b = 16u * h;
    return vec4<u32>(
        ((W[o + 2u] >> sh) & m) | q5_high(qh, b),
        ((W[o + 3u] >> sh) & m) | q5_high(qh, b + 4u),
        ((W[o + 4u] >> sh) & m) | q5_high(qh, b + 8u),
        ((W[o + 5u] >> sh) & m) | q5_high(qh, b + 12u),
    );
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let dm = unpack2x16float(W[gb * 6u]);
    return vec3<f32>(dm.x, dm.x, dm.y);
}
