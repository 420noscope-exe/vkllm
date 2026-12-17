//!include quant8_common
// NVFP4 (uploaded unchanged, 9 words per 64-element block): word 0 holds the
// four unsigned E4M3 scales of the 16-element sub-blocks, words 1..8 the
// e2m1 codes, sub-block t in bytes 8t..8t+7 (byte j: element j low nibble,
// j + 8 high nibble). Twice an e2m1 value is an integer (0, 1, 2, 3, 4, 6,
// 8, 12, signed), so weight = q * E4M3 / 2.
const QK: u32 = 64u;
// Separate scales for the two 16-element halves of a sub-block.
const Q8_SPLIT: bool = true;
// No offset: q8_scale's b is 0.
const Q8_OFFSET: bool = false;

// Four e2m1 codes (the low nibble of each byte) as int8 of twice their values.
fn e2m1_x2(w: u32) -> u32 {
    // Twice the magnitudes 0..7, a nibble each: 0 1 2 3 4 6 8 12.
    let mags = 0xC8643210u;
    var r = 0u;
    for (var i = 0u; i < 4u; i++) {
        let c = (w >> (8u * i)) & 0xfu;
        let mag = (mags >> (4u * (c & 7u))) & 0xfu;
        r |= (select(mag, 256u - mag, (c & 8u) != 0u) & 0xffu) << (8u * i);
    }
    return r;
}

// Elements 16h .. 16h+15 of 32-element sub-block s are NVFP4 sub-block 2s + h.
fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 9u + 1u + 2u * (2u * s + h);
    return vec4<u32>(e2m1_x2(W[o]), e2m1_x2(W[o + 1u]), e2m1_x2(W[o] >> 4u), e2m1_x2(W[o + 1u] >> 4u));
}

// Half an unsigned E4M3 byte (ggml's ue4m3_to_fp32).
fn ue4m3_half(x: u32) -> f32 {
    let v = select(bitcast<f32>((x << 20u) + (119u << 23u)), f32(x & 7u) * 0.0009765625, x < 8u);
    return select(v, 0.0, x == 0x7fu);
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let w = W[gb * 9u] >> (16u * s);
    return vec3<f32>(ue4m3_half(w & 0x7fu), ue4m3_half((w >> 8u) & 0x7fu), 0.0);
}
