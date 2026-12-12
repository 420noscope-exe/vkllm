//!include quant8_common
// MXFP4 (repacked): 4 words of 4-bit e2m1 codes per block, byte j holding
// element j (low nibble) and j + 16 (high nibble); the 8-bit E8M0 block
// exponents follow at word P.d_off, four per word. Twice an e2m1 value is
// an integer (0, 1, 2, 3, 4, 6, 8, 12, signed), so weight = q * 2^(e-128).
const QK: u32 = 32u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// No offset: q8_scale's b is 0.
const Q8_OFFSET: bool = false;

// Four e2m1 codes (one per byte) as int8 of twice their values.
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

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 4u;
    let sh = 4u * h;
    return vec4<u32>(e2m1_x2(W[o] >> sh), e2m1_x2(W[o + 1u] >> sh), e2m1_x2(W[o + 2u] >> sh), e2m1_x2(W[o + 3u] >> sh));
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let e = (W[P.d_off + gb / 4u] >> (8u * (gb % 4u))) & 0xffu;
    let d = ldexp(1.0, i32(e) - 128);
    return vec3<f32>(d, d, 0.0);
}
