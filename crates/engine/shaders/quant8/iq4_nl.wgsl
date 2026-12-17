//!include quant8_common
// IQ4_NL (repacked like Q4_0): byte j of the 4 words holds element j (low
// nibble) and j + 16 (high nibble); weight = level(q) * d, where the 16
// non-linear levels (ggml's `kvalues_iq4nl`) are themselves int8 values.
const QK: u32 = 32u;
// One scale per 32 elements (a0 == a1 in q8_scale).
const Q8_SPLIT: bool = false;
// No offset: q8_scale's b is 0.
const Q8_OFFSET: bool = false;

// The 16 levels as signed bytes, four per word (code c in byte c % 4 of word c / 4).
const IQ4_NL_LEVELS: vec4<u32> = vec4<u32>(0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);

// The levels of the four codes in the low nibbles of the bytes of `w`, as int8.
fn iq4_bytes(w: u32) -> u32 {
    var r = 0u;
    for (var i = 0u; i < 4u; i++) {
        let c = (w >> (8u * i)) & 0xfu;
        r |= ((IQ4_NL_LEVELS[c >> 2u] >> (8u * (c & 3u))) & 0xffu) << (8u * i);
    }
    return r;
}

fn q8_words(gb: u32, s: u32, h: u32) -> vec4<u32> {
    let o = gb * 4u;
    let sh = 4u * h;
    return vec4<u32>(iq4_bytes(W[o] >> sh), iq4_bytes(W[o + 1u] >> sh), iq4_bytes(W[o + 2u] >> sh), iq4_bytes(W[o + 3u] >> sh));
}

fn q8_scale(gb: u32, s: u32) -> vec3<f32> {
    let d = dscale(gb);
    return vec3<f32>(d, d, 0.0);
}
