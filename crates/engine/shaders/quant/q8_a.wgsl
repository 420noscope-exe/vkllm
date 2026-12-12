//!include quant_common
// Q8_A (vkllm's 8-bit affine format, native, 9 words): [d | m] then 8 words
// of signed bytes, element j in byte j; value = q * d + m.
const QK: u32 = 32u;
const UNITS: u32 = 4u;

// Sign-extends the four bytes of `w` (unpack4xI8 would make naga require Int8).
fn i8x4(w: u32) -> vec4<f32> {
    let s = bitcast<i32>(w);
    return vec4<f32>(vec4<i32>(extractBits(s, 0u, 8u), extractBits(s, 8u, 8u), extractBits(s, 16u, 8u), extractBits(s, 24u, 8u)));
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 9u;
    let dm = unpack2x16float(W[o]);
    let w = o + 1u + 2u * u;
    return Unit(i8x4(W[w]) * dm.x + dm.y, i8x4(W[w + 1u]) * dm.x + dm.y, 8u * u, 8u * u + 4u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 9u;
    let dm = unpack2x16float(W[o]);
    return i8x4(W[o + 1u + e / 4u]) * dm.x + dm.y;
}
