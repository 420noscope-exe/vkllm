//!include quant_common
// Q8_0 (repacked): 8 words of int8 per block, f16 scales at P.d_off.
const QK: u32 = 32u;
const UNITS: u32 = 4u;

// Sign-extends the four bytes of `w` (unpack4xI8 would make naga require Int8).
fn i8x4(w: u32) -> vec4<f32> {
    let s = bitcast<i32>(w);
    return vec4<f32>(vec4<i32>(extractBits(s, 0u, 8u), extractBits(s, 8u, 8u), extractBits(s, 16u, 8u), extractBits(s, 24u, 8u)));
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 8u + 2u * u;
    let d = dscale(gb);
    return Unit(i8x4(W[o]) * d, i8x4(W[o + 1u]) * d, 8u * u, 8u * u + 4u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    return i8x4(W[gb * 8u + e / 4u]) * dscale(gb);
}
