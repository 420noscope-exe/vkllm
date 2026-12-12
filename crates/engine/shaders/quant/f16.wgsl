//!include quant_common
// f16 weights; a "block" is 8 elements (4 words).
const QK: u32 = 8u;
const UNITS: u32 = 1u;

fn h4(o: u32) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(W[o]), unpack2x16float(W[o + 1u]));
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 4u;
    return Unit(h4(o), h4(o + 2u), 0u, 4u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    return h4(gb * 4u + e / 2u);
}
