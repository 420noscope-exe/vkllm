//!include quant_common
// bf16 weights; a "block" is 8 elements (4 words).
const QK: u32 = 8u;
const UNITS: u32 = 1u;

fn b4(o: u32) -> vec4<f32> {
    let w0 = W[o];
    let w1 = W[o + 1u];
    return bitcast<vec4<f32>>(vec4<u32>(w0 << 16u, w0 & 0xffff0000u, w1 << 16u, w1 & 0xffff0000u));
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 4u;
    return Unit(b4(o), b4(o + 2u), 0u, 4u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    return b4(gb * 4u + e / 2u);
}
