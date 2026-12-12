//!include quant_common
// f32 weights; a "block" is 8 elements.
const QK: u32 = 8u;
const UNITS: u32 = 1u;

fn f4(o: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(W[o], W[o + 1u], W[o + 2u], W[o + 3u]));
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 8u;
    return Unit(f4(o), f4(o + 4u), 0u, 4u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    return f4(gb * 8u + e);
}
