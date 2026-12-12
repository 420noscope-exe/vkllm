//!include quant_common
// Q5_1 (native, 6 words): [d | m], [high bits], 4 words of nibbles; value = q * d + m.
const QK: u32 = 32u;
const UNITS: u32 = 4u;

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 6u;
    let dm = unpack2x16float(W[o]);
    let qh = W[o + 1u];
    let w = W[o + 2u + u];
    let a = (nib_lo(w) + bits4(qh, 4u * u) * 16.0) * dm.x + dm.y;
    let b = (nib_hi(w) + bits4(qh, 16u + 4u * u) * 16.0) * dm.x + dm.y;
    return Unit(a, b, 4u * u, 16u + 4u * u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 6u;
    let dm = unpack2x16float(W[o]);
    let w = W[o + 2u + (e & 15u) / 4u];
    let q = select(nib_lo(w), nib_hi(w), e >= 16u);
    return (q + bits4(W[o + 1u], e) * 16.0) * dm.x + dm.y;
}
