//!include quant_common
// Q5_0 (repacked, 5 words): [high bits] then 4 words of nibbles; f16 scales at P.d_off.
// Bit j of the high-bit word is the 5th bit of element j; value = (q - 16) * d.
const QK: u32 = 32u;
const UNITS: u32 = 4u;

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 5u;
    let qh = W[o];
    let w = W[o + 1u + u];
    let d = dscale(gb);
    let a = (nib_lo(w) + bits4(qh, 4u * u) * 16.0 - 16.0) * d;
    let b = (nib_hi(w) + bits4(qh, 16u + 4u * u) * 16.0 - 16.0) * d;
    return Unit(a, b, 4u * u, 16u + 4u * u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 5u;
    let w = W[o + 1u + (e & 15u) / 4u];
    let q = select(nib_lo(w), nib_hi(w), e >= 16u);
    return (q + bits4(W[o], e) * 16.0 - 16.0) * dscale(gb);
}
