//!include quant_common
// Q4_1 (native, 5 words): [d | m] then 4 words of nibbles; value = q * d + m.
const QK: u32 = 32u;
const UNITS: u32 = 4u;

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 5u;
    let dm = unpack2x16float(W[o]);
    let w = W[o + 1u + u];
    return Unit(nib_lo(w) * dm.x + dm.y, nib_hi(w) * dm.x + dm.y, 4u * u, 16u + 4u * u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 5u;
    let dm = unpack2x16float(W[o]);
    let w = W[o + 1u + (e & 15u) / 4u];
    return select(nib_lo(w), nib_hi(w), e >= 16u) * dm.x + dm.y;
}
