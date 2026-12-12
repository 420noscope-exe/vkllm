//!include quant_common
// Q4_0 (repacked): 4 words of nibbles per block, f16 scales at P.d_off.
// Byte j holds element j (low nibble) and j + 16 (high nibble); value = (q - 8) * d.
const QK: u32 = 32u;
const UNITS: u32 = 4u;

fn load8(gb: u32, u: u32) -> Unit {
    let w = W[gb * 4u + u];
    let d = dscale(gb);
    return Unit((nib_lo(w) - 8.0) * d, (nib_hi(w) - 8.0) * d, 4u * u, 16u + 4u * u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let w = W[gb * 4u + (e & 15u) / 4u];
    let q = select(nib_lo(w), nib_hi(w), e >= 16u);
    return (q - 8.0) * dscale(gb);
}
