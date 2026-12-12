//!include quant_common
// Q6_K (widened on upload, 56 words): 32 words low nibbles (ql), 16 words 2-bit
// highs (qh), 8 words of f16 scale products d·sc (16 values).
// For half n (128 elements) and l in 0..32, with ql/qh/sc advanced by 64/32/8 bytes per half:
//   e = l      : ql[l] low,     qh[l] bits 0-1, sc[l/16]
//   e = l + 32 : ql[l+32] low,  qh[l] bits 2-3, sc[l/16 + 2]
//   e = l + 64 : ql[l] high,    qh[l] bits 4-5, sc[l/16 + 4]
//   e = l + 96 : ql[l+32] high, qh[l] bits 6-7, sc[l/16 + 6]
// value = (q - 32) * (d·sc).
const QK: u32 = 256u;
const UNITS: u32 = 32u;

// The d·sc product `si` (0..16) of the block at word `o`.
fn q6_scale(o: u32, si: u32) -> f32 {
    let p = unpack2x16float(W[o + 48u + si / 2u]);
    return select(p.x, p.y, (si & 1u) == 1u);
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 56u;
    let n = u / 16u;
    let r = u % 16u;
    let i = r % 8u;
    let sh = select(0u, 2u, r >= 8u); // 0: elements l and l+64, 2: l+32 and l+96
    let w = W[o + n * 16u + sh * 4u + i];
    let h = W[o + 32u + n * 8u + i];
    let si = n * 8u + i / 4u + sh;
    let a = (nib_lo(w) + crumbs(h, sh) * 16.0 - 32.0) * q6_scale(o, si);
    let b = (nib_hi(w) + crumbs(h, sh + 4u) * 16.0 - 32.0) * q6_scale(o, si + 4u);
    let e0 = n * 128u + sh * 16u + 4u * i;
    return Unit(a, b, e0, e0 + 64u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let o = gb * 56u;
    let n = e / 128u;
    let g = (e % 128u) / 32u;
    let i = (e % 32u) / 4u;
    let w = W[o + n * 16u + (g % 2u) * 8u + i];
    let h = W[o + 32u + n * 8u + i];
    let q = select(nib_lo(w), nib_hi(w), g >= 2u) + crumbs(h, 2u * g) * 16.0 - 32.0;
    return q * q6_scale(o, n * 8u + i / 4u + 2u * g);
}
