//!include quant_common
// IQ2_XXS (repacked: the f16 scale d split off to P.d_off): 16 words per
// block, two for each 32 elements. The first holds four codebook indices, one
// per byte and 8 elements; the second four 7-bit sign masks and, in the top
// four bits, the scale s of the 32 elements. A codebook entry gives the
// magnitudes of its 8 elements as 2-bit levels (8, 25, 43); a sign mask's
// eighth bit makes the number of set bits even. weight = ±magnitude * d * (0.5 + s) / 4.
const QK: u32 = 256u;
const UNITS: u32 = 32u;

//!include iq2_xxs_grid

// The codebook in workgroup memory, two entries per word: indexing a constant
// array would copy it into every invocation's registers at each lookup.
var<workgroup> IQ2_LUT: array<u32, 128>;

// Fills IQ2_LUT; every invocation of the workgroup calls this first.
fn quant_init(li: u32) {
    if (li < 128u) {
        IQ2_LUT[li] = IQ2_XXS_GRID[li];
    }
    workgroupBarrier();
}

// Four weights: the levels in the low 8 bits of `c` times d, with the signs in
// bits 0 to 3 of `s`.
fn iq2_vals(c: u32, s: u32, d: f32) -> vec4<f32> {
    let l = (vec4<u32>(c) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u);
    let v = vec4<f32>(8u + 17u * l + (l >> vec4<u32>(1u))) * d;
    let sign = (vec4<u32>(s) << vec4<u32>(31u, 30u, 29u, 28u)) & vec4<u32>(0x80000000u);
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(v) ^ sign);
}

fn load8(gb: u32, u: u32) -> Unit {
    let o = gb * 16u + 2u * (u / 4u);
    let l = u % 4u;
    let bits = W[o + 1u];
    let i = (W[o] >> (8u * l)) & 0xffu;
    let c = IQ2_LUT[i >> 1u] >> (16u * (i & 1u));
    let s7 = (bits >> (7u * l)) & 127u;
    let s = s7 | ((countOneBits(s7) & 1u) << 7u);
    let d = dscale(gb) * (0.5 + f32(bits >> 28u)) * 0.25;
    return Unit(iq2_vals(c, s, d), iq2_vals(c >> 8u, s >> 4u, d), 8u * u, 8u * u + 4u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let q = load8(gb, e / 8u);
    return select(q.a, q.b, (e & 4u) != 0u);
}
