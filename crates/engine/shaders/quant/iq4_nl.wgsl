//!include quant_common
// IQ4_NL (repacked like Q4_0): 4 words of nibbles per block, f16 scales at
// P.d_off. Byte j holds element j (low nibble) and j + 16 (high nibble);
// weight = IQ4_NL_LEVELS[q] * d, ggml's non-linear `kvalues_iq4nl`.
const QK: u32 = 32u;
const UNITS: u32 = 4u;

// The 16 levels as signed bytes, four per word (code c in byte c % 4 of word c / 4):
// -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113.
const IQ4_NL_LEVELS: vec4<u32> = vec4<u32>(0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);

// The levels as floats, in workgroup memory: a lookup there is about twice
// as fast as picking the byte out of IQ4_NL_LEVELS (with 16 entries in 16
// banks, a subgroup's lookups never conflict).
var<workgroup> IQ4_LUT: array<f32, 16>;

// Fills IQ4_LUT; every invocation of the workgroup calls this first.
fn quant_init(li: u32) {
    if (li < 16u) {
        IQ4_LUT[li] = f32(i32(((IQ4_NL_LEVELS[li >> 2u] >> (8u * (li & 3u))) & 0xffu) << 24u) >> 24u);
    }
    workgroupBarrier();
}

// The levels of the four codes in the low nibbles of the bytes of `w`.
fn iq4_lo(w: u32) -> vec4<f32> {
    return vec4<f32>(IQ4_LUT[w & 0xfu], IQ4_LUT[(w >> 8u) & 0xfu], IQ4_LUT[(w >> 16u) & 0xfu], IQ4_LUT[(w >> 24u) & 0xfu]);
}

fn load8(gb: u32, u: u32) -> Unit {
    let w = W[gb * 4u + u];
    let d = dscale(gb);
    return Unit(iq4_lo(w) * d, iq4_lo(w >> 4u) * d, 4u * u, 16u + 4u * u);
}

fn load4(gb: u32, e: u32) -> vec4<f32> {
    let w = W[gb * 4u + (e & 15u) / 4u];
    return iq4_lo(select(w, w >> 4u, e >= 16u)) * dscale(gb);
}
