// Helpers shared by the 8-bit weight decoders in quant8/, used by mul_mat_q8.
//
// Every format exposes its 32-element sub-blocks as 8-bit integers:
//   const QK                      elements per block
//   fn q8_words(gb, s, h) -> vec4<u32>   elements 16h .. 16h+15 of sub-block s
//                                        of global block gb, four per word, in order
//   fn q8_scale(gb, s) -> vec3<f32>      (a0, a1, b): weight = a_h * q + b, with
//                                        a0 for the first 16 elements and a1 for the rest
// Weights live in `W: array<u32>` as for the float decoders (quant/), with
// f16 block scales at word offset `P.d_off` where the format has them.

// The f16 scale of block `gb`, stored after the block bodies.
fn dscale(gb: u32) -> f32 {
    let w = unpack2x16float(W[P.d_off + gb / 2u]);
    return select(w.x, w.y, (gb & 1u) == 1u);
}

// Signed byte `i` of the byte array starting at word `o`.
fn sbyte_at(o: u32, i: u32) -> f32 {
    return f32(i32(((W[o + i / 4u] >> (8u * (i % 4u))) & 0xffu) << 24u) >> 24u);
}
