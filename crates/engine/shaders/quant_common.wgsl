// Helpers shared by the weight-format decoders in quant/.
//
// Every format exposes the same interface to the matmul kernels:
//   const QK     elements per block
//   const UNITS  "units" per block; a unit is 8 weights in two runs of 4
//   fn load8(gb, u) -> Unit   unit u of global block gb, dequantized,
//                              with the element offsets (in the block) of both runs
//   fn load4(gb, e) -> vec4   4 consecutive weights starting at element e (e % 4 == 0)
// Units are laid out so that consecutive units read consecutive 32-bit words,
// which keeps a subgroup's loads coalesced in the matrix-vector kernel.
//
// Weights live in the global `W: array<u32>`. Formats whose blocks aren't a
// multiple of 4 bytes are repacked on upload (see engine/src/repack.rs): the
// block bodies come first, then their f16 scales packed two per word at word
// offset `P.d_off`.

struct Unit {
    a: vec4<f32>,
    b: vec4<f32>,
    e0: u32,
    e1: u32,
}

// The four low / high nibbles of the four bytes of `w`.
fn nib_lo(w: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>(w & 0xfu, (w >> 8u) & 0xfu, (w >> 16u) & 0xfu, (w >> 24u) & 0xfu));
}
fn nib_hi(w: u32) -> vec4<f32> {
    return nib_lo(w >> 4u);
}

// Two-bit field at bit `s` of each byte of `w`.
fn crumbs(w: u32, s: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>((w >> s) & 3u, (w >> (s + 8u)) & 3u, (w >> (s + 16u)) & 3u, (w >> (s + 24u)) & 3u));
}

// Bit `s` of each byte of `w`.
fn byte_bits(w: u32, s: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>((w >> s) & 1u, (w >> (s + 8u)) & 1u, (w >> (s + 16u)) & 1u, (w >> (s + 24u)) & 1u));
}

// Bits s..s+3 of `w`.
fn bits4(w: u32, s: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>((w >> s) & 1u, (w >> (s + 1u)) & 1u, (w >> (s + 2u)) & 1u, (w >> (s + 3u)) & 1u));
}

// Byte `i` of the byte array starting at word `o`.
fn byte_at(o: u32, i: u32) -> u32 {
    return (W[o + i / 4u] >> (8u * (i % 4u))) & 0xffu;
}

// Signed byte `i` of the byte array starting at word `o`.
fn sbyte_at(o: u32, i: u32) -> f32 {
    return f32(i32(byte_at(o, i) << 24u) >> 24u);
}

// The f16 scale of block `gb`, stored after the block bodies.
fn dscale(gb: u32) -> f32 {
    let w = unpack2x16float(W[P.d_off + gb / 2u]);
    return select(w.x, w.y, (gb & 1u) == 1u);
}

// 6-bit scale and min `j` (0..8) of a Q4_K / Q5_K block; the 12 scale bytes start at word `o`.
fn scale_min_k4(o: u32, j: u32) -> vec2<f32> {
    if (j < 4u) {
        return vec2<f32>(f32(byte_at(o, j) & 63u), f32(byte_at(o, j + 4u) & 63u));
    }
    let sc = (byte_at(o, j + 4u) & 0xfu) | ((byte_at(o, j - 4u) >> 6u) << 4u);
    let m = (byte_at(o, j + 4u) >> 4u) | ((byte_at(o, j) >> 6u) << 4u);
    return vec2<f32>(f32(sc), f32(m));
}

// Scales and mins of sub-blocks 2j and 2j+1 of a Q4_K / Q5_K block, as
// (scale_a, min_a, scale_b, min_b); the 12 scale bytes start at word `o`.
fn k4_pair(o: u32, j: u32) -> vec4<f32> {
    let sh = 8u * ((2u * j) & 3u);
    let a = W[o] >> sh;
    let b = W[o + 1u] >> sh;
    if (j < 2u) {
        return vec4<f32>(vec4<u32>(a & 63u, b & 63u, (a >> 8u) & 63u, (b >> 8u) & 63u));
    }
    let c = W[o + 2u] >> sh;
    return vec4<f32>(vec4<u32>(
        (c & 0xfu) | (((a >> 6u) & 3u) << 4u),
        ((c >> 4u) & 0xfu) | (((b >> 6u) & 3u) << 4u),
        ((c >> 8u) & 0xfu) | (((a >> 14u) & 3u) << 4u),
        ((c >> 12u) & 0xfu) | (((b >> 14u) & 3u) << 4u),
    ));
}
