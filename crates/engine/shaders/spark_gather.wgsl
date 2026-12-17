// One row of a BF16 table into floats: D[dst_off + c] = W[row][c] for
// c < n, the row being the token IDX[idx_off] (the DSpark Markov head's
// `markov_w1` row of the previous token, which the GPU picked itself).
struct Params {
    n: u32,        // row length (even)
    idx_off: u32,  // u32 index of the row number in IDX
    dst_off: u32,  // first float of D
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> IDX: array<u32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;  // BF16 pairs, little-endian
@group(0) @binding(2) var<storage, read_write> D: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= P.n) {
        return;
    }
    let w = W[IDX[P.idx_off] * (P.n / 2u) + c / 2u];
    let bits = select(w & 0xffff0000u, w << 16u, c % 2u == 0u);
    D[P.dst_off + c] = bitcast<f32>(bits);
}
