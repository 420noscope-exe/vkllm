// Inkling 2's loop controller input: the rows of A and B, each RMS-normed
// (no weights, eps 1e-6), side by side: Y[t] = [norm(A[t]) | norm(B[t])].
// One workgroup per (token, half).
struct Params {
    n: u32,      // row length of A and B
    n_tok: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

//!include reduce

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t = wg.y * 65535u + wg.x;
    if (t >= P.n_tok) {
        return;
    }
    let half = wg.z;
    let xb = t * P.n;
    var ss = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let v = select(A[xb + c], B[xb + c], half == 1u);
        ss += v * v;
    }
    let scale = inverseSqrt(wg_sum(ss, sg, lane, nsg) / f32(P.n) + 1e-6);
    let yb = (2u * t + half) * P.n;
    for (var c = li; c < P.n; c += 256u) {
        Y[yb + c] = select(A[xb + c], B[xb + c], half == 1u) * scale;
    }
}
