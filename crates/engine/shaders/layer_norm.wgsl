// Y[row] = (X[row] - mean) / sqrt(var + eps) * Wt: LayerNorm with a weight
// and no bias (Nemotron-H's multi-token prediction head ends in one). One
// workgroup per row.
struct Params {
    n: u32,        // row length
    rows: u32,
    x_off: u32,    // first element of X
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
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
    let row = wg.y * 65535u + wg.x;
    if (row >= P.rows) {
        return;
    }
    let xb = P.x_off + row * P.n;
    var s = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        s += X[xb + c];
    }
    let mean = wg_sum(s, sg, lane, nsg) / f32(P.n);
    var ss = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let d = X[xb + c] - mean;
        ss += d * d;
    }
    let scale = inverseSqrt(wg_sum(ss, sg, lane, nsg) / f32(P.n) + P.eps);
    let yb = row * P.n;
    for (var c = li; c < P.n; c += 256u) {
        Y[yb + c] = (X[xb + c] - mean) * scale * Wt[c];
    }
}
