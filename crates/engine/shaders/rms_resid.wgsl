// Y[row] = Y[row] * S + X[row] / sqrt(mean(X[row]^2) + eps) * Wt
// (one workgroup per row): a sub-block's normed output added to a residual
// that is itself scaled per channel (Ergo).

struct Params {
    n: u32,        // row length
    rows: u32,
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
@group(0) @binding(2) var<storage, read> S: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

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
    let b = row * P.n;
    var ss = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let v = X[b + c];
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P.n) + P.eps);
    for (var c = li; c < P.n; c += 256u) {
        Y[b + c] = Y[b + c] * S[c] + X[b + c] * scale * Wt[c];
    }
}
