// Y[row] = X[row] / sqrt(mean(X[row]^2) + eps) * Wt   (one workgroup per row).
// Also used per attention head (Qwen3's q/k norms) with n = head_dim.
// With add, Y += the result (Gemma's norms on attention and FFN outputs).

struct Params {
    n: u32,        // row length
    rows: u32,
    x_off: u32,    // first element of X
    eps: f32,
    add: u32,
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
    var ss = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let v = X[xb + c];
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P.n) + P.eps);
    let yb = row * P.n;
    for (var c = li; c < P.n; c += 256u) {
        let y = X[xb + c] * scale * Wt[c];
        if (P.add != 0u) {
            Y[yb + c] += y;
        } else {
            Y[yb + c] = y;
        }
    }
}
