// Grouped RMS norm (Qwen 4's hyper-connection and Engram norms): each row of
// `n` floats of X (from float offset x_off) is normalized on its own and
// multiplied by the weight row of its stream, row % period:
//   Y[row][c] = X[row][c] / sqrt(mean(X[row]^2) + eps) * W[(row % period) * n + c]
// One workgroup per row.
struct Params {
    n: u32,
    rows: u32,
    x_off: u32,
    period: u32,
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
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
    let wb = (row % P.period) * P.n;
    let yb = row * P.n;
    for (var c = li; c < P.n; c += 256u) {
        Y[yb + c] = X[xb + c] * scale * W[wb + c];
    }
}
