// In-place softmax of each row of X (rows of n): x = exp(scale * x - max) / sum.
struct Params {
    n: u32,
    rows: u32,
    scale: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;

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
    var m = -3.0e38;
    for (var c = li; c < P.n; c += 256u) {
        m = max(m, P.scale * X[b + c]);
    }
    m = wg_max(m, sg, lane, nsg);
    var s = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let e = exp(P.scale * X[b + c] - m);
        X[b + c] = e;
        s += e;
    }
    let inv = 1.0 / wg_sum(s, sg, lane, nsg);
    for (var c = li; c < P.n; c += 256u) {
        X[b + c] *= inv;
    }
}
