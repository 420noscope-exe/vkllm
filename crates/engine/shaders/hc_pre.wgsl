// Collapses Qwen 4's hc residual streams into one sub-block input: the mean
// over the streams of the normed streams XN, each gated by the sigmoid of
// its gate G (both [t][s][c]):
//   Y[t][c] = inv * sum_s XN[t][s][c] * sigmoid(G[t][s][c])
struct Params {
    n_tok: u32,
    n: u32,
    hc: u32,
    inv: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> XN: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.n) {
        return;
    }
    let t = idx / P.n;
    let c = idx % P.n;
    var acc = 0.0;
    for (var s = 0u; s < P.hc; s++) {
        let i = (t * P.hc + s) * P.n + c;
        acc += XN[i] / (1.0 + exp(-G[i]));
    }
    Y[idx] = acc * P.inv;
}
