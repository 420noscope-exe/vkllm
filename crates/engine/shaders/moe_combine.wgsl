// X[t][i] += sum over slots s of WTS[t][s] * Y[t*k + s][i]  (experts' outputs into the residual).
struct Params {
    n_tok: u32,
    n: u32,
    k: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read> WTS: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.n) {
        return;
    }
    let t = idx / P.n;
    let i = idx % P.n;
    var s = 0.0;
    for (var j = 0u; j < P.k; j++) {
        s += WTS[t * P.k + j] * Y[(t * P.k + j) * P.n + i];
    }
    X[idx] += s;
}
