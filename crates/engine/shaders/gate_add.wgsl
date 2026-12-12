// Gated residual: X[t][c] += MOD[g_off + c] * Y[t * y_stride + y_off + c].
struct Params {
    n_tok: u32,
    n: u32,
    y_stride: u32,
    y_off: u32,
    g_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read> MOD: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n_tok * P.n) {
        return;
    }
    let t = i / P.n;
    let c = i % P.n;
    X[i] += MOD[P.g_off + c] * Y[t * P.y_stride + P.y_off + c];
}
