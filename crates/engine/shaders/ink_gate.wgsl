// Inkling 2's attention output gate: X *= sigmoid(G) (elementwise, n values).
struct Params {
    n: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i < P.n) {
        X[i] = X[i] / (1.0 + exp(-G[i]));
    }
}
