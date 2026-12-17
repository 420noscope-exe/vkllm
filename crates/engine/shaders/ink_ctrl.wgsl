// Inkling 2's loop controller output: the layer input X mixed with the
// previous pass's message M by the controller's gain and forget logits:
// OUT = X - tanh(F) * X + tanh(G) * M (elementwise, n values).
struct Params {
    n: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> M: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> F: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;

// tanh is ±1 in f32 beyond ±15; clamping keeps large inputs from becoming NaN.
fn tanh_c(x: f32) -> f32 {
    return tanh(clamp(x, -15.0, 15.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n) {
        return;
    }
    let x = X[i];
    OUT[i] = x - tanh_c(F[i]) * x + tanh_c(G[i]) * M[i];
}
