// Adds a shared expert's output, gated per token by the sigmoid of its gate
// logit (Qwen 3.5/3.6's mixture of experts), to the residual:
//   X[t][c] += sigmoid(G[t * g_stride + g_off]) * Y[t][c]
// for n_tok tokens of n channels.
struct Params {
    n_tok: u32,
    n: u32,
    g_stride: u32,
    g_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n_tok * P.n) {
        return;
    }
    let t = i / P.n;
    X[i] += Y[i] / (1.0 + exp(-G[t * P.g_stride + P.g_off]));
}
