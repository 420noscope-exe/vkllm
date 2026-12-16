// Gemma 4 E2B/E4B per-layer input gate, in place:
// G[t][j] = gelu(G[t][j]) * P[off + t * stride + j] for t < n_tok, j < w
// (GELU with the tanh approximation, as `glu` mode 1).
struct Params {
    n_tok: u32,
    w: u32,
    stride: u32,
    off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> G: array<f32>;
@group(0) @binding(1) var<storage, read> IN: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n_tok * P.w) {
        return;
    }
    let t = i / P.w;
    let j = i % P.w;
    let g = G[i];
    // tanh saturates long before 10; clamping keeps large inputs from becoming NaN.
    let a = 0.5 * g * (1.0 + tanh(clamp(0.7978845608 * (g + 0.044715 * g * g * g), -10.0, 10.0)));
    G[i] = a * IN[P.off + t * P.stride + j];
}
