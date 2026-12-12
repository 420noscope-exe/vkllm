// Rotary embedding of adjacent pairs (2i, 2i+1) with per-token angle tables:
// TAB[t][i] holds cos, TAB[sin_off + t][i] sin (head_dim / 2 per token), so
// any position scheme (FLUX's 4-axis ids) works. In place on
// X[t * stride + off + head * head_dim ..].
struct Params {
    n_tok: u32,
    n_head: u32,
    head_dim: u32,
    stride: u32,
    off: u32,
    sin_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> TAB: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let half = P.head_dim / 2u;
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.n_head * half) {
        return;
    }
    let i = idx % half;
    let th = idx / half;
    let t = th / P.n_head;
    let h = th % P.n_head;
    let c = TAB[t * half + i];
    let s = TAB[P.sin_off + t * half + i];
    let o = t * P.stride + P.off + h * P.head_dim + 2u * i;
    let x0 = X[o];
    let x1 = X[o + 1u];
    X[o] = x0 * c - x1 * s;
    X[o + 1u] = x1 * c + x0 * s;
}
