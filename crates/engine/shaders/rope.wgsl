// Rotary position embedding, in place on X[token][head][dim].
// mode 0: rotate adjacent pairs (2i, 2i+1) (LLaMA); mode 1: pairs (i, i + n_rot/2) (NeoX, Qwen).
// The angle for pair i is position * INV[i]: the per-pair frequencies are
// computed on the host, which covers plain, linear, LLaMA 3 and YaRN scaling.
struct Params {
    n_tok: u32,
    n_heads: u32,
    head_dim: u32,
    n_rot: u32,
    pos0: u32,
    mode: u32,
    mscale: f32,   // YaRN magnitude correction (1 otherwise)
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> INV: array<f32>;

const TWO_PI: f32 = 6.283185307179586;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let half = P.n_rot / 2u;
    let idx = gid.y * nwg.x * 256u + gid.x;
    let total = P.n_tok * P.n_heads * half;
    if (idx >= total) {
        return;
    }
    let i = idx % half;
    let th = idx / half; // token * n_heads + head
    let t = th / P.n_heads;
    var theta = f32(P.pos0 + t) * INV[i];
    // Reduce to [-pi, pi]: GPU sin/cos are only accurate there.
    theta -= TWO_PI * round(theta / TWO_PI);
    let c = cos(theta) * P.mscale;
    let s = sin(theta) * P.mscale;
    let base = th * P.head_dim;
    var i0 = base + 2u * i;
    var i1 = i0 + 1u;
    if (P.mode == 1u) {
        i0 = base + i;
        i1 = base + i + half;
    }
    let x0 = X[i0];
    let x1 = X[i1];
    X[i0] = x0 * c - x1 * s;
    X[i1] = x0 * s + x1 * c;
}
