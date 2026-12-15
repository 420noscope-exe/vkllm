// The low-rank gate input of a Qwen 4 hyper-connection mixer: the first `lr`
// values of each row of D (the down projection, possibly followed by the
// stream injection logits) scaled by 1/hc and passed through SiLU:
//   LO[t][i] = silu(D[t * d_stride + i] * inv)
struct Params {
    n_tok: u32,
    lr: u32,
    d_stride: u32,
    inv: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> D: array<f32>;
@group(0) @binding(1) var<storage, read_write> LO: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.lr) {
        return;
    }
    let t = idx / P.lr;
    let i = idx % P.lr;
    let v = D[t * P.d_stride + i] * P.inv;
    LO[idx] = v / (1.0 + exp(-v));
}
