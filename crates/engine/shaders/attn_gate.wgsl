// Qwen 4's gated attention, whose query projection QG holds per head the
// query, then the gate: [t][h][2 * hd]. mode 0 copies the queries out,
// A[t][h][d] = QG[t][h][d]; mode 1 gates the attention output in place,
// A[t][h][d] *= sigmoid(QG[t][h][hd + d]).
struct Params {
    n_tok: u32,
    n_head: u32,
    hd: u32,
    mode: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read> QG: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.n_head * P.hd) {
        return;
    }
    let th = idx / P.hd;
    let d = idx % P.hd;
    let src = th * 2u * P.hd + d;
    if (P.mode == 0u) {
        A[idx] = QG[src];
    } else {
        A[idx] *= 1.0 / (1.0 + exp(-QG[src + P.hd]));
    }
}
