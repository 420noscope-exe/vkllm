// Qwen 4's QSA selection applied to attention scores S
// ([(t * n_head + h) * kv_len + p], before the softmax): positions of token
// t's complete blocks that it didn't pick (SC[t][block] < TH[t], see
// qsa_select) get a score that the softmax turns into 0. Its incomplete
// last block (the tail) is always kept; TH < 0 keeps everything.
struct Params {
    n_tok: u32,
    n_head: u32,
    pos0: u32,
    kv_len: u32,
    n_blocks: u32,
    block: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<storage, read> SC: array<f32>;
@group(0) @binding(2) var<storage, read> TH: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let t = gid.y;
    if (p >= P.kv_len || t >= P.n_tok) {
        return;
    }
    let pt = P.pos0 + t;
    let th = TH[t];
    if (p > pt || th < 0.0) {
        return;
    }
    let vis = (pt + 1u) / P.block;
    if (p >= vis * P.block || SC[t * P.n_blocks + p / P.block] >= th) {
        return;
    }
    for (var h = 0u; h < P.n_head; h++) {
        S[(t * P.n_head + h) * P.kv_len + p] = -3.0e38;
    }
}
