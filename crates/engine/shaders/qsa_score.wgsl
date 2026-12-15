// Qwen 4's QSA indexer scores (llama.cpp's lightning indexer with every head
// weighted by `scale`): for token t (position pos0 + t) and each block b it
// can see (b < (pos0 + t + 1) / block: the block is complete),
//   SC[t][b] = scale * sum_h relu(Q[t][h] . POOL[b])
// and -1 for the blocks it can't see. Q is [t][n_head][dim] (normed and
// rotated), POOL [b][dim]; rows of SC are n_blocks long.
struct Params {
    n_tok: u32,
    pos0: u32,
    n_head: u32,
    dim: u32,
    n_blocks: u32,
    block: u32,
    scale: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> POOL: array<f32>;
@group(0) @binding(2) var<storage, read_write> SC: array<f32>;

const MAXQ: u32 = 2048u;
var<workgroup> q: array<f32, MAXQ>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.y;
    let nq = P.n_head * P.dim;
    for (var i = li; i < nq; i += 64u) {
        q[i] = Q[t * nq + i];
    }
    workgroupBarrier();
    let b = wg.x * 64u + li;
    if (b >= P.n_blocks) {
        return;
    }
    let vis = (P.pos0 + t + 1u) / P.block;
    var score = -1.0;
    if (b < vis) {
        score = 0.0;
        for (var h = 0u; h < P.n_head; h++) {
            var d = 0.0;
            for (var i = 0u; i < P.dim; i++) {
                d += q[h * P.dim + i] * POOL[b * P.dim + i];
            }
            score += max(d, 0.0);
        }
        score *= P.scale;
    }
    SC[t * P.n_blocks + b] = score;
}
