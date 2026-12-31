// The norm of an expert's output, each expert with its own weights (Ergo's
// ffn_post_exp_norm): for every (token, expert) pair p,
// X[p] = X[p] / sqrt(mean(X[p]^2) + eps) * Wt[IDS[p]].
// (one workgroup per pair). With streamed experts IDS names slots, and only
// the pairs listed from `list` on are ready.

struct Params {
    n: u32,        // row length
    pairs: u32,    // pairs to do
    eps: f32,
    list: u32,     // where their list starts in IDS; ~0: all pairs in order
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
@group(0) @binding(2) var<storage, read> IDS: array<u32>;

//!include reduce

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    var p = wg.y * 65535u + wg.x;
    if (p >= P.pairs) {
        return;
    }
    if (P.list != 0xffffffffu) {
        p = IDS[P.list + p];
    }
    let xb = p * P.n;
    let wb = IDS[p] * P.n;
    var ss = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let v = X[xb + c];
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P.n) + P.eps);
    for (var c = li; c < P.n; c += 256u) {
        X[xb + c] = X[xb + c] * scale * Wt[wb + c];
    }
}
