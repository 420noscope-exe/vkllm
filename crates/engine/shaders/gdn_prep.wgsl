// Qwen 4's Gated DeltaNet inputs, in place. Workgroup x < 2 * n_k
// L2-normalizes query head x (x < n_k) or key head x - n_k of token y in the
// convolution output X (rows of x_stride: queries, keys, then values), as
// llama.cpp's build_gdn_l2_norm: v / sqrt(sum v^2 + eps). Workgroup
// x = 2 * n_k turns the token's BA row [b (n_v) | a (n_v)] into
// [beta = sigmoid(b) | g = softplus(a + DT[h]) * A[h]] (A is -exp(A_log)).
struct Params {
    n_tok: u32,
    n_k: u32,
    hd: u32,
    x_stride: u32,
    n_v: u32,
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> BA: array<f32>;
@group(0) @binding(2) var<storage, read> DT: array<f32>;
@group(0) @binding(3) var<storage, read> A: array<f32>;

//!include reduce

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t = wg.y;
    if (t >= P.n_tok) {
        return;
    }
    if (wg.x == 2u * P.n_k) {
        let b = t * 2u * P.n_v;
        for (var h = li; h < P.n_v; h += 128u) {
            BA[b + h] = 1.0 / (1.0 + exp(-BA[b + h]));
            let a = BA[b + P.n_v + h] + DT[h];
            // softplus, linear past 20 as ggml's
            var sp = a;
            if (a <= 20.0) {
                sp = log(1.0 + exp(a));
            }
            BA[b + P.n_v + h] = sp * A[h];
        }
        return;
    }
    let base = t * P.x_stride + wg.x * P.hd;
    var ss = 0.0;
    for (var i = li; i < P.hd; i += 128u) {
        let v = X[base + i];
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total + P.eps);
    for (var i = li; i < P.hd; i += 128u) {
        X[base + i] = X[base + i] * scale;
    }
}
