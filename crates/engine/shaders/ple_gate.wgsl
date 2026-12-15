// Qwen 4's Engram gate (llama.cpp's qwen4exp build_ple): per token t and
// residual stream s, the key K[t][s] (from the n-gram embedding) and the
// stream R[t][s] are RMS-normed (weights WK[s], WQ[s]); their dot product d,
// over sqrt(n), gives the stream's gate sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
// on the shared value V[t]:
//   G[t][s][c] = V[t][c] * gate[t][s]
// One workgroup per (stream, token).
struct Params {
    n_tok: u32,
    n: u32,
    hc: u32,
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> K: array<f32>;
@group(0) @binding(1) var<storage, read> R: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read> WK: array<f32>;
@group(0) @binding(4) var<storage, read> WQ: array<f32>;
@group(0) @binding(5) var<storage, read_write> G: array<f32>;

//!include reduce

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let s = wg.x;
    let t = wg.y;
    if (t >= P.n_tok) {
        return;
    }
    let row = (t * P.hc + s) * P.n;
    let wb = s * P.n;
    var kk = 0.0;
    var rr = 0.0;
    var kr = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let k = K[row + c];
        let r = R[row + c];
        kk += k * k;
        rr += r * r;
        kr += k * WK[wb + c] * r * WQ[wb + c];
    }
    let skk = wg_sum(kk, sg, lane, nsg);
    let srr = wg_sum(rr, sg, lane, nsg);
    let skr = wg_sum(kr, sg, lane, nsg);
    let n = f32(P.n);
    let d = skr * inverseSqrt(skk / n + P.eps) * inverseSqrt(srr / n + P.eps) / sqrt(n);
    let gate = 1.0 / (1.0 + exp(-sign(d) * sqrt(max(abs(d), 1e-6))));
    for (var c = li; c < P.n; c += 256u) {
        G[row + c] = V[t * P.n + c] * gate;
    }
}
