// Inkling 2's attention softmax, in place over S[t][h][lo..=pos0+t] (`lo`
// follows the sliding window), one workgroup per row: each score gains the
// relative-position bias of its distance d = (pos0 + t) - p, the head's
// features R[t0 + t][h] times row d of the layer's bias table RB (0 from
// `extent` on), and the token's per-head sink logit SINK[t0 + t][h] joins
// the denominator (llama.cpp subtracts it from the bias and adds a zero
// sink, which is the same).
struct Params {
    n_head: u32,
    pos0: u32,
    kv_len: u32,   // row stride of S
    window: u32,
    n_rel: u32,    // <= MAXR
    extent: u32,
    t0: u32,       // the chunk's first token, for R and SINK
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<storage, read> R: array<f32>;
@group(0) @binding(2) var<storage, read> RB: array<f32>;
@group(0) @binding(3) var<storage, read> SINK: array<f32>;

//!include reduce

const MAXR: u32 = 32u;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t = wg.y;
    let h = wg.x;
    let tok = P.t0 + t;
    let base = (t * P.n_head + h) * P.kv_len;
    let pos = P.pos0 + t;
    let lo = select(0u, max(pos + 1u, P.window) - P.window, P.window > 0u);
    var r: array<f32, 32>;
    let rb = (tok * P.n_head + h) * P.n_rel;
    for (var i = 0u; i < P.n_rel; i++) {
        r[i] = R[rb + i];
    }
    var m = -3.0e38;
    for (var p = lo + li; p <= pos; p += 256u) {
        let d = pos - p;
        var b = 0.0;
        if (d < P.extent) {
            for (var i = 0u; i < P.n_rel; i++) {
                b += RB[d * P.n_rel + i] * r[i];
            }
        }
        let s = S[base + p] + b;
        S[base + p] = s;
        m = max(m, s);
    }
    let sink = SINK[tok * P.n_head + h];
    m = max(wg_max(m, sg, lane, nsg), sink);
    var sum = 0.0;
    for (var p = lo + li; p <= pos; p += 256u) {
        let e = exp(S[base + p] - m);
        S[base + p] = e;
        sum += e;
    }
    let inv = 1.0 / (wg_sum(sum, sg, lane, nsg) + exp(sink - m));
    for (var p = lo + li; p <= pos; p += 256u) {
        S[base + p] *= inv;
    }
}
