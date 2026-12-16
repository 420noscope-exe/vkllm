// In-place causal softmax over S[t][h][lo..=pos0+t]; one workgroup per row.
// `lo` follows the sliding window. With `bidir`, rows run to kv_len (a batch
// of one image's tokens that attend to each other both ways: Gemma 3 and 4). With attention sinks (gpt-oss), each head's
// learned logit SINK[h] joins the denominator without contributing a value.

struct Params {
    n_head: u32,
    pos0: u32,
    kv_len: u32,
    window: u32,
    has_sink: u32,
    bidir: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> S: array<f32>;
@group(0) @binding(1) var<storage, read> SINK: array<f32>;

//!include reduce

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t = wg.y;
    let base = (t * P.n_head + wg.x) * P.kv_len;
    let causal = P.pos0 + t + 1u;
    let lo = select(0u, max(causal, P.window) - P.window, P.window > 0u);
    let n = select(causal, P.kv_len, P.bidir != 0u);
    var m = -3.0e38;
    for (var p = lo + li; p < n; p += 256u) {
        m = max(m, S[base + p]);
    }
    m = wg_max(m, sg, lane, nsg);
    var sink = -3.0e38;
    if (P.has_sink != 0u) {
        sink = SINK[wg.x];
        m = max(m, sink);
    }
    var s = 0.0;
    for (var p = lo + li; p < n; p += 256u) {
        let e = exp(S[base + p] - m);
        S[base + p] = e;
        s += e;
    }
    s = wg_sum(s, sg, lane, nsg);
    if (P.has_sink != 0u) {
        s += exp(sink - m);
    }
    let inv = 1.0 / s;
    for (var p = lo + li; p < n; p += 256u) {
        S[base + p] *= inv;
    }
}
