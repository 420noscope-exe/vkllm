// Gemma 4's audio encoder attention (llama.cpp's gemma4a.cpp): each token i
// attends to itself and the `ctx - 1` tokens before it (keys at or after
// token 0), per head. Score of key i - d: (q·QS) · (k · k_scale + REL[d]),
// QS the per-dimension query scale, REL[d] the projected relative position
// embedding of distance d; then cap · tanh(score / cap), softmax, and the
// weighted sum of the values. One workgroup per (token, head).
struct Params {
    n: u32,        // tokens
    n_head: u32,
    hd: u32,       // dimensions per head
    width: u32,    // row stride of Q, K, V, O and REL (n_head · hd)
    ctx: u32,      // keys per query at most (at most 16)
    k_scale: f32,
    cap: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read> REL: array<f32>;
@group(0) @binding(4) var<storage, read> QS: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;

//!include reduce

var<workgroup> sc: array<f32, 16>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let i = wg.x;
    let h = wg.y;
    if (i >= P.n || h >= P.n_head) {
        return;
    }
    let base = h * P.hd;
    let nk = min(P.ctx, i + 1u);
    for (var d = 0u; d < nk; d++) {
        let kr = (i - d) * P.width + base;
        let rr = d * P.width + base;
        var s = 0.0;
        for (var j = li; j < P.hd; j += 128u) {
            let q = Q[i * P.width + base + j] * QS[j];
            s += q * (K[kr + j] * P.k_scale + REL[rr + j]);
        }
        s = wg_sum(s, sg, lane, nsg);
        if (li == 0u) {
            sc[d] = P.cap * tanh(s / P.cap);
        }
    }
    workgroupBarrier();
    var m = -3.0e38;
    for (var d = 0u; d < nk; d++) {
        m = max(m, sc[d]);
    }
    var tot = 0.0;
    for (var d = 0u; d < nk; d++) {
        tot += exp(sc[d] - m);
    }
    for (var j = li; j < P.hd; j += 128u) {
        var acc = 0.0;
        for (var d = 0u; d < nk; d++) {
            acc += exp(sc[d] - m) * V[(i - d) * P.width + base + j];
        }
        O[i * P.width + base + j] = acc / tot;
    }
}
