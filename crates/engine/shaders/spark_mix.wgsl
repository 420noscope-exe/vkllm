// The DSpark draft's view of the main model's hidden states (llama.cpp's
// `build_inject_ctx_mix`): for each token, the weighted sum of `ns` states
// X[s][t] (each `n` wide, `slot` floats apart) by the learned weights W,
// RMS-normed and scaled by Nw:
//   O[o] = rms_norm(sum_s W[s] * X[s][t]) * Nw,  t = t0 + r
// for rows r < `rows`. The output row o is r, or with `ring` > 0 the slot
// (pos0 + t) % ring of a ring of per-position rows. One workgroup per row.
struct Params {
    n: u32,
    ns: u32,
    slot: u32,
    t0: u32,
    rows: u32,
    ring: u32,
    pos0: u32,
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> Nw: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;

//!include reduce

fn mixed(t: u32, c: u32) -> f32 {
    var v = 0.0;
    for (var s = 0u; s < P.ns; s++) {
        v += W[s] * X[s * P.slot + t * P.n + c];
    }
    return v;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let r = wg.y * 65535u + wg.x;
    if (r >= P.rows) {
        return;
    }
    let t = P.t0 + r;
    var ss = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let v = mixed(t, c);
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P.n) + P.eps);
    var o = r;
    if (P.ring > 0u) {
        o = (P.pos0 + t) % P.ring;
    }
    for (var c = li; c < P.n; c += 256u) {
        O[o * P.n + c] = mixed(t, c) * scale * Nw[c];
    }
}
