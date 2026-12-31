// Inkling 2's per-head work between the projections and attention, as
// llama.cpp's `inkling2` graph does it, one workgroup per (token, head),
// the heads being the n_head query heads, then the n_kv key heads, then
// the n_kv value heads:
//   queries: times the per-channel QC, then scaled to an L2 norm of at most
//     qk_clip (x * clip / max(|x|, clip)); and the head's relative-position
//     features R (n_rel per head) likewise with RC and rel_clip; in the
//     full-attention layers (`full`) both then times tau(p) = 1 + alpha *
//     ln(max(1, (p + 1) / floor));
//   keys: L2-capped at qk_clip, into the f16 cache;
//   values: RMS-normed (no weights), into the f16 cache.
// Position p goes to cache slot p % ctx (a ring for sliding-window layers).
struct Params {
    n_tok: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_rel: u32,
    pos0: u32,
    ctx: u32,
    full: u32,
    qk_clip: f32,
    rel_clip: f32,
    eps: f32,
    log_floor: f32,
    log_alpha: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> KC: array<u32>;
@group(0) @binding(4) var<storage, read_write> VC: array<u32>;
@group(0) @binding(5) var<storage, read> QC: array<f32>;
@group(0) @binding(6) var<storage, read_write> R: array<f32>;
@group(0) @binding(7) var<storage, read> RC: array<f32>;

const WG: u32 = 64u;

var<workgroup> xs: array<f32, 512>; // head_dim <= 512
var<workgroup> red: array<f32, 64>;

// The sum of every invocation's `v` (from uniform control flow).
fn total(li: u32, v: f32) -> f32 {
    workgroupBarrier();
    red[li] = v;
    workgroupBarrier();
    var s = 0.0;
    for (var i = 0u; i < WG; i++) {
        s += red[i];
    }
    return s;
}

//!include half

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let heads = P.n_head + 2u * P.n_kv;
    let id = wg.y * 65535u + wg.x;
    if (id >= P.n_tok * heads) {
        return;
    }
    let t = id / heads;
    let hh = id % heads;
    let hd = P.head_dim;
    let p = P.pos0 + t;
    let tau = select(1.0, 1.0 + P.log_alpha * log(max(1.0, (f32(p) + 1.0) / P.log_floor)), P.full != 0u);

    if (hh < P.n_head) {
        let h = hh;
        let base = (t * P.n_head + h) * hd;
        var ss = 0.0;
        for (var d = li; d < hd; d += WG) {
            let x = Q[base + d] * QC[h * hd + d];
            xs[d] = x;
            ss += x * x;
        }
        let f = P.qk_clip / max(sqrt(total(li, ss)), P.qk_clip) * tau;
        for (var d = li; d < hd; d += WG) {
            Q[base + d] = xs[d] * f;
        }
        let rb = (t * P.n_head + h) * P.n_rel;
        var r = 0.0;
        if (li < P.n_rel) {
            r = R[rb + li] * RC[h * P.n_rel + li];
        }
        let fr = P.rel_clip / max(sqrt(total(li, r * r)), P.rel_clip) * tau;
        if (li < P.n_rel) {
            R[rb + li] = r * fr;
        }
        return;
    }
    let is_v = hh >= P.n_head + P.n_kv;
    let h = hh - P.n_head - select(0u, P.n_kv, is_v);
    let base = (t * P.n_kv + h) * hd;
    var ss = 0.0;
    for (var d = li; d < hd; d += WG) {
        let x = select(K[base + d], V[base + d], is_v);
        xs[d] = x;
        ss += x * x;
    }
    let tot = total(li, ss);
    let f = select(P.qk_clip / max(sqrt(tot), P.qk_clip), inverseSqrt(tot / f32(hd) + P.eps), is_v);
    workgroupBarrier();
    let d2 = hd / 2u;
    let dst = (h * P.ctx + p % P.ctx) * d2;
    for (var d = li; d < d2; d += WG) {
        let v = pack_half(vec2<f32>(xs[2u * d], xs[2u * d + 1u]) * f);
        if (is_v) {
            VC[dst + d] = v;
        } else {
            KC[dst + d] = v;
        }
    }
}
