// S[t][h][p] = scale * Q[t][h] · K[kv(h)][p] for p <= pos0 + t (causal), or
// with `bidir` for every p < kv_len (a batch of one image's tokens that
// attend to each other both ways: Gemma 3 and 4).
// A workgroup handles 64 positions for up to 8 query heads that share one KV
// head (grouped-query attention), so each K row is read once for all of them
// (4 in the _rep4 variant, for heads wider than 256). Position p is cache
// slot p % ctx (a ring for sliding-window layers).
struct Params {
    n_tok: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    pos0: u32,
    kv_len: u32,   // row stride of S (= pos0 + n_tok)
    ctx: u32,
    rep_groups: u32,
    scale: f32,
    window: u32,   // sliding window (0: none): keys p > pos - window
    bidir: u32,    // 1: every query sees keys < kv_len
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> KC: array<u32>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;

const REP: u32 = 8u;
var<workgroup> qs: array<f32, 2048>; // REP heads x head_dim (<= 2048 / REP)

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_rep = P.n_head / P.n_kv;
    let kvh = wg.y / P.rep_groups;
    let rg = wg.y % P.rep_groups;
    let h0 = kvh * n_rep + rg * REP;
    let nh = min(REP, n_rep - rg * REP);
    let t = wg.z;
    let hd = P.head_dim;
    let qb = (t * P.n_head + h0) * hd;
    for (var i = li; i < nh * hd; i += 64u) {
        qs[i] = Q[qb + i];
    }
    workgroupBarrier();

    let p = wg.x * 64u + li;
    let lo = select(0u, max(P.pos0 + t + 1u, P.window) - P.window, P.window > 0u);
    let end = select(P.pos0 + t + 1u, P.kv_len, P.bidir != 0u);
    if (p >= end || p < lo) {
        return;
    }
    var acc: array<f32, REP>;
    let d2 = hd / 2u;
    let kb = (kvh * P.ctx + p % P.ctx) * d2;
    for (var d = 0u; d < d2; d++) {
        let k = unpack2x16float(KC[kb + d]);
        for (var r = 0u; r < REP; r++) {
            let o = r * hd + 2u * d;
            acc[r] += k.x * qs[o] + k.y * qs[o + 1u];
        }
    }
    for (var r = 0u; r < nh; r++) {
        S[(t * P.n_head + h0 + r) * P.kv_len + p] = acc[r] * P.scale;
    }
}
