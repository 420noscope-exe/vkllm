// O[t][h] = sum_p S[t][h][p] * V[kv(h)][p] over positions p <= pos0 + t (with
// `bidir`, p < kv_len: see attn_scores.wgsl).
// Positions are split across workgroups (x) when decoding long contexts;
// with more than one split, partial sums go to O at [split][t][h][dim] and
// attn_merge adds them up. Position p is cache slot p % ctx; the _rep4
// variant takes 4 heads per workgroup (for heads wider than 256).
struct Params {
    n_tok: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    pos0: u32,
    kv_len: u32,
    ctx: u32,
    rep_groups: u32,
    split_len: u32,
    window: u32,
    bidir: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> S: array<f32>;
@group(0) @binding(1) var<storage, read> VC: array<u32>;
@group(0) @binding(2) var<storage, read_write> O: array<vec2<f32>>;

const REP: u32 = 8u;
var<workgroup> part: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_rep = P.n_head / P.n_kv;
    let kvh = wg.y / P.rep_groups;
    let rg = wg.y % P.rep_groups;
    let h0 = kvh * n_rep + rg * REP;
    let nh = min(REP, n_rep - rg * REP);
    let t = wg.z;
    let d2 = P.head_dim / 2u;
    let ns = 256u / d2;           // position slices per workgroup
    let dw = li % d2;
    let slice = li / d2;
    let p_end = min(select(P.pos0 + t + 1u, P.kv_len, P.bidir != 0u), (wg.x + 1u) * P.split_len);
    let lo = select(0u, max(P.pos0 + t + 1u, P.window) - P.window, P.window > 0u);
    let p_begin = max(lo, wg.x * P.split_len);

    var acc: array<vec2<f32>, REP>;
    if (slice < ns) {
        for (var p = p_begin + slice; p < p_end; p += ns) {
            let v = unpack2x16float(VC[(kvh * P.ctx + p % P.ctx) * d2 + dw]);
            let sb = (t * P.n_head + h0) * P.kv_len + p;
            for (var r = 0u; r < REP; r++) {
                // Heads past the group's last repeat it (stays in bounds); results are dropped.
                acc[r] += S[sb + min(r, nh - 1u) * P.kv_len] * v;
            }
        }
    }
    let out_base = (wg.x * P.n_tok + t) * P.n_head * d2;
    for (var r = 0u; r < REP; r++) {
        part[li] = acc[r];
        workgroupBarrier();
        if (slice == 0u && r < nh) {
            var s = part[dw];
            for (var i = 1u; i < ns; i++) {
                s += part[i * d2 + dw];
            }
            O[out_base + (h0 + r) * d2 + dw] = s;
        }
        workgroupBarrier();
    }
}
