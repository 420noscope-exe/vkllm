// Mixture-of-experts matrix-vector products: for each (token, slot) pair p,
// Y[p] = W[expert(p)] · X[p / x_div] (+ B[expert(p)]).
// The weight tensor holds all experts' rows back to back (expert e owns rows
// e*m .. (e+1)*m); this chunk holds experts e0 .. e1. One workgroup row (y)
// per pair, so the expert is uniform within a workgroup.
//
// Streamed experts (see model/stream.rs) list the pairs of each chunk, sorted
// by expert, after the ids: workgroup row y then takes the pair IDS[e1 + y],
// and a dispatch covers only the pairs whose experts this chunk holds.
struct Params {
    m: u32,        // rows per expert
    k: u32,        // row length
    pairs: u32,    // tokens * experts used; with flag 2, the pairs in the list
    d_off: u32,
    x_div: u32,    // pairs per input row (experts used for gate/up, 1 for down)
    e0: u32,       // first expert in this weight chunk
    e1: u32,       // one past the last; with flag 2, where the pair list starts in IDS
    flags: u32,    // 1: add bias, 2: take pairs from a list
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> IDS: array<u32>;

//!include quant

// Rows per subgroup (see mul_mat_vec).
const NR: u32 = 1u;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) sgs: u32,
    @builtin(local_invocation_index) li: u32,
) {
    quant_init(li);
    let listed = (P.flags & 2u) != 0u;
    var pair = wg.y;
    if (listed) {
        pair = IDS[P.e1 + wg.y];
    }
    let e = IDS[pair];
    if (e < P.e0 || (!listed && (pair >= P.pairs || e >= P.e1))) {
        return;
    }
    let bpr = P.k / QK;
    let upr = bpr * UNITS;
    let xb = (pair / P.x_div) * (P.k / 4u);
    let base = (e - P.e0) * P.m;
    let per_wg = nsg * NR;
    for (var r0 = wg.x * per_wg; r0 < P.m; r0 += nwg.x * per_wg) {
        let row = r0 + sg * NR;
        var acc = array<f32, NR>();
        if (row < P.m) {
            var rb = array<u32, NR>();
            for (var r = 0u; r < NR; r++) {
                rb[r] = (base + min(row + r, P.m - 1u)) * bpr;
            }
            for (var u = lane; u < upr; u += sgs) {
                let blk = u / UNITS;
                let ui = u % UNITS;
                let q0 = load8(rb[0] + blk, ui);
                let xo = xb + blk * (QK / 4u);
                let xa = X[xo + q0.e0 / 4u];
                let xc = X[xo + q0.e1 / 4u];
                acc[0] += dot(q0.a, xa) + dot(q0.b, xc);
                for (var r = 1u; r < NR; r++) {
                    let q = load8(rb[r] + blk, ui);
                    acc[r] += dot(q.a, xa) + dot(q.b, xc);
                }
            }
        }
        for (var r = 0u; r < NR; r++) {
            let s = subgroupAdd(acc[r]);
            let rr = row + r;
            if (rr < P.m && lane == 0u) {
                var v = s;
                if ((P.flags & 1u) != 0u) {
                    v += B[e * P.m + rr];
                }
                Y[pair * P.m + rr] = v;
            }
        }
    }
}
