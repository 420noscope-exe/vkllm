// Matrix-vector products for a few tokens at once: Y[t] = W · X[t] (+ bias)
// (+ Y[t]) for t < n, reading each weight once for up to MT tokens (a
// speculative-decoding verify batch costs far less than n single tokens).
// Each subgroup computes NR rows, so each input load serves NR rows. Same
// layout and parameters as mul_mat_vec.

struct Params {
    m: u32,
    k: u32,
    n: u32,
    d_off: u32,
    y_off: u32,
    y_stride: u32,
    flags: u32,    // 1: add bias B[b_off + row], 2: accumulate into Y
    b_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;

//!include quant

// Tokens per pass.
const MT: u32 = 8u;
// Rows per subgroup.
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
    let bpr = P.k / QK;
    let upr = bpr * UNITS;
    let k4 = P.k / 4u;
    let per_wg = nsg * NR;
    for (var t0 = 0u; t0 < P.n; t0 += MT) {
        let nt = min(MT, P.n - t0);
        for (var r0 = wg.x * per_wg; r0 < P.m; r0 += nwg.x * per_wg) {
            let row = r0 + sg * NR;
            var acc = array<array<f32, MT>, NR>();
            if (row < P.m) {
                var rb = array<u32, NR>();
                for (var r = 0u; r < NR; r++) {
                    rb[r] = min(row + r, P.m - 1u) * bpr;
                }
                for (var u = lane; u < upr; u += sgs) {
                    let blk = u / UNITS;
                    let ui = u % UNITS;
                    var q = array<Unit, NR>();
                    for (var r = 0u; r < NR; r++) {
                        q[r] = load8(rb[r] + blk, ui);
                    }
                    let xo = blk * (QK / 4u);
                    // Constant trip counts so the loops unroll and `acc` stays
                    // in registers (a variable index would spill it to memory).
                    for (var t = 0u; t < MT; t++) {
                        if (t < nt) {
                            let xb = (t0 + t) * k4 + xo;
                            let xa = X[xb + q[0].e0 / 4u];
                            let xc = X[xb + q[0].e1 / 4u];
                            for (var r = 0u; r < NR; r++) {
                                acc[r][t] += dot(q[r].a, xa) + dot(q[r].b, xc);
                            }
                        }
                    }
                }
            }
            for (var r = 0u; r < NR; r++) {
                for (var t = 0u; t < MT; t++) {
                    if (t >= nt) {
                        break;
                    }
                    let s = subgroupAdd(acc[r][t]);
                    let rr = row + r;
                    if (rr < P.m && lane == 0u) {
                        let yi = (t0 + t) * P.y_stride + P.y_off + rr;
                        var v = s;
                        if ((P.flags & 1u) != 0u) {
                            v += B[P.b_off + rr];
                        }
                        if ((P.flags & 2u) != 0u) {
                            v += Y[yi];
                        }
                        Y[yi] = v;
                    }
                }
            }
        }
    }
}
