// Matrix-vector product for token generation: Y[t] = W · X[t] (+ bias) (+ Y[t]).
// One subgroup computes one output row: its lanes walk the row's units, so a
// subgroup's loads are contiguous, then subgroupAdd reduces. This kernel is
// bound by memory bandwidth (every weight is read once per token).

struct Params {
    m: u32,        // rows in this weight chunk
    k: u32,        // row length
    n: u32,        // input vectors (tokens)
    d_off: u32,    // word offset of the f16 scale region (repacked formats)
    y_off: u32,    // first output element for this chunk (row offset)
    y_stride: u32, // output elements per token
    flags: u32,    // 1: add bias B[b_off + row], 2: accumulate into Y
    b_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;

//!include quant

// Rows per subgroup: each input load is reused for NR rows, and NR
// independent weight loads are in flight per lane.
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
    for (var t = 0u; t < P.n; t++) {
        // `r0` is uniform across the workgroup so subgroupAdd stays in uniform control flow.
        for (var r0 = wg.x * per_wg; r0 < P.m; r0 += nwg.x * per_wg) {
            let row = r0 + sg * NR;
            var acc = array<f32, NR>();
            if (row < P.m) {
                // Rows past the end repeat the last row; their results are dropped.
                var rb = array<u32, NR>();
                for (var r = 0u; r < NR; r++) {
                    rb[r] = min(row + r, P.m - 1u) * bpr;
                }
                let xb = t * k4;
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
                    let yi = t * P.y_stride + P.y_off + rr;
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
