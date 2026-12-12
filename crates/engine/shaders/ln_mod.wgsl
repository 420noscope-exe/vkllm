// LayerNorm without affine weights, then modulation (adaLN):
// Y[r] = (X[r] - mean) / sqrt(var + eps) * (1 + MOD[scale_off..]) + MOD[shift_off..].
// One workgroup per row.
struct Params {
    n: u32,
    rows: u32,
    scale_off: u32,
    shift_off: u32,
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> MOD: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

//!include reduce

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let row = wg.y * 65535u + wg.x;
    if (row >= P.rows) {
        return;
    }
    let b = row * P.n;
    var s = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        s += X[b + c];
    }
    let mean = wg_sum(s, sg, lane, nsg) / f32(P.n);
    var q = 0.0;
    for (var c = li; c < P.n; c += 256u) {
        let d = X[b + c] - mean;
        q += d * d;
    }
    let rstd = inverseSqrt(wg_sum(q, sg, lane, nsg) / f32(P.n) + P.eps);
    for (var c = li; c < P.n; c += 256u) {
        Y[b + c] = (X[b + c] - mean) * rstd * (1.0 + MOD[P.scale_off + c]) + MOD[P.shift_off + c];
    }
}
