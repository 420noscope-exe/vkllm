// Mamba2's gated, grouped RMS norm, in place (llama.cpp: y * silu(z), then
// RMS norm over each group of d_inner / n_group values, times the weight):
//   v = Y[t][i] * silu(Z[t][i]);  Y[t][i] = v / sqrt(mean_group(v^2) + eps) * W[i]
// One workgroup per (group, token).
struct Params {
    d_inner: u32,
    group_len: u32,  // d_inner / n_group
    z_stride: u32,   // floats per token in ZX (z is at the start of each row)
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> Y: array<f32>; // [n_tok][d_inner]
@group(0) @binding(1) var<storage, read> ZX: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;       // [d_inner]

//!include reduce

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let g = wg.x;
    let t = wg.y;
    let yb = t * P.d_inner + g * P.group_len;
    let zb = t * P.z_stride + g * P.group_len;
    var ss = 0.0;
    for (var i = li; i < P.group_len; i += 256u) {
        let z = ZX[zb + i];
        let v = Y[yb + i] * z / (1.0 + exp(-z));
        Y[yb + i] = v;
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P.group_len) + P.eps);
    for (var i = li; i < P.group_len; i += 256u) {
        Y[yb + i] = Y[yb + i] * scale * W[g * P.group_len + i];
    }
}
