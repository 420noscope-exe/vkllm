// The gated output norm of the Gated DeltaNet, in place on Y ([t][h][hd]):
// an RMS norm per head times W, gated by sigmoid(z) (Qwen 4) or, with
// `silu`, by silu(z) = z * sigmoid(z) (Qwen 3.5 and 3.6):
//   Y[t][h][j] = Y[t][h][j] / sqrt(mean_j Y^2 + eps) * W[j] * gate(Z[t * z_stride + z_off + h * hd + j])
// One workgroup per (head, token).
struct Params {
    n_tok: u32,
    n_head: u32,
    hd: u32,
    z_stride: u32,
    z_off: u32,
    eps: f32,
    silu: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> Y: array<f32>;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;

//!include reduce

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let h = wg.x;
    let t = wg.y;
    if (t >= P.n_tok) {
        return;
    }
    let base = (t * P.n_head + h) * P.hd;
    var ss = 0.0;
    for (var i = li; i < P.hd; i += 128u) {
        let v = Y[base + i];
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P.hd) + P.eps);
    let zb = t * P.z_stride + P.z_off + h * P.hd;
    for (var i = li; i < P.hd; i += 128u) {
        let z = Z[zb + i];
        var g = 1.0 / (1.0 + exp(-z));
        if (P.silu != 0u) {
            g *= z;
        }
        Y[base + i] = Y[base + i] * scale * W[i] * g;
    }
}
