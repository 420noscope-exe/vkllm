// Adds a Qwen 4 sub-block's output B ([t][c]) back into every residual
// stream X ([t][s][c]), scaled per stream by 2 * sigmoid of its injection
// logit (D[t * d_stride + d_off + s], times inv = 1/hc). With `has_shared`, the
// shared expert's output SH, gated per token by sigmoid(SG[t]), is added to
// B first:
//   X[t][s][c] += (B[t][c] + SH[t][c] * sigmoid(SG[t])) * 2 * sigmoid(D[..s] * inv)
struct Params {
    n_tok: u32,
    n: u32,
    hc: u32,
    d_stride: u32,
    d_off: u32,
    inv: f32,
    has_shared: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read> SH: array<f32>;
@group(0) @binding(4) var<storage, read> SG: array<f32>;

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.n) {
        return;
    }
    let t = idx / P.n;
    let c = idx % P.n;
    var b = B[idx];
    if (P.has_shared != 0u) {
        b += SH[idx] * sigmoid(SG[t]);
    }
    for (var s = 0u; s < P.hc; s++) {
        let w = 2.0 * sigmoid(D[t * P.d_stride + P.d_off + s] * P.inv);
        X[(t * P.hc + s) * P.n + c] += b * w;
    }
}
