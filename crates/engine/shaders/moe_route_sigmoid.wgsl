// Nemotron-H's and Inkling 2's expert routing (llama.cpp's sigmoid gating
// with a selection bias): p[e] = sigmoid(L[t][e]); the k experts with the
// highest p[e] + BIAS[e] (ties: lower index) are picked, with weights p[e],
// divided by their sum (at least `floor`: llama.cpp clamps it to 6.1e-5 for
// Nemotron-H and adds 1e-20 for Inkling 2, the same for any sum above
// 1e-13) if norm, times scale.
struct Params {
    n_tok: u32,
    n_expert: u32,
    k: u32,
    norm: u32,
    scale: f32,
    floor: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read> BIAS: array<f32>;
@group(0) @binding(2) var<storage, read_write> IDS: array<u32>;
@group(0) @binding(3) var<storage, read_write> WTS: array<f32>;

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= P.n_tok) {
        return;
    }
    let base = t * P.n_expert;
    var picked_sum = 0.0;
    var prev_v = 3.0e38;
    var prev_e = -1;
    for (var j = 0u; j < P.k; j++) {
        var best_v = -3.0e38;
        var best_e = -1;
        for (var e = 0u; e < P.n_expert; e++) {
            let v = sigmoid(L[base + e]) + BIAS[e];
            let after = v < prev_v || (v == prev_v && i32(e) > prev_e);
            if (after && (best_e < 0 || v > best_v)) {
                best_v = v;
                best_e = i32(e);
            }
        }
        prev_v = best_v;
        prev_e = best_e;
        let e = u32(max(best_e, 0));
        IDS[t * P.k + j] = e;
        let w = sigmoid(L[base + e]);
        WTS[t * P.k + j] = w;
        picked_sum += w;
    }
    var f = P.scale;
    if (P.norm != 0u) {
        f /= max(picked_sum, P.floor);
    }
    for (var j = 0u; j < P.k; j++) {
        WTS[t * P.k + j] *= f;
    }
}
