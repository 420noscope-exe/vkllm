// Picks each token's experts from router logits L[token][expert].
// mode 0: softmax over all experts, take the top k, optionally renormalise
//         (Qwen3-MoE); mode 1: take the top k logits, softmax over them (gpt-oss).
struct Params {
    n_tok: u32,
    n_expert: u32,
    k: u32,
    mode: u32,
    norm: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> L: array<f32>;
@group(0) @binding(1) var<storage, read_write> IDS: array<u32>;
@group(0) @binding(2) var<storage, read_write> WTS: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= P.n_tok) {
        return;
    }
    let base = t * P.n_expert;
    var mx = -3.0e38;
    for (var e = 0u; e < P.n_expert; e++) {
        mx = max(mx, L[base + e]);
    }
    var total = 0.0;
    if (P.mode == 0u) {
        for (var e = 0u; e < P.n_expert; e++) {
            total += exp(L[base + e] - mx);
        }
    }
    // Selection by repeated arg-max in (logit desc, index asc) order; k is small.
    var picked_sum = 0.0;
    var prev_v = 3.0e38;
    var prev_e = -1;
    for (var j = 0u; j < P.k; j++) {
        var best_v = -3.0e38;
        var best_e = -1;
        for (var e = 0u; e < P.n_expert; e++) {
            let v = L[base + e];
            let after = v < prev_v || (v == prev_v && i32(e) > prev_e);
            // Only a strictly larger value replaces: ties keep the lower index.
            if (after && (best_e < 0 || v > best_v)) {
                best_v = v;
                best_e = i32(e);
            }
        }
        prev_v = best_v;
        prev_e = best_e;
        IDS[t * P.k + j] = u32(max(best_e, 0));
        var w = exp(best_v - mx);
        if (P.mode == 0u) {
            w /= total;
        }
        WTS[t * P.k + j] = w;
        picked_sum += w;
    }
    if (P.mode == 1u || P.norm != 0u) {
        for (var j = 0u; j < P.k; j++) {
            WTS[t * P.k + j] /= picked_sum;
        }
    }
}
