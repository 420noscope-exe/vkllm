// Inkling 2's expert activation (SITU) on fused gate/up rows, one per
// (token, slot) pair p: with g = UP[p][j] and u = UP[p][ff + j], each times
// the pair's expert scale S[IDS[p]] when `scaled` (NVFP4 experts' per-expert
// `ffn_gate_up_exps.scale`),
//   G[p][j] = beta * tanh(g / beta) * sigmoid(g) * lb * tanh(u / lb).
struct Params {
    pairs: u32,
    ff: u32,
    beta: f32,
    lb: f32,
    scaled: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> UP: array<f32>;
@group(0) @binding(1) var<storage, read_write> G: array<f32>;
@group(0) @binding(2) var<storage, read> IDS: array<u32>;
@group(0) @binding(3) var<storage, read> S: array<f32>;

// tanh is ±1 in f32 beyond ±15; clamping keeps large inputs from becoming NaN.
fn tanh_c(x: f32) -> f32 {
    return tanh(clamp(x, -15.0, 15.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.pairs * P.ff) {
        return;
    }
    let p = i / P.ff;
    let j = i % P.ff;
    var sc = 1.0;
    if (P.scaled != 0u) {
        sc = S[IDS[p]];
    }
    let g = UP[p * 2u * P.ff + j] * sc;
    let u = UP[p * 2u * P.ff + P.ff + j] * sc;
    G[i] = P.beta * tanh_c(g / P.beta) / (1.0 + exp(-g)) * P.lb * tanh_c(u / P.lb);
}
