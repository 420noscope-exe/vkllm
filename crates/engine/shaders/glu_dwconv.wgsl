// Gemma 4's audio conformer convolution, its first half (llama.cpp's
// gemma4a.cpp): the GLU of X (rows of 2·c: the first c values times the
// sigmoid of the last c), then a causal depthwise convolution over time,
// Y[t][ch] = Σ_j W[ch][j] · glu(t - (k - 1) + j)[ch], glu of rows before 0 being 0.
struct Params {
    n: u32,   // rows (time steps)
    c: u32,   // channels
    k: u32,   // kernel width
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n * P.c) {
        return;
    }
    let t = idx / P.c;
    let ch = idx % P.c;
    var acc = 0.0;
    for (var j = 0u; j < P.k; j++) {
        let back = P.k - 1u - j;
        if (t >= back) {
            let r = (t - back) * 2u * P.c;
            let a = X[r + ch];
            let g = X[r + P.c + ch];
            acc += W[ch * P.k + j] * a / (1.0 + exp(-g));
        }
    }
    Y[idx] = acc;
}
