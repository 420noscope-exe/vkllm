// GELU-gated linear unit over fused gate/up rows (Gemma 4's ffn_gate_up_exps):
// each of the `n / half` input rows of U holds `half` gate values, then `half`
// up values; G[p * half + j] = gelu(U[p * 2 * half + j]) * U[p * 2 * half + half + j].
struct Params {
    n: u32,    // outputs (rows * half)
    half: u32, // gate (= up) values per row
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> G: array<f32>;
@group(0) @binding(1) var<storage, read> U: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n) {
        return;
    }
    let p = i / P.half;
    let j = i % P.half;
    let g = U[p * 2u * P.half + j];
    let u = U[p * 2u * P.half + P.half + j];
    // tanh approximation, as glu's mode 1; clamped so large inputs don't become NaN.
    let a = 0.5 * g * (1.0 + tanh(clamp(0.7978845608 * (g + 0.044715 * g * g * g), -10.0, 10.0)));
    G[i] = a * u;
}
