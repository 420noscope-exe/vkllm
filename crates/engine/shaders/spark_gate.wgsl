// The DSpark Markov head's recurrent step (Inkling 2's RNN head, llama.cpp's
// `build_dspark_markov_head`): from the joint projection C = [c0 | c1 | c2]
// (`n` each), gate = sigmoid(c0), cand = tanh(c1),
//   S = cand + gate * (S - cand)    (the state, in place at s_off)
//   M = tanh(c2)                    (the input of the bias projection)
struct Params {
    n: u32,
    s_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> C: array<f32>;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> M: array<f32>;

// tanh saturates long before |x| = 10; clamping keeps large inputs from becoming NaN.
fn tanh_c(x: f32) -> f32 {
    return tanh(clamp(x, -10.0, 10.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= P.n) {
        return;
    }
    let gate = 1.0 / (1.0 + exp(-C[c]));
    let cand = tanh_c(C[P.n + c]);
    let s = S[P.s_off + c];
    S[P.s_off + c] = cand + gate * (s - cand);
    M[c] = tanh_c(C[2u * P.n + c]);
}
