// Gated linear unit, in place: G = act(G) * U. mode 0: SiLU (SwiGLU),
// 1: GELU (tanh approximation), 2: gpt-oss's clamped SwiGLU
// (min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + 1)),
// 3: relu(G)^2 with no gate (Nemotron-H; U is not read).
struct Params {
    n: u32,
    mode: u32,
    alpha: f32,
    limit: f32,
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
    let g = G[i];
    if (P.mode == 3u) {
        let r = max(g, 0.0);
        G[i] = r * r;
        return;
    }
    if (P.mode == 2u) {
        let x = min(g, P.limit);
        let y = clamp(U[i], -P.limit, P.limit);
        G[i] = x / (1.0 + exp(-P.alpha * x)) * (y + 1.0);
        return;
    }
    var a: f32;
    if (P.mode == 0u) {
        a = g / (1.0 + exp(-g));
    } else {
        // tanh saturates long before 10; clamping keeps large inputs from becoming NaN.
        a = 0.5 * g * (1.0 + tanh(clamp(0.7978845608 * (g + 0.044715 * g * g * g), -10.0, 10.0)));
    }
    G[i] = a * U[i];
}
