// A *= s (elementwise), e.g. Gemma's per-layer output scale; with cap > 0
// instead A = cap * tanh(A / cap) (Gemma's final logit softcap).
struct Params {
    n: u32,
    s: f32,
    cap: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> A: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i < P.n) {
        if (P.cap > 0.0) {
            A[i] = P.cap * tanh(clamp(A[i] / P.cap, -10.0, 10.0));
        } else {
            A[i] *= P.s;
        }
    }
}
