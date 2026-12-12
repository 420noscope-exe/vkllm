// OUT[t][out_off + j] = silu(IN[t][in_off + j]) * IN[t][in_off + half + j]
// (gate and up halves of one projection), with token strides.
struct Params {
    n_tok: u32,
    half: u32,
    in_stride: u32,
    in_off: u32,
    out_stride: u32,
    out_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> IN: array<f32>;
@group(0) @binding(1) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.half) {
        return;
    }
    let t = idx / P.half;
    let j = idx % P.half;
    let b = t * P.in_stride + P.in_off;
    let g = IN[b + j];
    OUT[t * P.out_stride + P.out_off + j] = g / (1.0 + exp(-g)) * IN[b + P.half + j];
}
