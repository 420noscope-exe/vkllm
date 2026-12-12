// Multiplies each (token, slot) expert weight by its expert's output scale
// (Gemma 4's ffn_down_exps.scale): WTS[p] *= S[IDS[p]].
struct Params {
    n: u32, // pairs
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> WTS: array<f32>;
@group(0) @binding(1) var<storage, read> IDS: array<u32>;
@group(0) @binding(2) var<storage, read> S: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= P.n) {
        return;
    }
    WTS[p] *= S[IDS[p]];
}
