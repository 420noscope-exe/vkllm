// Writes this step's K and V (f32 [token][kv_head][dim]) into the f16 caches
// laid out as [kv_head][position][dim] (two halves per word).
struct Params {
    n_tok: u32,
    n_kv: u32,
    head_dim: u32,
    pos0: u32,
    ctx: u32,      // cache capacity in positions
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> K: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> V: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> KC: array<u32>;
@group(0) @binding(3) var<storage, read_write> VC: array<u32>;

//!include half

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let d2 = P.head_dim / 2u;
    let idx = gid.y * nwg.x * 256u + gid.x;
    if (idx >= P.n_tok * P.n_kv * d2) {
        return;
    }
    let d = idx % d2;
    let h = (idx / d2) % P.n_kv;
    let t = idx / (d2 * P.n_kv);
    let dst = (h * P.ctx + (P.pos0 + t) % P.ctx) * d2 + d;
    KC[dst] = pack_half(K[idx]);
    VC[dst] = pack_half(V[idx]);
}
