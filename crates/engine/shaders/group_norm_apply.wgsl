// Y = (X - mean[g]) * rstd[g] * GB[c] + GB[c + C], then SiLU if `silu`; in place.
struct Params {
    n: u32,
    c: u32,
    groups: u32,
    silu: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> STATS: array<f32>;
@group(0) @binding(2) var<storage, read> GB: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n) {
        return;
    }
    let ch = i % P.c;
    let g = ch / (P.c / P.groups);
    var v = (X[i] - STATS[2u * g]) * STATS[2u * g + 1u] * GB[ch] + GB[P.c + ch];
    if (P.silu != 0u) {
        v = v / (1.0 + exp(-v));
    }
    X[i] = v;
}
