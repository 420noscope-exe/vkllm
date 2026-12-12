// GroupNorm over X[pixel][channel] (channels-last), in three steps:
// mode 0 (dispatch [chunks, groups]): PART[g][chunk] = sum of x over a chunk
//   of pixels of group g; mode 1: the same for (x - mean)^2;
// mode 2 (dispatch [groups]): STATS[g] = (mean, rstd) from the partial sums
//   (finish = 0: mean only, 1: rstd, using the mean already stored).
struct Params {
    hw: u32,
    c: u32,
    groups: u32,
    chunk: u32,
    chunks: u32,
    mode: u32,
    finish: u32,
    eps: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> STATS: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;

//!include reduce

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let cpg = P.c / P.groups;
    if (P.mode == 2u) {
        let g = wg.x;
        var s = 0.0;
        for (var i = li; i < P.chunks; i += 256u) {
            s += PART[g * P.chunks + i];
        }
        let t = wg_sum(s, sg, lane, nsg) / f32(P.hw * cpg);
        if (li == 0u) {
            if (P.finish == 0u) {
                STATS[2u * g] = t;
            } else {
                STATS[2u * g + 1u] = inverseSqrt(t + P.eps);
            }
        }
        return;
    }
    let chunk = wg.x;
    let g = wg.y;
    let p0 = chunk * P.chunk;
    let p1 = min(p0 + P.chunk, P.hw);
    let mean = select(0.0, STATS[2u * g], P.mode == 1u);
    var s = 0.0;
    let count = (p1 - p0) * cpg;
    for (var e = li; e < count; e += 256u) {
        let p = p0 + e / cpg;
        let v = X[p * P.c + g * cpg + e % cpg] - mean;
        s += select(v, v * v, P.mode == 1u);
    }
    let t = wg_sum(s, sg, lane, nsg);
    if (li == 0u) {
        PART[g * P.chunks + chunk] = t;
    }
}
