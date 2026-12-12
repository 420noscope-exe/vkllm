// Combines flash_decode's splits: O[h] = sum_i w_i PART[i][h] / (sum_i w_i
// L_i + sink), w_i = exp(M_i - max). One workgroup per head.
struct Params {
    n_head: u32,
    head_dim: u32,
    splits: u32,
    has_sink: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> PART: array<vec2<f32>>; // [split][h][dim]
@group(0) @binding(1) var<storage, read> ML: array<vec2<f32>>;   // [split][h]: (max, sum)
@group(0) @binding(2) var<storage, read> SINK: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let d2 = P.head_dim / 2u;
    var mx = -3.0e38;
    for (var i = 0u; i < P.splits; i++) {
        mx = max(mx, ML[i * P.n_head + h].x);
    }
    var sum = 0.0;
    if (P.has_sink != 0u) {
        mx = max(mx, SINK[h]);
        sum = exp(SINK[h] - mx);
    }
    for (var i = 0u; i < P.splits; i++) {
        let s = ML[i * P.n_head + h];
        sum += s.y * exp(s.x - mx);
    }
    let inv = 1.0 / sum;
    for (var d = li; d < d2; d += 64u) {
        var o = vec2<f32>(0.0);
        for (var i = 0u; i < P.splits; i++) {
            o += PART[(i * P.n_head + h) * d2 + d] * exp(ML[i * P.n_head + h].x - mx);
        }
        O[h * d2 + d] = o * inv;
    }
}
