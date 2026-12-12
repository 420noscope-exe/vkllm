// Quantizes activations for mul_mat_q8: each 32-element block of X becomes 8
// words of int8 (XQ) and (d, d * sum of the int8 values) (XS), x ≈ d * q.
struct Params {
    blocks: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> XQ: array<u32>;
@group(0) @binding(2) var<storage, read_write> XS: array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let b = gid.y * nwg.x * 256u + gid.x;
    if (b >= P.blocks) {
        return;
    }
    var v: array<vec4<f32>, 8>;
    var amax = 0.0;
    for (var i = 0u; i < 8u; i++) {
        v[i] = X[b * 8u + i];
        let a = abs(v[i]);
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
    }
    let d = amax / 127.0;
    let inv = select(0.0, 1.0 / d, d > 0.0);
    var sum = 0;
    for (var i = 0u; i < 8u; i++) {
        let q = vec4<i32>(round(v[i] * inv));
        sum += q.x + q.y + q.z + q.w;
        XQ[b * 8u + i] = (u32(q.x) & 0xffu) | ((u32(q.y) & 0xffu) << 8u) | ((u32(q.z) & 0xffu) << 16u) | (u32(q.w) << 24u);
    }
    XS[b] = vec2<f32>(d, d * f32(sum));
}
