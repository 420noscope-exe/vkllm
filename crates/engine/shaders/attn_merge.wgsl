// O[i] = sum over splits of the partial attention outputs Part[split][i].
struct Params {
    n: u32,        // elements per split
    splits: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> Part: array<f32>;
@group(0) @binding(1) var<storage, read_write> O: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= P.n) {
        return;
    }
    var s = 0.0;
    for (var k = 0u; k < P.splits; k++) {
        s += Part[k * P.n + i];
    }
    O[i] = s;
}
