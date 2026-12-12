// The sampler's repetition penalties, applied to the logits in place:
// for each (token, count) pair in PEN, l = (l > 0 ? l / repeat : l * repeat)
// - (count * frequency + presence). Each token appears at most once in PEN.
// NaN logits become -inf first, as on the CPU.

struct Params {
    n: u32,         // pairs in PEN
    repeat: f32,
    frequency: f32,
    presence: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> L: array<f32>;
@group(0) @binding(1) var<storage, read> PEN: array<vec2<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) {
        return;
    }
    let tok = PEN[i].x;
    var l = L[tok];
    // NaN by its bits (a float compare may be ordered, and false, for NaN).
    if ((bitcast<u32>(l) & 0x7fffffffu) > 0x7f800000u) {
        l = bitcast<f32>(0xff800000u);
    }
    if (l > 0.0) {
        l = l / P.repeat;
    } else {
        l = l * P.repeat;
    }
    L[tok] = l - (f32(PEN[i].y) * P.frequency + P.presence);
}
