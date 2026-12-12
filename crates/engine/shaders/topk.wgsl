// One pass of top-k selection: each workgroup sorts a chunk of CHUNK
// candidates in shared memory and writes its best `k` as (value bits, token)
// pairs. Passes repeat over the survivors until one chunk is left.
// Order: higher value first, then lower token (so the first candidate is what
// a CPU argmax picking the first maximum would pick). NaN counts as -inf.

struct Params {
    n: u32,    // input candidates
    k: u32,    // kept per chunk (<= CHUNK)
    raw: u32,  // 1: input is raw f32 logits, the token being the index
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> IN: array<u32>;
@group(0) @binding(1) var<storage, read_write> OUT: array<vec2<u32>>;

const CHUNK: u32 = 2048u;
const WG: u32 = 256u;

var<workgroup> sv: array<f32, CHUNK>;
var<workgroup> si: array<u32, CHUNK>;

fn before(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    return va > vb || (va == vb && ia < ib);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * CHUNK;
    let ninf = bitcast<f32>(0xff800000u);
    for (var j = li; j < CHUNK; j += WG) {
        let g = base + j;
        var v = ninf;
        var id = 0xffffffffu;
        if (g < P.n) {
            if (P.raw == 1u) {
                v = bitcast<f32>(IN[g]);
                id = g;
            } else {
                v = bitcast<f32>(IN[2u * g]);
                id = IN[2u * g + 1u];
            }
            // NaN by its bits (a float compare may be ordered, and false, for NaN).
            if ((bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u) {
                v = ninf;
            }
        }
        sv[j] = v;
        si[j] = id;
    }
    workgroupBarrier();
    // Bitonic sort into `before` order.
    for (var size = 2u; size <= CHUNK; size <<= 1u) {
        for (var stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (var p = li; p < CHUNK / 2u; p += WG) {
                let a = 2u * stride * (p / stride) + p % stride;
                let b = a + stride;
                let up = (a & size) == 0u;
                let va = sv[a];
                let vb = sv[b];
                let ia = si[a];
                let ib = si[b];
                if (before(vb, ib, va, ia) == up) {
                    sv[a] = vb;
                    sv[b] = va;
                    si[a] = ib;
                    si[b] = ia;
                }
            }
            workgroupBarrier();
        }
    }
    for (var j = li; j < P.k; j += WG) {
        OUT[wg.x * P.k + j] = vec2<u32>(bitcast<u32>(sv[j]), si[j]);
    }
}
