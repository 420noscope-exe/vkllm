// Qwen 4's QSA block selection: TH[t] = the top-th largest score among the
// blocks token t (position pos0 + t) can see, SC[t][0 .. (pos0 + t + 1) / block],
// so that its blocks with SC >= TH are its picks; -1 (all of them) when it
// sees at most `top`. Scores are rectified sums (>= 0), whose float bits sort
// like the values: a radix select over 8-bit digits, most significant first.
// One workgroup per token.
struct Params {
    n_tok: u32,
    pos0: u32,
    n_blocks: u32,
    block: u32,
    top: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> SC: array<f32>;
@group(0) @binding(1) var<storage, read_write> TH: array<f32>;

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> pick: vec2<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.x;
    let vis = min((P.pos0 + t + 1u) / P.block, P.n_blocks);
    if (vis <= P.top) {
        if (li == 0u) {
            TH[t] = -1.0;
        }
        return;
    }
    let row = t * P.n_blocks;
    var prefix = 0u;
    var mask = 0u;
    var kth = P.top;
    for (var round = 0u; round < 4u; round++) {
        let shift = 24u - 8u * round;
        atomicStore(&hist[li], 0u);
        workgroupBarrier();
        for (var b = li; b < vis; b += 256u) {
            let bits = bitcast<u32>(max(SC[row + b], 0.0));
            if ((bits & mask) == prefix) {
                atomicAdd(&hist[(bits >> shift) & 255u], 1u);
            }
        }
        workgroupBarrier();
        if (li == 0u) {
            var acc = 0u;
            var d = 255u;
            loop {
                let c = atomicLoad(&hist[d]);
                if (acc + c >= kth || d == 0u) {
                    break;
                }
                acc += c;
                d -= 1u;
            }
            pick = vec2<u32>(d, kth - acc);
        }
        let s = workgroupUniformLoad(&pick);
        prefix |= s.x << shift;
        mask |= 255u << shift;
        kth = s.y;
    }
    if (li == 0u) {
        TH[t] = bitcast<f32>(prefix);
    }
}
