// Input of a multi-token prediction ("NextN") head (Nemotron-H, Qwen 3.5/3.6): for each of
// `rows` rows r,
//   CAT[r] = [ rms(E[e_off + r]) * WE ; rms(h(r)) * WH ]   (2 * n floats)
// where E holds token embeddings and h(r) is a hidden state of the main
// model: P[0] for row 0 when `h_first` is set (the state carried over from
// the previous call), else row h_off + r - h_first of H. One workgroup per
// row and side (wg.y: 0 the embedding, 1 the hidden state).
struct Params {
    n: u32,        // row length (n_embd)
    rows: u32,
    e_off: u32,    // first row of E
    h_off: u32,    // row of H for output row h_first
    h_first: u32,  // 1: row 0 reads P
    eps: f32,
}
var<immediate> P_: Params;

@group(0) @binding(0) var<storage, read> E: array<f32>;
@group(0) @binding(1) var<storage, read> H: array<f32>;
@group(0) @binding(2) var<storage, read> PH: array<f32>;
@group(0) @binding(3) var<storage, read> WE: array<f32>;
@group(0) @binding(4) var<storage, read> WH: array<f32>;
@group(0) @binding(5) var<storage, read_write> CAT: array<f32>;

//!include reduce

fn src(side: u32, row: u32, c: u32) -> f32 {
    if (side == 0u) {
        return E[(P_.e_off + row) * P_.n + c];
    }
    if (P_.h_first != 0u && row == 0u) {
        return PH[c];
    }
    return H[(P_.h_off + row - P_.h_first) * P_.n + c];
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let row = wg.x;
    let side = wg.y;
    if (row >= P_.rows) {
        return;
    }
    var ss = 0.0;
    for (var c = li; c < P_.n; c += 256u) {
        let v = src(side, row, c);
        ss += v * v;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P_.n) + P_.eps);
    let yb = row * 2u * P_.n + side * P_.n;
    for (var c = li; c < P_.n; c += 256u) {
        var w = 0.0;
        if (side == 0u) {
            w = WE[c];
        } else {
            w = WH[c];
        }
        CAT[yb + c] = src(side, row, c) * scale * w;
    }
}
