// Inkling 2's short causal convolution with a residual, over `ch` channels
// of a batch of n_tok tokens at positions pos0.. (llama.cpp's `convolve`):
//   OUT[t][c] (+)= (x(p) + sum_i W[c][i] * x(p - taps + 1 + i)
//                   + sum_lag TAPS[t][c / head_ch][lag] * x(p - lag)) * scale
// with x(p) = IN[t][c] for the batch's own positions, earlier inputs from
// the history ring (position q in row q % ring: HIST[q % ring][c_off + c],
// `stride` floats a row), and 0 before position 0. The dynamic taps (head_ch
// > 0: full-attention keys and values) are per token and per head of
// head_ch channels. Each invocation runs one channel through the batch in
// order, saving every input in the ring after its use.
struct Params {
    n_tok: u32,
    ch: u32,
    pos0: u32,
    ring: u32,     // history rows (>= taps)
    stride: u32,   // floats per history row
    c_off: u32,    // the channels' first column in the history
    taps: u32,     // <= MAXT
    head_ch: u32,  // channels per dynamic-tap head (0: none)
    add: u32,      // 1: OUT += result
    scale: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> IN: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> TAPS: array<f32>;
@group(0) @binding(3) var<storage, read_write> HIST: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;

const MAXT: u32 = 8u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = gid.y * nwg.x * 64u + gid.x;
    if (c >= P.ch) {
        return;
    }
    var w: array<f32, 8>;
    for (var i = 0u; i < P.taps; i++) {
        w[i] = W[c * P.taps + i];
    }
    let n_heads = select(0u, P.ch / max(P.head_ch, 1u), P.head_ch > 0u);
    let h = select(0u, c / max(P.head_ch, 1u), P.head_ch > 0u);
    for (var t = 0u; t < P.n_tok; t++) {
        let p = P.pos0 + t;
        let x = IN[t * P.ch + c];
        // xs[i]: the input at p - (taps - 1) + i; the last one is x.
        var xs: array<f32, 8>;
        for (var i = 0u; i + 1u < P.taps; i++) {
            let back = P.taps - 1u - i;
            if (p >= back) {
                xs[i] = HIST[((p - back) % P.ring) * P.stride + P.c_off + c];
            }
        }
        xs[P.taps - 1u] = x;
        var acc = 0.0;
        for (var i = 0u; i < P.taps; i++) {
            acc += w[i] * xs[i];
        }
        if (P.head_ch > 0u) {
            let tb = (t * n_heads + h) * P.taps;
            for (var lag = 0u; lag < P.taps; lag++) {
                acc += TAPS[tb + lag] * xs[P.taps - 1u - lag];
            }
        }
        HIST[(p % P.ring) * P.stride + P.c_off + c] = x;
        let y = (x + acc) * P.scale;
        let o = t * P.ch + c;
        if (P.add != 0u) {
            OUT[o] += y;
        } else {
            OUT[o] = y;
        }
    }
}
