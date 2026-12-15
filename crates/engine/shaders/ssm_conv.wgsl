// Mamba2's causal depthwise convolution over the x, B and C channels, with
// bias and SiLU, carrying the last d_conv - 1 inputs of each channel between
// calls (llama.cpp's ggml_ssm_conv + bias + silu):
//   Y[t][c] = silu(BIAS[c] + sum_k W[c][k] * in[t + k - (d_conv - 1)][c])
// where inputs before this call's first token come from the state S, oldest
// first, and S ends holding this call's last d_conv - 1 inputs (or older ones
// shifted along when fewer tokens came). One thread per channel walks the tokens.
//!if snap
// ssm_conv_snap (speculative decoding): the state after each of the first
// `snap` tokens also goes to SNAP ([token][ch][d_conv - 1]), so the state can
// be stepped back to any of them. Plain ssm_conv has none of this.
//!endif
struct Params {
    n_tok: u32,
    ch: u32,        // channels (d_inner + 2 * n_group * d_state)
    d_conv: u32,    // kernel width, at most MAXC
    in_stride: u32, // floats per token in X (the whole in-projection row)
    in_off: u32,    // first channel's offset within a row of X
    has_bias: u32,
//!if snap
    snap: u32,      // tokens whose following state goes to SNAP
//!endif
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;      // [ch][d_conv]
@group(0) @binding(2) var<storage, read> BIAS: array<f32>;   // [ch]
@group(0) @binding(3) var<storage, read_write> S: array<f32>; // [ch][d_conv - 1]
@group(0) @binding(4) var<storage, read_write> Y: array<f32>; // [n_tok][ch]
//!if snap
@group(0) @binding(5) var<storage, read_write> SNAP: array<f32>; // [snap][ch][d_conv - 1]
//!endif

const MAXC: u32 = 8u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = gid.y * nwg.x * 256u + gid.x;
    if (c >= P.ch) {
        return;
    }
    let hist = P.d_conv - 1u;
    var win: array<f32, MAXC>; // the last `hist` inputs, oldest first
    var w: array<f32, MAXC>;
    for (var k = 0u; k < hist; k++) {
        win[k] = S[c * hist + k];
    }
    for (var k = 0u; k < P.d_conv; k++) {
        w[k] = W[c * P.d_conv + k];
    }
    var b = 0.0;
    if (P.has_bias != 0u) {
        b = BIAS[c];
    }
    for (var t = 0u; t < P.n_tok; t++) {
        let xt = X[t * P.in_stride + P.in_off + c];
        var acc = b + xt * w[hist];
        for (var k = 0u; k < hist; k++) {
            acc += win[k] * w[k];
        }
        Y[t * P.ch + c] = acc / (1.0 + exp(-acc));
        for (var k = 0u; k + 1u < hist; k++) {
            win[k] = win[k + 1u];
        }
        win[hist - 1u] = xt;
//!if snap
        if (t < P.snap) {
            for (var k = 0u; k < hist; k++) {
                SNAP[(t * P.ch + c) * hist + k] = win[k];
            }
        }
//!endif
    }
    for (var k = 0u; k < hist; k++) {
        S[c * hist + k] = win[k];
    }
}
