// Qwen 4's Engram convolution: depthwise and causal, dilated by `dil`, over
// the normed gated values N ([t][ch]), with SiLU; the result and the gated
// values G go into the residual streams X (all three [t][ch], ch = hc * n):
//   X[t][c] += G[t][c] + silu(sum_k W[c][k] * N[t - (k_len - 1 - k) * dil][c])
// Inputs before this call's first token come from the state S
// ([c][(k_len - 1) * dil], oldest first), which ends holding this call's
// last inputs. One thread per channel walks the tokens.
struct Params {
    n_tok: u32,
    ch: u32,
    k_len: u32,
    dil: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> N: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> X: array<f32>;

const MAXH: u32 = 32u;
const MAXK: u32 = 8u;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = gid.y * nwg.x * 256u + gid.x;
    if (c >= P.ch) {
        return;
    }
    let hist = (P.k_len - 1u) * P.dil;
    var win: array<f32, MAXH>; // the last `hist` inputs, oldest first
    var w: array<f32, MAXK>;
    for (var k = 0u; k < hist; k++) {
        win[k] = S[c * hist + k];
    }
    for (var k = 0u; k < P.k_len; k++) {
        w[k] = W[c * P.k_len + k];
    }
    for (var t = 0u; t < P.n_tok; t++) {
        let i = t * P.ch + c;
        let xt = N[i];
        var acc = xt * w[P.k_len - 1u];
        for (var k = 0u; k + 1u < P.k_len; k++) {
            acc += w[k] * win[hist - (P.k_len - 1u - k) * P.dil];
        }
        X[i] += G[i] + acc / (1.0 + exp(-acc));
        for (var k = 0u; k + 1u < hist; k++) {
            win[k] = win[k + 1u];
        }
        if (hist > 0u) {
            win[hist - 1u] = xt;
        }
    }
    for (var k = 0u; k < hist; k++) {
        S[c * hist + k] = win[k];
    }
}
