// Qwen 4's Gated DeltaNet recurrence (ggml's gated_delta_net). Each value
// head h keeps a hd x hd state S[h][j][i] (value index j, key index i) and,
// per token, with query and key head h % n_k (the converter tiles them):
//   S *= exp(g[h]);  delta[j] = (v[j] - sum_i S[j][i] k[i]) * beta[h]
//   S[j][i] += k[i] * delta[j];  Y[t][h][j] = scale * sum_i S[j][i] q[i]
// X holds the normalized convolution output (queries, keys, values in rows
// of x_stride), BA the per-head [beta (n_v) | g (n_v)] rows (gdn_prep).
// One subgroup per state row (h, j): lane l keeps S[j][i] for i = l,
// l + subgroup size, ... (PER of them, so hd may be up to PER times the
// subgroup size) in registers, and subgroupAdd sums the products, so tokens
// need no barriers. Workgroups stride over the rows, so any number of them
// covers n_v * hd whatever the subgroup size.
//!if snap
// The `_snap` variant (speculative decoding) also writes the state after each
// of the first `snap` tokens, [snap][n_v * hd][hd] like S, so the state can
// be stepped back to any of them when drafts are rejected.
//!endif
struct Params {
    n_tok: u32,
    n_v: u32,
    n_k: u32,
    hd: u32,
    x_stride: u32,
    scale: f32,
//!if snap
    snap: u32,
//!endif
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> BA: array<f32>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
//!if snap
@group(0) @binding(4) var<storage, read_write> SNAP: array<f32>;
//!endif

const PER: u32 = 16u;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) sgs: u32,
) {
    let hd = P.hd;
    let n_rows = P.n_v * hd;
    let kd = P.n_k * hd;
    for (var r = wg.x * nsg + sg; r < n_rows; r += nwg.x * nsg) {
        let h = r / hd;
        let j = r % hd;
        let kh = h % P.n_k;
        var st: array<f32, PER>;
        for (var m = 0u; m < PER; m++) {
            let i = m * sgs + lane;
            st[m] = 0.0;
            if (i < hd) {
                st[m] = S[r * hd + i];
            }
        }
        for (var t = 0u; t < P.n_tok; t++) {
            let beta = BA[t * 2u * P.n_v + h];
            let decay = exp(BA[t * 2u * P.n_v + P.n_v + h]);
            let xb = t * P.x_stride;
            let qb = xb + kh * hd;
            let kb = xb + kd + kh * hd;
            let v = X[xb + 2u * kd + h * hd + j];
            var acc = 0.0;
            for (var m = 0u; m < PER; m++) {
                let i = m * sgs + lane;
                if (i < hd) {
                    let s = st[m] * decay;
                    st[m] = s;
                    acc += s * X[kb + i];
                }
            }
            let delta = (v - subgroupAdd(acc)) * beta;
            var out = 0.0;
            for (var m = 0u; m < PER; m++) {
                let i = m * sgs + lane;
                if (i < hd) {
                    let s = st[m] + X[kb + i] * delta;
                    st[m] = s;
                    out += s * X[qb + i];
                }
            }
            let y = subgroupAdd(out);
            if (lane == 0u) {
                Y[t * n_rows + r] = y * P.scale;
            }
//!if snap
            if (t < P.snap) {
                for (var m = 0u; m < PER; m++) {
                    let i = m * sgs + lane;
                    if (i < hd) {
                        SNAP[(t * n_rows + r) * hd + i] = st[m];
                    }
                }
            }
//!endif
        }
        for (var m = 0u; m < PER; m++) {
            let i = m * sgs + lane;
            if (i < hd) {
                S[r * hd + i] = st[m];
            }
        }
    }
}
