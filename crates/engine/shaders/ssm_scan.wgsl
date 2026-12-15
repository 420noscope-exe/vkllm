// Mamba2's selective scan (llama.cpp's ggml_ssm_scan with a scalar decay per
// head), plus the skip term D:
//   dt = softplus(DT[t][h] + DT_BIAS[h]),  dA = exp(dt * A[h])
//   s[r][n] = s[r][n] * dA + B[t][g][n] * x[t][r] * dt
//   Y[t][r] = sum_n s[r][n] * C[t][g][n] + D[h] * x[t][r]
// for each inner dimension r = h * head_dim + p, head h in group
// g = h / heads_per_group. The state S is [d_inner][d_state] and carries over
// between calls.
// One subgroup per r (like llama.cpp's Vulkan kernel): lane i keeps states
// n = i, i + subgroup size, ... in registers (PER of them, so d_state may be
// up to PER times the subgroup size), and subgroupAdd sums each token's
// output, so tokens need no barriers. Workgroups stride over the rows, so any
// number of them covers d_inner whatever the subgroup size.
struct Params {
    n_tok: u32,
    d_inner: u32,
    head_dim: u32,
    d_state: u32,
    heads_per_group: u32,
    x_stride: u32,     // floats per token in XBC (x, then B, then C)
    b_off: u32,        // offset of B (group 0) in a row of XBC
    c_off: u32,        // offset of C (group 0) in a row of XBC
    dt_stride: u32,    // floats per token in ZX (the in-projection row)
    dt_off: u32,       // offset of the time steps in a row of ZX
//!if snap
    snap: u32,         // tokens whose following state also goes to SNAP
//!endif
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> XBC: array<f32>;
@group(0) @binding(1) var<storage, read> ZX: array<f32>;
@group(0) @binding(2) var<storage, read> DT_BIAS: array<f32>;
@group(0) @binding(3) var<storage, read> A: array<f32>;
@group(0) @binding(4) var<storage, read> D: array<f32>;
@group(0) @binding(5) var<storage, read_write> S: array<f32>;
@group(0) @binding(6) var<storage, read_write> Y: array<f32>; // [n_tok][d_inner]
//!if snap
// The `_snap` variant (speculative decoding) also writes the state after each
// of the first `snap` tokens, [snap][d_inner][d_state], so the state can be
// stepped back to one of them.
@group(0) @binding(7) var<storage, read_write> SNAP: array<f32>;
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
    let n_s = P.d_state;
    for (var r = wg.x * nsg + sg; r < P.d_inner; r += nwg.x * nsg) {
        let h = r / P.head_dim;
        let g = h / P.heads_per_group;
        var st: array<f32, PER>;
        for (var j = 0u; j < PER; j++) {
            let n = j * sgs + lane;
            st[j] = 0.0;
            if (n < n_s) {
                st[j] = S[r * n_s + n];
            }
        }
        let a = A[h];
        let dd = D[h];
        let dtb = DT_BIAS[h];
        for (var t = 0u; t < P.n_tok; t++) {
            let raw = ZX[t * P.dt_stride + P.dt_off + h] + dtb;
            // softplus, linear past 20 like llama.cpp
            var dt = raw;
            if (raw <= 20.0) {
                dt = log(1.0 + exp(raw));
            }
            let da = exp(dt * a);
            let x = XBC[t * P.x_stride + r];
            let xdt = x * dt;
            let bb = t * P.x_stride + P.b_off + g * n_s;
            let cb = t * P.x_stride + P.c_off + g * n_s;
            var acc = 0.0;
            for (var j = 0u; j < PER; j++) {
                let n = j * sgs + lane;
                if (n < n_s) {
                    let s = st[j] * da + XBC[bb + n] * xdt;
                    st[j] = s;
                    acc += s * XBC[cb + n];
                }
            }
            let y = subgroupAdd(acc);
            if (lane == 0u) {
                Y[t * P.d_inner + r] = y + dd * x;
            }
//!if snap
            if (t < P.snap) {
                let sb = (t * P.d_inner + r) * n_s;
                for (var j = 0u; j < PER; j++) {
                    let n = j * sgs + lane;
                    if (n < n_s) {
                        SNAP[sb + n] = st[j];
                    }
                }
            }
//!endif
        }
        for (var j = 0u; j < PER; j++) {
            let n = j * sgs + lane;
            if (n < n_s) {
                S[r * n_s + n] = st[j];
            }
        }
    }
}
