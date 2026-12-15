// ssm_scan (see there) for four rows of one head per subgroup: the rows share
// the time step and B and C, so each token's softplus/exp and its B and C
// loads are paid once per four rows, and the four sums (subgroupAdd) overlap.
// Lane i keeps states n = i + j * subgroup size, j < 4, of each row in a vec4,
// so d_state may be up to four times the subgroup size; head_dim must be a
// multiple of 4. States past d_state read B = C = 0 and stay 0.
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

// B or C values n = lane + j * sgs of a row starting at `o` (0 past d_state).
fn load4(o: u32, lane: u32, sgs: u32) -> vec4<f32> {
    var v = vec4<f32>(0.0);
    for (var j = 0u; j < 4u; j++) {
        let n = lane + j * sgs;
        if (n < P.d_state) {
            v[j] = XBC[o + n];
        }
    }
    return v;
}

fn load_state(r: u32, lane: u32, sgs: u32) -> vec4<f32> {
    var v = vec4<f32>(0.0);
    for (var j = 0u; j < 4u; j++) {
        let n = lane + j * sgs;
        if (n < P.d_state) {
            v[j] = S[r * P.d_state + n];
        }
    }
    return v;
}

//!if snap
fn store_snap(t: u32, r: u32, lane: u32, sgs: u32, v: vec4<f32>) {
    let base = (t * P.d_inner + r) * P.d_state;
    for (var j = 0u; j < 4u; j++) {
        let n = lane + j * sgs;
        if (n < P.d_state) {
            SNAP[base + n] = v[j];
        }
    }
}

//!endif
fn store_state(r: u32, lane: u32, sgs: u32, v: vec4<f32>) {
    for (var j = 0u; j < 4u; j++) {
        let n = lane + j * sgs;
        if (n < P.d_state) {
            S[r * P.d_state + n] = v[j];
        }
    }
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) sgs: u32,
) {
    for (var r = (wg.x * nsg + sg) * 4u; r < P.d_inner; r += nwg.x * nsg * 4u) {
        let h = r / P.head_dim;
        let g = h / P.heads_per_group;
        var s0 = load_state(r, lane, sgs);
        var s1 = load_state(r + 1u, lane, sgs);
        var s2 = load_state(r + 2u, lane, sgs);
        var s3 = load_state(r + 3u, lane, sgs);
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
            let xo = t * P.x_stride + r;
            let x = vec4<f32>(XBC[xo], XBC[xo + 1u], XBC[xo + 2u], XBC[xo + 3u]);
            let xdt = x * dt;
            let b = load4(t * P.x_stride + P.b_off + g * P.d_state, lane, sgs);
            let c = load4(t * P.x_stride + P.c_off + g * P.d_state, lane, sgs);
            s0 = s0 * da + b * xdt.x;
            s1 = s1 * da + b * xdt.y;
            s2 = s2 * da + b * xdt.z;
            s3 = s3 * da + b * xdt.w;
            let y = vec4<f32>(subgroupAdd(dot(s0, c)), subgroupAdd(dot(s1, c)), subgroupAdd(dot(s2, c)), subgroupAdd(dot(s3, c)));
            if (lane < 4u) {
                Y[t * P.d_inner + r + lane] = y[lane] + dd * x[lane];
            }
//!if snap
            if (t < P.snap) {
                store_snap(t, r, lane, sgs, s0);
                store_snap(t, r + 1u, lane, sgs, s1);
                store_snap(t, r + 2u, lane, sgs, s2);
                store_snap(t, r + 3u, lane, sgs, s3);
            }
//!endif
        }
        store_state(r, lane, sgs, s0);
        store_state(r + 1u, lane, sgs, s1);
        store_state(r + 2u, lane, sgs, s2);
        store_state(r + 3u, lane, sgs, s3);
    }
}
