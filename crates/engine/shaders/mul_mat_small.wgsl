// Matrix-matrix product for short prompts: like mul_mat, but each workgroup
// computes a 128-row x 32-token tile, so a batch of a few dozen tokens is
// padded to a multiple of 32 rather than 128 (mul_mat's tile) and the
// weights are still read once per 32 tokens. Each thread accumulates a
// 4-row x 4-token block.
struct Params {
    m: u32,
    k: u32,
    n: u32,
    d_off: u32,
    y_off: u32,
    y_stride: u32,
    flags: u32,
    b_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;

//!include quant

const BM: u32 = 128u;
const BN: u32 = 32u;
const BK: u32 = 16u;

// [k][row] and [k][token], 4 values per vec4 along row / token.
var<workgroup> ws: array<vec4<f32>, 512>; // BK * BM / 4
var<workgroup> xs: array<vec4<f32>, 128>; // BK * BN / 4

fn load_w(row0: u32, k0: u32, g: u32, bpr: u32) -> vec4<f32> {
    let row = row0 + g % BM;
    let kk = k0 + (g / BM) * 4u;
    if (row < P.m && kk < P.k) {
        return load4(row * bpr + kk / QK, kk % QK);
    }
    return vec4<f32>(0.0);
}

fn load_x(tok0: u32, k0: u32, g: u32, k4: u32) -> vec4<f32> {
    let tok = tok0 + g % BN;
    let kq = (g / BN) * 4u;
    if (tok < P.n && k0 + kq < P.k) {
        return X[tok * k4 + (k0 + kq) / 4u];
    }
    return vec4<f32>(0.0);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    quant_init(li);
    let row0 = wg.x * BM;
    let tok0 = wg.y * BN;
    let tr = li % 32u; // rows row0 + 4*tr .. +4
    let tc = li / 32u; // tokens tok0 + 4*tc .. +4
    let bpr = P.k / QK;
    let k4 = P.k / 4u;
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    var wa = load_w(row0, 0u, li, bpr);
    var wb = load_w(row0, 0u, li + 256u, bpr);
    // 128 vec4 of input per slab: the first half of the workgroup loads them.
    var xv = vec4<f32>(0.0);
    if (li < 128u) {
        xv = load_x(tok0, 0u, li, k4);
    }
    let wr = li % BM;
    let wk = (li / BM) * 4u; // second group: wk + 8
    let xc = li % BN;
    let xk = (li / BN) * 4u;

    for (var k0 = 0u; k0 < P.k; k0 += BK) {
        let c = wr / 4u;
        let s = wr % 4u;
        ws[(wk + 0u) * 32u + c][s] = wa.x;
        ws[(wk + 1u) * 32u + c][s] = wa.y;
        ws[(wk + 2u) * 32u + c][s] = wa.z;
        ws[(wk + 3u) * 32u + c][s] = wa.w;
        ws[(wk + 8u) * 32u + c][s] = wb.x;
        ws[(wk + 9u) * 32u + c][s] = wb.y;
        ws[(wk + 10u) * 32u + c][s] = wb.z;
        ws[(wk + 11u) * 32u + c][s] = wb.w;
        if (li < 128u) {
            let cc = xc / 4u;
            let sx = xc % 4u;
            xs[(xk + 0u) * 8u + cc][sx] = xv.x;
            xs[(xk + 1u) * 8u + cc][sx] = xv.y;
            xs[(xk + 2u) * 8u + cc][sx] = xv.z;
            xs[(xk + 3u) * 8u + cc][sx] = xv.w;
        }
        workgroupBarrier();
        let next = k0 + BK;
        if (next < P.k) {
            wa = load_w(row0, next, li, bpr);
            wb = load_w(row0, next, li + 256u, bpr);
            if (li < 128u) {
                xv = load_x(tok0, next, li, k4);
            }
        }
        for (var kk = 0u; kk < BK; kk++) {
            let a = ws[kk * 32u + tr];
            let b = xs[kk * 8u + tc];
            c0 += a * b.x;
            c1 += a * b.y;
            c2 += a * b.z;
            c3 += a * b.w;
        }
        workgroupBarrier();
    }

    let acc = array<vec4<f32>, 4>(c0, c1, c2, c3);
    for (var j = 0u; j < 4u; j++) {
        let tok = tok0 + 4u * tc + j;
        if (tok >= P.n) {
            continue;
        }
        for (var i = 0u; i < 4u; i++) {
            let row = row0 + 4u * tr + i;
            if (row < P.m) {
                let yi = tok * P.y_stride + P.y_off + row;
                var v = acc[j][i];
                if ((P.flags & 1u) != 0u) {
                    v += B[P.b_off + row];
                }
                if ((P.flags & 2u) != 0u) {
                    v += Y[yi];
                }
                Y[yi] = v;
            }
        }
    }
}
