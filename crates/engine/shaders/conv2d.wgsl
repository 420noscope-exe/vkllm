// 2-D convolution (3x3 with padding 1, or 1x1) on channels-last images as an
// implicit matrix product: Y[p][co] = B[co] + sum over (tap, ci) of
// W[co][tap * cin + ci] * X[pixel(p, tap)][ci], tiled like mul_mat (128
// output channels x 128 pixels per workgroup). With `up` set the input is
// first upsampled 2x (nearest), which is folded into the loads.
struct Params {
    m: u32,      // output channels
    k: u32,      // taps * cin
    n: u32,      // output pixels
    cin: u32,
    w_out: u32,
    h_out: u32,
    ksize: u32,  // 1 or 3
    up: u32,
    n0: u32,     // first output pixel of this dispatch
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;

const BM: u32 = 128u;
const BN: u32 = 128u;
const BK: u32 = 16u;

// [k][row] and [k][token], 4 values per vec4 along row / token.
var<workgroup> ws: array<vec4<f32>, 512>; // BK * BM / 4
var<workgroup> xs: array<vec4<f32>, 512>; // BK * BN / 4

fn load_w(row0: u32, k0: u32, g: u32, bpr: u32) -> vec4<f32> {
    let row = row0 + g % BM;
    let kk = k0 + (g / BM) * 4u;
    if (row < P.m && kk < P.k) {
        return W[(row * P.k + kk) / 4u];
    }
    return vec4<f32>(0.0);
}

fn load_x(tok0: u32, k0: u32, g: u32, k4: u32) -> vec4<f32> {
    let tok = tok0 + g % BN;
    let kk = k0 + (g / BN) * 4u;
    if (tok >= P.n || kk >= P.k) {
        return vec4<f32>(0.0);
    }
    let tap = kk / P.cin;
    let ci = kk % P.cin;
    var y = i32(tok / P.w_out);
    var x = i32(tok % P.w_out);
    if (P.ksize == 3u) {
        y += i32(tap / 3u) - 1;
        x += i32(tap % 3u) - 1;
        if (y < 0 || x < 0 || y >= i32(P.h_out) || x >= i32(P.w_out)) {
            return vec4<f32>(0.0);
        }
    }
    var w_in = P.w_out;
    if (P.up != 0u) {
        y /= 2;
        x /= 2;
        w_in /= 2u;
    }
    return X[((u32(y) * w_in + u32(x)) * P.cin + ci) / 4u];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row0 = wg.x * BM;
    let tok0 = P.n0 + wg.y * BN;
    let tr = li % 16u; // rows row0 + 4*tr .. +4 and row0 + 64 + 4*tr .. +4
    let tc = li / 16u; // tokens tok0 + 4*tc .. +4 and tok0 + 64 + 4*tc .. +4
    let bpr = 0u;
    let k4 = 0u;
    // Separate variables (not an array) so they stay in registers.
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    var c4 = vec4<f32>(0.0);
    var c5 = vec4<f32>(0.0);
    var c6 = vec4<f32>(0.0);
    var c7 = vec4<f32>(0.0);
    var d0 = vec4<f32>(0.0);
    var d1 = vec4<f32>(0.0);
    var d2 = vec4<f32>(0.0);
    var d3 = vec4<f32>(0.0);
    var d4 = vec4<f32>(0.0);
    var d5 = vec4<f32>(0.0);
    var d6 = vec4<f32>(0.0);
    var d7 = vec4<f32>(0.0);

    // Each thread stages 2 weight groups and 1 input group per 16-wide slab;
    // the next slab is fetched into registers while this one is multiplied.
    var wa = load_w(row0, 0u, li, bpr);
    var wb = load_w(row0, 0u, li + 256u, bpr);
    var xv = load_x(tok0, 0u, li, k4);
    var xw = load_x(tok0, 0u, li + 256u, k4);
    let wr = li % BM;
    let wk = (li / BM) * 4u; // second group: wk + 8
    let xc = li % BN;
    let xk = (li / BN) * 4u; // second group: xk + 8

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
        let cc = xc / 4u;
        let sx = xc % 4u;
        xs[(xk + 0u) * 32u + cc][sx] = xv.x;
        xs[(xk + 1u) * 32u + cc][sx] = xv.y;
        xs[(xk + 2u) * 32u + cc][sx] = xv.z;
        xs[(xk + 3u) * 32u + cc][sx] = xv.w;
        xs[(xk + 8u) * 32u + cc][sx] = xw.x;
        xs[(xk + 9u) * 32u + cc][sx] = xw.y;
        xs[(xk + 10u) * 32u + cc][sx] = xw.z;
        xs[(xk + 11u) * 32u + cc][sx] = xw.w;
        workgroupBarrier();
        let next = k0 + BK;
        if (next < P.k) {
            wa = load_w(row0, next, li, bpr);
            wb = load_w(row0, next, li + 256u, bpr);
            xv = load_x(tok0, next, li, k4);
            xw = load_x(tok0, next, li + 256u, k4);
        }
        for (var kk = 0u; kk < BK; kk++) {
            // Neighbouring lanes read neighbouring vec4s: no bank conflicts.
            let a0 = ws[kk * 32u + tr];
            let a1 = ws[kk * 32u + 16u + tr];
            let b = xs[kk * 32u + tc];
            let e = xs[kk * 32u + 16u + tc];
            c0 += a0 * b.x;
            c1 += a1 * b.x;
            c2 += a0 * b.y;
            c3 += a1 * b.y;
            c4 += a0 * b.z;
            c5 += a1 * b.z;
            c6 += a0 * b.w;
            c7 += a1 * b.w;
            d0 += a0 * e.x;
            d1 += a1 * e.x;
            d2 += a0 * e.y;
            d3 += a1 * e.y;
            d4 += a0 * e.z;
            d5 += a1 * e.z;
            d6 += a0 * e.w;
            d7 += a1 * e.w;
        }
        workgroupBarrier();
    }

    let acc = array<vec4<f32>, 16>(c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7);
    for (var j = 0u; j < 8u; j++) {
        let tok = tok0 + 4u * tc + (j % 4u) + (j / 4u) * 64u;
        if (tok >= P.n) {
            continue;
        }
        for (var i = 0u; i < 8u; i++) {
            let row = row0 + 4u * tr + (i % 4u) + (i / 4u) * 64u;
            if (row < P.m) {
                Y[tok * P.m + row] = acc[2u * j + i / 4u][i % 4u] + B[row];
            }
        }
    }
}
