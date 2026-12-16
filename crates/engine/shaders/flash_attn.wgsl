// Attention without a scores buffer (online softmax): O[i][h] = softmax_j(scale * Q[i][h] · K[j][kv(h)]) V[j][kv(h)].
// Q, K, V and O are [token][head][D] with their own token strides (in floats),
// so they can be column ranges of wider buffers. With `causal` 1, query i
// sees keys j <= i that are also below `valid` (padding is masked as keys).
// With `causal` 2 (Llama 3.2 Vision's encoder), tokens come in `tile`-long
// blocks whose first `tile_valid` tokens are real and the rest padding, and
// blocks from `tiles` on are padding too; real queries see every key and
// padding queries only real keys.
//
// A workgroup handles QB = 64 queries of one head against blocks of KB = 64
// keys, register-tiled like mul_mat: each thread computes 4 x 4 scores
// (queries tq + 16i, keys tk + 16j) from Q and K slabs in shared memory, the
// block's softmax statistics are kept per query row, and each thread then
// accumulates 4 queries x D/16 dimensions (td + 16e) of the output from
// probabilities and V slabs in shared memory. Compiled for D = 128 and, as
// `flash_attn_d80`, D = 80 (with DC = 16), `flash_attn_d64`, D = 64, and
// `flash_attn_d72`, D = 72 (with DC = 8 and the `ragged` lines: D is not a
// multiple of 16, so each thread's last output dimension may lie past D and
// is computed from stale values but never written).
struct Params {
    n_q: u32,
    n_kv: u32,
    n_head: u32,
    n_head_kv: u32,
    q_stride: u32,
    kv_stride: u32,
    o_stride: u32,
    causal: u32,
    valid: u32,
    scale: f32,
    q0: u32, // first query of this dispatch
    tile: u32,
    tile_valid: u32,
    tiles: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;

const D: u32 = 128u;
const DPT: u32 = (D + 15u) / 16u; // output dims per thread
const QB: u32 = 64u;
const KB: u32 = 64u;
const DC: u32 = 32u;  // dimensions per Q/K slab (divides D)
const RPP: u32 = 256u / DC; // slab rows loaded per pass
const VC: u32 = 16u;  // keys per V slab
const VR: u32 = (VC * D + 255u) / 256u; // passes loading a V slab
const PAD: u32 = 65u; // padded row of the [dim][query|key] slabs and of P
const NEG: f32 = -1e30;

var<workgroup> qs: array<f32, 2080>; // DC * PAD
var<workgroup> ks: array<f32, 2080>; // DC * PAD
var<workgroup> ps: array<f32, 4160>; // QB * PAD
var<workgroup> vs: array<f32, 2048>; // VC * D (D <= 128)
var<workgroup> mrow: array<f32, 64>;
var<workgroup> arow: array<f32, 64>;
var<workgroup> lrow: array<f32, 64>;

// Whether token i is real (not padding) under `causal` 2.
fn real(i: u32) -> bool {
    return i / P.tile < P.tiles && i % P.tile < P.tile_valid;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.y;
    let hk = h / (P.n_head / P.n_head_kv);
    let q0 = P.q0 + wg.x * QB;
    let tq = li / 16u; // queries tq + 16i
    let tk = li % 16u; // keys tk + 16j, and output dims tk + 16e

    var kv_end = P.n_kv;
    if (P.causal == 1u) {
        kv_end = min(kv_end, min(min(q0 + QB, P.n_q), P.valid));
    }
    if (li < QB) {
        mrow[li] = NEG;
        lrow[li] = 0.0;
    }
    var acc: array<f32, 4 * DPT>; // [query i][dim e] = acc[i * DPT + e]
    for (var e = 0u; e < 4u * DPT; e++) {
        acc[e] = 0.0;
    }

    for (var k0 = 0u; k0 < kv_end; k0 += KB) {
        // Scores for this key block, over D in slabs of DC.
        var s: array<f32, 16>; // [query i][key j] = s[i * 4 + j]
        for (var e = 0u; e < 16u; e++) {
            s[e] = 0.0;
        }
        for (var c0 = 0u; c0 < D; c0 += DC) {
            workgroupBarrier();
            for (var r = 0u; r < QB / RPP; r++) {
                let dd = li % DC;
                let row = li / DC + RPP * r; // 0..63
                var qv = 0.0;
                if (q0 + row < P.n_q) {
                    qv = Q[(q0 + row) * P.q_stride + h * D + c0 + dd] * P.scale;
                }
                qs[dd * PAD + row] = qv;
                var kv = 0.0;
                if (k0 + row < P.n_kv) {
                    kv = K[(k0 + row) * P.kv_stride + hk * D + c0 + dd];
                }
                ks[dd * PAD + row] = kv;
            }
            workgroupBarrier();
            for (var d = 0u; d < DC; d++) {
                let a = vec4<f32>(qs[d * PAD + tq], qs[d * PAD + tq + 16u], qs[d * PAD + tq + 32u], qs[d * PAD + tq + 48u]);
                let b = vec4<f32>(ks[d * PAD + tk], ks[d * PAD + tk + 16u], ks[d * PAD + tk + 32u], ks[d * PAD + tk + 48u]);
                for (var i = 0u; i < 4u; i++) {
                    s[i * 4u + 0u] += a[i] * b.x;
                    s[i * 4u + 1u] += a[i] * b.y;
                    s[i * 4u + 2u] += a[i] * b.z;
                    s[i * 4u + 3u] += a[i] * b.w;
                }
            }
        }
        // Masked scores to shared memory.
        for (var i = 0u; i < 4u; i++) {
            let qi = tq + 16u * i;
            for (var j = 0u; j < 4u; j++) {
                let kj = tk + 16u * j;
                var ok = k0 + kj < P.n_kv;
                if (P.causal == 1u) {
                    ok = ok && k0 + kj <= q0 + qi && k0 + kj < P.valid;
                } else if (P.causal == 2u) {
                    ok = ok && (real(q0 + qi) || real(k0 + kj));
                }
                ps[qi * PAD + kj] = select(NEG, s[i * 4u + j], ok);
            }
        }
        workgroupBarrier();
        // Row statistics: new running max and the rescale of what came before.
        if (li < QB) {
            var mb = NEG;
            for (var j = 0u; j < KB; j++) {
                mb = max(mb, ps[li * PAD + j]);
            }
            let mo = mrow[li];
            let mn = max(mo, mb);
            mrow[li] = mn;
            arow[li] = exp(mo - mn);
        }
        workgroupBarrier();
        for (var i = 0u; i < 4u; i++) {
            let qi = tq + 16u * i;
            let m = mrow[qi];
            for (var j = 0u; j < 4u; j++) {
                let o = qi * PAD + tk + 16u * j;
                let v = ps[o];
                ps[o] = select(exp(v - m), 0.0, v <= NEG);
            }
        }
        workgroupBarrier();
        if (li < QB) {
            var sum = 0.0;
            for (var j = 0u; j < KB; j++) {
                sum += ps[li * PAD + j];
            }
            lrow[li] = lrow[li] * arow[li] + sum;
        }
        for (var i = 0u; i < 4u; i++) {
            let a = arow[tq + 16u * i];
            for (var e = 0u; e < DPT; e++) {
                acc[i * DPT + e] *= a;
            }
        }
        // O += P V, over the block's keys in slabs of VC.
        for (var v0 = 0u; v0 < KB; v0 += VC) {
            workgroupBarrier();
            for (var r = 0u; r < VR; r++) {
                let e = li + 256u * r; // 0..VC * D - 1
//!if ragged
                if (e >= VC * D) {
                    break;
                }
//!endif
                let j = e / D;
                let d = e % D;
                var vv = 0.0;
                if (k0 + v0 + j < P.n_kv) {
                    vv = V[(k0 + v0 + j) * P.kv_stride + hk * D + d];
                }
                vs[j * D + d] = vv;
            }
            workgroupBarrier();
            for (var j = 0u; j < VC; j++) {
                var vrow: array<f32, DPT>;
                for (var e = 0u; e < DPT; e++) {
                    vrow[e] = vs[j * D + tk + 16u * e];
                }
                for (var i = 0u; i < 4u; i++) {
                    let p = ps[(tq + 16u * i) * PAD + v0 + j];
                    for (var e = 0u; e < DPT; e++) {
                        acc[i * DPT + e] += p * vrow[e];
                    }
                }
            }
        }
        workgroupBarrier();
    }

    workgroupBarrier();
    for (var i = 0u; i < 4u; i++) {
        let qi = tq + 16u * i;
        if (q0 + qi < P.n_q) {
            let l = lrow[qi];
            let inv = select(1.0 / l, 0.0, l == 0.0);
            for (var e = 0u; e < DPT; e++) {
//!if ragged
                if (tk + 16u * e >= D) {
                    break;
                }
//!endif
                O[(q0 + qi) * P.o_stride + h * D + tk + 16u * e] = acc[i * DPT + e] * inv;
            }
        }
    }
}
