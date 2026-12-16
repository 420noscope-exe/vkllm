// Prompt attention for LLMs straight from the f16 KV cache (no scores
// buffer): O[t][h] = softmax over keys p of scale * Q[t][h] · K[kv(h)][p],
// times V. Query t sits at position pos0 + t and sees keys p <= pos0 + t
// (and p > pos0 + t - window with a sliding window); with attention sinks
// (gpt-oss) each head's logit SINK[h] joins the denominator. With `kv_len`
// set, every query sees keys 0..kv_len instead, still within its window:
// Llama 3.2 Vision's cross-attention over its image tokens, and a batch of
// one image's tokens that attend to each other both ways (Gemma 3 and 4,
// `kv_len` = pos0 + n_tok).
// Tiled like flash_attn.wgsl: 64 queries x 64 keys per step, each thread 4x4
// scores and 4 queries x D/16 output dims.
// Ring caches (Gemma's sliding-window layers, `ring` set) hold position p in
// slot p % ctx; ctx is at least the window plus the batch, so every key a
// query sees is still there (keys loaded below a window are masked anyway).
// `ring` is uniform, so full-length caches skip the modulo at no cost.
// build.rs compiles D = 128 (this file), 64 (`_d64`) and 256 (`_d256`, with
// VS = 8 so the V slab keeps its 2048 floats).
struct Params {
    n_tok: u32,
    n_head: u32,
    n_kv: u32,
    pos0: u32,
    ctx: u32,      // cache capacity (positions per head; a ring's slots)
    window: u32,   // 0: none
    has_sink: u32,
    scale: f32,
    ring: u32,     // 1: ring cache (slot p % ctx)
    kv_len: u32,   // 0: causal by position; else every query sees keys < kv_len
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> KC: array<u32>;
@group(0) @binding(2) var<storage, read> VC: array<u32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@group(0) @binding(4) var<storage, read> SINK: array<f32>;

const D: u32 = 128u;
const DPT: u32 = D / 16u; // output dims per thread
const QB: u32 = 64u;
const KB: u32 = 64u;
const DC: u32 = 32u;  // dimensions per Q/K slab
const VS: u32 = 16u;  // keys per V slab
const PAD: u32 = 65u;
const NEG: f32 = -1e30;

fn kv_at(c: u32, kvh: u32, p: u32, d: u32) -> f32 {
    var slot = p;
    if (P.ring != 0u) {
        slot = p % P.ctx;
    }
    let w = (kvh * P.ctx + slot) * (D / 2u) + d / 2u;
    var v: vec2<f32>;
    if (c == 0u) {
        v = unpack2x16float(KC[w]);
    } else {
        v = unpack2x16float(VC[w]);
    }
    return select(v.x, v.y, (d & 1u) == 1u);
}

var<workgroup> qs: array<f32, 2080>; // DC * PAD
var<workgroup> ks: array<f32, 2080>; // DC * PAD
var<workgroup> ps: array<f32, 4160>; // QB * PAD
var<workgroup> vs: array<f32, 2048>; // VS * D (16 x 128, 16 x 64 or 8 x 256)
var<workgroup> mrow: array<f32, 64>;
var<workgroup> arow: array<f32, 64>;
var<workgroup> lrow: array<f32, 64>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.y;
    let hk = h / (P.n_head / P.n_kv);
    let q0 = wg.x * QB;
    let tq = li / 16u; // queries tq + 16i
    let tk = li % 16u; // keys tk + 16j, and output dims tk + 16e

    // Keys from the earliest any query here sees to the latest.
    var kv_end = P.pos0 + min(q0 + QB, P.n_tok);
    if (P.kv_len > 0u) {
        kv_end = P.kv_len;
    }
    var kv_lo = 0u;
    if (P.window > 0u && P.pos0 + q0 + 1u > P.window) {
        kv_lo = (P.pos0 + q0 + 1u - P.window) / KB * KB;
    }
    if (li < QB) {
        // A sink is a key with logit SINK[h] and no value.
        if (P.has_sink != 0u) {
            mrow[li] = SINK[h];
            lrow[li] = 1.0;
        } else {
            mrow[li] = NEG;
            lrow[li] = 0.0;
        }
    }
    var acc: array<f32, 4 * DPT>; // [query i][dim e] = acc[i * DPT + e]
    for (var e = 0u; e < 4u * DPT; e++) {
        acc[e] = 0.0;
    }

    for (var k0 = kv_lo; k0 < kv_end; k0 += KB) {
        // Scores for this key block, over D in slabs of DC.
        var s: array<f32, 16>; // [query i][key j] = s[i * 4 + j]
        for (var e = 0u; e < 16u; e++) {
            s[e] = 0.0;
        }
        for (var c0 = 0u; c0 < D; c0 += DC) {
            workgroupBarrier();
            for (var r = 0u; r < 8u; r++) {
                let dd = li % DC;
                let row = li / DC + 8u * r; // 0..63
                var qv = 0.0;
                if (q0 + row < P.n_tok) {
                    qv = Q[((q0 + row) * P.n_head + h) * D + c0 + dd] * P.scale;
                }
                qs[dd * PAD + row] = qv;
                var kv = 0.0;
                if (k0 + row < kv_end) {
                    kv = kv_at(0u, hk, k0 + row, c0 + dd);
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
                let pos = P.pos0 + q0 + qi;
                let p = k0 + kj;
                var ok = p <= pos;
                if (P.kv_len > 0u) {
                    ok = p < P.kv_len;
                }
                if (P.window > 0u) {
                    ok = ok && p + P.window > pos;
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
        // O += P V, over the block's keys in slabs of VS.
        for (var v0 = 0u; v0 < KB; v0 += VS) {
            workgroupBarrier();
            for (var e = li; e < VS * D; e += 256u) {
                let j = e / D;
                let d = e % D;
                var vv = 0.0;
                if (k0 + v0 + j < kv_end) {
                    vv = kv_at(1u, hk, k0 + v0 + j, d);
                }
                vs[j * D + d] = vv;
            }
            workgroupBarrier();
            for (var j = 0u; j < VS; j++) {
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
        if (q0 + qi < P.n_tok) {
            let l = lrow[qi];
            let inv = select(1.0 / l, 0.0, l == 0.0);
            for (var e = 0u; e < DPT; e++) {
                O[((q0 + qi) * P.n_head + h) * D + tk + 16u * e] = acc[i * DPT + e] * inv;
            }
        }
    }
}
