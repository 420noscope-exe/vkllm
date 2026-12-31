// Per-head work between the q/k/v projections and attention, in one pass:
// optional RMS norm of each query and key head (Qwen3), rotary embedding
// (as rope.wgsl), then queries back in place and keys plus values into the
// f16 caches (as kv_store.wgsl). One workgroup per (token, head), heads
// being the n_head query heads then the n_kv key heads. With vnorm 1, values
// are RMS-normalized (no weights) before caching (Gemma 4); with 2 they are
// cached at 1/256 of their size, for models whose values f16 can't hold
// (Ergo's draft), and what attention makes of them is scaled back after it.
// Position p goes to cache slot p % ctx, so a cache smaller than the context
// is a ring (sliding-window layers).
//
// The `mrope` variant (`qk_rope_store_mrope`) takes each token's rotary
// position from POS instead of `pos0 + t` (the cache slot stays `pos0 + t`):
// four components per token (temporal, height, width, extra), of which pair
// i uses the one its sector picks under Qwen3-VL's interleaved M-RoPE (ggml's
// GGML_ROPE_TYPE_IMROPE): sector s = i % (sec0 + sec1 + sec2 + sec3) takes
// height when s % 3 == 1 and s < 3 sec1, width when s % 3 == 2 and s < 3
// sec2, temporal when s % 3 == 0 and s < 3 sec0, else the extra one. Image
// tokens of Qwen 3.5/3.6 have their own height and width positions.
struct Params {
    n_tok: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_rot: u32,
    pos0: u32,
    mode: u32,     // 0: adjacent pairs (LLaMA), 1: (i, i + n_rot/2) (NeoX)
    mscale: f32,
    ctx: u32,      // cache capacity in positions
    norm: u32,     // 1: RMS-normalize heads with QN / KN first
    eps: f32,
    vnorm: u32,    // 1: RMS-normalize value heads (no weights), 2: cache values / 256
//!if mrope
    sec0: u32,     // M-RoPE sections, in rotated pairs
    sec1: u32,
    sec2: u32,
    sec3: u32,
//!endif
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> KC: array<u32>;
@group(0) @binding(4) var<storage, read_write> VC: array<u32>;
@group(0) @binding(5) var<storage, read> INV: array<f32>;
@group(0) @binding(6) var<storage, read> QN: array<f32>;
@group(0) @binding(7) var<storage, read> KN: array<f32>;
//!if mrope
@group(0) @binding(8) var<storage, read> POS: array<vec4<u32>>; // per token: temporal, height, width, extra
//!endif

const TWO_PI: f32 = 6.283185307179586;
const WG: u32 = 64u;

var<workgroup> xs: array<f32, 512>; // head_dim <= 512
var<workgroup> red: array<f32, 64>;

//!if mrope
// Token t's position for rotated pair i (see the header).
fn mrope_pos(t: u32, i: u32) -> u32 {
    let p = POS[t];
    let s = i % (P.sec0 + P.sec1 + P.sec2 + P.sec3);
    if (s % 3u == 1u && s < 3u * P.sec1) {
        return p.y;
    }
    if (s % 3u == 2u && s < 3u * P.sec2) {
        return p.z;
    }
    if (s % 3u == 0u && s < 3u * P.sec0) {
        return p.x;
    }
    return p.w;
}
//!endif

//!include half

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let heads = P.n_head + P.n_kv;
    let id = wg.y * 65535u + wg.x;
    if (id >= P.n_tok * heads) {
        return;
    }
    let t = id / heads;
    let hh = id % heads;
    let is_k = hh >= P.n_head;
    let h = select(hh, hh - P.n_head, is_k);
    let hd = P.head_dim;
    let base = select((t * P.n_head + h) * hd, (t * P.n_kv + h) * hd, is_k);

    var ss = 0.0;
    for (var c = li; c < hd; c += WG) {
        let x = select(Q[base + c], K[base + c], is_k);
        xs[c] = x;
        ss += x * x;
    }
    if (P.norm != 0u) {
        red[li] = ss;
        workgroupBarrier();
        var total = 0.0;
        for (var i = 0u; i < WG; i++) {
            total += red[i];
        }
        let scale = inverseSqrt(total / f32(hd) + P.eps);
        for (var c = li; c < hd; c += WG) {
            xs[c] *= scale * select(QN[c], KN[c], is_k);
        }
    }
    workgroupBarrier();

    // Rotate pairs in place in shared memory.
    let half = P.n_rot / 2u;
    for (var i = li; i < half; i += WG) {
        var theta = f32(P.pos0 + t) * INV[i];
//!if mrope
        theta = f32(mrope_pos(t, i)) * INV[i];
//!endif
        // Reduce to [-pi, pi]: GPU sin/cos are only accurate there.
        theta -= TWO_PI * round(theta / TWO_PI);
        let c = cos(theta) * P.mscale;
        let s = sin(theta) * P.mscale;
        var i0 = 2u * i;
        var i1 = i0 + 1u;
        if (P.mode == 1u) {
            i0 = i;
            i1 = i + half;
        }
        let x0 = xs[i0];
        let x1 = xs[i1];
        xs[i0] = x0 * c - x1 * s;
        xs[i1] = x0 * s + x1 * c;
    }
    workgroupBarrier();

    if (!is_k) {
        for (var c = li; c < hd; c += WG) {
            Q[base + c] = xs[c];
        }
        return;
    }
    var vs = 1.0;
    if (P.vnorm == 2u) {
        vs = 1.0 / 256.0;
    } else if (P.vnorm != 0u) {
        var sv = 0.0;
        for (var c = li; c < hd; c += WG) {
            sv += V[base + c] * V[base + c];
        }
        workgroupBarrier();
        red[li] = sv;
        workgroupBarrier();
        var total = 0.0;
        for (var i = 0u; i < WG; i++) {
            total += red[i];
        }
        vs = inverseSqrt(total / f32(hd) + P.eps);
    }
    let d2 = hd / 2u;
    let dst = (h * P.ctx + (P.pos0 + t) % P.ctx) * d2;
    for (var d = li; d < d2; d += WG) {
        KC[dst + d] = pack_half(vec2<f32>(xs[2u * d], xs[2u * d + 1u]));
        VC[dst + d] = pack_half(vec2<f32>(V[base + 2u * d], V[base + 2u * d + 1u]) * vs);
    }
}
