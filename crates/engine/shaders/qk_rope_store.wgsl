// Per-head work between the q/k/v projections and attention, in one pass:
// optional RMS norm of each query and key head (Qwen3), rotary embedding
// (as rope.wgsl), then queries back in place and keys plus values into the
// f16 caches (as kv_store.wgsl). One workgroup per (token, head), heads
// being the n_head query heads then the n_kv key heads. With vnorm, values
// are RMS-normalized (no weights) before caching (Gemma 4). Position p goes
// to cache slot p % ctx, so a cache smaller than the context is a ring
// (sliding-window layers).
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
    vnorm: u32,    // 1: RMS-normalize value heads (no weights)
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

const TWO_PI: f32 = 6.283185307179586;
const WG: u32 = 64u;

var<workgroup> xs: array<f32, 512>; // head_dim <= 512
var<workgroup> red: array<f32, 64>;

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
    if (P.vnorm != 0u) {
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
        KC[dst + d] = pack2x16float(vec2<f32>(xs[2u * d], xs[2u * d + 1u]));
        VC[dst + d] = pack2x16float(vec2<f32>(V[base + 2u * d], V[base + 2u * d + 1u]) * vs);
    }
}
