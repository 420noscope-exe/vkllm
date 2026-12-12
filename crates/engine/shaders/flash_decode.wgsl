// Attention for one new token straight from the f16 cache ("flash decoding"):
// scores, softmax and the weighted sum of values in one pass, with a running
// max per head (online softmax), so no scores buffer and one dispatch.
//
// A workgroup takes the query heads that share one KV head (up to REP) over
// one split of the visible positions, TP positions at a time: each thread
// scores one position for all of the heads, then threads (dimension pair dw,
// slice) accumulate probabilities x values. With one split the output is
// final (sinks included); otherwise each split writes its unnormalized output
// and (max, sum), and flash_decode_merge combines them. Position p is cache
// slot p % ctx (a ring for sliding-window layers); the _rep4 variant takes 4
// heads per workgroup, for heads wider than 256.
struct Params {
    n_head: u32,
    n_kv: u32,
    head_dim: u32,  // multiple of 8, <= 2048 / REP
    ctx: u32,       // cache capacity in positions
    rep_groups: u32,
    p_start: u32,   // first visible position (sliding window)
    p_end: u32,     // one past the last (the new token's position + 1)
    split_len: u32,
    splits: u32,
    has_sink: u32,
    scale: f32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> KC: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> VC: array<u32>;
@group(0) @binding(3) var<storage, read_write> O: array<vec2<f32>>;  // [h][dim] or [split][h][dim]
@group(0) @binding(4) var<storage, read_write> ML: array<vec2<f32>>; // [split][h]: (max, sum)
@group(0) @binding(5) var<storage, read> SINK: array<f32>;

//!include reduce

const REP: u32 = 8u;
const TP: u32 = 256u;
const NEG: f32 = -3.0e38;

var<workgroup> qs: array<f32, 2048>; // REP x head_dim
var<workgroup> ps: array<f32, 2048>; // REP x TP probabilities
var<workgroup> part: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let n_rep = P.n_head / P.n_kv;
    let kvh = wg.y / P.rep_groups;
    let rg = wg.y % P.rep_groups;
    let h0 = kvh * n_rep + rg * REP;
    let nh = min(REP, n_rep - rg * REP);
    let hd = P.head_dim;
    let d2 = hd / 2u;
    let d8 = hd / 8u;
    // Heads past the group's last repeat it (stays in bounds); results are dropped.
    for (var i = li; i < REP * hd; i += 256u) {
        let r = min(i / hd, nh - 1u);
        qs[i] = Q[(h0 + r) * hd + i % hd] * P.scale;
    }
    workgroupBarrier();

    let b = P.p_start + wg.x * P.split_len;
    let e = min(b + P.split_len, P.p_end);
    let dw = li % d2;
    let slice = li / d2;
    let ns = 256u / d2;
    var m: array<f32, REP>;          // running max (the same in every thread)
    var l: array<f32, REP>;          // this thread's part of the sum
    var acc: array<vec2<f32>, REP>;  // this thread's part of the output
    for (var r = 0u; r < REP; r++) {
        m[r] = NEG;
        l[r] = 0.0;
        acc[r] = vec2<f32>(0.0);
    }
    for (var t0 = b; t0 < e; t0 += TP) {
        let p = t0 + li;
        let ok = p < e;
        var s: array<f32, REP>;
        for (var r = 0u; r < REP; r++) {
            s[r] = 0.0;
        }
        if (ok) {
            let kb = (kvh * P.ctx + p % P.ctx) * d8;
            for (var d = 0u; d < d8; d++) {
                let k4 = KC[kb + d];
                let k0 = unpack2x16float(k4.x);
                let k1 = unpack2x16float(k4.y);
                let k2 = unpack2x16float(k4.z);
                let k3 = unpack2x16float(k4.w);
                for (var r = 0u; r < REP; r++) {
                    let o = r * hd + 8u * d;
                    s[r] += k0.x * qs[o] + k0.y * qs[o + 1u] + k1.x * qs[o + 2u] + k1.y * qs[o + 3u]
                        + k2.x * qs[o + 4u] + k2.y * qs[o + 5u] + k3.x * qs[o + 6u] + k3.y * qs[o + 7u];
                }
            }
        }
        for (var r = 0u; r < REP; r++) {
            let mn = max(m[r], wg_max(select(NEG, s[r], ok), sg, lane, nsg));
            let a = exp(m[r] - mn);
            m[r] = mn;
            let pr = select(0.0, exp(s[r] - mn), ok);
            l[r] = l[r] * a + pr;
            acc[r] *= a;
            ps[r * TP + li] = pr;
        }
        workgroupBarrier();
        let n = min(TP, e - t0);
        if (slice < ns) {
            for (var j = slice; j < n; j += ns) {
                let v = unpack2x16float(VC[(kvh * P.ctx + (t0 + j) % P.ctx) * d2 + dw]);
                for (var r = 0u; r < REP; r++) {
                    acc[r] += ps[r * TP + j] * v;
                }
            }
        }
        workgroupBarrier();
    }

    for (var r = 0u; r < REP; r++) {
        let lt = wg_sum(l[r], sg, lane, nsg);
        part[li] = select(vec2<f32>(0.0), acc[r], slice < ns);
        workgroupBarrier();
        if (slice == 0u && r < nh) {
            var o = part[dw];
            for (var i = 1u; i < ns; i++) {
                o += part[i * d2 + dw];
            }
            let h = h0 + r;
            if (P.splits == 1u) {
                var sum = lt;
                if (P.has_sink != 0u) {
                    // The sink joins the denominator only.
                    let sk = SINK[h];
                    let mx = max(m[r], sk);
                    sum = sum * exp(m[r] - mx) + exp(sk - mx);
                    o *= exp(m[r] - mx);
                }
                O[h * d2 + dw] = o / sum;
            } else {
                O[(wg.x * P.n_head + h) * d2 + dw] = o;
                if (dw == 0u) {
                    ML[wg.x * P.n_head + h] = vec2<f32>(m[r], lt);
                }
            }
        }
        workgroupBarrier();
    }
}
