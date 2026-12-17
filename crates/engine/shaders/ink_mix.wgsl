// Inkling 2's attention over the depth: for each token, the states
// X[s][t] (s < ns, each n_embd wide, stride `slot` floats between states)
// are RMS-normed (no weights, eps 1e-6), each query row Q[q] scores them,
// softmax(score / sqrt(n_embd)) over the states, and the output is the
// weighted sum of the normed states:
//   O[q][t - t0] = sum_s p[q][s] * norm(X[s][t]),  p[q] = softmax_s(norm(X[s][t]) · Q[q] / sqrt(n))
// (llama.cpp's `mix`; its states are the earlier blocks' outputs and the
// current stream, in any order). One workgroup per token t0 + wg.
struct Params {
    n: u32,        // n_embd
    ns: u32,       // states (<= MAXS)
    nq: u32,       // queries (<= MAXQ)
    slot: u32,     // floats from one state to the next
    t0: u32,       // first token
    rows: u32,     // tokens; output q of token t0 + r goes to row q * rows + r
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;

const MAXS: u32 = 6u;
const MAXQ: u32 = 4u;
const NACC: u32 = 30u; // MAXS * (1 + MAXQ)
const WG: u32 = 256u;

// Per subgroup partial sums of the NACC accumulators (at most 64 subgroups).
var<workgroup> part: array<f32, 1920>; // 64 * NACC
var<workgroup> tot: array<f32, 30>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let r = wg.y * 65535u + wg.x;
    if (r >= P.rows) {
        return;
    }
    let t = P.t0 + r;
    // acc[s] = sum of squares of state s; acc[MAXS + s * MAXQ + q] = state s · query q.
    var acc: array<f32, 30>;
    for (var c = li; c < P.n; c += WG) {
        for (var s = 0u; s < P.ns; s++) {
            let x = X[s * P.slot + t * P.n + c];
            acc[s] += x * x;
            for (var q = 0u; q < P.nq; q++) {
                acc[MAXS + s * MAXQ + q] += x * Q[q * P.n + c];
            }
        }
    }
    for (var i = 0u; i < NACC; i++) {
        let v = subgroupAdd(acc[i]);
        if (lane == 0u) {
            part[sg * NACC + i] = v;
        }
    }
    workgroupBarrier();
    if (li < NACC) {
        var v = 0.0;
        for (var g = 0u; g < nsg; g++) {
            v += part[g * NACC + li];
        }
        tot[li] = v;
    }
    workgroupBarrier();

    // Every invocation works out the same weights.
    var inv: array<f32, 6>;
    for (var s = 0u; s < P.ns; s++) {
        inv[s] = inverseSqrt(tot[s] / f32(P.n) + 1e-6);
    }
    let scale = inverseSqrt(f32(P.n));
    var w: array<f32, 24>; // w[q * MAXS + s]: the weight of normed state s in output q
    for (var q = 0u; q < P.nq; q++) {
        var m = -3.0e38;
        for (var s = 0u; s < P.ns; s++) {
            m = max(m, tot[MAXS + s * MAXQ + q] * inv[s] * scale);
        }
        var sum = 0.0;
        for (var s = 0u; s < P.ns; s++) {
            let e = exp(tot[MAXS + s * MAXQ + q] * inv[s] * scale - m);
            w[q * MAXS + s] = e;
            sum += e;
        }
        for (var s = 0u; s < P.ns; s++) {
            w[q * MAXS + s] *= inv[s] / sum;
        }
    }
    for (var c = li; c < P.n; c += WG) {
        var o: array<f32, 4>;
        for (var s = 0u; s < P.ns; s++) {
            let x = X[s * P.slot + t * P.n + c];
            for (var q = 0u; q < P.nq; q++) {
                o[q] += w[q * MAXS + s] * x;
            }
        }
        for (var q = 0u; q < P.nq; q++) {
            O[(q * P.rows + r) * P.n + c] = o[q];
        }
    }
}
