// Qwen 4's QSA block keys (llama.cpp's qwen4exp build_qsa_sel). mode 0: for
// each block b = b0 + workgroup x (positions b * block ..), the mean of its
// raw indexer keys, RMS-normed (weight W), rotated (NeoX pairs over the
// first n_rot values, angle = (b * block) * INV[i]) and stored as POOL[b].
// Raw keys of this call's tokens (positions pos0 ..) come from KR
// ([t][dim]); earlier ones from RING, which holds the raw key of the latest
// position p in slot p % block. mode 1: stores the raw keys of this call's
// last block positions in RING (run after mode 0 has read it).
//
// The `mrope` variant (`qsa_pool_mrope`) rotates block b0 + j by the M-RoPE
// position of its first member, POS[j] (interleaved sections, as in
// qk_rope_store.wgsl), instead of b * block: Qwen 4 prompts with images,
// whose tokens' positions aren't their cache slots (llama.cpp's
// `new_pool_pos`).
struct Params {
    b0: u32,
    n_tok: u32,
    pos0: u32,
    dim: u32,
    n_rot: u32,
    block: u32,
    eps: f32,
    mode: u32,
//!if mrope
    sec0: u32,     // M-RoPE sections, in rotated pairs
    sec1: u32,
    sec2: u32,
    sec3: u32,
//!endif
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> KR: array<f32>;
@group(0) @binding(1) var<storage, read_write> RING: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> INV: array<f32>;
@group(0) @binding(4) var<storage, read_write> POOL: array<f32>;
//!if mrope
@group(0) @binding(5) var<storage, read> POS: array<vec4<u32>>; // per pooled block: its first member's positions

// Block j's position for rotated pair i (interleaved M-RoPE).
fn mrope_pos(j: u32, i: u32) -> u32 {
    let p = POS[j];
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

//!include reduce

const MAXD: u32 = 512u;
const TWO_PI: f32 = 6.283185307179586;
var<workgroup> buf: array<f32, MAXD>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) nsg: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    if (P.mode == 1u) {
        let first = max(P.pos0, P.pos0 + P.n_tok - min(P.n_tok, P.block));
        for (var p = first; p < P.pos0 + P.n_tok; p++) {
            for (var i = li; i < P.dim; i += 128u) {
                RING[(p % P.block) * P.dim + i] = KR[(p - P.pos0) * P.dim + i];
            }
        }
        return;
    }
    let b = P.b0 + wg.x;
    var ss = 0.0;
    for (var i = li; i < P.dim; i += 128u) {
        var acc = 0.0;
        for (var m = 0u; m < P.block; m++) {
            let p = b * P.block + m;
            if (p >= P.pos0) {
                acc += KR[(p - P.pos0) * P.dim + i];
            } else {
                acc += RING[(p % P.block) * P.dim + i];
            }
        }
        let mean = acc / f32(P.block);
        buf[i] = mean;
        ss += mean * mean;
    }
    let total = wg_sum(ss, sg, lane, nsg);
    let scale = inverseSqrt(total / f32(P.dim) + P.eps);
    for (var i = li; i < P.dim; i += 128u) {
        buf[i] = buf[i] * scale * W[i];
    }
    workgroupBarrier();
    let half = P.n_rot / 2u;
    let pos = f32(b * P.block);
    for (var i = li; i < P.dim; i += 128u) {
        var v = buf[i];
        if (i < P.n_rot) {
            let pi = i % half;
            var theta = pos * INV[pi];
//!if mrope
            theta = f32(mrope_pos(wg.x, pi)) * INV[pi];
//!endif
            theta -= TWO_PI * round(theta / TWO_PI);
            let c = cos(theta);
            let s = sin(theta);
            if (i < half) {
                v = buf[i] * c - buf[i + half] * s;
            } else {
                v = buf[i - half] * s + buf[i] * c;
            }
        }
        POOL[b * P.dim + i] = v;
    }
}
