// Lists a batch's (token, slot) pairs by expert for mul_mat_id_q8: with
// IDS[p] the expert of pair p, R[e] .. R[e + 1] becomes the range of expert
// e's pairs in the list R[list_off ..] (in no particular order within an
// expert: each pair's products are computed alone, so the order doesn't
// change any result). One workgroup; up to 1024 experts.
struct Params {
    pairs: u32,
    n_expert: u32,
    list_off: u32,
}
var<immediate> P: Params;

@group(0) @binding(0) var<storage, read> IDS: array<u32>;
@group(0) @binding(1) var<storage, read_write> R: array<u32>;

const MAX_EXPERTS: u32 = 1024u;
var<workgroup> cnt: array<atomic<u32>, MAX_EXPERTS>;
var<workgroup> beg: array<u32, MAX_EXPERTS>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    for (var e = li; e < P.n_expert; e += 256u) {
        atomicStore(&cnt[e], 0u);
    }
    workgroupBarrier();
    for (var p = li; p < P.pairs; p += 256u) {
        atomicAdd(&cnt[min(IDS[p], MAX_EXPERTS - 1u)], 1u);
    }
    workgroupBarrier();
    if (li == 0u) {
        var s = 0u;
        for (var e = 0u; e < P.n_expert; e++) {
            beg[e] = s;
            R[e] = s;
            s += atomicLoad(&cnt[e]);
            atomicStore(&cnt[e], 0u);
        }
        R[P.n_expert] = s;
    }
    workgroupBarrier();
    for (var p = li; p < P.pairs; p += 256u) {
        let e = min(IDS[p], MAX_EXPERTS - 1u);
        R[P.list_off + beg[e] + atomicAdd(&cnt[e], 1u)] = p;
    }
}
