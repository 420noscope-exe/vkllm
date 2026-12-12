// Workgroup-wide reductions (subgroup reduce, then across subgroups via shared memory).
// Must be called from uniform control flow by every invocation.
var<workgroup> red: array<f32, 64>;

fn wg_sum(v: f32, sg: u32, lane: u32, nsg: u32) -> f32 {
    let s = subgroupAdd(v);
    if (lane == 0u) {
        red[sg] = s;
    }
    workgroupBarrier();
    var t = 0.0;
    for (var i = 0u; i < nsg; i++) {
        t += red[i];
    }
    workgroupBarrier();
    return t;
}

fn wg_max(v: f32, sg: u32, lane: u32, nsg: u32) -> f32 {
    let s = subgroupMax(v);
    if (lane == 0u) {
        red[sg] = s;
    }
    workgroupBarrier();
    var t = red[0];
    for (var i = 1u; i < nsg; i++) {
        t = max(t, red[i]);
    }
    workgroupBarrier();
    return t;
}
