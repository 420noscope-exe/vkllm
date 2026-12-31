// Two floats as two f16 halves in a word, rounded to nearest (ties to even).
//
// pack2x16float alone may round either way: Vulkan leaves the choice to the
// driver, and Mesa's AMD compiler cuts the extra bits off
// (v_cvt_pkrtz_f16_f32). That doubles the largest error and makes every
// stored value a little too small instead of half of them, which showed in a
// model's logits. So the values are rounded to what f16 can hold first, and
// pack2x16float has nothing left to round.
fn pack_half(v: vec2<f32>) -> u32 {
    let b = bitcast<vec2<u32>>(v);
    let a = b & vec2<u32>(0x7fffffffu);
    // f16 keeps the top 10 of f32's 23 mantissa bits: add just under half of
    // the last one kept, or exactly half when it is odd, and drop the rest.
    let r = (b + 0xfffu + ((b >> vec2<u32>(13u)) & vec2<u32>(1u))) & vec2<u32>(0xffffe000u);
    // From 2^16 on (f16 has no such numbers; infinity and NaN too), as is.
    let n = bitcast<vec2<f32>>(select(r, b, a >= vec2<u32>(0x47800000u)));
    // Below 2^-14, f16's steps stay at 2^-24.
    let s = round(v * 16777216.0) * 5.9604644775390625e-8;
    return pack2x16float(select(n, s, a < vec2<u32>(0x38800000u)));
}
