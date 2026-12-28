/// `2^k` for `−1022 ≤ k ≤ 1023`, built from its bit pattern so it is exact
/// by construction.
fn pow2(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// `v · 2^k`, exact whenever the result is a normal number. Two steps keep
/// each factor representable (`k` ranges over `[−1023, 1074]` here).
pub(crate) fn mul_pow2(v: f64, k: i32) -> f64 {
    let half = k / 2;
    v * pow2(half) * pow2(k - half)
}

/// The exponent `e` with `2^e ≤ m < 2^(e+1)`, for finite `m > 0`.
pub(crate) fn binary_exponent(m: f64) -> i32 {
    let biased = ((m.to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0
    {
        // Subnormal: normalise first (2^54 is exact).
        binary_exponent(m * pow2(54)) - 54
    }
    else
    {
        biased - 1023
    }
}
