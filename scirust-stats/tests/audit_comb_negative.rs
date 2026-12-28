//! The same assertion must pass here and fail on the pre-fix worktree.

#[test]
fn ln_binomial_large_n_small_k_does_not_cancel() {
    let actual = scirust_stats::comb::ln_binomial(u64::MAX, 1);
    let expected = (u64::MAX as f64).ln();
    assert!(
        (actual - expected).abs() < 1e-12,
        "actual={actual}, expected={expected}"
    );
}
