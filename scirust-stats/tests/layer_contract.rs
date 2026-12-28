use scirust_stats::{
    htest::{Tail, t_test_one_sample},
    nonparam::pearson_test,
};

#[test]
fn shared_power_of_two_scaling_preserves_both_tests() {
    let x = [1., 2., 3., 4.];
    let y = [2., 3., 5., 4.];
    // Exact binary factors. Squaring unscaled deviations at either
    // extreme would overflow or underflow. Miri may perturb math calls.
    for exponent in [-600_i32, 0, 600]
    {
        let factor = f64::from_bits(((1023 + exponent) as u64) << 52);
        let sample = x.map(|v| v * factor);
        let t = t_test_one_sample(&sample, 0., Tail::TwoSided).unwrap();
        let r = pearson_test(&sample, &y, Tail::TwoSided).unwrap();
        // x has mean 5/2 and sample variance 5/3, hence t = sqrt(15).
        // The centered cross product is 4, both centered sums of squares 5.
        let tolerance = 32.0 * f64::EPSILON;
        assert!(
            (t.statistic - 15.0_f64.sqrt()).abs() < tolerance * 4.0,
            "{t:?}"
        );
        assert!((r.coefficient - 0.8).abs() < tolerance, "{r:?}");
    }
}
