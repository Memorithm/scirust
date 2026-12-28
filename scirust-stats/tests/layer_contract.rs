use scirust_stats::{
    htest::{Tail, t_test_one_sample},
    nonparam::pearson_test,
};
#[test]
fn shared_power_of_two_scaling_preserves_both_tests() {
    let x = [1., 2., 3., 4.];
    let y = [2., 3., 5., 4.];
    let large = x.map(|v| v * 2.0_f64.powi(600));
    let t = |a: &[f64]| t_test_one_sample(a, 0., Tail::TwoSided).unwrap().statistic;
    let r = |a: &[f64]| pearson_test(a, &y, Tail::TwoSided).unwrap().coefficient;
    assert!(t(&large).is_finite());
    assert_eq!(t(&x), t(&large));
    assert_eq!(r(&x), r(&large));
}
