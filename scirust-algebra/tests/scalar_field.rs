//! Exercise the private scalar implementations through the public Lie algebra.

use scirust_algebra::{Field, Ring, core::LieAlgebra, lie::Vec3};

fn halve<T: LieAlgebra>(v: &T) -> Option<T> {
    let one = T::Scalar::one();
    let half = one.checked_div(&one.add(&one))?;
    Some(v.scale(&half))
}

#[test]
fn vector_scaling_uses_the_f64_field() {
    let v = halve(&Vec3::new(4.0, -2.0, 0.5)).unwrap();
    assert_eq!((v.x, v.y, v.z), (2.0, -1.0, 0.25));
    assert_eq!(Field::checked_div(&1.0_f64, &-0.0), None);
}
