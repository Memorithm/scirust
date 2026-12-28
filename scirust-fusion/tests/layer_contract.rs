use scirust_fusion::{FusedKernel, KernelType};
#[test]
fn shared_identity_kind_copies_the_input() {
    let kernel = FusedKernel::new(KernelType::Identity, vec![0], vec![0], vec![1]);
    let mut out = [0.; 2];
    kernel.execute(&[&[2., -3.]], &mut out);
    assert_eq!(out, [2., -3.]);
}
