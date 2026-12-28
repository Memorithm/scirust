use scirust_algebra::{discrete::Permutation, schreier::Bsgs};
#[test]
fn discrete_permutations_feed_the_stabilizer_chain() {
    let cycle = Permutation::new([1, 2, 0]).unwrap();
    let chain = Bsgs::<3, 8>::build(&[cycle]).unwrap();
    assert_eq!(chain.order(), Some(3));
    assert!(chain.contains(&cycle.compose(&cycle)));
    assert!(!chain.contains(&Permutation::new([1, 0, 2]).unwrap()));
}
