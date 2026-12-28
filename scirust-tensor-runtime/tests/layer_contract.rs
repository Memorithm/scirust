use scirust_tensor_runtime::{CanonicalBuildError, CanonicalProgram, CanonicalValue};
#[test]
fn handles_survive_failed_input_declaration() {
    let mut program = CanonicalProgram::new();
    let a = program.input("x", &[2]).unwrap();
    assert!(matches!(
        program.input("x", &[2]),
        Err(CanonicalBuildError::DuplicateInputName { .. })
    ));
    let b = program.input("y", &[2]).unwrap();
    assert_eq!(CanonicalValue::from(a), a.value());
    assert_ne!(a.value(), b.value());
}
