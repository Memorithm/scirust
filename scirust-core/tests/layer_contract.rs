use scirust_core::autodiff::scheduler::{LrSchedule, StepLr};
use scirust_core::optim::{HasLearningRate, RMSprop};

#[test]
fn raw_optimizer_accepts_the_tape_scheduler() {
    let mut opt = RMSprop::new(1.0);
    StepLr::new(1.0, 0.5, 2).drive(&mut opt, 4);
    assert_eq!(HasLearningRate::lr(&opt), 0.25);
}
