/// The one capability every optimizer family shares: a readable and
/// writable learning rate.
///
/// Implemented by the tape family (via a blanket impl over
/// [`Optimizer`](crate::autodiff::optim::Optimizer)), by the whole N-D
/// family ([`crate::nn::nd_optim`]) and by the raw-slice family ([`crate::optim`]), so a single [`LrSchedule`](crate::autodiff::scheduler::LrSchedule)
/// implementation can drive any of the optimizers through
/// [`LrSchedule::drive`](crate::autodiff::scheduler::LrSchedule::drive).
pub trait HasLearningRate {
    /// The current learning rate.
    fn lr(&self) -> f32;

    /// Overwrite the learning rate (what schedulers call).
    fn set_lr(&mut self, lr: f32);
}
