use scirust_core::autodiff::reverse::{Tape, Tensor};
use scirust_core::nn::{Loss, MseLoss};

fn main() {
    let tape = Tape::new();
    let x = tape.input(Tensor::from_vec(vec![2.0, -1.0], 1, 2));
    let target = tape.input(Tensor::from_vec(vec![1.0, 3.0], 1, 2));
    let pred = x.hadamard(x);
    let loss = MseLoss::new().forward(&tape, pred, target);

    assert_eq!(loss.shape(), (1, 1));
    assert_eq!(tape.value(loss.idx()).data, [6.5]);
    tape.backward(loss.idx());
    assert_eq!(tape.grad(pred.idx()).data, [3.0, -2.0]);
    assert_eq!(tape.grad(x.idx()).data, [12.0, 4.0]);
}
