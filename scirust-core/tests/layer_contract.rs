use scirust_core::autodiff::scheduler::{CosineAnnealing, LrSchedule, StepLr};
use scirust_core::optim::{HasLearningRate, RMSprop};

#[test]
fn raw_optimizer_accepts_the_tape_scheduler() {
    let mut opt = RMSprop::new(1.0);
    StepLr::new(1.0, 0.5, 2).drive(&mut opt, 4);
    assert_eq!(HasLearningRate::lr(&opt), 0.25);
}

#[test]
fn drive_schedules_tape_and_nd_optimizers() {
    use scirust_core::autodiff::optim::Adam;
    use scirust_core::nn::nd_optim::NdAdam;

    let sched = CosineAnnealing::new(0.1, 0.001, 100);
    let mut tape_opt = Adam::new(0.7);
    let mut nd_opt = NdAdam::with_lr(0.7);

    let mut prev = f32::INFINITY;
    for step in [0_usize, 25, 50, 75, 100]
    {
        sched.drive(&mut tape_opt, step);
        sched.drive(&mut nd_opt, step);

        let expected = sched.lr_at(step);
        assert_eq!(HasLearningRate::lr(&tape_opt), expected, "step {step}");
        assert_eq!(HasLearningRate::lr(&nd_opt), expected, "step {step}");
        assert!(
            expected < prev,
            "learning rate must decrease: step {step}, {prev} → {expected}"
        );
        prev = expected;
    }
    assert!((HasLearningRate::lr(&nd_opt) - 0.001).abs() < 1e-6);
}

#[test]
fn drive_works_through_boxed_scheduler() {
    use scirust_core::nn::nd_optim::NdAdam;

    let s: Box<dyn LrSchedule> = Box::new(StepLr::new(0.1, 0.5, 10));
    let mut opt = NdAdam::with_lr(0.9);
    s.drive(&mut opt, 10);
    assert_eq!(HasLearningRate::lr(&opt), 0.05);
}

#[test]
fn old_patch_api_accumulates_every_overlap() {
    use scirust_core::autodiff::reverse::Tensor;
    use scirust_core::nn::conv_utils::{col2im_raw, im2col_raw};
    let image = Tensor::from_vec((1..=9).map(|x| x as f32).collect(), 1, 9);
    let columns = im2col_raw(&image, 1, 1, 3, 3, 2, 1, 0);
    assert_eq!(columns.shape(), (4, 4));
    let back = col2im_raw(&columns, 1, 1, 3, 3, 2, 1, 0);
    assert_eq!(back.data, [1., 4., 3., 8., 20., 12., 7., 16., 9.]);
}

#[test]
fn public_rng_replays_the_dropout_stream() {
    use scirust_core::autodiff::reverse::{Tape, Tensor};
    use scirust_core::nn::{Dropout, Module, PcgEngine, rng};
    let tape = Tape::new();
    let mut layer = Dropout::new(0.5, 17);
    let mut rng: PcgEngine = rng::PcgEngine::new(17);
    let x = tape.input(Tensor::from_vec(vec![1.; 16], 1, 16));
    layer.set_training(false);
    assert_eq!(layer.forward(&tape, x).idx(), x.idx());
    layer.set_training(true);
    for _ in 0..2
    {
        let expected: Vec<_> = (0..16)
            .map(|_| if rng.float() < 0.5 { 0. } else { 2. })
            .collect();
        let out = layer.forward(&tape, x);
        assert_eq!(tape.value(out.idx()).data, expected);
    }
}

#[test]
fn nd_storage_is_shared_by_the_tape_and_tensor_train_api() {
    use scirust_core::autodiff::{nd::NdTape, reverse::Tensor};
    use scirust_core::tensor::{TensorND, tensor_nd};
    use scirust_core::tn::tt_decompose::{reconstruct_tensor, tt_decompose_tensor};
    let matrix = Tensor::from_vec(vec![1., 2., 2., 4.], 2, 2);
    let x: TensorND = tensor_nd::TensorND::from_tensor_2d(&matrix);
    let tt = tt_decompose_tensor(&x, 2, 1e-6);
    let rebuilt = reconstruct_tensor(&tt);
    assert_eq!(rebuilt.len(), 4);
    for (a, b) in rebuilt.iter().zip(&matrix.data)
    {
        assert!((a - b).abs() < 1e-4);
    }
    let tape = NdTape::new();
    let v = tape.input(x);
    let gradients = tape.backward(v.mul(v).sum());
    assert_eq!(gradients[0].to_tensor_2d().unwrap().data, [2., 4., 4., 8.]);
}

#[test]
fn hybrid_layer_keeps_public_batch_gradients() {
    use scirust_core::autodiff::reverse::{Tape, Tensor};
    use scirust_core::quantum::{
        Circuit, Observable, Operation, Parameter, ParameterId, hybrid::QuantumLayer,
    };
    let ids = [ParameterId(0), ParameterId(1)];
    let mut c = Circuit::new(1).unwrap();
    for id in ids
    {
        c.push(Operation::Ry {
            target: 0,
            parameter: Parameter::Symbol(id),
        })
        .unwrap();
    }
    let q = QuantumLayer::new(c, Observable::z(0), vec![ids[0]], vec![ids[1]]).unwrap();
    let tape = Tape::new();
    let input = tape.input(Tensor::from_vec(
        vec![0., std::f32::consts::FRAC_PI_2],
        2,
        1,
    ));
    let shared = tape.input(Tensor::from_vec(vec![0.], 1, 1));
    assert!(q.forward(input, shared).is_err());
    let out = q.forward_batch(input, shared).unwrap();
    assert_eq!(out.shape(), (2, 1));
    out.sum().backward();
    assert!((tape.grad(shared.idx()).data[0] + 1.).abs() < 1e-5);
}
