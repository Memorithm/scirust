# Reverse-mode autodiff on the 2D tape

The [XOR example](QUICKSTART.md) records each forward pass on an explicit
`scirust_core::autodiff::reverse::Tape`. A backward pass follows those
operations in reverse and adds contributions wherever paths meet. This guide
covers the [2D implementation](../scirust-core/src/autodiff/reverse.rs).
The [N-dimensional tape](../scirust-core/src/autodiff/nd.rs) and
[canonical tensor runtime](../scirust-tensor-runtime/src/lib.rs) have
separate interfaces.

## Check a gradient by hand

Use the same variable twice in a product. This checks both the derivative of
the loss and the accumulation of two paths into one input. The following [runnable example](../scirust-core/examples/tape_gradient.rs)
is included in the repository.

```rust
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
```

Run it from the workspace root. The program exits silently when all assertions
pass.

```bash
cargo run --locked -p scirust-core --example tape_gradient
```

For each element, let $p_i = x_i^2$ and let $t_i$ be the target. The two
predictions are $[4, 1]$, so the residuals are $[3, -2]$. The mean squared
error is $L = (3^2 + (-2)^2)/2 = 6.5$.

| Quantity | Calculation | Result |
|---|---|---|
| Gradient at the predictions | $2(p_i - t_i)/2$ | `[3, -2]` |
| Contribution from each occurrence of `x` | $x_i(p_i - t_i)$ | `[6, 2]` |
| Total gradient at the input | $2x_i(p_i - t_i)$ | `[12, 4]` |

The values in this example are exactly representable in `f32`. For more
general computations, choose and justify an error tolerance against an
independent reference.

## What the tape stores

A `Tensor` owns row-major `Vec<f32>` data and its row and column counts.
`Tensor::from_vec(data, rows, cols)` requires the length to equal the checked
product of the dimensions. `tape.input(tensor)` moves this value into the
tape and returns a `Var<'t>`. The handle contains a tape reference and an
index. It implements `Copy`, so `x.hadamard(x)` reuses a single node without
duplicating the input buffer.

Each index addresses three entries.

| Entry | Purpose |
|---|---|
| `Node` | Operation, output shape and any `SavedData` needed by its backward rule |
| `DeviceTensor` | Forward result, currently a wrapper around a host `Tensor` |
| `Tensor` gradient | Buffer with the node's shape, initialized to zero |

For example, the backward rule for `relu()` reads the parent value and
passes the gradient through only where that input is positive. The derivative
used at zero is 0. Reusing the parent avoids retaining an additional
four-byte mask per element on the tape. The product above records `Op::MulBroadcast` with the
same parent index twice.

`tape.value(i)` and `tape.grad(i)` return owned copies. Reading them in a
hot loop can copy large buffers. Use `var.shape()` when only the dimensions
are needed. `tape.try_value(i)` returns an error for an invalid index.

## What backward computes

`loss.backward()` delegates to `tape.backward(loss.idx())`. Use either form.

1. The tape clears **all** gradient buffers in place. Multiple calls start
   fresh, even if an earlier call used a different output.
2. It fills the selected output's gradient with ones. For a non-scalar
   output this computes the derivative of the sum of its elements. Reduce
   or weight the output explicitly when another objective is intended.
3. It walks from the selected index down to zero, skipping nodes whose
   incoming gradient is entirely zero. Each operation contributes to its
   parents. Broadcast products reduce those contributions to the original
   operand shapes before adding them.
4. Intermediate gradients remain readable after the pass. The example uses
   this to check `pred` and `x` independently.

To combine several scalar losses, form their weighted sum on one tape and
differentiate that scalar once. If separate passes are required, save and
combine their gradients outside the tape.

## Choose a loss

Import the [`Loss` trait](../scirust-core/src/nn/loss/mod.rs) to call
`loss_fn.forward(&tape, prediction, target)`. Use nonempty inputs and keep
both variables on the same tape.

- [`MseLoss`](../scirust-core/src/nn/loss/mse.rs) expects matching shapes.
  It squares the elementwise residual and averages over **all elements**.
- [`CrossEntropyLoss`](../scirust-core/src/nn/loss/cross_entropy.rs) takes
  raw logits and one-hot targets, both shaped `(batch, classes)`. It
  subtracts a row maximum, computes log-softmax and averages the negative
  target-weighted log probabilities over **batch rows**. Feeding softmax
  probabilities would apply the normalization twice.
- `CrossEntropyLoss::forward_with_indices` takes the tape, the logits and
  a borrowed `Tensor` of shape `(batch, 1)`. Supply finite integer-valued
  class IDs from 0 through `classes - 1`. This interface builds a dense
  one-hot target internally.

## Keep training state consistent

Follow the [module contract](../scirust-core/src/nn/module.rs) and the
[optimizer implementation](../scirust-core/src/autodiff/optim.rs).

1. Create a fresh tape for each training step. Keep the model and optimizer
   across steps. During `model.forward(&tape, input)`, a
   [linear layer](../scirust-core/src/nn/linear.rs) registers its weights
   and bias on that tape and remembers their indices.
2. Compute the loss and run backward. If using `tape.clip_grad_norm(limit)`,
   remember that its norm includes the tape's input and intermediate
   gradients as well as parameter gradients.
3. Call `optimizer.step(&model.parameter_indices(), &tape)` after the
   forward pass has registered the current parameters. Adam keys its moment
   buffers by numeric tape index. Keep the parameter-to-index mapping stable
   across steps, especially when adding conditional operations.
4. Call `model.sync(&tape)` before dropping the tape. This persists the
   updated parameters in the model. Recompute the forward pass to evaluate
   the new weights. Replacing a stored parameter does not recompute the
   downstream node values.

## Common pitfalls

- **Tape identity.** The lifetime prevents a handle from outliving its tape.
  Two live tapes can still have compatible lifetimes. `try_add` and
  `try_matmul` check identity at runtime and return an error on a mismatch.
  Their `add` and `matmul` wrappers unwrap errors and can panic.
- **Detaching a branch.** `v.detach()` copies the value into a new input on
  the same tape. Gradients through that input stop there. Other uses of
  the original `v` can still contribute gradients.
- **Evaluation mode.** `tape.no_grad(|| ...)` records newly pushed results
  as input nodes without parent edges. Values and gradient slots still use
  memory. The previous recording flag is restored on normal return or
  panic unwinding. Separately, `model.train(false)` switches mode-aware layers such
  as [Dropout](../scirust-core/src/nn/dropout.rs) to evaluation. Switch back
  with `model.train(true)` before resuming training.
- **Device execution.** A new tape has no GPU engine. Plain `matmul` routes
  through an attached `GpuEngine` when `set_prefer_gpu_matmul(true)` is set.
  Explicit `matmul_gpu` can fall back to CPU without an engine. The method
  name alone establishes neither GPU execution nor device residency. See
  the [backend guide](GPU.md) for additional context.

## Run the existing regression tests

Run these checks from the workspace root.

```bash
cargo test --locked -p scirust-core --lib backward_preserves_intermediate_node_gradients
cargo test --locked -p scirust-core --lib binary_ops_reject_variables_from_different_tapes
cargo test --locked -p scirust-core --lib no_grad
cargo test --locked -p scirust-core --lib relu_reuses_parent
cargo test --locked -p scirust-core --lib nn::loss::mse::tests
cargo test --locked -p scirust-core --lib nn::loss::cross_entropy::tests
```
