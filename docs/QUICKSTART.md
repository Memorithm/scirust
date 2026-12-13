# Train and check an XOR classifier on the CPU

Start at the root of a SciRust checkout with the
[repository toolchain](../rust-toolchain.toml) installed. This exercise uses
four points defined in Rust. It needs no dataset or GPU. The first Cargo build
may need network access for dependencies.

## Run the example

```bash
cargo run --locked -p quickstart_v2
```

Read the four predictions under `Évaluation finale`. The label is 1 when
exactly one coordinate is 1.

| Input | Expected class |
|---|---:|
| (0, 0) | 0 |
| (1, 1) | 0 |
| (0, 1) | 1 |
| (1, 0) | 1 |

The [example](../examples/quickstart_v2/src/main.rs) prints the final mean
loss and the number of correct predictions. It exits with code 0 for `4/4`
and 1 for incomplete convergence. These are the training points. The result
checks that the components can learn XOR and says nothing about accuracy on
unseen data.

## Follow one update

The model starts with `PcgEngine::new(42)`. A linear layer maps the two
coordinates to eight values, ReLU applies a nonlinearity, and a second linear
layer produces two logits. Prediction selects the larger logit. Training uses
one-hot targets and cross-entropy.

The example runs 1,000 epochs, with one update per point. This excerpt is
inside the training loop.

```rust
let tape = Tape::new();
let x = tape.input(Tensor::from_vec(x_arr.to_vec(), 1, 2));
let target = tape.input(Tensor::from_vec(to_one_hot(label), 1, 2));

let logits = model.forward(&tape, x);
let loss = loss_fn.forward(&tape, logits, target);
tape.backward(loss.idx());

opt.step(&model.parameter_indices(), &tape);
model.sync(&tape);
```

1. A `Tensor` owns the data. A `Var` identifies a value recorded on this tape.
2. The forward pass records operations. Calling `tape.backward(loss.idx())`
   propagates gradients from the scalar loss.
3. Adam uses those gradients at a learning rate of 0.05. `model.sync(&tape)`
   copies updated parameters back into the model before this tape is dropped.
   The model and optimizer persist across updates.

The printed training loss averages the four losses observed during the
epoch. The final predictions use the model after the last update.

## Check the CLI and its tests

The [CLI implementation](../scirust-cli/src/quickstart.rs) runs the same XOR
task and prints a shorter report. Run it from source without installing a
binary.

```bash
cargo run --locked -p scirust-cli --bin scirust -- quickstart
cargo test --locked -p scirust-cli --lib quickstart::tests
```

Look for `final accuracy: 4/4`. The tests also check that the final recorded
loss is finite and lower than the first, and compare the loss bits from two
shorter runs in the same build. Exact loss values can depend on the target
and build configuration.

## Continue

- [Train the MNIST classifier](MNIST.md) with external IDX data.
- [Explore the autodiff tape](ARCHITECTURE.md).
- [Find other commands and feature flags](REFERENCE.md).
