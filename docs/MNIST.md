# Train the MNIST classifier on the CPU

The [workspace example](../examples/mnist_classifier/src/main.rs) classifies
handwritten digits with a multilayer perceptron. It uses flattened 28 × 28
images, a linear layer with 256 outputs, ReLU, and a final linear layer with
10 logits. Training uses cross-entropy and Adam with a learning rate of 0.001,
a batch size of 64, five epochs and seed 42. The program evaluates the test
split once after training.

## 1. Check the code without downloading data

Run these commands from the SciRust repository root. The loader tests create
small synthetic IDX files. The second command type-checks the classifier.

```bash
cargo test --locked -p scirust-core --lib data::mnist::tests
cargo check --locked -p mnist_classifier
```

For an end-to-end training example without an external dataset, use the
[XOR quickstart](QUICKSTART.md).

## 2. Prepare the four IDX files

If you already have uncompressed MNIST files, set `MNIST_DIR` to their
directory and skip the download. The example expects these exact names.

| Split | Images | Labels |
|---|---|---|
| Training | `train-images-idx3-ubyte` | `train-labels-idx1-ubyte` |
| Test | `t10k-images-idx3-ubyte` | `t10k-labels-idx1-ubyte` |

Otherwise, the following Bash commands use the
[CVDF MNIST mirror](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz)
and create a fresh directory outside the checkout. They require `curl`,
`gzip`, `mktemp` and `sha256sum`. Keep the same shell for the next step.

```bash
MNIST_DIR="$(mktemp -d "$HOME/scirust-mnist.XXXXXXXX")" && (
  set -eu
  cd "$MNIST_DIR"
  base=https://storage.googleapis.com/cvdf-datasets/mnist
  for file in train-images-idx3-ubyte train-labels-idx1-ubyte \
              t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
  do
    curl -fSL "$base/$file.gz" -o "$file.gz"
    gzip -dc "$file.gz" > "$file"
  done
  sha256sum ./*-ubyte > SHA256SUMS
  printf 'MNIST_DIR=%s\n' "$MNIST_DIR"
)
```

Continue only after all four downloads and decompressions succeed. The local
`SHA256SUMS` records the files you used for later comparisons. It does not
authenticate the download. To check for subsequent changes, run
`(cd "$MNIST_DIR" && sha256sum -c SHA256SUMS)`.

## 3. Run a small experiment or the full split

For a shorter trial, use the first 6,000 training and 1,000 test examples.

```bash
MNIST_DIR="${MNIST_DIR:?Set MNIST_DIR to the IDX directory}" \
  MNIST_MAX_TRAIN=6000 MNIST_MAX_TEST=1000 \
  cargo run --locked --release -p mnist_classifier
```

For the full data, omit the limits. The assignment above makes the limits
local to that command. If you exported them separately, unset them first.

```bash
unset MNIST_MAX_TRAIN MNIST_MAX_TEST
MNIST_DIR="${MNIST_DIR:?Set MNIST_DIR to the IDX directory}" \
  cargo run --locked --release -p mnist_classifier
```

The classifier reads `MNIST_DIR` from the environment. A positional path
after `--` has no effect. The [IDX loader](../scirust-core/src/data/mnist.rs)
normalizes pixel bytes to `f32` values in [0, 1] and converts labels to
one-hot vectors. Both splits are loaded before `subsample` copies the
requested prefixes. Smaller limits reduce training and evaluation work,
but the loader still needs memory for the complete input files.

## 4. Interpret the result

Check the printed dataset path and the `Utilisé` counts. The program shows
the mean loss per epoch and a final `Accuracy` with the number of correct
predictions and total test examples.

| Test accuracy | Program verdict | Exit code |
|---|---|---:|
| At least 90% | `SUCCÈS` | 0 |
| At least 85% and below 90% | `PARTIEL` | 0 |
| Below 85% | `ÉCHEC` | 1 |

These are thresholds in the example. Exit code 0 alone does not establish
90% accuracy. A short trial can fall below the thresholds. For comparisons,
record the commit, toolchain, input hashes, both sample counts and measured
accuracy. A prefix can have a different class distribution than the full
split.

If loading fails, check that the four filenames match the table and contain
uncompressed IDX bytes. A gzip archive renamed to `-ubyte` will fail the IDX
magic-number check.
