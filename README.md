<p align="center">
  <img src="https://github.com/user-attachments/assets/c36c292c-5893-44c2-94d9-3895ec0749e8" alt="SciRust" width="760">
</p>

# SciRust

[![CI](https://github.com/Memorithm/scirust/actions/workflows/ci.yml/badge.svg)](https://github.com/Memorithm/scirust/actions/workflows/ci.yml)
[![ARM64](https://github.com/Memorithm/scirust/actions/workflows/native-arm64.yml/badge.svg)](https://github.com/Memorithm/scirust/actions/workflows/native-arm64.yml)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B-000000?logo=rust)](rust-toolchain.toml)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue)](LICENSE.md)

SciRust is an experimental Rust workspace for deterministic machine
learning, scientific computing, simulation, and industrial algorithms. Its
design priority is inspectability: reference implementations, explicit seeds,
oracle-based tests, and opt-in hardware backends live in the same repository.

SciRust is a research and engineering project. It is **not** a drop-in
replacement for PyTorch, a certified safety component, or a validated medical,
financial, or industrial control product.

## Project status

The repository is under active development and contains more than one hundred
workspace crates. APIs and crate boundaries may change before a stable release.
The root package is currently version `0.14.0` and declares Rust `1.89` as its
minimum supported version.

| Area | Current scope | Maturity |
|---|---|---|
| Tensor and autodiff core | Dense tensors, reverse-mode autodiff, neural-network layers, optimizers | Research implementation |
| Deterministic execution | Seeded examples, fixed-order reductions, inference artifacts and audit utilities | Tested for documented paths; not a universal cross-platform guarantee |
| CPU acceleration | Scalar and architecture-specific SIMD paths | Available |
| WGPU | Opt-in canonical tensor adapter and GPU kernels | Experimental |
| CUDA | Opt-in canonical tensor adapter; requires NVIDIA driver, NVRTC, and a CUDA device at runtime | Experimental; hardware-dependent |
| Scientific computing | Solvers, symbolic methods, statistics, simulation, signal processing, and domain crates | Scope varies by crate |
| Industrial and regulated domains | Reference algorithms and deterministic demonstrations | Educational/research use; no certification |
| SciAgent and RSI | Local model and algorithm-refinement experiments | Experimental |

The status above deliberately describes repository scope rather than claiming
production readiness. Crate-specific limitations belong in each crate's API
documentation or README.

## Design principles

- **Rust-first implementation.** Default compute paths do not wrap libtorch or
  ONNX Runtime. Optional operating-system, BLAS, WGPU, and CUDA integrations are
  documented where enabled.
- **Verification over headline metrics.** Numerical code is tested against
  analytic results, reference implementations, invariants, or CPU oracles where
  those checks exist.
- **Determinism is scoped.** Bitwise claims apply only to the exact code path,
  target, features, toolchain, and test described by the corresponding evidence.
- **Hardware backends are opt-in.** The default build does not activate WGPU or
  CUDA.
- **Unsafe code is localized.** Individual crates state their own unsafe-code
  policy; the repository does not make a blanket zero-unsafe claim.

## Quick start

Install Git and [rustup](https://rustup.rs/). Run the following commands
from a shell with a native linker. The first build needs access to the
Rust distribution, crates.io and the Git dependencies in [Cargo.lock](Cargo.lock).

```bash
git clone https://github.com/Memorithm/scirust.git
cd scirust
rustup show active-toolchain
cargo run --locked -p quickstart_v2
```

Look for four correct predictions on the four XOR training points. The
[walkthrough](docs/QUICKSTART.md) follows one update through the model,
autodiff tape and Adam optimizer. All input data for this example is in
the checkout.

### Use the CLI

```bash
cargo run --locked -p scirust-cli -- help
cargo run --locked -p scirust-cli --bin scirust -- quickstart
```

The `scirust-cli` package defaults to `scirust`. The separate
`scirust-reward` binary reads JSON Lines for automation. See the
[command reference](docs/REFERENCE.md) for both interfaces, input files
and example invocations.

To install just the interactive binary and inspect the build, run

```bash
cargo install --locked --path scirust-cli --bin scirust
scirust version
scirust info
```

### Use a library

Cargo resolves path dependencies relative to the manifest containing them.
For example, a workspace package at `examples/my_experiment/Cargo.toml`
would use the same path convention as the [XOR example](examples/quickstart_v2/Cargo.toml).

```toml
[dependencies]
scirust-core = { path = "../../scirust-core" }
scirust-solvers = { path = "../../scirust-solvers" }
```

## Choose a CPU experiment

Run the commands from the workspace root with the [pinned toolchain](rust-toolchain.toml).

| Task | Command | What to check |
|---|---|---|
| Inspect tensor views | `cargo test --locked -p scirust-tensor-core` | Empty shapes, strides, offsets and materialization bounds |
| Explore graph connectivity | `cargo test --locked -p scirust-graph --lib` | Directed components, incoming edges and deep traversals |
| Convert packed Boolean coefficients | `cargo test --locked -p scirust-simd --lib pvp::` | [Bit ordering, padding and paired measurements](docs/PVP_TRANSPOSE.md) |
| Compare experiments | `cargo test --locked -p scirust-stats` | [Paired bootstrap intervals, Morris and Sobol](docs/RESEARCH_STATISTICS.md) |
| Run a tensor program | `cargo run --locked -p scirust --example canonical_tensor_cpu --features tensor-canonical-cpu` | CPU execution through the canonical facade |
| Prepare a digit classifier | `cargo check --locked -p mnist_classifier` | [MNIST files and training procedure](docs/MNIST.md) |

## Repository map

| Path | Purpose |
|---|---|
| [`scirust-core/`](scirust-core/) | Core tensor, autodiff, neural-network, and quantization code |
| [`scirust-cli/`](scirust-cli/) | Unified `scirust` command-line interface |
| [`scirust-tensor-core/`](scirust-tensor-core/) | Canonical tensor representation |
| [`scirust-tensor-runtime/`](scirust-tensor-runtime/) | Canonical execution runtime |
| [`scirust-gpu/`](scirust-gpu/) | CPU reference, WGPU, and CUDA adapters behind features |
| [`scirust-learning/`](scirust-learning/) | Learning algorithms, NLP utilities, and reinforcement learning |
| [`scirust-solvers/`](scirust-solvers/) | Numerical solvers and linear algebra |
| [`scirust-symbolic/`](scirust-symbolic/) | Symbolic expressions and differentiation |
| [`scirust-sim/`](scirust-sim/) | Deterministic simulation environments |
| [`scirust-signal/`](scirust-signal/) | Signal processing and radar-oriented reference algorithms |
| [`scirust-industrial/`](scirust-industrial/) | Industrial demonstration CLI |
| [`scirust-mcp/`](scirust-mcp/) | Model Context Protocol server |
| [`scirust-sciagent/`](scirust-sciagent/) | Experimental local language-model tooling |
| [`examples/`](examples/) | Runnable examples |
| [`docs/`](docs/) | Guides, design notes, evidence, and archived research notes |
| [`paper/`](paper/) | Technical reports and paper material; measurements are historical unless dated otherwise |
| [`external/`](external/) | Vendored external project snapshots; not part of the SciRust public API |

This map highlights entry points rather than listing every crate. Use
`cargo metadata --locked --no-deps --format-version 1` for the authoritative workspace inventory.

## Features and hardware backends

The root crate has no default features. The canonical tensor facade is exposed
through explicit features:

| Feature | Effect |
|---|---|
| `tensor-canonical` | Canonical tensor facade with a caller-supplied backend |
| `tensor-canonical-cpu` | Facade plus the deterministic CPU reference adapter |
| `tensor-canonical-wgpu` | Facade plus the WGPU adapter |
| `tensor-canonical-cuda` | Facade plus the CUDA adapter |

Examples:

```bash
cargo test --locked -p scirust-gpu --features wgpu
cargo test --locked -p scirust-gpu --features cuda
```

Some device tests can skip when no adapter is available. See the
[software Vulkan check](docs/GPU.md) for a required adapter and the
[FLAT consumer checks](docs/FLAT_PIN.md) for the distinction between
host planning, runtime compatibility and physical qualification.

## Verification

The main workflow is defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
Run the standard local checks with:

```bash
cargo +nightly-2026-07-02 fmt --all -- --check
cargo +nightly-2026-07-02 clippy --workspace --all-targets --locked -- -D warnings
cargo +nightly-2026-07-02 build --workspace --all-targets --locked
cargo +nightly-2026-07-02 test --workspace --locked
```

Additional workflows cover native ARM64, release, SOS, and Studio-specific
paths. Some hardware tests require self-hosted runners and therefore provide a
narrower guarantee than portable hosted CI. See
[`docs/TEST_PROTOCOL.md`](docs/TEST_PROTOCOL.md) for the repository's acceptance
protocol and [`docs/evidence/`](docs/evidence/) for retained evidence.

Test totals and benchmark numbers are intentionally omitted here because they
become stale as the workspace changes. Reproduce a result from its dated report
and exact command instead.

## Documentation

- [Quickstart](docs/QUICKSTART.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Command and API reference](docs/REFERENCE.md)
- [Public function lexicon](docs/API_LEXICON.md)
- [GPU status and usage](docs/GPU.md)
- [Test protocol](docs/TEST_PROTOCOL.md)
- [Release process](docs/RELEASING.md)
- [Security policy](SECURITY.md)
- [Licensing guide](LICENSING.md)
- [Changelog](CHANGELOG.md)
- [Research notes](docs/research-notes/)
- [Audit archive](docs/audits/)
- [Documentation overview](docs/translations/Documentation_EN.md)

Historical reports record the state and measurements of a particular revision.
They should not be read as guarantees for the current `master` branch.

## BANC v888 sparse recurrent research

The [BANC v888 research guide](docs/V888_CONNECTOME_BOOTSTRAP.md) defines
the V888-only source scope, structural controls and portable CPU/WGPU
experiments. The [executable graph contract](docs/V888_EXECUTABLE_GRAPH_QUALIFICATION.md)
distinguishes directed edges, contacts and events. Raw connectome files
stay outside the checkout. Synthetic graph tests require no external data.

## Contributing and security

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a change. Report
security issues through the private process in [`SECURITY.md`](SECURITY.md), not
through a public issue.

## License

SciRust is source-available under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md). Commercial use is not
granted by that license. See [`LICENSING.md`](LICENSING.md) for the separate
commercial licensing path.

Copyright © 2026 Tarek Zekriti.
