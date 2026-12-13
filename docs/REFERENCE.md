# SciRust command and API reference

For a first CPU run, follow the [XOR quickstart](QUICKSTART.md). For
a specific operation, find its CLI example in section 2 or locate its
library in the [public API index](API_LEXICON.md). Use rustdoc to check
signatures and available methods for your build.

Run the Bash commands from the repository root. Replace inputs such as
`model.qsr1`, `runs/sciagent-v1` and run IDs with your own artifacts.
Choose fresh paths for output files.

## 1. Quality checks

The [repository toolchain](../rust-toolchain.toml) pins
`nightly-2026-07-02` for development. The [root manifest](../Cargo.toml)
declares Rust 1.89 as its minimum. CI checks 1.89.0 and also runs stable
and nightly builds. Install the additional toolchains with
`rustup toolchain install stable 1.89.0 --profile minimal` if needed.

These commands reproduce selected checks from the [main
workflow](../.github/workflows/ci.yml) and [documentation
workflow](../.github/workflows/rustdoc.yml). The main workflow sets
`RUSTFLAGS="-D warnings"` and `CARGO_INCREMENTAL=0`. Feature-specific,
platform and hardware jobs have additional prerequisites.

| Check | Command |
|---|---|
| Formatting | `cargo +nightly-2026-07-02 fmt --all -- --check` |
| Lints | `cargo +nightly-2026-07-02 clippy --workspace --all-targets --locked -- -D warnings` |
| Build | `cargo +nightly-2026-07-02 build --workspace --all-targets --locked` |
| Tests | `cargo +nightly-2026-07-02 test --workspace --locked` |
| Stable build and tests | `cargo +stable build --workspace --all-targets --locked && cargo +stable test --workspace --locked` |
| Minimum Rust version | `cargo +1.89.0 check --workspace --all-targets --locked` |
| Rustdoc | `RUSTDOCFLAGS="-D warnings" cargo +stable doc --workspace --no-deps --locked` |
| AArch64 type check | `cargo +nightly-2026-07-02 check --workspace --all-targets --features scirust-simd/nightly-simd,scirust-simd/transformer-inference --locked --target aarch64-unknown-linux-gnu` |
| Default dependency graph with cargo-deny | `cargo +stable deny --locked --workspace check` |

Install the cross target with
`rustup +nightly-2026-07-02 target add aarch64-unknown-linux-gnu` before
the AArch64 check. Cross-compilation alone gives no execution or timing
evidence. The dependency check needs `cargo-deny`, which you can install
with `cargo +stable install --locked cargo-deny`.

Select features explicitly. A workspace-wide `--all-features` build would
combine mutually exclusive BLAS providers. See section 6 for provider
requirements and the [test protocol](TEST_PROTOCOL.md) for recording results.

## 2. The `scirust` unified CLI

Run directly from a checkout.

```bash
cargo run --locked -p scirust-cli --bin scirust -- help
cargo run --locked -p scirust-cli --bin scirust -- quickstart
```

To use the shorter commands below, install the interactive binary and make
sure Cargo's binary directory is on your `PATH`.

```bash
cargo install --locked --path scirust-cli --bin scirust
scirust help
scirust version
```

The [CLI package](../scirust-cli/Cargo.toml) also builds `scirust-reward`,
a JSON Lines interface for automation described in section 4.6.

The [CLI contract](CLI_CONTRACT.md) defines exit codes. Code 0 means success,
1 indicates a domain failure or negative result and 2 covers usage, parsing
or I/O errors. Studio also uses 3 for validation, 5 for numerical failure,
6 for cancellation and 7 for internal or storage errors. Check the command's
specific outcome when interpreting a negative result.

To reproduce an experiment, record the source revision, Rust version, target,
features, backend, seed and input artifacts. A fixed seed controls the
corresponding generator. Bitwise reproducibility needs a test for the
specific execution path and environment.

### 2.1 Meta

| Command | Description | Example |
|---|---|---|
| `scirust help` | List all commands, grouped by theme. | `scirust help` |
| `scirust version` | Show the project version and short Git SHA when available (`unknown` otherwise). | `scirust version` |
| `scirust info` | Show capabilities, optional features and reproduction guidance. | `scirust info` |

### 2.2 Learning & optimization

| Command | Description | Example |
|---|---|---|
| `quickstart` | Train the XOR demo MLP (2→8→2). Exit 0 requires 4/4 correct training points. | `scirust quickstart` |
| `som train [--seed N] [--epochs E]` | Train the ownership model and report accuracy vs the majority baseline. | `scirust som train --epochs 3` |
| `evo [--seed N] [--gens G]` | Minimize the sphere function with a seeded genetic algorithm. | `scirust evo --gens 20` |
| `cmaes [--seed N] [--steps S]` | Minimize the sphere function with a seeded CMA-ES. | `scirust cmaes --steps 20` |

Implemented in `scirust-core`, `scirust-som-*`, `scirust-evo`.

### 2.3 Symbolic math

| Command | Description | Example |
|---|---|---|
| `diff <expr> [var]` | Symbolic derivative. | `scirust diff "x^2 + 3*x"` |
| `simplify <expr>` | Algebraic simplification. | `scirust simplify "x*1 + 0"` |
| `eval <expr> [x=.. ..]` | Evaluate at given variable values. | `scirust eval "x^2 + 1" x=3` |
| `solve <expr> [var]` | Symbolic real roots of `expr = 0` (linear/quadratic). | `scirust solve "x^2 - 4"` |
| `prove <a> <b>` | Attempt to prove equivalence. Exit 1 means the prover could not establish it. | `scirust prove "x + x" "2*x"` |
| `gradient <expr> x=.. [y=..]` | Numeric gradient at a point (1 or 2 variables). | `scirust gradient "x^2" x=3` |
| `to-rust <expr>` | Transpile an expression to Rust source. | `scirust to-rust "x + 1"` |
| `regress <xs> <ys> [degree]` | Least-squares fit (linear, or polynomial of given degree). | `scirust regress "0,1,2" "1,3,5"` |
| `symreg <xs> <ys> [--seed N]` | Discover a closed-form `y=f(x)` by genetic programming. | `scirust symreg "0,1,2,3" "0,2,4,6"` |
| `trig <expr>` | Apply trigonometric identities, then simplify. | `scirust trig "sin(x)^2 + cos(x)^2"` |
| `patterns "v1,v2,.."` | Detect trend patterns in a numeric series. | `scirust patterns "1,2,3,4"` |

Implemented in `scirust-symbolic`, `scirust-symreg`.

### 2.4 Logic

| Command | Description | Example |
|---|---|---|
| `sat "1,-2;2;-1,3"` | DPLL satisfiability (clauses separated by `;`, literals by `,` and `-v` = ¬v). Exit code 1 when UNSAT. | `scirust sat "1,-2;2"` and `scirust sat "1;-1"` → UNSAT (exit 1) |

Implemented in `scirust-neuro-symbolic`.

### 2.5 Numerical solvers

| Command | Description | Example |
|---|---|---|
| `integrate <expr> <a> <b> [var] [--method M]` | Definite integral (`romberg` \| `simpson` \| `gauss`). | `scirust integrate "x" 0 1` |
| `root <expr> <a> <b> [var] [--method M]` | A root in `[a,b]` (`brent` \| `bisection` \| `secant` \| `newton`). | `scirust root "x^2 - 2" 0 2` |
| `minimize <expr> <a> <b> [var]` | Compare both endpoints and at most one stationary point found by Brent's method. Other interior minima may be missed. | `scirust minimize "x^2 - 4*x + 7" 0 5` |
| `optimize <expr> --start a,b --vars x,y` | Multi-variable minimum via Nelder–Mead (derivative-free). | `scirust optimize "(x-1)^2 + (y-2)^2" --vars x,y --start 0,0` |
| `linsolve "r;r" "b"` | Solve `A·x = b` by LU (rows separated by `;`, coefficients by `,`). | `scirust linsolve "2,1;1,3" "3,5"` |
| `lstsq "r;r;r" "b"` | Least-squares `A·x ≈ b` via QR (rows ≥ cols). | `scirust lstsq "1,0;1,1;1,2" "1,2,3"` |
| `det "r;r"` | Determinant of a square matrix. | `scirust det "2,1;1,3"` |
| `cholesky "r;r"` | Cholesky factor `L` of an SPD matrix (`A = L·Lᵀ`). | `scirust cholesky "4,2;2,3"` |
| `qr "r;r"` | QR decomposition `A = Q·R` (prints Q and R). | `scirust qr "1,1;0,1;1,0"` |
| `cg "r;r" "b"` | Solve SPD `A·x = b` by conjugate gradient (iterative). | `scirust cg "4,1;1,3" "1,2"` |
| `inverse "r;r"` | Inverse of a square matrix (LU). | `scirust inverse "4,7;2,6"` |
| `solve-system "f1;f2" --vars x,y --start a,b` | Solve a nonlinear system `F(x)=0` (Broyden quasi-Newton). | `scirust solve-system "x^2 + y^2 - 4; x - y" --vars x,y --start 1,1` |
| `polyroots "c0,c1,.."` | Real roots of a polynomial (ascending coefficients). | `scirust polyroots "-2,0,1"` |
| `ode <f(t,y)> <y0> <t0> <t1> [h] [--method M]` | Integrate `dy/dt = f(t,y)` (`rk4` \| `dopri5` adaptive). | `scirust ode "y" 1 0 1` or `scirust ode "y" 1 0 1 --method dopri5` |
| `fem-heat <nodes> <length> <source>` | 1D steady heat `-u'' = source` via linear finite elements. | `scirust fem-heat 9 1 1` |
| `pinn [--seed N] [--steps S]` | Fit a neural network using the residual of `u'' = -u` in the loss and compare with `sin x`. | `scirust pinn --steps 50` |

Implemented in `scirust-solvers`, `scirust-symbolic` (expression parsing),
`scirust-core::nn::pinn`.

### 2.6 Tensor networks

| Command | Description | Example |
|---|---|---|
| `tt "r;r" [--factors d] [--max-rank r] [--tol t] [--max-err e]` | Tensor-train (TT-SVD) compression of a matrix. Reports ratio & error. | `scirust tt "1,2,3,4;2,4,6,8;3,6,9,12;4,8,12,16"` |
| `quantum [--seed N] [--qubits Q] [--chi C]` | MPS quantum-circuit simulator (bond-capped SVD) with an exact GHZ-state check + storage savings vs a dense 2ⁿ state vector. | `scirust quantum --qubits 12 --chi 16` |

Implemented in `scirust-tn`, `scirust-core::quantum`.

### 2.7 NLP

| Command | Description | Example |
|---|---|---|
| `bpe "<corpus>" [--vocab N] [--encode "<text>"] [--bytes]` | Train a deterministic BPE tokenizer (`--bytes` = lossless byte-level). | `scirust bpe "low lower lowest" --vocab 30` |
| `lm ["t0,t1,.."] [--seed N] [--steps S] [--lr R] [--opt OPT]` | Train a tiny causal decoder LM (N-D tape) to recall a token sequence. `OPT` ∈ `adam\|adamw\|lion\|schedule-free\|ademamix\|soap\|lookahead\|lamb\|adan\|adafactor\|shampoo\|prodigy\|galore`. | `scirust lm "1,2,3,1,2,3" --steps 10 --opt adamw` |
| `deltanet [--seed N] [--steps S]` | Train a single-head DeltaNet (delta-rule linear attention) layer to fit a sequence and report the change in MSE. | `scirust deltanet --steps 5` |
| `mamba [--seed N] [--steps S]` | Train a Mamba selective state-space layer (S6 scan) to fit a sequence. | `scirust mamba --steps 5` |
| `retnet [--seed N] [--steps S]` | Train a RetNet retention layer (recurrent ≡ parallel linear attention) to fit a sequence. | `scirust retnet --steps 5` |
| `gla [--seed N] [--steps S]` | Train a Gated Linear Attention layer (data-dependent forget gate) to fit a sequence. | `scirust gla --steps 5` |
| `hgrn [--seed N] [--steps S]` | Train an HGRN gated-linear-RNN token mixer (lower-bounded forget gate) to fit a sequence. | `scirust hgrn --steps 5` |
| `rwkv [--seed N] [--steps S]` | Train an RWKV time-mixing (WKV) layer (per-channel decay + bonus) to fit a sequence. | `scirust rwkv --steps 5` |

Implemented in `scirust-learning`, `scirust-core::nn::nd_layers`.

### 2.8 Code analysis

| Command | Description | Example |
|---|---|---|
| `analyze <file.rs> [--sarif]` | Ownership analysis of real Rust (use-after-move E0382, borrow conflicts E0502/E0503, escaped borrows, undeclared variables). `--sarif` emits SARIF 2.1.0 for CI code scanning. Returns `0` for no fault, `1` for detected faults and `2` for usage, I/O or syntax errors. | `scirust analyze scirust-som/examples/use_after_move.rs` or `scirust analyze src/lib.rs --sarif > som.sarif` |

Implemented in `scirust-som-cli` (parses with the real Rust grammar via `syn`).

### 2.9 SCIAGENT SLM

The [SciAgent commands](../scirust-cli/src/sciagent.rs) use a small language
model for Rust and agent tasks. Use `sciagent info` to inspect the default
configuration. All other subcommands require a trained checkpoint. The path
`runs/sciagent-v1` below is an example. Replace it with your checkpoint
directory.

| Command | Description | Example |
|---|---|---|
| `sciagent info [--model NAME] [--checkpoint PATH]` | Inspect a built-in configuration (`debug`, `350m` or `7b`) or read checkpoint metadata. | `scirust sciagent info` |
| `sciagent ask "<prompt>" --checkpoint PATH` | Answer a prompt with the trained model. | `scirust sciagent ask "pub fn add" --checkpoint runs/sciagent-v1` |
| `sciagent chat --checkpoint PATH` | Interactive chat session. | `scirust sciagent chat --checkpoint runs/sciagent-v1` |
| `sciagent explain <path> --checkpoint PATH [--lines N-M]` | Explain a Rust file or a 1-based inclusive range of lines. | `scirust sciagent explain src/main.rs --checkpoint runs/sciagent-v1 --lines 10-40` |
| `sciagent generate "<description>" --checkpoint PATH` | Generate Rust code from a natural-language description. | `scirust sciagent generate "a function that reverses a string" --checkpoint runs/sciagent-v1` |
| `sciagent attest --checkpoint PATH` | Print the CCOS attestation log of the inference (entries, chain head, validity, JSONL). | `scirust sciagent attest --checkpoint runs/sciagent-v1` |
| `sciagent quantize --checkpoint PATH [--group N] [--output PATH]` | Quantize weights in groups. Use a positive group size (default 32) and an optional output file. | `scirust sciagent quantize --checkpoint runs/sciagent-v1 --group 32 --output sciagent-int4.bin` |

The [INT4 size estimate](../scirust-sciagent/src/quantize.rs) counts two
codes per byte, rounding up within each tensor, plus four bytes per scale.
The binary export writes one byte per code plus scales and metadata. To
measure the actual file length in bytes, run
`wc -c < sciagent-int4.bin`.

### 2.10 Inference integrity

| Command | Description | Example |
|---|---|---|
| `verify emit <model.qsr1> <out.proof> [batch] [seeds...]` | Seal a canonical `SCIRUST-PROOF-1` certificate (artifact sha256, resource certificate, FNV+sha256 output fingerprints over seeded inputs). Use the same model bytes and seeds to compare fingerprints. | `scirust verify emit model.qsr1 model.proof 4 42 43` |
| `verify verify <bundle.proof> <model.qsr1>` | Recompute the evidence against the supplied model. Exit `0` means MATCH and `1` means MISMATCH. | `scirust verify verify model.proof model.qsr1` |
| `certify [--seed N] [--eps E]` | Certify a ReLU MLP's output bounds over an L∞ box — IBP (layer-by-layer) and CROWN (tighter linear relaxation) side by side. | `scirust certify --eps 0.02` |
| `conformal [--seed N] [--alpha A]` | Demonstrate split-conformal prediction intervals at nominal coverage 1−α. | `scirust conformal --alpha 0.1` |
| `calibrate [--seed N]` | Fit a temperature `T` and compare expected calibration errors. | `scirust calibrate --seed 1` |
| `guard [--seed N] [--alpha A]` | Demonstrate conformal Accept/Abstain/Reject verdicts. | `scirust guard --alpha 0.1` |
| `attest [--seed N]` | Verify a hash-chained inference log and run a forged-inference test. | `scirust attest --seed 42` |

See `scirust_runtime::proofcli`, `scirust_runtime::attest` and the
`scirust_core::nn` modules for the underlying algorithms.

### 2.11 Compression

| Command | Description | Example |
|---|---|---|
| `gptq [--seed N] [--samples S] [--damp D]` | GPTQ int8 weight quantization (second-order error feedback). Compare the error with round-to-nearest. | `scirust gptq --seed 1` |
| `awq [--seed N] [--samples S] [--grid G]` | AWQ activation-aware int8 quantization (search-based per-channel scaling). Report the selected `alpha` and compare errors. | `scirust awq --seed 1` |
| `bitnet [--seed N]` | BitNet b1.58 ternary `{-1,0,+1}` quantization with a multiplication-free matmul check. | `scirust bitnet --seed 1` |
| `kvcache [--seed N] [--budget B]` | Elastic INT4 KV-cache compression (base and residual tiles, per-group scales). Report the compression ratio and attention cosine similarity. `--budget` exercises bounded paging. | `scirust kvcache --budget 4096` |

Implemented in `scirust-core::quantization`, `scirust-core::nn::elastic_kv_cache`.

### 2.12 SciRust Studio

Supply `--store <dir>` or set `SCIRUST_STUDIO_STORE` to record runs and
inspect them later. The explicit option takes precedence. Use `runs list` to
find actual run IDs.

| Command | Description | Example |
|---|---|---|
| `catalog [--format text\|json]` | List the capabilities this build can run as a scenario. | `scirust catalog` or `scirust catalog --format json` |
| `run <scenario.scirust.toml> [--format text\|json] [--store <dir>]` | Validate and execute a SciRust Studio scenario file. Tutorial scenarios ship in `docs/studio/tutorials/`. | `scirust run docs/studio/tutorials/double_pendulum.scirust.toml --store .scirust/runs` |
| `runs list [--store <dir>] [--format text\|json]` | List recorded runs in the store. | `scirust runs list --store .scirust/runs` |
| `runs show <run-id> [--store <dir>]` | Show one recorded run. | `scirust runs show 01J… --store .scirust/runs` |
| `runs verify [<run-id>] [--store <dir>]` | Re-verify the hashes of recorded runs. | `scirust runs verify --store .scirust/runs` |
| `runs discard <run-id> [--store <dir>]` | Remove only an interrupted run's unfinalized directory. Finalized runs are protected. | `scirust runs discard 01J… --store .scirust/runs` |

The `scirust-studio-*` crates implement these commands. Scenario errors use
2 for usage, 3 for validation, 5 for numerical failure, 6 for cancellation and
7 for storage failures.

### 2.13 Trading simulations and proof checks

| Command | Description | Example |
|---|---|---|
| `trader info` | Describe the auditable trading pipeline. | `scirust trader info` |
| `trader run [--steps N] [--output PATH]` | Run a mock exchange simulation and write the decision proof to `PATH`. | `scirust trader run --steps 2 --output trader-proof.json` |
| `trader predict` | Process one market snapshot. | `scirust trader predict --exchange mock` |
| `trader audit <proof.json>` | Audit a proof file emitted by `trader run`. | `scirust trader audit trader-proof.json` |
| `trader verify <proof.json>` | Check the manifest, weight fingerprints, interval order and consistency flags. | `scirust trader verify trader-proof.json` |
| `trader backtest [--steps N]` | Run the risk-management simulation. | `scirust trader backtest --steps 50` |
| `trader strategies` | List built-in strategies. | `scirust trader strategies` |
| `trader scan` | Scan mock markets with selected constraints. | `scirust trader scan --seed 42` |
| `trader chart --output FILE.svg` | Write a simulated equity curve. | `scirust trader chart --output curve.svg` |
| `trader dashboard --output FILE.html` | Write a simulation dashboard. | `scirust trader dashboard --output dashboard.html` |

The [trader dispatcher](../scirust-trader/src/cli.rs) documents additional
flags in `scirust trader help`. The `verify` command checks stored records
without rerunning inference or reconstructing the market. These checks give
no evidence of future market performance.

### 2.14 Library capabilities

`scirust help` also lists the following **library crates** for
discoverability. Use the Rust APIs in sections 7 and 8 to access them.
Passing a library name to the CLI produces an `unknown command` error.

- **Pattern detection** includes `scirust-vision` (CNN, conv2D, pooling, HOG, LBP,
  Haar, NMS, template matching, Otsu, Canny), `scirust-audio` (Goertzel,
  spectrum, Mel filterbank, MFCC+deltas, chroma, onset, YIN pitch, spectral
  features), `scirust-graph` (BFS/DFS, shortest path, VF2 subgraph
  isomorphism, motifs, label propagation, modularity, centrality),
  `scirust-sequential` (HMM forward/backward/Viterbi/Baum–Welch, CRF,
  Needleman–Wunsch, DTW full+banded+path), `scirust-multivariate` (PCA
  Jacobi, ICA FastICA, K-Means++, silhouette, Mahalanobis, MDS, CCA),
  `scirust-unsupervised` (autoencoder, isolation forest, DBSCAN, LOF, GMM
  EM with BIC/AIC, one-class SVM), `scirust-seasonal` (STL, ACF/PACF,
  periodogram, X-11, Mann–Kendall, Sen's slope, seasonal CUSUM, binary
  segmentation), `scirust-nlp-advanced` (NER BIO, LDA Gibbs, relation
  extraction, TF-IDF, TextRank, RAKE, MinHash).
- **Algorithm creation** includes `scirust-automl` (preprocessing, model selection,
  Bayesian GP/grid/random HPO, ensembles), `scirust-synthesis` (SExpr
  grammar, Sketch, bottom-up/top-down enumeration, genetic programming,
  beam search), `scirust-algogen` (10 sorts, 8 searches, graph algorithms,
  DP, divide-and-conquer, complexity fitting), `scirust-codetrans` (AST,
  pattern matching, 20 optimization rules, DCE/CSE/LICM, Rust→Python/C
  transpilation), `scirust-rl-algo` (REINFORCE, actor-critic, Q-learning,
  MCTS, meta-learning, CEGAR, invariant inference), `scirust-scaffold`
  (DSL, code generation Rust/Python/C, 16 templates, doc generation).

## 3. `scirust-industrial` — industrial integration CLI

```bash
cargo install --locked --path scirust-industrial   # provides the `scirust-industrial` binary
```

### 3.1 Integration commands

| Command | Description | Example |
|---|---|---|
| `discover --simulated [--filter F] [--endpoint E]` | List sensors available on the OPC-UA server (default endpoint `opc.tcp://localhost:4840`). | `scirust-industrial discover --simulated --filter temp` |
| `test-opcua --simulated [--endpoint E] [--samples N]` | Test the OPC-UA connection and read values. | `scirust-industrial test-opcua --simulated --samples 5` |
| `test-mqtt --simulated [--host H] [--port P] [--topic T]` | Test the MQTT connection and publish a message. | `scirust-industrial test-mqtt --simulated --topic scirust/test/hello` |
| `gen-config --output F [--template T] [--stations N] [--line-id L]` | Generate a pipeline configuration file from a `minimal`, `automotive`, `bearing` or `pdm` template. | `scirust-industrial gen-config --output line.json --template automotive --stations 4` |
| `scaffold --name N [--output O] [--template T]` | Generate a complete monitoring project. | `scirust-industrial scaffold --name my-monitor --template bearing` |
| `run [--config F] [--cycles N] [--report R]` | Run a monitoring pipeline from a config file. | `scirust-industrial run --config line.json --cycles 10 --report report.json` |
| `doctor [--config F]` | Diagnose integration problems (8 checks). | `scirust-industrial doctor --config line.json` |

### 3.2 Domain demonstrations

| Command | Description | Example |
|---|---|---|
| `nav-tdoa [--speed M]` | Locate an emitter using time differences of arrival. | `scirust-industrial nav-tdoa` |
| `nav-fusion [--steps N] [--outage K]` | Track uncertainty during and after a simulated GNSS outage in a GNSS/INS filter. | `scirust-industrial nav-fusion --steps 200 --outage 40` |
| `track-imm [--steps N]` | Run a multiple-model filter during a simulated maneuver. | `scirust-industrial track-imm --steps 100` |
| `track-ud [--steps N]` | Square-root UD Kalman filter vs classical Kalman (agreement + PSD covariance). | `scirust-industrial track-ud --steps 100` |
| `water-leak [--pipe-length M] [--wave-speed M] [--sample-rate Hz] [--leak-at M]` | Acoustic leak localization by cross-correlation. | `scirust-industrial water-leak --leak-at 250` |
| `water-surge [--rho R] [--wave-speed A] [--delta-v V] [--bulk K] [--e-pipe E] [--diameter D] [--wall W]` | Compute Joukowsky overpressure and Korteweg wave speed. | `scirust-industrial water-surge --delta-v 2.0` |
| `ot-firmware [--size N] [--block N] [--tamper-block I]` | Compare the attestation of an intact and a modified firmware image. | `scirust-industrial ot-firmware --tamper-block 3` |
| `ot-plc` | PLC integrity + critical-write detection (Stuxnet pattern). | `scirust-industrial ot-plc` |
| `golden-batch [--lag K]` | Compare a batch with a reference using dynamic time warping and a chained audit log. | `scirust-industrial golden-batch --lag 10` |

Implemented in `scirust-opcua`, `scirust-mqtt`, `scirust-integration`,
`scirust-nav`, `scirust-estimation`, `scirust-water`, `scirust-ids`,
`scirust-func-safety`. See [`docs/AUTOMOTIVE_ROADMAP.md`](AUTOMOTIVE_ROADMAP.md)
for the full guide.

## 4. Auxiliary binaries

### 4.1 `som-analyze` / `cargo som` — ownership linter for CI

```bash
cargo install --locked --path scirust-som/crates/cli   # installs som-analyze + cargo-som
cargo som --sarif src/lib.rs > som.sarif       # SARIF 2.1.0 (code scanning)
som-analyze src/lib.rs                    # same engine as `scirust analyze`
```

Parses the file with the real Rust grammar (`syn`), runs the deterministic
ownership oracle, prints the per-token table (ownership/borrow/fault) and
diagnostics. See the [example inputs](../scirust-som/examples/) for two
ownership errors.

### 4.2 `scirust_verify` — verifiable inference certificates

```bash
cargo run --locked -p scirust-runtime --bin scirust_verify -- emit model.qsr1 model.proof 4 42 43
cargo run --locked -p scirust-runtime --bin scirust_verify -- verify model.proof model.qsr1
```

This binary exposes the same engine as `scirust verify` in section 2.10.

### 4.3 `openclaw-u` — autonomous agent demo (outside the framework)

```bash
cargo run --locked -p scirust --features openclaw --bin openclaw-u
```

This experimental binary has its own [entry point](../src/main.rs) and
requires the `openclaw` feature.

### 4.4 Runtime audit binaries (`scirust-runtime/src/bin/`)

For example, run the edge inference oracle from the repository root.

```bash
cargo run --locked -p scirust-runtime --bin edge_oracle
```

Other targets include `bench_latency` (p99/p50 latency), `bn_check`, `cnn_audit`,
`eval_artifact`, `generic_check`, `layers_check`, `neon_bench`
(aarch64), `proof_bundle` (reproducible 64-bit fingerprint), `train_artifact`
(SRT1), and int8 quantization tools such as `quant_audit`,
`quant_artifact_audit`, `quant_conv_audit`, `quant_conv_int8_audit`,
`quant_depthwise_audit`, `quant_fullint_audit`, `quant_lib_audit`,
`quant_pointwise_audit`, `quant_static_audit`.

### 4.5 Workspace examples

Run one command at a time. Cargo selects the package with `-p`. The OBD2
package contains multiple binaries, so select its target with `--bin`.

```bash
cargo run --locked -p quickstart_v2
cargo run --locked -p transformer_demo
cargo run --locked -p transformer_compress
cargo run --locked -p sentiment_demo
cargo run --locked -p industrial-monitor
cargo run --locked -p ids_demo
cargo run --locked -p obd2_diagnostic --bin obd2_diagnostic
cargo run --locked -p scirust --features tensor-canonical-cpu --example canonical_tensor_cpu
```

The following two examples need external files. Adjust the paths to the
[uncompressed MNIST files](MNIST.md) and the [CIFAR-10 binary
batches](../examples/cifar10_classifier/src/main.rs) on your machine.

```bash
MNIST_DIR="$PWD/mnist" cargo run --locked --release -p mnist_classifier
CIFAR10_DIR="$PWD/cifar-10-batches-bin" cargo run --locked --release -p cifar10_classifier
```

The root workspace excludes `examples/benchmarks`, `examples/simd_views_demo`
and `scirust-burn-bridge`. See the [workspace manifest](../Cargo.toml) for
the full list.

### 4.6 Symbolic verification for automation

[`scirust-reward`](../scirust-cli/src/reward_main.rs) reads one JSON object
per line from standard input. It returns one JSON result per scored record
in input order.

```bash
printf '%s\n' '{"schema_version":1,"kind":"symbolic_equivalence","id":"case-1","candidate":"x + x","reference":"2*x"}' \
  | cargo run --quiet --locked -p scirust-cli --bin scirust-reward
```

This example uses the unit test for `proven_equal` and should score 1.
`not_proven` and `candidate_parse_error` both score 0. Failure to establish
equivalence leaves the question open. A malformed reference, invalid request
or unsupported schema instead ends the process with code 2. Check the exit
code before accepting a batch because earlier lines may already have been
written. The reader accepts up to 4,096 nonblank records and 1 MiB per line
including its newline.

### 4.7 Statistical analysis for experiments

The [statistics example](../scirust-stats/examples/research_stats.rs) reads
one JSON request per process. For example, adjust three p-values using Holm's
method.

```bash
printf '%s\n' '{"schema":1,"operation":"holm","p_values":[0.01,0.04,0.03]}' \
  | cargo run --quiet --locked -p scirust-stats --example research_stats
```

On success, `result.adjusted` lists the adjusted values in input order.
A rejected request returns `status: "rejected"` and exit code 21. See
[Research statistics](RESEARCH_STATISTICS.md) for paired contrasts, sensitivity
analysis, size limits and independent reference checks.

## 5. Measurement probes

```bash
# SOM metrics (train 200 programs seed 42, eval 50 held-out programs seed 9042)
cargo test --locked -p scirust-som-inference --release --lib metrics_probe -- --ignored --nocapture
```

This [synthetic probe](../scirust-som/crates/inference/src/lib.rs) is
ignored in a default test run. Record the seeds and source revision when
reporting its measurements.

## 6. Selected Cargo features

| Crate | Feature | Effect |
|---|---|---|
| scirust-core | `rayon` *(default)* | CPU data parallelism |
| scirust-core / scirust-simd | `portable-simd` | kernels and generic `std::simd` API (nightly, enabled transitively by the `scirust-core` feature) |
| scirust-simd | `nightly-simd` | AMX on x86_64 and SVE/SME, dotprod and i8mm on AArch64 (pinned nightly, architecture-selected paths) |
| scirust-core | `blas-openblas` / `blas-mkl` | mutually exclusive OpenBLAS and MKL providers |
| scirust-core | `blas-openblas-system` | select `openblas-src/system` using an installed OpenBLAS provider |
| scirust-gpu | `wgpu` / `cuda` | opt-in WGPU and CUDA backends with separate runtime requirements |
| scirust (root) | `tensor-canonical` | canonical tensor API with a caller-provided backend |
| scirust (root) | `tensor-canonical-cpu` / `tensor-canonical-wgpu` / `tensor-canonical-cuda` | enable the corresponding adapter |
| scirust (root) | `openclaw` | enable the `openclaw-u` demo binary |

The [OpenBLAS system job](../.github/workflows/ci.yml) installs
`libopenblas-dev` on Ubuntu 24.04 and compares AXPY and GEMM with the
scalar backend. For optional GPU adapters, distinguish compilation from
execution. A WGPU test on a software Vulkan adapter such as Mesa lavapipe
provides no physical GPU timing evidence.

For the optional **Linux x86_64 only** `blas-mkl` feature, provide an absolute
trusted directory containing `libmkl_rt.so` before compiling. Run the following command
once the operator has installed and validated MKL.

```bash
SCIRUST_MKL_LIB_DIR=/path/to/trusted/mkl/lib \
  cargo build --locked -p scirust-core --no-default-features --features blas-mkl
```

Without that directory, the MKL build deliberately fails. Normal Rust and
OpenBLAS paths do not use it. CI checks that the optional MKL dependency graph
contains neither `ocipkg` nor `intel-mkl-src`. See
[RUSTSEC-2026-0450](https://rustsec.org/advisories/RUSTSEC-2026-0450.html).

## 7. Crate map (entry points)

| Crate | Role | Main entry |
|---|---|---|
| `scirust` (root) | facade `scirust::{core,simd,symbolic,learning,solvers}` | `src/lib.rs` |
| `scirust-core` | 2D tensor, autodiff tape, NN layers, int8 quantization, data, AMP/DP/pruning/distributed | `autodiff::reverse::{Tape,Tensor,Var}`, `nn::*` |
| `scirust-simd` | SIMD kernels and runtime dispatch | `dispatch::runtime_backend()` |
| `scirust-tensor-core` | dense tensor data and shape | `TensorND` |
| `scirust-tensor-runtime` | reference graph execution | `ReferenceGraphSession`, `ReferencePlanRuntime` |
| `scirust-stats` | descriptive statistics, paired resampling and sensitivity analysis | `describe`, `resampling`, `sensitivity` |
| `scirust-runtime` | deterministic SRT1 inference + manifest | `lib.rs` + audit bins |
| `scirust-solvers` | linalg, solvers | `linalg::*` |
| `scirust-learning` | optim/control/NLP pipeline | `nlp::sentiment` |
| `scirust-symbolic` | symbolic differentiation | `lib.rs` |
| `scirust-neuro-symbolic` | datalog, CSP, SAT/SMT, KG, probabilistic | `Reasoner` |
| `scirust-evo` | seeded GA / CMA-ES / OpenES / NSGA-II | `GeneticAlgorithm`, `Nsga2` |
| `scirust-tn` | Tensor-Train (re-exports `core::tn`) | `TTLinear` |
| `scirust-signal` | FFT, features, radar, **denoising** (7 families + auto/tournament/cascade + streaming) | `denoise::{denoise_auto, denoise_best, denoise_cascade}` |
| `scirust-vision` | EO/IR optronics + **2-D denoising** (median, separable wavelets, NLM) | `denoise::{median2d, wavelet_denoise2d_auto, nlm2d}` |

For the workspace package and target inventory, run
`cargo metadata --locked --format-version 1 --no-deps`.

## 8. Function documentation

```bash
cargo +stable doc --workspace --no-deps --locked --open
```

Rustdoc shows the public API for the selected features and target. Use the
[function lexicon](API_LEXICON.md) to search by domain, then consult the
matching crate's documentation and tests. For example, to include the root
CPU tensor adapter, run
`cargo +stable doc --locked --no-deps -p scirust --features tensor-canonical-cpu --open`.

## 9. Repository documents

| Document | Content |
|---|---|
| `README.md` | positioning, quick start, feature status |
| `CHANGELOG.md` | release history (Keep a Changelog) |
| `docs/archive/LIVESTATE.md` | archived inter-session logbook (measured state) |
| [XOR](QUICKSTART.md), [MNIST](MNIST.md), [Architecture](ARCHITECTURE.md), [GPU](GPU.md) | guides |
| [Research statistics](RESEARCH_STATISTICS.md) | paired comparisons and sensitivity analysis |
| [CLI contract](CLI_CONTRACT.md) | command groups and exit codes |
| [Test protocol](TEST_PROTOCOL.md) | verification commands and evidence boundaries |
| `paper/SciRust-technical-report.md` | technical report |
| `docs/AUTOMOTIVE_ROADMAP.md` | Automotive / Industry 4.0 extension — axes, priorities, metrics |
| `docs/INDUSTRIAL_ROADMAP.md` | Industrial-adoption roadmap (P0/P1/P2) |
| `docs/studio/` | SciRust Studio documentation and tutorial scenarios |
| `docs/sos/` | SOS (Scientific Operating System) documentation |
| `docs/audits/` | Point-in-time audit archive |
| `docs/evidence/` | Retained raw evidence for published figures |
