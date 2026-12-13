# SciRust local acceptance protocol

Use [the Bash script](../scripts/test-protocol.sh) from the workspace root on Linux
to run a named selection of checks. Its verdict covers that selection and host.
For the merge checks, see [CI](../.github/workflows/ci.yml) and the other
[workflows](../.github/workflows/).

## Quick reference

```bash
bash scripts/test-protocol.sh --list
bash scripts/test-protocol.sh --only fmt,clippy --no-clean
bash scripts/test-protocol.sh --quick --strict --no-clean
bash scripts/test-protocol.sh --only determinism --strict --no-clean
bash scripts/test-protocol.sh --only examples --strict --no-clean
bash scripts/test-protocol.sh --skip gpu --no-clean
```

Use the toolchain in [rust-toolchain.toml](../rust-toolchain.toml). The script
uses GNU utilities including timeout and checks the workspace filesystem for
24 GiB free for large runs, 3 GiB for smaller selections, and less than 95% use.
These are preflight thresholds. Actual usage varies with the target and cache.
Use `--no-clean` to preserve build directories. By default the script removes
`target/doc` and `target/debug/incremental`. During the ARM check it may reclaim
`target/debug` if space is low and removes the cross-target tree afterwards.
Run in a dedicated checkout with no concurrent Cargo builds.

## The gates

| Selection | Coverage |
| --- | --- |
| `--quick` | `fmt`, `clippy`, `build`, `test`, `determinism` |
| Default | Quick checks plus `simd`, `doc`, `aarch64`, `deny` and optional `clippy-gpu`, `gpu`, `stable` |
| `--with-examples` | Adds optional `examples` to the default plan |
| `--only` | Comma-separated list. Every named check becomes required. Use `--strict` to fail on missing prerequisites. |
| `--skip` | Exclude names from the default or quick plan |

Use `--list` with the same selection to preview it without creating files.
Unknown names, empty selections, repeated lists and mixing `--only` with
`--skip` or `--quick` return code 2. Use `--with-examples` with the default
plan only. Use `--only examples` for a dedicated run.

## What "test ALL functionality" means here

`test` runs the locked workspace with default features. Ignored tests,
other feature combinations and hardware campaigns need separate runs.
`examples` runs four packages without datasets, with a five-minute timeout
per command including any compilation. `aarch64` can install the target via
rustup and type-checks it. Native ARM execution needs a separate runner.
The optional GPU check requires vulkaninfo and a working Vulkan adapter.
A software Vulkan result cannot establish physical GPU performance.

## The determinism gate, in detail

Two workspace test runs use the same name filters. Both must succeed and
produce the same nonempty sorted list of passing tests. This checks coverage.
Then two processes run the release [fingerprint example](../scirust-core/examples/determinism_fingerprint.rs).
The script checks the six stage names in order, hexadecimal widths and total,
then compares the two complete outputs. The example hashes f32 bits from
matrix products, attention, elementwise operations and convolution.
Matching fingerprints give evidence for these inputs and build on this host.
They do not guarantee equality for every kernel, target or thread count.

## Evidence bundle

Each execution writes a unique directory under `target/protocol-logs/`.
Read `summary.txt` for the commit, selection count, gate results and verdict,
and `toolchain.txt` for the tools and host. For reproducibility failures
compare `determinism-sig{1,2}.txt` for test names, `determinism-values{1,2}.txt`
and `determinism-values.diff` for numerical results, and the corresponding logs
for process failures. An early error can leave a partial bundle.

## Interpreting the verdict

| Verdict | Exit | Meaning |
| --- | --- | --- |
| PASS | 0 | All selected checks passed |
| PASS_WITH_GAPS | 0 | Missing prerequisite or optional failure. Review the individual checks. |
| FAIL | 1 | Required failure or incomplete report |
| No verdict | 2 or 3 | Invalid arguments or disk check failed |

For automated acceptance use `--only` and `--strict` together and require
a complete report. A setup failure can also return 1 before a report is written.

## Notes & limits (honest scope)

The [script regression suite](../scripts/test_acceptance_protocol.sh) checks
argument handling, verdicts and fingerprint drift using disposable fixtures.
The CI Cargo jobs exercise the real kernels independently.

## On-device Jetson bench: the cost of determinism (O1)

[The O1 benchmark](../scripts/bench-o1-jetson.sh) measures reduction overhead
on a native target and records platform state. Keep device runs separate
from local acceptance. Schedule shared machines through RemoteOps.

## Cross-platform proof: the portable f32 path (x86_64 ↔ Jetson)

[The portable f32 replay](../scripts/proof-portable-f32.sh) checks committed
goldens and sweep fingerprints. Compare bundles at the same commit, toolchain
and sweep mode. The default samples the bit space. The separate `--full`
mode enumerates the f32 bit patterns for its unary sweeps. Neither mode
certifies every composition of operations.
