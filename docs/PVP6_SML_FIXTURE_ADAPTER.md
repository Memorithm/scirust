# SML PVP6 fixture adapter

The [checker](../scirust-simd/examples/pvp6_fixture_check.rs) reads the
SML-owned `sml-pvp6-anf-fixture/v1` corpus. Use the complete check below
for the frozen interchange. SciRust owns the bitplane conversion and CPU
transform. SML retains the independent monomial oracle and model semantics.

## Reproduce

From a checkout of SML-GENIUS with access to the
[generator at the tested revision](https://github.com/Memorithm/SML-GENIUS/blob/aaf8522866c86faf2b7692f0b8dcc3205aa9a0bb/crates/sml-core/examples/pascal_boolean_pb8_gate_bank.rs),
use a new output file. The
[fixture contract](https://github.com/Memorithm/SML-GENIUS/blob/aaf8522866c86faf2b7692f0b8dcc3205aa9a0bb/docs/SML-PVP6-ANF-FIXTURE-CONTRACT.md)
specifies exact records and byte order.

```bash
cargo run --locked --release -p sml-core --example pascal_boolean_pb8_gate_bank -- \
  pvp6-fixture > pvp6_fixture.csv
```

From the SciRust root on Linux, supply the path to those bytes.

```bash
bash scripts/check-pvp6-values.sh /path/to/pvp6_fixture.csv
```

[The wrapper](../scripts/check-pvp6-values.sh) checks SHA-256 on a private
copy before running the numerical checker on that copy. The expected digest
is `feb1a144e23d9a29439b7cad6704f56637a7f7ead1a9b9abb39ad9c0ac5325fd`.
An identity mismatch or numerical failure returns a nonzero exit code.
The raw CSV stays outside the repository.

## What the two Rust modes verify

- `--fixture PATH` retains the `structural-ok` receipt. It checks the header,
  exact ordered keys, canonical schedules, hexadecimal syntax, padding,
  line endings and trailer. A valid-looking word may still be incorrect.
- Adding `--verify-values` requests `values-ok`. For each of four densities,
  this checks the coefficient count of every gate, evaluates coefficients
  by direct submask enumeration and compares each address with the
  [packed transform](../scirust-simd/src/pvp.rs). It unpacks that result
  and checks all 2,048 truth words. The 6,144 queries must select the
  expected addresses and all 24,576 output words must match, including
  the final word. Both Rust modes leave corpus identity to the wrapper.

## Validation on 13 December 2026

Two local generations using the pinned example and its three required SML
modules, compiled in isolation with Rust 1.89.0 on Windows x86-64, each
produced 1,404,649 bytes with the frozen digest. Both Rust modes accepted
the unmodified corpus. Four separate single-field changes were then checked.

| Modified field | Structural | Numerical |
| --- | --- | --- |
| First coefficient word | Accepted | Rejected |
| Last truth word | Accepted | Rejected |
| First query address | Rejected | Rejected |
| Last output word, final hex digit | Accepted | Rejected |

For self-contained tests of the schedules, a four-monomial truth table
and corruption detection, run the following command.

```bash
cargo test --locked -p scirust-simd --example pvp6_fixture_check
```

These checks cover the frozen synthetic fixture at K = 2,048 and G = 16.
They do not measure performance, replay SML's five-arm timing protocol,
evaluate a trained model or establish a preferred architecture. See
[the larger synthetic conversion test](PVP_TRANSPOSE.md) for a separate
experiment with 25,000 gates.
