# FLAT dependencies in SciRust

Use the [consumer matrix](integration/FLAT_CONSUMER_MATRIX.md) and its
[reviewed revisions](integration/flat-consumer-matrix-v1.json) when preparing
an update. There are two independent consumers of `flat-attention`.

- [scirust-gpu](../scirust-gpu/Cargo.toml) enables the WGPU runtime through
  `flat-attention`. The bridge shares WGPU 0.20 types with SciRust.
- [The root package](../Cargo.toml) enables contextual planning through
  `flat-autotune`. Its `flat-attention-planner` and `flat-elastic-kernel`
  dependencies use the planner revision. The direct Elastic dependency is
  `elastic-core`. WGPU 0.20 also appears through the existing runtime path.
  Keep WGPU disabled on the newer planner.

## Check the checkout

From the repository root, use Python 3.11+ to verify the two manifests,
the package names and exact Git sources in [Cargo.lock](../Cargo.lock).
The offline tests also check that the verifier rejects missing, duplicated
and misresolved identities.

```bash
python3 scripts/verify_flat_consumer_matrix.py
python3 -m unittest discover -s scripts/tests -p 'test_flat_*.py' -v
```

With Rust 1.89.0 and Cargo dependencies available, verify both active graphs
as in the [matrix job](../.github/workflows/flat-consumer-matrix.yml).

```bash
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  cargo +1.89.0 tree -p scirust-gpu --features flat-attention --edges normal --locked > "$tmp/runtime"
  cargo +1.89.0 tree -p scirust --features flat-autotune --edges normal --locked > "$tmp/planner"
  python3 scripts/verify_flat_consumer_matrix.py --runtime-tree "$tmp/runtime" --contextual-tree "$tmp/planner"
)
```

## Release candidate

Supply the independently selected 40-character FLAT runtime commit in
`FLAT_RUNTIME_SHA`. Deriving it from the checkout would only test internal
consistency.

```bash
python3 scripts/check-flat-m33-pin.py "${FLAT_RUNTIME_SHA:?set the intended runtime commit}"
```

[Issue #1732](https://github.com/Memorithm/scirust/issues/1732) also requires
[live cache, replay and EOS checks](FLAT_M33_SCIAGENT_DECODE_KV.md), adapter
identity and a paired comparison against the previous path. Static checks
cannot establish device residency, numerical parity or physical throughput.
