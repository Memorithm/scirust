# Packed bitplane conversion for 25,000 independent gates

The two conversions in [pvp.rs](../scirust-simd/src/pvp.rs) exchange the
gate and address axes. Each 64 × 64 tile exchanges six pairs of coordinate
bits using a 512-byte local array. Empty tiles skip the exchanges. For
matrices with either dimension below 16 the implementation visits set bits
directly. The input is checked before conversion. The output preserves
least-significant-bit ordering and zero tail padding. The in-place Pascal
transform itself is unchanged.

## Measurements on 13 December 2026

[Raw samples](evidence/pvp-transpose-2026-12-13.csv) from one Windows x86-64
session on an Intel Core i7-1185G7, Rust 1.89.0 (`29483883e`), `-O`, default
target features. The [harness](../tools/pvp_transpose_compare.rs) checks
both packed outputs and both round trips before timing. Each sample covers
packing and unpacking together, including allocation and drop. The two
versions run in one process with alternating order, two warm-up pairs
and twelve measured pairs for each shape and input pattern. Each median
is the mean of sorted observations six and seven, converted from ns to ms.

| Addresses per gate | Dense input, before (ms) | Dense input, after (ms) | Sparse, before (ms) | Sparse, after (ms) | All zero, before (ms) | All zero, after (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 55.364 | 0.607 | 12.189 | 0.625 | 9.968 | 0.177 |
| 1,024 | 1,112.292 | 28.327 | 186.534 | 11.618 | 154.451 | 6.000 |
| 4,096 | 4,524.804 | 131.462 | 660.808 | 38.220 | 624.001 | 26.405 |

Dense inputs use a fixed xorshift sequence. Sparse inputs have one set bit
in the first word of each gate. The host was shared and CPU frequency was
uncontrolled. Read these as local observations. This measures neither the
butterfly in [PVP3](PVP3_NATIVE_BENCHMARK_PROTOCOL.md) nor model training,
inference speed or hardware bandwidth.

For 25,000 gates × 4,096 addresses the input occupies 25,000 × 64 × 8 =
12,800,000 bytes. Each output row needs 391 words, with 24 unused bits per
row. The output occupies 4,096 × 391 × 8 = 12,812,288 bytes. These sizes
exclude allocator costs, the other live buffers, and model metadata. They
are distinct from process RAM and device memory measurements.

## Reproduce

From the repository root with Git, Bash and the Rust 1.89.0 toolchain,
compile the two source files independently. The [baseline](https://github.com/Memorithm/scirust/commit/aa079d40f6a7fd14cdff3f7054a9e445233d2dc8)
must be available locally. Check the SHA-256 values below when comparing
against these specific results.

```bash
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  src=scirust-simd/src/pvp.rs
  git show aa079d40f6a7fd14cdff3f7054a9e445233d2dc8:"$src" > "$tmp/before.rs"
  sha256sum "$tmp/before.rs" "$src" tools/pvp_transpose_compare.rs
  rustc +1.89.0 --edition=2021 -O --crate-name before --crate-type rlib "$tmp/before.rs" -o "$tmp/libbefore.rlib"
  rustc +1.89.0 --edition=2021 -O --crate-name after --crate-type rlib "$src" -o "$tmp/libafter.rlib"
  rustc +1.89.0 --edition=2021 -O --extern before="$tmp/libbefore.rlib" --extern after="$tmp/libafter.rlib" tools/pvp_transpose_compare.rs -o "$tmp/compare"
  "$tmp/compare"
)
```

| File | SHA-256 with LF endings |
| --- | --- |
| Before | `5c9742e2bce4e145925c56b98a2c9c41968153d6c48393e42d9b4c1edba2f60b` |
| After | `863386a83fc8adec65fc18dc768bed847ac7847bdcb76897cb0c4bf9f5e1f336` |
| Harness | `a8a57ecc3f37256adc55293755c92e863ad439e3989a9ad0af26a70e62cf4d07` |

For the independent bit-by-bit oracle, singleton positions and partial
tiles, run `cargo test --locked -p scirust-simd --lib pvp::tests`.
