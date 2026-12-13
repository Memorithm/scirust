#!/usr/bin/env bash
# Check the identity of the actual bytes consumed by the numerical replay.
set -euo pipefail
if [[ $# != 1 || ! -f "$1" ]]; then
  echo "usage: bash scripts/check-pvp6-values.sh PATH_TO_PVP6_CSV" >&2
  exit 2
fi
expected=feb1a144e23d9a29439b7cad6704f56637a7f7ead1a9b9abb39ad9c0ac5325fd
copy=$(mktemp)
trap 'rm -f -- "$copy"' EXIT
# Include one extra byte so a valid prefix with a trailer cannot pass.
head -c 1404650 -- "$1" > "$copy"
actual=$(sha256sum < "$copy")
if [[ ${actual%% *} != "$expected" ]]; then
  echo "PVP6 fixture SHA-256 mismatch" >&2
  exit 1
fi
echo "PVP6 SHA-256 $expected" >&2
cargo run --locked -q -p scirust-simd --example pvp6_fixture_check -- \
  --fixture "$copy" --verify-values
