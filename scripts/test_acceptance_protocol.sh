#!/usr/bin/env bash
# Exercise the local protocol in a disposable workspace. No builds or device access.
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch"/{scripts,bin}
cp scripts/test-protocol.sh "$scratch/scripts/"
export PATH="$scratch/bin:$PATH" NO_COLOR=1
cd "$scratch"
cat > bin/df <<'EOF'
#!/usr/bin/env bash
echo 'Filesystem Size Used Avail Use% Mounted'
echo 'test 63000000 30000000 33000000 48% /'
EOF
cat > bin/cargo <<'EOF'
#!/usr/bin/env bash
set -eu
echo "$*" >> calls
case "$1" in
  test) echo 'test golden ... ok' ;;
  metadata) echo '{"manifest_path":"fixture"}' ;;
  run)
    if [[ "$*" != *determinism_fingerprint* ]]; then
      [[ "$*" != *industrial_monitor* && ! -f fail_example ]]
      exit $?
    fi
    if [[ -f empty ]]; then exit 0; fi
    for stage in matmul_512 bmm2d_batchpar bmm2d_rowpar attention elementwise conv2d; do
      echo "stage $stage 0x0123456789abcdef"
    done
    if [[ -f drift && -f second ]]; then
      echo 'TOTAL 0x0000000000000000'
    else
      echo 'TOTAL 0x0123456789abcdef'
    fi
    touch second
    ;;
  deny) exit 1 ;;
esac
EOF
chmod +x bin/{cargo,df}
expect() {
  local expected=$1 rc=0
  shift
  bash scripts/test-protocol.sh "$@" > output 2>&1 || rc=$?
  if [[ "$rc" != "$expected" ]]; then
    cat output
    echo "Expected $expected, got $rc for $*" >&2
    exit 1
  fi
}
expect 2 --only
expect 2 --only=unknown
expect 2 --only=test --only fmt --list
expect 2 --skip fmt --skip=deny --list
expect 2 --quick --with-examples
expect 2 --only fmt --with-examples
expect 2 --skip examples --with-examples
expect 2 --skip fmt,
expect 2 --only test --quick
expect 2 --only doc --skip test
expect 2 --quick --skip fmt,clippy,build,test,determinism
expect 0 --list --only examples
grep -Fq '* examples' output
[[ ! -e target && ! -e calls ]]
mkdir -p target/doc
expect 0 --only determinism --no-clean
[[ -d target/doc ]]
grep -q '6 matching stage fingerprints' target/protocol-logs/*/summary.txt
rm -f second
touch drift
expect 1 --only determinism
grep -q 'numeric fingerprints' target/protocol-logs/*/summary.txt
touch empty
expect 1 --only determinism
expect 0 --only examples
grep -Fxq 'run --locked -q -p industrial-monitor' calls
touch fail_example
expect 1 --only examples
expect 0 --only deny
grep -q '^verdict=PASS_WITH_GAPS$' target/protocol-logs/*/summary.txt
expect 1 --only deny --strict
echo "Local protocol regression checks passed"
