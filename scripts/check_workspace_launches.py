"""Smoke-test prebuilt debug targets from the nightly workspace build.

Each line selects an executable and literal arguments. Never pass an unknown
program --help by default. Some demos treat unknown flags as input paths.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    debug = Path(os.environ.get("CARGO_TARGET_DIR", "target")).resolve() / "debug"
    seen = set()
    for line in sys.stdin:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        kind, name, *args = line.split()
        if kind not in ("--bin", "--example") or not re.fullmatch(r"[\w-]+", name):
            raise ValueError(f"invalid launch: {line}")
        if (kind, name) in seen:
            raise ValueError(f"duplicate launch: {line}")
        seen.add((kind, name))
        binary = debug / "examples" / name if kind == "--example" else debug / name
        print(f"Checking {line.strip()}", flush=True)
        with tempfile.TemporaryDirectory() as work:
            check(binary, args, Path(work))
    if not seen:
        raise ValueError("empty launch list")
    print(f"Checked {len(seen)} workspace targets")


def check(binary, args, work):
    name = binary.name
    stdin, expected, marker = "", 0, None
    if name == "proof_bundle":
        (work / "target").mkdir()
    elif name in ("cargo-som", "som-analyze"):
        (work / "owned.rs").write_text("fn main() { let n = 1; let _copy = n; }\n")
    elif name == "scirust-mcp":
        stdin = '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}\n'
    elif name == "scirust-studio-worker":
        stdin = '{"type":"hello","protocol_version":1}\n'
    elif name in ("scientific-orchestrator", "sciagent-dialogue"):
        stdin, expected, marker = "{\n", 2, "invalid JSON"
    elif name == "scirust_verify":
        expected, marker = 2, "usage:"
    elif name == "sciagent-corpus-check":
        (work / "empty.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "train_end": 1,
                    "validation_end": 2,
                    "embargo_ms": 0,
                    "records": [],
                }
            )
        )
        expected, marker = 1, "unsupported version or record count"

    result = subprocess.run(
        [binary, *args],
        check=False,
        cwd=work,
        input=stdin,
        text=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "HOME": str(work), "RAYON_NUM_THREADS": "2"},
        timeout=45,
    )
    output = result.stdout + result.stderr
    if (
        result.returncode != expected
        or not output.strip()
        or (marker and marker not in output)
    ):
        raise RuntimeError(f"{name} returned {result.returncode}: {output[-1200:]}")
    if args == ["--help"] and "usage" not in output.lower():
        raise ValueError(f"{name} did not print usage")
    if name == "scirust-mcp" and not json.loads(result.stdout)["result"]["tools"]:
        raise ValueError("empty tool list")
    if name == "scirust-studio-worker":
        reply = json.loads(result.stdout)
        if reply["type"] != "ready" or reply["protocol_version"] != 1:
            raise ValueError("worker handshake failed")
    if name in ("cargo-som", "som-analyze"):
        report = json.loads(result.stdout)
        if report["version"] != "2.1.0" or report["runs"][0]["results"]:
            raise ValueError("expected clean SARIF output")


if __name__ == "__main__":
    main()
