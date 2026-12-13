#!/usr/bin/env python3
"""Fail closed when SciRust's documented FLAT consumer graph drifts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "docs/integration/flat-consumer-matrix-v1.json"
WGPU_PACKAGE_RE = re.compile(
    r"\bwgpu v([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[-+][0-9A-Za-z.-]+)?)"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FLAT consumer matrix mismatch: {message}")


def load_toml(path: str) -> dict:
    with (ROOT / path).open("rb") as handle:
        return tomllib.load(handle)


def verify_dependency(actual: dict | str, expected: dict, integration_id: str) -> None:
    key = expected["key"]
    if "version" in expected:
        version = actual.get("version") if isinstance(actual, dict) else actual
        require(version == expected["version"], f"{integration_id}.{key} version")
        return

    require(isinstance(actual, dict), f"{integration_id}.{key} dependency shape")
    require(actual.get("optional") is True, f"{integration_id}.{key} must stay opt-in")
    require("tag" not in actual and "branch" not in actual, f"{integration_id}.{key} mixed refs")
    require(
        re.fullmatch(r"[0-9a-f]{40}", expected["revision"]),
        f"{integration_id}.{key} must have a full Git SHA",
    )
    require(
        actual.get("git") == expected["repository"],
        f"{integration_id}.{key} repository",
    )
    require(
        actual.get("rev") == expected["revision"],
        f"{integration_id}.{key} revision",
    )
    require(
        actual.get("package", key) == expected["package"],
        f"{integration_id}.{key} package",
    )
    require(
        actual.get("default-features", True) == expected["default_features"],
        f"{integration_id}.{key} default-features",
    )
    require(
        sorted(actual.get("features", [])) == sorted(expected["features"]),
        f"{integration_id}.{key} features",
    )


def verify_manifests(matrix: dict) -> None:
    require(matrix.get("schema") == "scirust-flat-consumer-matrix/v1", "schema")
    require(matrix.get("msrv") == "1.89.0", "declared matrix MSRV")

    root_manifest = load_toml("Cargo.toml")
    require(
        root_manifest["package"]["rust-version"] == matrix["msrv"].removesuffix(".0"),
        "root MSRV",
    )

    # The two FLAT consumers have different revisions. A substring in an
    # unrelated source (or in the requested rev alone) proves neither pin.
    expected_sources = Counter()
    for integration in matrix["integrations"]:
        manifest = load_toml(integration["manifest"])
        dependencies = manifest["dependencies"]
        for expected in integration["dependencies"]:
            key = expected["key"]
            require(key in dependencies, f"{integration['id']}.{key} missing")
            verify_dependency(dependencies[key], expected, integration["id"])
            if "revision" in expected:
                revision = expected["revision"]
                source = f"git+{expected['repository']}?rev={revision}#{revision}"
                expected_sources[expected["package"], source] = 1

    names = {name for name, _ in expected_sources}
    locked = Counter(
        (package["name"], package.get("source"))
        for package in load_toml("Cargo.lock")["package"]
        if package["name"] in names
    )
    require(
        locked == expected_sources,
        f"Cargo.lock Git identities differ: missing {expected_sources - locked}, "
        f"unexpected {locked - expected_sources}",
    )


def verify_wgpu_versions(graph: str, integration: dict) -> None:
    required = integration["active_graph"]["required"]
    allowed = {
        item.removeprefix("wgpu v")
        for item in required
        if item.startswith("wgpu v")
    }
    require(
        len(allowed) == 1,
        f"{integration['id']} must qualify exactly one WGPU major.minor line",
    )

    observed = set(WGPU_PACKAGE_RE.findall(graph))
    require(observed, f"{integration['id']} graph contains no WGPU package")

    allowed_line = next(iter(allowed))
    unexpected = sorted(
        version
        for version in observed
        if version != allowed_line and not version.startswith(f"{allowed_line}.")
    )
    require(
        not unexpected,
        f"{integration['id']} graph contains unqualified WGPU versions {unexpected!r}",
    )


def verify_graph(path: Path, integration: dict) -> None:
    graph = path.read_text(encoding="utf-8")
    for required in integration["active_graph"]["required"]:
        require(required in graph, f"{integration['id']} graph missing {required!r}")
    for forbidden in integration["active_graph"]["forbidden"]:
        require(forbidden not in graph, f"{integration['id']} graph contains {forbidden!r}")
    verify_wgpu_versions(graph, integration)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-tree", type=Path)
    parser.add_argument("--contextual-tree", type=Path)
    args = parser.parse_args()

    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    verify_manifests(matrix)

    integrations = {item["id"]: item for item in matrix["integrations"]}
    if args.runtime_tree is not None:
        verify_graph(args.runtime_tree, integrations["flat-runtime-wgpu-v1"])
    if args.contextual_tree is not None:
        verify_graph(
            args.contextual_tree,
            integrations["flat-contextual-host-advisory-v1"],
        )

    print("FLAT consumer matrix matches manifests, lockfile and supplied graphs")


if __name__ == "__main__":
    main()
