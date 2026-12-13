"""Offline regression tests for the actual FLAT / Elastic consumer matrix."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "verify_flat_consumer_matrix.py"
spec = importlib.util.spec_from_file_location("matrix", SCRIPT)
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(matrix.MATRIX_PATH.read_text(encoding="utf-8"))
        self.lock = matrix.load_toml("Cargo.lock")
        self.packages = self.lock["package"]
        self.kernel = next(p for p in self.packages if p["name"] == "flat-elastic-kernel")

    def assert_rejected(self):
        original = matrix.load_toml
        with patch.object(matrix, "load_toml", lambda p: self.lock if p == "Cargo.lock" else original(p)):
            with self.assertRaisesRegex(SystemExit, "Cargo.lock Git identities"):
                matrix.verify_manifests(self.contract)

    def test_committed_consumer_pins(self):
        matrix.verify_manifests(self.contract)

    def test_kernel_cannot_borrow_planner_revision(self):
        self.packages.remove(self.kernel)
        self.assert_rejected()

    def test_requested_revision_does_not_prove_resolution(self):
        self.kernel["source"] = self.kernel["source"].split("#")[0] + "#" + "0" * 40
        self.assert_rejected()

    def test_duplicate_identity_is_ambiguous(self):
        self.packages.append(self.kernel.copy())
        self.assert_rejected()

    def test_swapped_repository_with_same_sha(self):
        self.kernel["source"] = self.kernel["source"].replace("Memorithm/", "other/")
        self.assert_rejected()

    def test_missing_elastic_core_even_when_transitive_pins_remain(self):
        self.packages[:] = [p for p in self.packages if p["name"] != "elastic-core"]
        self.assert_rejected()


if __name__ == "__main__":
    unittest.main()
