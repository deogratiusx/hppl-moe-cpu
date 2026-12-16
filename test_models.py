"""Offline checks for accidental mixing of model artifacts. No HF credentials needed."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import core
from source import MED_REV, MEDGEMMA
from weights import sha


class ModelIsolationTests(unittest.TestCase):
    def test_require_medical_manifest(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(bench, "MED_DIR", Path(d)),
        ):
            with self.assertRaisesRegex(ValueError, "prepare_medgemma"):
                bench.verify_files("medgemma")
            (Path(d) / "checksums.json").write_text(
                json.dumps({"repo": "wrong", "revision": MED_REV})
            )
            with self.assertRaisesRegex(ValueError, "revision"):
                bench.verify_files("medgemma")

    def test_local_checksums(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(bench, "MED_DIR", Path(d)),
        ):
            root = Path(d)
            hashes = {"repo": MEDGEMMA, "revision": MED_REV}
            for name in (*bench.SPECS, "trace.npz", "oracle.npz"):
                path = root / (name + ".bin" if name in bench.SPECS else name)
                path.write_bytes(name.encode())
                hashes[name] = sha(path)
            (root / "checksums.json").write_text(json.dumps(hashes))
            self.assertEqual(bench.verify_files("medgemma"), (root, hashes))
            (root / "oracle.npz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "oracle.npz"):
                bench.verify_files("medgemma")
            hashes.pop("oracle.npz")
            (root / "checksums.json").write_text(json.dumps(hashes))
            with self.assertRaisesRegex(ValueError, "oracle.npz"):
                bench.verify_files("medgemma")

    def test_distinct_weight_locations(self):
        with patch.object(core, "map_banks") as load:
            core.load_weights("medgemma")
            load.assert_called_once_with(core.MED_DIR)
            core.load_weights("gemma")
            load.assert_called_with(core.CACHE)
            self.assertNotEqual(core.MED_DIR, core.CACHE)
