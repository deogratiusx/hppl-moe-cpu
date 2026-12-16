"""Small independent checks for arithmetic and the benchmark report."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import numpy as np

import a_cache
import b_group
import c_parallel
import controls
from core import Case, Store, as_bf16, freeze
from report import summarize


class VerificationTests(unittest.TestCase):
    def test_hand_calculated_outputs_and_work_counts(self):
        # Each expert returns 10*z times [1, 0], [0, 1] or [1, 1].
        gate_up = np.tile(np.diag([10, 1]).astype(np.float32), (3, 1, 1))
        down = np.array([[[1], [0]], [[0], [1]], [[1], [1]]], dtype=np.float32)
        banks = as_bf16(gate_up), as_bf16(down)
        case = freeze(
            Case(
                np.array([[[1, 2], [1, -1]]], dtype=np.float32),
                np.array([[[2, 0, 1], [1, 2, 0]]], dtype=np.int32),
                np.array([[[0.5, 0.25, 0.75], [0.5, 0.25, 0.125]]], dtype=np.float32),
            )
        )
        expected = np.array([[[15, 25], [-3.75, -7.5]]], dtype=np.float32)
        methods = {
            controls.serial: 6,
            controls.lru: 5,
            controls.group: 3,
            controls.combined: 3,
            a_cache.solve: 5,
            b_group.solve: 3,
            c_parallel.solve: 3,
        }
        with patch.dict(os.environ, MOE_WORKERS="2", MOE_SCHEDULE="round_robin"):
            for solve, expansions in methods.items():
                with self.subTest(solver=solve.__module__):
                    store = Store(banks, 2)
                    bench.validate(solve(case, store), expected)
                    self.assertEqual(sum(store.counts), expansions)

        swapped = Case(case.x, case.ids, case.gates[..., ::-1])
        with self.assertRaises(AssertionError):
            bench.validate(controls.serial(swapped, Store(banks, 2)), expected)

    def test_report_rejects_an_extra_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "DONE").touch()
            settings = {
                "workload": ["mixed"],
                "batch": [1],
                "methods": ["serial"],
                "repeat": 1,
                "steps": 1,
            }
            (root / "environment.json").write_text(json.dumps({"args": settings}))
            first = ("mixed", 1, "serial", 1, 1.0, 8, 0.0)
            extra = ("shared", 1, "serial", 1, 1.0, 8, 0.0)
            with (root / "measurements.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    (
                        "workload",
                        "batch",
                        "method",
                        "rep",
                        "wall_ms",
                        "expanded",
                        "max_abs_error",
                    )
                )
                writer.writerow(first)
            self.assertEqual(summarize(root)[0]["median_ms"], 1.0)
            with (root / "measurements.csv").open("a", newline="") as stream:
                csv.writer(stream).writerow(extra)
            with self.assertRaisesRegex(ValueError, "Unexpected or repeated"):
                summarize(root)
