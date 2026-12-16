"""Run the public commands on one small batch with known reuse."""

import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from report import summarize

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkCLI(unittest.TestCase):
    def run_shared_batch(self, methods):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "trial"
            command = [
                sys.executable,
                "bench.py",
                "--out",
                str(out),
                "--workers",
                "2",
                "--batch",
                "4",
                "--workload",
                "shared",
                "--steps",
                "1",
                "--repeat",
                "1",
                "--methods",
                *methods,
            ]
            subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE)
            env = json.loads((out / "environment.json").read_text())
            self.assertEqual(env["parallel"]["workers_requested"], "2")
            return {r["method"]: r["expansions"] for r in summarize(out)}

    def test_grouping_expands_each_shared_expert_once(self):
        # Four identical routes with eight expert assignments each.
        counts = self.run_shared_batch(["serial", "group", "c_parallel"])
        self.assertEqual(counts, {"serial": 32, "group": 8, "c_parallel": 8})

    @unittest.skipUnless(find_spec("numba"), "Optional dependency: numba")
    def test_fusion_skips_full_expansions(self):
        counts = self.run_shared_batch(["serial", "jit_copy", "jit_fused"])
        self.assertEqual(counts, {"serial": 32, "jit_copy": 8, "jit_fused": 0})
