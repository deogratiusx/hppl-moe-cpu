"""Offline stress test. Gemma 4 dev inputs and routes, random BF16 weights.

This is intentionally outside bench.py. Never writes a model cache or reads
oracle.npz. A serial calculation on the same generated matrices is the reference.
"""

import argparse
import csv
import json
from pathlib import Path
import random
from statistics import median
import subprocess
from time import perf_counter_ns
from unittest.mock import patch

from compare import BASELINES, bench, b_group, cpu_fallback
import numpy as np
from core import Store, as_bf16, replay
from source import ROOT, REV
from weights import SPECS, sha

SEED = 9026
MODE = "gemma_routes_synthetic_weights"


def random_bank():
    rng = np.random.default_rng(SEED)
    for shape in SPECS.values():
        matrix = np.empty(shape, dtype=np.uint16)
        for expert in range(shape[0]):
            data = rng.standard_normal(shape[1:], dtype=np.float32)
            data *= np.float32(1 / np.sqrt(shape[-1]))
            matrix[expert] = as_bf16(data)
        matrix.flags.writeable = False
        yield matrix


def run(folder, repeats):
    trace_hash = sha(ROOT / "trace.npz")
    if trace_hash != json.loads((ROOT / "checksums.json").read_text())["trace.npz"]:
        raise ValueError("unexpected trace")
    methods = {"serial": bench.controls.serial, "group": bench.controls.group,
               **BASELINES, "b_group": b_group.solve}
    args = argparse.Namespace(mode=MODE, split="dev", steps=6, repeat=repeats,
                              batch=[1, 4, 8], workload=["mixed", "half", "shared"],
                              slots=8, methods=list(methods), out=str(folder))
    folder.mkdir(parents=True, exist_ok=False)
    with patch.object(subprocess, "check_output", cpu_fallback):
        info = bench.describe(args)
    info.update(trace_sha256=trace_hash, trace_revision=REV, weights="synthetic BF16",
                generator_seed=SEED, shapes=SPECS, reference="serial",
                scripts={str(p.relative_to(ROOT)): sha(p) for p in (
                    ROOT / "b_group.py", ROOT / "core.py", ROOT / "controls.py",
                    Path(__file__).resolve(), Path(__file__).with_name("previous.py").resolve())})
    (folder / "environment.json").write_text(json.dumps(info, indent=2))
    store = Store(tuple(random_bank()), args.slots)
    with (folder / "measurements.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["mode", "split", "workload", "batch", "steps", "slots",
                         "method", "rep", "wall_ms", "expanded", "max_abs_error"])
        for load in args.workload:
            for b in args.batch:
                case = replay(load, b, args.steps, "dev")
                expected = sum(np.unique(ids).size for ids in case.ids)
                timings = {name: [] for name in methods}
                store.reset()
                gold = methods["serial"](case, store)  # Also warms up serial.
                for rep in range(repeats + 1):
                    order = list(methods)
                    random.Random(305 + rep).shuffle(order)
                    for name in order:
                        if not rep and name == "serial":
                            continue
                        store.reset()
                        start = perf_counter_ns()
                        answer = methods[name](case, store)
                        wall_ms = (perf_counter_ns() - start) / 1e6
                        error = bench.validate(answer, gold)
                        expanded = sum(store.counts)
                        target = case.ids.size if name == "serial" else expected
                        # Every non-singleton batch in this pinned dev sample clears R=1.10.
                        if expanded != target:
                            raise ValueError((name, load, b, expanded, target))
                        if rep:
                            writer.writerow([MODE, "dev", load, b, args.steps, args.slots,
                                             name, rep, wall_ms, expanded, error])
                            timings[name].append(wall_ms)
                            out.flush()
                print(load, b, {k: round(median(v), 2) for k, v in timings.items()}, flush=True)
    (folder / "DONE").write_text("All results matched serial on synthetic weights.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("positive repeat count required")
    with bench.threadpool_limits(limits=1, user_api="blas"):
        run(args.out, args.repeat)
