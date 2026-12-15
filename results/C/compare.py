"""Calibrate on dev 1–6, compare scheduling policies on dev 7–12."""

import csv
import json
import os
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

import bench
import c_parallel as c
import controls
from core import Case, Store, freeze, load_weights, replay, selection
from weights import sha


def calibration(root):
    with Path(__file__).with_name("measurements.csv").open() as f:
        previous = list(csv.DictReader(f))
    for p, expected in c.TIME_FACTORS.items():
        ratios = []
        for workload, batch in (
            ("mixed", 1),
            ("mixed", 8),
            ("half", 8),
            ("shared", 1),
            ("shared", 8),
        ):
            times = [
                float(r["wall_ms"])
                for r in previous
                if r["method"] == f"balanced-{p}"
                and r["workload"] == workload
                and int(r["batch"]) == batch
            ]
            cost = 0
            for ids in replay(workload, batch, 6, "dev", root).ids:
                cost += max(
                    sum(c.FIXED_MS + c.ROW_MS * len(pairs) for _, pairs in jobs)
                    for jobs in c.partition(ids, p, "balanced")
                )
            ratios.append(median(times) / cost)
        print(p, median(ratios), flush=True)
        if abs(median(ratios) - expected) > 1e-6:
            raise ValueError("Check calibration data and constants")


def compare(folder):
    root, hashes = bench.verify_files("medgemma")
    calibration(root)
    with np.load(root / "oracle.npz") as archive:
        oracle = archive["values"]
    store = Store(load_weights("medgemma"), 8)
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "model": hashes,
        "split": "dev",
        "positions": [7, 8, 9, 10, 11, 12],
        "slots": 8,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "source": {
            path.name: sha(path)
            for path in (Path(c.__file__), Path(__file__), Path(bench.__file__))
        },
    }
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
    configs = [
        (policy, p) for policy in ("round_robin", "balanced") for p in c.TIME_FACTORS
    ]
    configs.extend([("adaptive", 8), ("group", 1)])
    scenarios = [("mixed", 1), ("shared", 1)] + [
        (w, b) for b in (4, 8) for w in ("mixed", "half", "shared")
    ]
    rng = random.Random(301)
    with (folder / "comparison.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "batch",
                "policy",
                "cap",
                "rep",
                "wall_ms",
                "cpu_ms",
                "expanded",
                "max_error",
                "step_workers",
            ]
        )
        for w, b in scenarios:
            inputs = replay(w, b, 12, "dev", root)
            case = freeze(Case(inputs.x[6:], inputs.ids[6:], inputs.gates[6:]))
            gold = oracle[selection(w, b, 12, "dev")].swapaxes(0, 1)[6:]
            count = sum(len(np.unique(ids)) for ids in case.ids)
            choices = {
                (policy, p): " ".join(
                    str(len(c.partition(ids, p, policy))) for ids in case.ids
                )
                for policy, p in configs
                if policy != "group"
            }
            for rep in range(8):
                rng.shuffle(configs)
                for policy, p in configs:
                    os.environ["MOE_WORKERS"] = str(p)
                    os.environ["MOE_SCHEDULE"] = policy
                    solve = controls.group if policy == "group" else c.solve
                    store.reset()
                    cpu = process_time_ns()
                    start = perf_counter_ns()
                    y = solve(case, store)
                    wall = (perf_counter_ns() - start) / 1e6
                    cpu = (process_time_ns() - cpu) / 1e6
                    error = bench.validate(y, gold)
                    assert sum(store.counts) == count
                    if rep:
                        writer.writerow(
                            [
                                w,
                                b,
                                policy,
                                p,
                                rep,
                                wall,
                                cpu,
                                count,
                                error,
                                choices.get((policy, p), "1 1 1 1 1 1"),
                            ]
                        )
            print(w, b, choices["adaptive", 8], flush=True)
            f.flush()


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        compare(Path(sys.argv[1]))
