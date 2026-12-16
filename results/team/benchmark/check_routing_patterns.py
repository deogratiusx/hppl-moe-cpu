"""Measure controls for A's LRU switch and B's identical-route shortcut."""

import bench  # isort: skip

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from time import perf_counter_ns

import a_cache
import b_group
import depth_replay
import numpy as np
from compare_replay import REPEATS, route_counts, solve_aging_lfu

import controls
import core

METHODS = {
    "lru_direct": a_cache.solve_lru,
    "a_lfu": solve_aging_lfu,
    "a_cache": a_cache.solve,
    "group": controls.group,
    "b_group": b_group.solve,
    "b_sorted": b_group.solve_sorted,
}


def main(out):
    if sys.platform == "win32":
        from run_benchmark import snapshot
    else:
        snapshot = depth_replay.power_snapshot
    root, hashes = bench.verify_files("medgemma")
    packed = core.load_weights("medgemma")
    store = core.Store(packed, 8)
    info = {
        "model": hashes,
        "layer": 0,
        "batch": 8,
        "steps": 12,
        "split": "dev",
        "repeat": REPEATS,
        "power": [snapshot()],
    }
    out.mkdir(exist_ok=False)
    rng = random.Random(20261216)
    with (
        np.load(root / "oracle.npz") as oracle,
        (out / "raw.csv").open("w", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(
            (
                "workload",
                "rep",
                "method",
                "ms",
                "expanded",
                "max_error",
                "assignments",
                "groups",
                "a_lru_steps",
                "b_direct_steps",
                "b_sorted_steps",
                "b_shared_steps",
            )
        )
        for workload in ("mixed", "shared"):
            case = core.replay(workload, 8, 12, "dev", root)
            gold = oracle["values"][core.selection(workload, 8, 12, "dev")].swapaxes(
                0, 1
            )
            assignments, groups, b_count, *paths = route_counts([case])
            lru_steps = sum(np.unique(ids).size <= 8 for ids in case.ids[:-1])
            expected = {"group": groups, "b_group": b_count, "b_sorted": groups}
            order = list(METHODS)
            for rep in range(REPEATS + 1):
                rng.shuffle(order)
                for name in order:
                    store.reset()
                    start = perf_counter_ns()
                    value = METHODS[name](case, store)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    error = bench.validate(value, gold)
                    expanded = sum(store.counts)
                    if name in expected and expanded != expected[name]:
                        raise ValueError(f"{name}: wrong expansion count")
                    if rep:
                        writer.writerow(
                            (
                                workload,
                                rep,
                                name,
                                elapsed,
                                expanded,
                                error,
                                assignments,
                                groups,
                                lru_steps,
                                *paths,
                            )
                        )
            stream.flush()
            info["power"].append(snapshot())
            print(f"Pattern complete: {workload}", flush=True)
    (out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with bench.threadpool_limits(limits=1, user_api="blas"):
        main(args.out)
