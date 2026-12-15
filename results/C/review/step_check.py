"""Reproduce the paired experiment with a warm pool and exact per-step checks."""

import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import bench
import c_parallel as c
from core import Store, load_weights, reduce_slots, replay, selection


def run(folder):
    if folder.exists():
        raise FileExistsError(folder)
    root, _ = bench.verify_files("medgemma")
    store = Store(load_weights("medgemma"), 8)
    rng = random.Random(453)
    with np.load(root / "oracle.npz") as f:
        oracle = f["values"]
    rows = []
    with (
        bench.threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        for w, b in [
            ("mixed", 8),
            ("mixed", 4),
            ("half", 8),
            ("half", 4),
            ("shared", 4),
            ("shared", 8),
            ("mixed", 1),
            ("shared", 1),
        ]:
            case = replay(w, b, 12, "dev", root)
            gold = oracle[selection(w, b, 12, "dev")].swapaxes(0, 1)
            partial = np.empty((b, 8, 2816), dtype=np.float32)
            for rep in range(12):
                indices = list(range(6, 12))
                rng.shuffle(indices)
                for t in indices:
                    x, ids, gates = case.x[t], case.ids[t], case.gates[t]
                    order = [2, 8]
                    rng.shuffle(order)
                    times = {}
                    for p in order:
                        start = perf_counter_ns()
                        batches = c.partition(ids, p, "balanced")
                        futures = [
                            pool.submit(c.run_batch, j, jobs, store, x, partial)
                            for j, jobs in enumerate(batches)
                        ]
                        for future in futures:
                            future.result()
                        y = reduce_slots(partial, gates)
                        times[p] = (perf_counter_ns() - start) / 1e6
                        bench.validate(y, gold[t])
                    if rep:
                        rows.append(
                            (
                                w,
                                b,
                                t + 1,
                                rep,
                                order[0],
                                len(c.partition(ids, 8, "adaptive")),
                                times[2],
                                times[8],
                            )
                        )
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "steps.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "B",
                "position",
                "rep",
                "first",
                "chosen",
                "two_ms",
                "eight_ms",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check 2 vs 8 balanced tasks in a persistent pool on MedGemma dev."
    )
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
