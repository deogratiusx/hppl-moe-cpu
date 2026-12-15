"""Isolate reuse at B=4 on synthetic inputs, outside the team's benchmark."""

import csv
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench  # Set the same BLAS environment before importing NumPy.
import numpy as np

import b_group
import controls
from core import Case, Store, as_bf16, freeze, tiny


def make_case(unique):
    source = tiny("mixed", 4, 6, "dev")
    rng = np.random.default_rng(210)
    ids = np.empty_like(source.ids)
    for t in range(len(ids)):
        # Each row has eight distinct IDs, each step has exactly U distinct IDs.
        names = rng.permutation(32)[:unique]
        block = names[np.arange(32) % unique].reshape(4, 8)
        ids[t] = rng.permuted(block, axis=1)
    return freeze(Case(source.x, ids, source.gates))


def probe(repeats=21):
    rng = np.random.default_rng(19)
    packed = tuple(as_bf16(rng.standard_normal(shape, dtype=np.float32) / 10)
                   for shape in ((32, 128, 128), (32, 128, 64)))
    store = Store(packed, 8)
    methods = {
        "sequential": lambda c, s: b_group._solve(c, s, float("inf")),
        "sorted": b_group.solve_sorted,
        "any_repeat": lambda c, s: b_group._solve(c, s, 1.01),
        "threshold_110": lambda c, s: b_group._solve(c, s, 1.10),
        "group": controls.group,
    }
    for unique in (32, 31, 30, 29, 28, 24, 16, 8):
        case = make_case(unique)
        ref = controls.serial(case, store)
        samples = {key: [] for key in methods}
        for rep in range(repeats + 1):
            order = list(methods)
            random.Random(2026 + rep).shuffle(order)
            for name in order:
                store.reset()
                start = perf_counter_ns()
                ans = methods[name](case, store)
                elapsed = (perf_counter_ns() - start) / 1e6
                bench.validate(ans, ref)
                if rep:
                    samples[name].append(elapsed)
        row = dict(unique=unique, repeats_per_step=32-unique, R=round(32/unique, 4))
        for name, values in samples.items():
            row[name + "_ms"] = round(statistics.median(values), 4)
        yield row


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        rows = list(probe())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
