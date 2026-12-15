"""Fit group cost on dev. Run from repository root with PYTHONPATH=."""

import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import bench
from core import Store, load_weights, project, replay


def main():
    root, _ = bench.verify_files("medgemma")
    case = replay("mixed", 8, 6, "dev", root)
    store = Store(load_weights("medgemma"), 8)
    rows = []
    with bench.threadpool_limits(limits=1, user_api="blas"):
        for i in range(32):
            x = case.x[i % 6]
            expert = int(case.ids[i % 6, i % 8, i // 8])
            for n in (1, 8) if i % 2 else (8, 1):
                inputs = x[0] if n == 1 else x
                start = perf_counter_ns()
                weights = store.unpack(expert, 0)
                middle = perf_counter_ns()
                project(inputs, weights)
                end = perf_counter_ns()
                if i >= 4:
                    rows.append((i, n, (middle - start) / 1e6, (end - middle) / 1e6))
    with Path(__file__).with_name("calibration.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["pair", "rows", "unpack_ms", "project_ms"])
        writer.writerows(rows)
    unpack = median(r[2] for r in rows)
    small, large = [median(r[3] for r in rows if r[1] == n) for n in (1, 8)]
    slope = (large - small) / 7
    print(
        "unpack, project(1), project(8), intercept, slope in ms",
        unpack,
        small,
        large,
        unpack + small - slope,
        slope,
    )


if __name__ == "__main__":
    main()
