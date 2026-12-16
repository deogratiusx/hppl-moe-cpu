"""Use the common shuffled harness with one named entry per configuration."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import bench
import c_parallel as c
from core import Store, load_weights, replay

THREADS = (1, 2, 4, 8)
POLICIES = ("round_robin", "balanced")


def variant(schedule, workers):
    def execute(case, store):
        os.environ["MOE_WORKERS"] = str(workers)
        os.environ["MOE_SCHEDULE"] = schedule
        return c.solve(case, store)

    return execute


def profile(folder, args):
    # Instrument the actual worker callable only in a separate diagnostic pass.
    store = Store(load_weights(args.mode), args.slots)
    original = c.run_batch
    with (folder / "tasks.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "batch",
                "schedule",
                "p",
                "rep",
                "step",
                "slot",
                "groups",
                "rows",
                "task_ms",
                "solve_ms",
            ]
        )
        for workload in args.workload:
            for batch in args.batch:
                case = replay(workload, batch, args.steps, args.split, bench.MED_DIR)
                for schedule in POLICIES:
                    for p in THREADS:
                        execute = variant(schedule, p)
                        for rep in range(3):
                            records = [[] for _ in range(p)]

                            def timed(slot, jobs, store, x, partial, records=records):
                                start = perf_counter_ns()
                                original(slot, jobs, store, x, partial)
                                elapsed = (perf_counter_ns() - start) / 1e6
                                records[slot].append(
                                    (
                                        len(jobs),
                                        sum(len(pairs) for _, pairs in jobs),
                                        elapsed,
                                    )
                                )

                            with patch.object(c, "run_batch", timed):
                                start = perf_counter_ns()
                                execute(case, store)
                                total = (perf_counter_ns() - start) / 1e6
                            for slot, items in enumerate(records):
                                assert len(items) == args.steps
                                for step, item in enumerate(items):
                                    writer.writerow(
                                        [
                                            workload,
                                            batch,
                                            schedule,
                                            p,
                                            rep,
                                            step,
                                            slot,
                                            *item,
                                            total,
                                        ]
                                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    args.mode = "medgemma"
    args.workload = ["mixed", "half", "shared"]
    args.batch = [1, 8]
    args.slots = 8
    args.steps = 6
    args.repeat = 7
    args.split = "dev"
    args.methods = ["group"]
    for schedule in POLICIES:
        for p in THREADS:
            name = f"{schedule}-{p}"
            bench.CONTROLS[name] = variant(schedule, p)
            args.methods.append(name)
    with bench.threadpool_limits(limits=1, user_api="blas"):
        bench.run(args)
        profile(Path(args.out), args)


if __name__ == "__main__":
    main()
