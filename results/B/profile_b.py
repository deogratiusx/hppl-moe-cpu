"""Separate phase timers for the adaptive implementation. Run outside bench.py."""

import argparse
import csv
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns as clock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench
import numpy as np

import b_group
from core import Store, load_weights, project, reduce_slots, replay, tiny


def profile(case, store):
    decision = planning = gather = unpack = compute = scatter = reduction = 0
    output = np.empty_like(case.x)
    partial = np.empty((*case.ids.shape[1:], case.x.shape[-1]), dtype=np.float32)
    for t, (x, ids, gates) in enumerate(case):
        t0 = clock()
        grouped = b_group.should_group(ids, b_group.MIN_REUSE)
        shared = grouped and (ids == ids[0]).all()
        decision += clock() - t0
        if grouped and not shared:
            t0 = clock()
            experts, rows, positions, ends = b_group.make_plan(ids)
            t1 = clock()
            inputs = x[rows]
            outputs = np.empty_like(inputs)
            t2 = clock()
            planning += t1 - t0
            gather += t2 - t1
            start = 0
            for end in ends:
                t0 = clock()
                w = store.unpack(int(experts[start]), 0)
                t1 = clock()
                key = start if end == start + 1 else slice(start, end)
                value = project(inputs[key], w)
                t2 = clock()
                outputs[key] = value
                t3 = clock()
                unpack += t1 - t0
                compute += t2 - t1
                scatter += t3 - t2
                start = end
            t0 = clock()
            partial[rows, positions] = outputs
            scatter += clock() - t0
        else:
            for row in range(1 if shared else len(ids)):
                for k, expert in enumerate(ids[row]):
                    t0 = clock()
                    w = store.unpack(int(expert), 0)
                    t1 = clock()
                    value = project(x if shared else x[row], w)
                    t2 = clock()
                    if shared:
                        partial[:, k] = value
                    else:
                        partial[row, k] = value
                    t3 = clock()
                    unpack += t1 - t0
                    compute += t2 - t1
                    scatter += t3 - t2
        t0 = clock()
        output[t] = reduce_slots(partial, gates)
        reduction += clock() - t0
    return output, dict(decision=decision, plan=planning, gather=gather,
                        unpack=unpack, project=compute, scatter=scatter, reduce=reduction)


def collect(mode, repeats):
    if mode != "tiny":
        root, _ = bench.verify_files(mode)
    store = Store(load_weights(mode), 8)
    for workload in ("mixed", "half", "shared"):
        for batch in (1, 4, 8):
            case = (tiny(workload, batch, 6, "dev") if mode == "tiny"
                    else replay(workload, batch, 6, "dev", root))
            store.reset()
            gold = b_group.solve(case, store)
            expansions = sum(store.counts)
            runs = []
            for rep in range(repeats + 1):
                store.reset()
                answer, stats = profile(case, store)
                bench.validate(answer, gold)
                if sum(store.counts) != expansions:
                    raise ValueError("profile diverged from b_group")
                if rep:
                    runs.append(stats)
            row = dict(mode=mode, workload=workload, batch=batch, expansions=expansions)
            for key in stats:
                row[key + "_ms"] = round(median(s[key] for s in runs) / 1e6, 5)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tiny", "medgemma", "gemma"), default="tiny")
    parser.add_argument("--repeat", type=int, default=15)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("positive repeat count required")
    with bench.threadpool_limits(limits=1, user_api="blas"):
        rows = list(collect(args.mode, args.repeat))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
