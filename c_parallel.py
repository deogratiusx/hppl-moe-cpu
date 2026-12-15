"""Layer-zero expert scheduling. One logical task owns a slot for a whole step."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from core import project, reduce_slots

# Milliseconds on the development CPU, fitted in results/C/calibrate.py.
FIXED_MS = 1.05228
ROW_MS = 0.067762


def partition(ids, workers, schedule):
    groups = {}
    for i, k in np.ndindex(ids.shape):
        groups.setdefault(int(ids[i, k]), []).append((i, k))
    jobs = list(groups.items())
    count = min(workers, len(jobs))
    if schedule == "round_robin":
        return [jobs[j::count] for j in range(count)]
    if schedule != "balanced":
        raise ValueError("MOE_SCHEDULE must be round_robin or balanced")

    # Longest estimated processing time first. Stable ties follow router order.
    loads = [0.0] * count
    batches = [[] for _ in loads]
    for expert, pairs in sorted(jobs, key=lambda job: -len(job[1])):
        j = min(range(count), key=loads.__getitem__)
        batches[j].append((expert, pairs))
        loads[j] += FIXED_MS + ROW_MS * len(pairs)
    return batches


def run_batch(slot, jobs, store, x, partial):
    for expert, pairs in jobs:
        weights = store.unpack(expert, slot)
        if len(pairs) == 1:
            i, k = pairs[0]
            partial[i, k] = project(x[i], weights)
        else:
            rows, indices = zip(*pairs)
            partial[rows, indices] = project(x[list(rows)], weights)


def solve(case, store):
    workers = min(int(os.getenv("MOE_WORKERS", "8")), store.capacity)
    if workers < 1:
        raise ValueError("MOE_WORKERS and slot capacity must be positive")
    schedule = os.getenv("MOE_SCHEDULE", "round_robin")
    output = np.empty_like(case.x)
    partial = np.empty((*case.ids.shape[1:], case.x.shape[-1]), dtype=np.float32)
    with (
        ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    ) as pool:
        for t, (x, ids, gates) in enumerate(case):
            batches = partition(ids, workers, schedule)
            if pool is None:
                run_batch(0, batches[0], store, x, partial)
            else:
                futures = [
                    pool.submit(run_batch, j, jobs, store, x, partial)
                    for j, jobs in enumerate(batches)
                ]
                for future in futures:
                    future.result()
            # Every (row, k) has exactly one writer. Reduce only after all writes.
            output[t] = reduce_slots(partial, gates)
    return output
