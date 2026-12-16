"""Assign independent expert groups to CPU workers with private FP32 slots."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from core import project, reduce_slots

# Milliseconds on the development CPU, fitted in results/C/calibrate.py.
FIXED_MS = 1.05228
ROW_MS = 0.067762


def partition(ids, workers, schedule):
    """Create one job per expert, carrying every token position it must fill."""
    groups = {}
    for i, k in np.ndindex(ids.shape):
        groups.setdefault(int(ids[i, k]), []).append((i, k))
    jobs = list(groups.items())
    count = min(workers, len(jobs))
    if schedule == "round_robin":
        return [jobs[j::count] for j in range(count)]
    if schedule not in ("balanced", "adaptive"):
        raise ValueError("MOE_SCHEDULE must be round_robin, balanced or adaptive")
    jobs.sort(key=lambda job: -len(job[1]))
    if schedule == "balanced":
        return assign(jobs, count)[0]
    return adaptive(jobs, count)


# Measured wall time / estimated critical path, dev positions 1–6 on M5.
# Reproduce with results/C/compare.py. Includes contention and dispatch.
TIME_FACTORS = {1: 0.898651, 2: 1.519813, 4: 3.320450, 8: 5.375567}


def adaptive(jobs, limit):
    """Choose active batches from current router assignments only."""
    best_time = float("inf")
    best = None
    for p, factor in TIME_FACTORS.items():
        if p > limit:
            continue
        batches, longest = assign(jobs, p)
        predicted = factor * longest
        if predicted < best_time:
            best, best_time = batches, predicted
    return best


def assign(jobs, count):
    """Greedy assignment for jobs already sorted by decreasing size."""
    loads = [0.0] * count
    batches = [[] for _ in loads]
    for expert, pairs in jobs:
        j = min(range(count), key=loads.__getitem__)
        batches[j].append((expert, pairs))
        loads[j] += FIXED_MS + ROW_MS * len(pairs)
    return batches, max(loads)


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
    return solve_with(case, store, run_batch)


def solve_with(case, store, worker):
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
            if len(batches) == 1:
                worker(0, batches[0], store, x, partial)
            else:
                # Submit every batch before waiting, so the workers can overlap.
                futures = [
                    pool.submit(worker, j, jobs, store, x, partial)
                    for j, jobs in enumerate(batches)
                ]
                for future in futures:
                    future.result()
            # Every (row, k) has exactly one writer. Reduce only after all writes.
            output[t] = reduce_slots(partial, gates)
    return output
