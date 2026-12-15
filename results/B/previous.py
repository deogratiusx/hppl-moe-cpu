"""Role B. Group assignments within one step, using one reusable weight slot."""

import numpy as np

from core import project, reduce_slots


# Minimum assignments per distinct expert for the adaptive path.
MIN_REUSE = 1.10


def make_plan(ids):
    """Return sorted expert IDs, original (row, k) indices and exclusive ends."""
    flat = ids.ravel()
    order = np.argsort(flat, kind="stable")
    experts = flat[order]
    ends = (np.flatnonzero(experts[1:] != experts[:-1]) + 1).tolist()
    ends.append(order.size)
    rows, positions = divmod(order, ids.shape[1])
    return experts, rows, positions, ends


def should_group(ids, min_reuse):
    """Use only this step's routes. The router picks distinct experts per row."""
    if ids.shape[0] == 1:
        return False
    # IDs are small nonnegative integers (16 or 128 possible experts).
    unique = np.count_nonzero(np.bincount(ids.ravel()))
    return ids.size >= min_reuse * unique


def _grouped(x, ids, store, partial):
    experts, rows, positions, ends = make_plan(ids)
    start = 0
    for end in ends:
        weights = store.unpack(int(experts[start]), 0)
        if end == start + 1:
            row = rows[start]
            partial[row, positions[start]] = project(x[row], weights)
        else:
            # Index pairs select corresponding cells, not a Cartesian product.
            r = rows[start:end]
            k = positions[start:end]
            partial[r, k] = project(x[r], weights)
        start = end


def _sequential(x, ids, store, partial):
    for row, assignments in enumerate(ids):
        for k, expert in enumerate(assignments):
            partial[row, k] = project(x[row], store.unpack(int(expert), 0))


def _solve(case, store, min_reuse):
    output = np.empty_like(case.x)
    partial = np.empty((*case.ids.shape[1:], case.x.shape[-1]), dtype=np.float32)
    for t, (x, ids, gates) in enumerate(case):
        if min_reuse is None or should_group(ids, min_reuse):
            _grouped(x, ids, store, partial)
        else:
            _sequential(x, ids, store, partial)
        output[t] = reduce_slots(partial, gates)
    return output


def solve_sorted(case, store):
    """Always sort, including when B=1. Used for the dev comparison."""
    return _solve(case, store, None)


def solve(case, store):
    """Benchmark entry point. Include the per-step decision in the timed call."""
    return _solve(case, store, MIN_REUSE)
