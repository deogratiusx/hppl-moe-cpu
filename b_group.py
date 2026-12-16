"""Group expert assignments for one step and restore the original router order."""

import numpy as np

from core import project, reduce_slots

MIN_REUSE = 1.10


def make_plan(ids):
    """Return sorted expert IDs, original (row, k) indices and exclusive ends."""
    flat = ids.ravel()
    order = flat.argsort(kind="stable")
    experts = flat[order]
    ends = (np.flatnonzero(experts[1:] != experts[:-1]) + 1).tolist()
    ends.append(order.size)
    # Recover the token row and its original top-k position before scattering.
    rows, positions = divmod(order, ids.shape[1])
    return experts, rows, positions, ends


def should_group(ids, min_reuse):
    """Reuse is estimated on this step only. Router top-k is distinct per row."""
    if ids.shape[0] == 1:
        return False
    # Direct execution expands once per assignment. Grouping expands once per ID.
    unique = np.count_nonzero(np.bincount(ids.ravel()))
    return ids.size >= min_reuse * unique


def _grouped(x, ids, store, partial):
    # Gather all assignments once. Each expert sees a contiguous slice of the block.
    experts, rows, positions, ends = make_plan(ids)
    inputs = x[rows]
    outputs = np.empty_like(inputs)
    start = 0
    for end in ends:
        weights = store.unpack(int(experts[start]), 0)
        if end == start + 1:
            outputs[start] = project(inputs[start], weights)
        else:
            outputs[start:end] = project(inputs[start:end], weights)
        start = end
    # Restore router order in one scatter, before multiplying by the gates.
    partial[rows, positions] = outputs


def _solve(case, store, min_reuse):
    output = np.empty_like(case.x)
    partial = np.empty((*case.ids.shape[1:], case.x.shape[-1]), dtype=np.float32)
    for t, (x, ids, gates) in enumerate(case):
        if min_reuse is None:
            _grouped(x, ids, store, partial)
        elif not should_group(ids, min_reuse):
            for row, assignments in enumerate(ids):
                for k, expert in enumerate(assignments):
                    partial[row, k] = project(x[row], store.unpack(int(expert), 0))
        elif (ids == ids[0]).all():
            # Rows have the same ordered IDs. Inputs and coefficients may differ.
            for k, expert in enumerate(ids[0]):
                partial[:, k] = project(x, store.unpack(int(expert), 0))
        else:
            _grouped(x, ids, store, partial)
        output[t] = reduce_slots(partial, gates)
    return output


def solve_sorted(case, store):
    """Always build a stable sort plan, even for one row or identical routes."""
    return _solve(case, store, None)


def solve(case, store):
    """Adaptive benchmark entry point, including dispatch and all data movement."""
    return _solve(case, store, MIN_REUSE)
