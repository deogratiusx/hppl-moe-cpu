"""Small reference implementations for expert dispatch and weight reuse."""

from collections import OrderedDict

import numpy as np

from core import project, reduce_slots


def serial(case, store):
    """Project one assignment at a time, in router order."""
    output = np.empty_like(case.x)
    partial = np.empty((*case.ids.shape[1:], case.x.shape[-1]), dtype=np.float32)
    for step, (x, ids, gates) in enumerate(case):
        for row, assignments in enumerate(ids):
            for position, expert in enumerate(assignments):
                weights = store.unpack(int(expert), 0)
                partial[row, position] = project(x[row], weights)
        output[step] = reduce_slots(partial, gates)
    return output


def lru_weights(expert, store, slots):
    """Access a resident expert or reuse the least recently used slot."""
    if expert in slots:
        slots.move_to_end(expert)
        return store.view(slots[expert])

    if len(slots) < store.capacity:
        slot = len(slots)
    else:
        _, slot = slots.popitem(last=False)
    weights = store.unpack(expert, slot)
    slots[expert] = slot
    return weights


def lru(case, store):
    """Use the same order as serial and retain weights across steps."""
    output = np.empty_like(case.x)
    slots = OrderedDict()
    for step, (x, ids, gates) in enumerate(case):
        partial = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
        for row, position in np.ndindex(ids.shape):
            expert = int(ids[row, position])
            partial[row, position] = project(x[row], lru_weights(expert, store, slots))
        output[step] = reduce_slots(partial, gates)
    return output


def solve_grouped(case, store, cache):
    output = np.empty_like(case.x)
    slots = OrderedDict()
    for step, (x, ids, gates) in enumerate(case):
        partial = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
        groups = {}
        for row, position in np.ndindex(ids.shape):
            groups.setdefault(int(ids[row, position]), []).append((row, position))
        for expert, assignments in groups.items():
            weights = (
                lru_weights(expert, store, slots) if cache else store.unpack(expert, 0)
            )
            if len(assignments) == 1:
                row, position = assignments[0]
                partial[row, position] = project(x[row], weights)
            else:
                rows, positions = zip(*assignments)
                partial[rows, positions] = project(x[list(rows)], weights)
        output[step] = reduce_slots(partial, gates)
    return output


def group(case, store):
    return solve_grouped(case, store, cache=False)


def combined(case, store):
    return solve_grouped(case, store, cache=True)
