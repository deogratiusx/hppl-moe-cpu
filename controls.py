"""AI-generated comparison controls. Every call starts with an empty slot map."""

from collections import OrderedDict
import numpy as np
from core import project, reduce_slots


def run(case, store, cache, group):
    output = np.empty_like(case.x)
    slots = OrderedDict()
    for t, (x, ids, gates) in enumerate(case):
        partial = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
        work = {}
        for i, k in np.ndindex(ids.shape):
            e = int(ids[i, k])
            key = e if group else (i, k, e)
            work.setdefault(key, []).append((i, k))
        for key, pairs in work.items():
            e = key if group else key[-1]
            if e in slots:
                slot = slots.pop(e)
                w = store.view(slot)
            else:
                slot = (
                    len(slots)
                    if len(slots) < store.capacity
                    else slots.popitem(last=False)[1]
                )
                w = store.unpack(e, slot)
            if cache:
                slots[e] = slot
            if len(pairs) == 1:
                i, k = pairs[0]
                partial[i, k] = project(x[i], w)
            else:
                rows, indices = zip(*pairs)
                partial[rows, indices] = project(x[list(rows)], w)
        output[t] = reduce_slots(partial, gates)
    return output


def serial(case, store):
    return run(case, store, False, False)


def lru(case, store):
    return run(case, store, True, False)


def group(case, store):
    return run(case, store, False, True)


def combined(case, store):
    return run(case, store, True, True)
