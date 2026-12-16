"""Cache expanded FP32 weights using recency or an aging frequency count."""
from collections import OrderedDict

import numpy as np

from core import project, reduce_slots

AGING_STEPS = 4


class CachePolicy:
    """Metadata only; all matrices remain in Store. Oldest wins frequency ties."""

    def __init__(self, capacity, aging_steps=AGING_STEPS, adaptive=True):
        if capacity < 1:
            raise ValueError("positive capacity required")
        self.capacity = capacity
        self.aging_steps = aging_steps
        self.adaptive = adaptive
        self.resident = OrderedDict()  # expert -> slot, oldest first
        self.freq = {}
        self.seen = set()
        self.use_lru = False

    def begin_step(self, t):
        # seen still contains the unique requests from the step just completed.
        if t:
            self.use_lru = self.adaptive and len(self.seen) <= self.capacity
            if self.aging_steps and t % self.aging_steps == 0:
                self.freq = {e: n // 2 for e, n in self.freq.items() if n >= 2}
        self.seen.clear()

    def access(self, e):
        """Return (slot, hit); only uses the current ID and prior accesses."""
        self.seen.add(e)
        self.freq[e] = self.freq.get(e, 0) + 1
        if e in self.resident:
            self.resident.move_to_end(e)
            return self.resident[e], True
        if len(self.resident) < self.capacity:
            slot = len(self.resident)
        elif self.use_lru:
            _, slot = self.resident.popitem(last=False)
        else:
            # min preserves insertion order for equal keys; resident is LRU ordered.
            victim = min(self.resident, key=lambda k: self.freq.get(k, 0))
            slot = self.resident.pop(victim)
        self.resident[e] = slot
        return slot, False


def solve(case, store):
    # Keep the cache across steps in one case. A new case starts empty.
    policy = CachePolicy(store.capacity)
    output = np.empty_like(case.x)
    for t, (x, ids, gates) in enumerate(case):
        policy.begin_step(t)
        partial = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
        for i, k in np.ndindex(ids.shape):
            e = int(ids[i, k])
            slot, hit = policy.access(e)
            w = store.view(slot) if hit else store.unpack(e, slot)
            partial[i, k] = project(x[i], w)
        output[t] = reduce_slots(partial, gates)
    return output


def solve_lru(case, store):
    """Diagnostic LRU, same direct traversal, no work-dict overhead."""
    resident = OrderedDict()
    output = np.empty_like(case.x)
    for t, (x, ids, gates) in enumerate(case):
        partial = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
        for i, k in np.ndindex(ids.shape):
            e = int(ids[i, k])
            if e in resident:
                slot = resident[e]
                resident.move_to_end(e)
                w = store.view(slot)
            else:
                slot = (len(resident) if len(resident) < store.capacity
                        else resident.popitem(last=False)[1])
                resident[e] = slot
                w = store.unpack(e, slot)
            partial[i, k] = project(x[i], w)
        output[t] = reduce_slots(partial, gates)
    return output
