"""Inputs and numerical contract shared by all implementations. NumPy only."""

from dataclasses import dataclass
import numpy as np

from source import CACHE, ROOT, MED_DIR
from weights import SPECS


@dataclass(frozen=True)
class Case:
    x: np.ndarray  # [step, token, hidden]
    ids: np.ndarray  # [step, token, k]
    gates: np.ndarray  # [step, token, k]

    def __iter__(self):
        return iter(zip(self.x, self.ids, self.gates))


def freeze(case):
    for array in (case.x, case.ids, case.gates):
        array.flags.writeable = False
    return case


def selection(workload, batch, steps, split):
    if batch not in (1, 4, 8) or not 1 <= steps <= 12:
        raise ValueError("use batch 1, 4 or 8 and 1 to 12 steps")
    order = {
        "mixed": list(range(8)),
        "shared": list(range(8, 16)),
        "half": [0, 8, 1, 9, 2, 10, 3, 11],
    }
    start = {"dev": 1, "test": 17}[split]
    return order[workload][:batch], slice(start, start + steps)


def replay(workload, batch, steps, split, root=ROOT):
    """Fixed positions from independent sequences. Only the prompt text changes."""
    rows, positions = selection(workload, batch, steps, split)
    with np.load(root / "trace.npz", allow_pickle=False) as archive:

        def select(name):
            values = archive[name][rows, positions]
            return np.ascontiguousarray(values.swapaxes(0, 1))

        return freeze(Case(select("inputs"), select("ids"), select("gates")))


def tiny(workload, batch, steps, split):
    """Fast API and race checks with 16 synthetic experts and top 8."""
    rng = np.random.default_rng(42 if split == "dev" else 211)
    x = rng.standard_normal((steps, batch, 128), dtype=np.float32)
    ids = np.empty((steps, batch, 8), dtype=np.int32)
    for t in range(steps):
        for i in range(batch):
            ids[t, i] = rng.choice(16, 8, replace=False)
        if workload == "shared":
            ids[t] = ids[t, 0]
            x[t] = x[t, 0]
        elif workload == "half" and batch > 1:
            ids[t, 1::2] = ids[t, 1]
            x[t, 1::2] = x[t, 1]
    gates = rng.random(ids.shape, dtype=np.float32)
    gates /= gates.sum(axis=2, keepdims=True)
    return freeze(Case(x, ids, gates))


def as_bf16(x):
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def load_weights(mode):
    if mode == "tiny":
        rng = np.random.default_rng(19)
        return tuple(
            as_bf16(rng.standard_normal(shape, dtype=np.float32) / 10)
            for shape in ((16, 128, 128), (16, 128, 64))
        )
    return map_banks(MED_DIR if mode == "medgemma" else CACHE)


def map_banks(folder):
    return tuple(
        np.memmap(folder / (key + ".bin"), dtype="<u2", mode="r", shape=shape)
        for key, shape in SPECS.items()
    )


class Store:
    """Fixed slots shared by each run. Loading into a slot overwrites both matrices."""

    def __init__(self, packed, capacity):
        self.packed = packed
        self.capacity = capacity
        self.buffers = [
            np.empty((capacity, *w.shape[1:]), dtype=np.float32) for w in packed
        ]
        self.counts = [0] * capacity
        self.size_bytes = sum(w.nbytes for w in self.buffers)

    def reset(self):
        self.counts = [0] * self.capacity

    def unpack(self, expert, slot):
        if not 0 <= slot < self.capacity:
            raise IndexError("slot outside budget")
        for src, dst in zip(self.packed, self.buffers):
            np.left_shift(
                src[expert], 16, dtype=np.uint32, out=dst[slot].view(np.uint32)
            )
        self.counts[slot] += 1
        return self.view(slot)

    def view(self, slot):
        return tuple(w[slot] for w in self.buffers)


def project(x, weights):
    """One routed Gemma 4 MLP. Supports one vector or a block of rows."""
    gate_up, down = weights
    gate, up = np.split(x @ gate_up.T, 2, axis=-1)
    gelu = (
        0.5
        * gate
        * (
            1.0
            + np.tanh(
                np.float32(0.7978845608028654) * gate * (1.0 + 0.044715 * gate * gate)
            )
        )
    )
    return (gelu * up) @ down.T


def reduce_slots(partial, gates):
    # partial[row, k] must still match gates[row, k] after regrouping.
    """Reduce top-k in router order, including per-expert scale already in gates."""
    return np.sum(partial * gates[:, :, None], axis=1, dtype=np.float32)
