"""Optional arm64 extension for C. No compilation or loading at import."""

import ctypes as ct
from pathlib import Path
import numpy as np


class Packed:
    def __init__(self, packed, capacity=8):
        self.packed = packed
        self.capacity = capacity


class Kernel:
    def __init__(self, library):
        lib = ct.CDLL(str(Path(library).resolve()))
        self.ops = {np.dtype("uint16"): lib.fused, np.dtype("float32"): lib.separate}
        for fn in self.ops.values():
            fn.restype = ct.c_int
            fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3

    def mm(self, x, w):
        if (
            x.ndim != 2
            or w.ndim != 2
            or not x.flags.c_contiguous
            or not w.flags.c_contiguous
            or not x.flags.aligned
            or not w.flags.aligned
            or x.shape[1] != w.shape[1]
            or x.dtype != np.float32
            or w.dtype not in self.ops
            or not 1 <= len(x) <= 8
            or not 1 <= len(w) <= 32768
            or not 1 <= w.shape[1] <= 32768
            or w.shape[1] % 16
        ):
            raise ValueError(
                "expected contiguous FP32 inputs and BF16 bits or FP32 weights, K divisible by 16, 1–8 rows"
            )
        y = np.empty((len(x), len(w)), dtype=np.float32)
        if self.ops[w.dtype](
            w.ctypes.data, x.ctypes.data, y.ctypes.data, len(w), w.shape[1], len(x)
        ):
            raise ValueError("unsupported dimensions")
        return y

    def worker(self, slot, jobs, store, x, partial):
        for expert, pairs in jobs:
            if len(pairs) == 1:
                i, k = pairs[0]
                z = x[i : i + 1]
            else:
                rows, indices = zip(*pairs)
                z = x[list(rows)]
            if isinstance(store, Packed):
                a, b = (w[expert] for w in store.packed)
            else:
                a, b = store.unpack(expert, slot)
            gate, up = np.split(self.mm(z, a), 2, axis=-1)
            gelu = (
                0.5
                * gate
                * (
                    1.0
                    + np.tanh(
                        np.float32(0.7978845608028654)
                        * gate
                        * (1.0 + 0.044715 * gate * gate)
                    )
                )
            )
            y = self.mm(gelu * up, b)
            if len(pairs) == 1:
                partial[i, k] = y[0]
            else:
                partial[rows, indices] = y
