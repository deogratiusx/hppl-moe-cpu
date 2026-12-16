"""Two CPU specializations of the same dot product."""

import numpy as np
from numba import njit

if __package__:
    from ..neon.native import Kernel
else:  # Standalone scripts in the original benchmark directory.
    from native import Kernel


@njit(inline="always")
def widen(v):
    # BF16 stores the upper 16 bits of FP32. Reinterpret the bits after shifting.
    bits = np.uint32(np.uint32(v) << 16)
    return bits.view(np.float32)


@njit(nogil=True, fastmath={"reassoc", "contract"})
def product(x, w):
    # The item size is constant for each Numba specialization.
    packed = w.itemsize == 2
    out = np.empty((x.shape[0], w.shape[0]), dtype=np.float32)
    for i in range(w.shape[0]):
        for b in range(x.shape[0]):
            total = np.float32(0)
            for j in range(w.shape[1]):
                # Widen on use for packed weights. FP32 weights are already expanded.
                value = widen(w[i, j]) if packed else np.float32(w[i, j])
                total += value * x[b, j]
            out[b, i] = total
    return out


class JIT(Kernel):
    """Reuse the native worker's grouping, activation and output scatter."""

    def __init__(self):
        pass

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
            or w.dtype not in (np.uint16, np.float32)
            or not 1 <= len(x) <= 8
            or w.shape[1] % 16
            or min(w.shape) < 1
        ):
            raise ValueError("invalid matrix inputs")
        return product(x, w)
