import os
import sys

import numpy as np

import bench
import c_parallel as c
import controls
import core

if __package__:
    from ..neon.native import Kernel, Packed
    from .jit_kernel import JIT
else:
    from jit_kernel import JIT
    from native import Kernel, Packed


def check(kernel):
    rng = np.random.default_rng(501)
    for k in [16, 64, 704, 2816]:
        w = core.as_bf16(rng.normal(size=(27, k)).astype("f") / 10)
        fp = (w.astype(np.uint32) << 16).view("f")
        for b in range(1, 9):
            x = rng.standard_normal((b, k), dtype=np.float32)
            y = kernel.mm(x, w)
            bench.validate(kernel.mm(x, fp), x @ fp.T)
            bench.validate(y, x @ fp.T)
    for bad_x, bad_w in [
        (x[:, :15], w[:, :15]),
        (x[:, ::-1], w),
        (x, w.astype(float)),
        (x[:0], w),
        (x, w[:, :16].copy()),
        (x[:, :15].copy(), w[:, :15].copy()),
    ]:
        try:
            kernel.mm(bad_x, bad_w)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")

    packed = core.load_weights("tiny")
    store = core.Store(packed, 8)
    raw = Packed(packed)
    count = 0
    for workload in ["mixed", "half", "shared"]:
        for batch in [1, 4, 8]:
            case = core.tiny(workload, batch, 6, "dev")
            ref = controls.group(case, store)
            for policy in ["balanced", "round_robin", "adaptive"]:
                os.environ["MOE_SCHEDULE"] = policy
                for p in (1, 2, 4, 8):
                    os.environ["MOE_WORKERS"] = str(p)
                    for _ in range(3):
                        a = c.solve_with(case, store, kernel.worker)
                        b = c.solve_with(case, raw, kernel.worker)
                        bench.validate(a, ref)
                        bench.validate(b, ref)
                        count += 1
    print(count, "tiny pairs passed; 32 matrix pairs and 6 invalid calls passed")


if __name__ == "__main__":
    check(JIT())
    if len(sys.argv) > 1:
        check(Kernel(sys.argv[1]))
