"""Separate follow-up, same six mixed positions, fixed prior calibration."""

import bench  # isort: skip
import csv
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from jit_kernel import JIT
from measure import snapshot
from native import Kernel, Packed

import c_parallel as c
import controls
import core


def main(library, out):
    out.mkdir(parents=True, exist_ok=False)
    snapshots = [snapshot()]
    root, _ = bench.verify_files("medgemma")
    packed = core.load_weights("medgemma")
    store = core.Store(packed, 8)
    raw = Packed(packed)
    handlers = {
        "numpy": c.run_batch,
        "jit_fused": JIT().worker,
        "fused": Kernel(library).worker,
    }
    data = core.replay("mixed", 8, 12, "dev", root)
    case = core.freeze(core.Case(data.x[6:], data.ids[6:], data.gates[6:]))
    with np.load(root / "oracle.npz") as f:
        ref = f["values"][core.selection("mixed", 8, 12, "dev")].swapaxes(0, 1)[6:]
    rng = random.Random(1301)
    cfg = [
        (m, s) for m in handlers for s in ["round_robin", "balanced", "adaptive"]
    ] + [("group", "serial")]
    os.environ["MOE_WORKERS"] = "8"
    with (out / "schedules.csv").open("w") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(["rep", "method", "schedule", "ms", "error"])
        for rep in range(15):
            rng.shuffle(cfg)
            for m, s in cfg:
                os.environ["MOE_SCHEDULE"] = s
                store.reset()
                st = store if m in ("group", "numpy") else raw
                t = perf_counter_ns()
                y = (
                    controls.group(case, store)
                    if m == "group"
                    else c.solve_with(case, st, handlers[m])
                )
                ms = (perf_counter_ns() - t) / 1e6
                err = bench.validate(y, ref)
                if rep:
                    log.writerow([rep, m, s, ms, err])
    snapshots.append(snapshot())
    (out / "schedule_env.json").write_text(json.dumps(snapshots, indent=2) + "\n")


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        main(sys.argv[1], Path(sys.argv[2]))
