import bench  # set thread limits before NumPy
import csv
import json
import os
import platform
import random
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
from native import Kernel, Packed

import c_parallel as c
import core
from weights import sha


def main(library, out):
    out.mkdir(parents=True, exist_ok=False)
    root, hashes = bench.verify_files("medgemma")
    packed = core.load_weights("medgemma")
    kernel = Kernel(library)
    store = core.Store(packed, 8)
    raw = Packed(packed)
    os.environ["MOE_SCHEDULE"] = "round_robin"
    with np.load(root / "oracle.npz") as f:
        gold = f["values"]
    here = Path(__file__).parent
    meta = dict(
        model=hashes,
        python=platform.python_version(),
        numpy=np.__version__,
        machine=platform.machine(),
        os=platform.mac_ver()[0],
        sources={
            p.name: sha(p)
            for p in [
                here / "kernel.cpp",
                here / "native.py",
                Path(__file__),
                Path(c.__file__),
                Path(library),
            ]
        },
    )
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (out / "raw.csv").open("w") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(
            "seed workload batch rep method p wall_ms cpu_ms error groups".split()
        )
        for seed in [301, 702]:
            rng = random.Random(seed)
            for w, B in [("mixed", 8), ("mixed", 1), ("shared", 8)]:
                data = core.replay(w, B, 12, "dev", root)
                case = core.freeze(core.Case(data.x[6:], data.ids[6:], data.gates[6:]))
                ref = gold[core.selection(w, B, 12, "dev")].swapaxes(0, 1)[6:]
                groups = sum(len(np.unique(ids)) for ids in case.ids)
                cfg = [
                    (alg, p)
                    for alg in ["numpy", "separate", "fused"]
                    for p in [1, 2, 4, 8]
                ]
                for rep in range(8):
                    rng.shuffle(cfg)
                    for alg, p in cfg:
                        os.environ["MOE_WORKERS"] = str(p)
                        store.reset()
                        st = raw if alg == "fused" else store
                        worker = c.run_batch if alg == "numpy" else kernel.worker
                        cpu = process_time_ns()
                        t = perf_counter_ns()
                        y = c.solve_with(case, st, worker)
                        ms = (perf_counter_ns() - t) / 1e6
                        cpu = (process_time_ns() - cpu) / 1e6
                        err = bench.validate(y, ref)
                        if sum(store.counts) != (0 if alg == "fused" else groups):
                            raise RuntimeError("unexpected unpack count")
                        if rep:
                            log.writerow(
                                [seed, w, B, rep, alg, p, ms, cpu, err, groups]
                            )
                    f.flush()
                print(seed, w, B, flush=True)


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        main(sys.argv[1], Path(sys.argv[2]))
