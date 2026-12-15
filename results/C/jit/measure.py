import bench  # isort: skip

# set thread limits before NumPy
import csv
import json
import os
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import llvmlite
import numba
import numpy as np
from jit_kernel import JIT, product
from native import Kernel, Packed

import c_parallel as c
import core
from weights import sha


def snapshot():
    state = {"utc": datetime.now(UTC).isoformat(), "load": os.getloadavg()}
    if sys.platform == "darwin":

        def cmd(*args):
            return subprocess.check_output(args, text=True).strip()

        state.update(
            cpu=cmd("sysctl", "-n", "machdep.cpu.brand_string"),
            power=cmd("pmset", "-g", "batt").splitlines()[0],
            lowpower=next(
                (
                    l.strip()
                    for l in cmd("pmset", "-g").splitlines()
                    if "lowpowermode" in l
                ),
                "",
            ),
            thermal=cmd("pmset", "-g", "therm"),
            swap=cmd("sysctl", "vm.swapusage"),
        )
        if "AC Power" not in state["power"] or state["lowpower"].split()[-1:] != ["0"]:
            raise RuntimeError("need AC and low power mode off")
    elif sys.platform == "linux":
        state.update(
            cpu=next(
                (
                    l
                    for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if "model name" in l
                ),
                "",
            ),
            affinity=len(os.sched_getaffinity(0)),
        )
        for name in ["cpu.max", "memory.max"]:
            path = Path("/sys/fs/cgroup") / name
            if path.exists():
                state[name] = path.read_text().strip()
    return state


def main(library, out):
    out.mkdir(parents=True, exist_ok=False)
    root, hashes = bench.verify_files("medgemma")
    packed = core.load_weights("medgemma")
    kernel = Kernel(library)
    jit = JIT()
    handlers = {
        "numpy": c.run_batch,
        "jit": jit.worker,
        "jit_fused": jit.worker,
        "separate": kernel.worker,
        "fused": kernel.worker,
    }
    snapshots = [snapshot()]
    store = core.Store(packed, 8)
    raw = Packed(packed)
    os.environ["MOE_SCHEDULE"] = "round_robin"
    with np.load(root / "oracle.npz") as f:
        gold = f["values"]
    here = Path(__file__).parent
    meta = dict(  # noqa: C408
        snapshots=snapshots,
        numba=numba.__version__,
        llvmlite=llvmlite.__version__,
        model=hashes,
        python=platform.python_version(),
        numpy=np.__version__,
        machine=platform.machine(),
        os=platform.platform(),
        sources={
            p.name: sha(p)
            for p in [
                here.parent / "neon" / "kernel.cpp",
                here / "jit_kernel.py",
                here.parent / "neon" / "native.py",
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
            "seed workload batch rep method p wall_ms cpu_ms error groups".split()  # noqa: SIM905
        )
        for seed in [301, 702]:
            rng = random.Random(seed)
            for w, B in [("mixed", 8), ("mixed", 1), ("shared", 8)]:
                data = core.replay(w, B, 12, "dev", root)
                case = core.freeze(core.Case(data.x[6:], data.ids[6:], data.gates[6:]))
                ref = gold[core.selection(w, B, 12, "dev")].swapaxes(0, 1)[6:]
                groups = sum(len(np.unique(ids)) for ids in case.ids)
                cfg = [(alg, p) for alg in handlers for p in [1, 2, 4, 8]]
                for rep in range(8):
                    rng.shuffle(cfg)
                    for alg, p in cfg:
                        os.environ["MOE_WORKERS"] = str(p)
                        store.reset()
                        st = raw if alg in ("fused", "jit_fused") else store
                        worker = handlers[alg]
                        before = len(product.signatures)
                        cpu = process_time_ns()
                        t = perf_counter_ns()
                        y = c.solve_with(case, st, worker)
                        ms = (perf_counter_ns() - t) / 1e6
                        cpu = (process_time_ns() - cpu) / 1e6
                        err = bench.validate(y, ref)
                        if rep and len(product.signatures) != before:
                            raise RuntimeError("JIT inside timed run")
                        if sum(store.counts) != (
                            0 if alg in ("fused", "jit_fused") else groups
                        ):
                            raise RuntimeError("unexpected unpack count")
                        if rep:
                            log.writerow(
                                [seed, w, B, rep, alg, p, ms, cpu, err, groups]
                            )
                    f.flush()
                snapshots.append(snapshot())
                meta["signatures"] = [str(v) for v in product.signatures]
                (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
                print(seed, w, B, flush=True)


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        main(sys.argv[1], Path(sys.argv[2]))
