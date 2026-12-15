"""CPU diagnostics. Run from repository root with PYTHONPATH=. in a fresh process."""

import csv
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
from threadpoolctl import threadpool_info

import c_parallel as c
from core import Store, load_weights, replay, selection
from source import MED_DIR

THREADS = (1, 2, 4, 8)
MIB = 1024**2
LIMITS = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def stream(kind, size, workers, repeats):
    # Total input + output footprint stays fixed as workers change.
    shift = kind == "expand"
    n = size // (6 if shift else 8) // workers
    src = np.full((workers, n), 3, np.uint16 if shift else np.uint32)
    dst = np.zeros((workers, n), np.uint32)
    loops = max(1, 128 * MIB // size)

    def run(j):
        a, b = src[j], dst[j]
        for _ in range(loops):
            if shift:
                np.left_shift(a, 16, dtype=np.uint32, out=b)
            else:
                np.copyto(b, a)

    with ThreadPoolExecutor(workers) as pool:
        for rep in range(repeats + 1):
            start = perf_counter_ns()
            if workers == 1:
                run(0)
            else:
                list(pool.map(run, range(workers)))
            seconds = (perf_counter_ns() - start) * 1e-9
            if rep:
                yield [
                    kind,
                    size,
                    workers,
                    loops,
                    rep,
                    (src.nbytes + dst.nbytes) * loops / seconds / 1e9,
                ]
    np.testing.assert_equal(dst, 3 << 16 if shift else 3)


def memory(folder):
    with (folder / "memory.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["kernel", "target_bytes", "workers", "passes", "rep", "logical_GB_s"]
        )
        sizes = [2**i for i in range(15, 29)]
        configs = [
            (k, size, p)
            for k in ("copy", "expand")
            for size in sizes
            for p in (THREADS if size == 256 * MIB else (1,))
        ]
        random.Random(43).shuffle(configs)
        for args in configs:
            writer.writerows(stream(*args, 7))


def child():
    # Keep bench.py out of this process: it sets every BLAS limit to one.
    case = replay("mixed", 8, 6, "dev", MED_DIR)
    store = Store(load_weights("medgemma"), 8)
    with np.load(MED_DIR / "oracle.npz") as archive:
        gold = archive["values"][selection("mixed", 8, 6, "dev")].swapaxes(0, 1)
    groups = sum(len(np.unique(ids)) for ids in case.ids)
    a = np.full((2048, 2048), 1 / 64, np.float32)
    b = np.empty_like(a)
    os.environ["MOE_SCHEDULE"] = "round_robin"
    out = []
    for rep in range(4):
        order = [0, *THREADS]
        random.Random(50 + rep).shuffle(order)
        for p in order:
            os.environ["MOE_WORKERS"] = str(p)
            store.reset()
            cpu = process_time_ns()
            start = perf_counter_ns()
            if p:
                result = c.solve(case, store)
            else:
                np.matmul(a, a, out=b)
            wall = (perf_counter_ns() - start) / 1e6
            cpu = (process_time_ns() - cpu) / 1e6
            if p:
                np.testing.assert_allclose(
                    result, gold, atol=2e-5, rtol=2e-5, equal_nan=False
                )
                assert sum(store.counts) == groups
            else:
                np.testing.assert_equal(b, 0.5)
            if rep:
                out.append(
                    ["moe" if p else "gemm2048", p or 1, rep, wall, cpu, cpu / wall]
                )
    print(json.dumps(out))


def main(folder):
    import bench

    bench.verify_files("medgemma")
    folder.mkdir(parents=True, exist_ok=False)
    info = {
        "numpy": np.__version__,
        "blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
        "pools": [x["internal_api"] for x in threadpool_info()],
        "cpu_count": os.cpu_count(),
    }
    if sys.platform == "darwin":
        for key in ["machdep.cpu.brand_string", "hw.memsize"] + [
            f"hw.perflevel{i}.{k}"
            for i in (0, 1)
            for k in ("name", "physicalcpu", "l1dcachesize", "l2cachesize", "cpusperl2")
        ]:
            info[key] = subprocess.getoutput("sysctl -n " + key)
    (folder / "hardware.json").write_text(json.dumps(info, indent=2))
    memory(folder)
    print("Memory complete", flush=True)
    with (folder / "blas.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "round",
                "requested",
                "kernel",
                "outer",
                "rep",
                "wall_ms",
                "cpu_ms",
                "cpu_wall",
            ]
        )
        for block in range(3):
            limits = ["1", "2", "4", "auto"]
            random.Random(73 + block).shuffle(limits)
            for limit in limits:
                env = os.environ.copy()
                for key in LIMITS:
                    env.pop(key, None)
                    if limit != "auto":
                        env[key] = limit
                raw = subprocess.check_output(
                    [sys.executable, __file__, "--child"], env=env, text=True
                )
                writer.writerows([block, limit, *row] for row in json.loads(raw))
                f.flush()
                print(block, limit, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child()
    else:
        main(Path(sys.argv[1]))
