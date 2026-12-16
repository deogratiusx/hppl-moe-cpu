"""Common CPU benchmark. Start this script as a fresh Python process."""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
import csv
import importlib
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import controls
from core import Store, load_weights, replay, selection, tiny
from source import CACHE, GEMMA, MED_DIR, MED_REV, MEDGEMMA, REV, ROOT
from weights import SPECS, sha

ATOL = 2e-5
RTOL = 2e-5
CONTROLS = {
    "serial": controls.serial,
    "lru": controls.lru,
    "group": controls.group,
    "combined": controls.combined,
}
TEAM = ("a_cache", "b_group", "c_parallel")
JIT_METHODS = ("jit_copy", "jit_fused")


def prepare_methods(names, store):
    """Bind each solver to its weight source before starting any timers."""
    methods = {}
    if set(names).intersection(JIT_METHODS):
        try:
            from results.C.jit.jit_kernel import JIT
        except ModuleNotFoundError as exc:
            if exc.name != "numba":
                raise
            raise SystemExit("Install Numba with: python -m pip install numba") from exc
        from c_parallel import solve_with
        from results.C.neon.native import Packed

        # Both variants run the same worker. Only the weight representation changes.
        jit = partial(solve_with, worker=JIT().worker)
        packed = Packed(store.packed, store.capacity)

    for name in names:
        if name in JIT_METHODS:
            methods[name] = (jit, packed if name == "jit_fused" else store)
        elif name in CONTROLS:
            methods[name] = (CONTROLS[name], store)
        else:
            methods[name] = (importlib.import_module(name).solve, store)
    return methods


def verify_files(mode):
    medical = mode == "medgemma"
    root = MED_DIR if medical else ROOT
    bank = root if medical else CACHE
    command = "prepare_medgemma.py" if medical else "weights.py"
    manifest = root / "checksums.json"
    if not manifest.exists():
        raise ValueError(f"Prepare {mode} first with python {command}")
    expected = json.loads(manifest.read_text())
    if medical and (expected.get("repo"), expected.get("revision")) != (
        MEDGEMMA,
        MED_REV,
    ):
        raise ValueError("Incorrect MedGemma revision")
    for key in (*SPECS, "trace.npz", "oracle.npz"):
        p = bank / (key + ".bin") if key in SPECS else root / key
        if key not in expected or not p.is_file() or sha(p) != expected[key]:
            raise ValueError(f"Check file {p}. Run python {command} for missing files.")
    return root, expected


def validate(y, gold):
    if not isinstance(y, np.ndarray) or y.shape != gold.shape or y.dtype != np.float32:
        raise ValueError("Expected FP32 with the same shape as the inputs.")
    if not np.isfinite(y).all():
        raise ValueError("Non-finite result")
    np.testing.assert_allclose(y, gold, rtol=RTOL, atol=ATOL, equal_nan=False)
    return float(np.max(np.abs(y - gold)))


def peak_rss():
    if sys.platform not in ("darwin", "linux"):
        return ""
    import resource

    factor = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor / 2**20


def describe(args):
    try:
        version = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        version = "archive"
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    if sys.platform == "darwin":
        try:
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            cpu = cpu or platform.machine()
    return {
        "args": vars(args),
        "revision": version,
        "cpu": cpu,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas_requested_threads": 1,
        "parallel": {
            "workers_requested": os.environ.get("MOE_WORKERS", "8"),
            "schedule": os.environ.get("MOE_SCHEDULE", "round_robin"),
        }
        if any(name in args.methods for name in ("c_parallel", *JIT_METHODS))
        else None,
        "blas": [
            {k: v for k, v in item.items() if k != "filepath"}
            for item in threadpool_info()
        ],
        "atol": ATOL,
        "rtol": RTOL,
    }


def run(args):
    if args.mode != "tiny":
        root, hashes = verify_files(args.mode)
        oracle = np.load(root / "oracle.npz", allow_pickle=False)["values"]
    packed = load_weights(args.mode)
    store = Store(packed, args.slots)
    methods = prepare_methods(args.methods, store)
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    details = describe(args)
    if args.mode != "tiny":
        repo, revision = (
            (MEDGEMMA, MED_REV) if args.mode == "medgemma" else (GEMMA, REV)
        )
        details["model"] = {**hashes, "repo": repo, "revision": revision}
    details["slot_mib"] = store.size_bytes / args.slots / 2**20
    details["scripts"] = {f.name: sha(f) for f in ROOT.glob("*.py")}
    if set(args.methods).intersection(JIT_METHODS):
        import numba

        details["numba"] = numba.__version__
        for path in ("results/C/jit/jit_kernel.py", "results/C/neon/native.py"):
            details["scripts"][path] = sha(ROOT / path)
    (folder / "environment.json").write_text(json.dumps(details, indent=2))
    fields = [
        "mode",
        "split",
        "workload",
        "batch",
        "steps",
        "slots",
        "method",
        "rep",
        "wall_ms",
        "cpu_ms",
        "expanded",
        "max_abs_error",
        "process_peak_mib",
        "token_vectors_per_s",
    ]
    with (folder / "measurements.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        for workload in args.workload:
            for batch in args.batch:
                if args.mode != "tiny":
                    case = replay(workload, batch, args.steps, args.split, root)
                    gold = oracle[
                        selection(workload, batch, args.steps, args.split)
                    ].swapaxes(0, 1)
                else:
                    case = tiny(workload, batch, args.steps, args.split)
                    gold = controls.serial(case, store)
                timings = {name: [] for name in methods}
                names = list(methods)
                for rep in range(args.repeat + 1):
                    random.Random(305 + rep).shuffle(names)
                    for name in names:
                        solve, weights = methods[name]
                        store.reset()
                        c = time.process_time_ns()
                        t = time.perf_counter_ns()
                        answer = solve(case, weights)
                        seconds = (time.perf_counter_ns() - t) / 1e9
                        cpu_ms = (time.process_time_ns() - c) / 1e6
                        error = validate(answer, gold)
                        if rep:
                            writer.writerow(
                                [
                                    args.mode,
                                    args.split,
                                    workload,
                                    batch,
                                    args.steps,
                                    args.slots,
                                    name,
                                    rep,
                                    seconds * 1e3,
                                    cpu_ms,
                                    sum(store.counts),
                                    error,
                                    peak_rss(),
                                    args.steps * batch / seconds,
                                ]
                            )
                            out.flush()
                            timings[name].append(seconds * 1e3)
                print(
                    workload,
                    batch,
                    "median ms",
                    {k: round(statistics.median(v), 3) for k, v in timings.items()},
                    flush=True,
                )
    (folder / "DONE").write_text("All measured arrays passed validation.\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Time the routed expert branch and check every output.",
        epilog="Include serial for speedup plots. Each method gets one discarded warm-up.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--out",
        required=True,
        default=argparse.SUPPRESS,
        help="New directory for measurements",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=os.getenv("MOE_WORKERS", "8"),
        help="Worker limit for c_parallel and Numba, capped by --slots",
    )
    p.add_argument(
        "--mode",
        choices=("tiny", "gemma", "medgemma"),
        default="tiny",
        help="Synthetic weights (tiny) or a prepared layer-zero replay",
    )
    p.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="Development or held-out inputs",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        metavar="METHOD",
        choices=[*CONTROLS, *TEAM, *JIT_METHODS],
        default=list(CONTROLS),
        help=(
            "Controls: serial, lru, group, combined. Team: a_cache, b_group, c_parallel. "
            "Numba: jit_copy expands to FP32, jit_fused converts on use."
        ),
    )
    p.add_argument(
        "--workload",
        nargs="+",
        choices=["mixed", "half", "shared"],
        default=["mixed", "half", "shared"],
        help="Distinct inputs, half with a shared prefix, or all sharing a prefix",
    )
    p.add_argument(
        "--batch",
        nargs="+",
        type=int,
        choices=[1, 4, 8],
        default=[1, 8],
        help="Token vectors per step",
    )
    p.add_argument(
        "--steps",
        type=int,
        choices=range(1, 13),
        default=6,
        help="Consecutive steps per call",
    )
    p.add_argument(
        "--slots",
        type=int,
        choices=[4, 8, 16, 32],
        default=8,
        help="FP32 expert slots shared across workers",
    )
    p.add_argument("--repeat", type=int, default=5, help="Measured rounds per setting")
    args = p.parse_args()
    if Path(args.out).exists():
        p.error(f"{args.out} already exists. Choose a new --out directory.")
    if args.workers < 1:
        p.error("--workers must be positive")
    os.environ["MOE_WORKERS"] = str(args.workers)
    if args.repeat < 1 or any(
        len(set(items)) != len(items)
        for items in (args.methods, args.batch, args.workload)
    ):
        p.error(
            "Use positive repetitions and unique methods, batch sizes and workloads."
        )
    with threadpool_limits(limits=1, user_api="blas"):
        run(args)
