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
        if "c_parallel" in args.methods
        else None,
        "blas": [
            {k: v for k, v in item.items() if k != "filepath"}
            for item in threadpool_info()
        ],
        "atol": ATOL,
        "rtol": RTOL,
    }


def run(args):
    methods = {
        name: CONTROLS[name]
        if name in CONTROLS
        else importlib.import_module(name).solve
        for name in args.methods
    }
    if args.mode != "tiny":
        root, hashes = verify_files(args.mode)
        oracle = np.load(root / "oracle.npz", allow_pickle=False)["values"]
    packed = load_weights(args.mode)
    store = Store(packed, args.slots)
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
                        store.reset()
                        c = time.process_time_ns()
                        t = time.perf_counter_ns()
                        answer = methods[name](case, store)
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
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("tiny", "gemma", "medgemma"), default="tiny")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument(
        "--methods", nargs="+", choices=[*CONTROLS, *TEAM], default=list(CONTROLS)
    )
    p.add_argument(
        "--workload",
        nargs="+",
        choices=["mixed", "half", "shared"],
        default=["mixed", "half", "shared"],
    )
    p.add_argument("--batch", nargs="+", type=int, choices=[1, 4, 8], default=[1, 8])
    p.add_argument("--steps", type=int, choices=range(1, 13), default=6)
    p.add_argument("--slots", type=int, choices=[4, 8, 16, 32], default=8)
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    if args.repeat < 1 or any(
        len(set(items)) != len(items)
        for items in (args.methods, args.batch, args.workload)
    ):
        p.error(
            "Use positive repetitions and unique methods, batch sizes and workloads."
        )
    with threadpool_limits(limits=1, user_api="blas"):
        run(args)
