"""Time close controls with each team implementation, using fixed MedGemma replay."""

import bench  # isort: skip

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import a_cache
import b_group
import depth_replay as replay
import numpy as np
from jit_kernel import JIT, product
from native import Packed
from numba import __version__ as numba_version

import c_parallel
import controls
import core

PRIMARY = (
    "serial_direct",
    "lru_direct",
    "a_cache",
    "group",
    "b_group",
    "combined",
    "c_numpy1",
    "c_numpy2",
    "jit1",
    "jit2",
    "jit_fused1",
    "jit_fused2",
)
CONCURRENT = (
    "serial_direct",
    "lru_direct",
    "a_lfu",
    "a_cache",
    "group",
    "b_group",
    "b_sorted",
)
CASES = 4
REPEATS = 5


def solve_direct(case, store):
    """Project one assignment at a time with the same direct loop as B."""
    output = np.empty_like(case.x)
    partial = np.empty((*case.ids.shape[1:], case.x.shape[-1]), dtype=np.float32)
    for step, (x, ids, gates) in enumerate(case):
        for row, assignments in enumerate(ids):
            for k, expert in enumerate(assignments):
                partial[row, k] = core.project(x[row], store.unpack(int(expert), 0))
        output[step] = core.reduce_slots(partial, gates)
    return output


def solve_aging_lfu(case, store):
    """Run A's traversal and eviction policy with only the switch disabled."""
    policy = a_cache.CachePolicy(store.capacity, adaptive=False)
    output = np.empty_like(case.x)
    for step, (x, ids, gates) in enumerate(case):
        policy.begin_step(step)
        partial = np.empty((*ids.shape, x.shape[-1]), dtype=np.float32)
        for row, k in np.ndindex(ids.shape):
            expert = int(ids[row, k])
            slot, hit = policy.access(expert)
            weights = store.view(slot) if hit else store.unpack(expert, slot)
            partial[row, k] = core.project(x[row], weights)
        output[step] = core.reduce_slots(partial, gates)
    return output


def workloads(layer, routes, vectors, scales):
    decode = []
    scenarios = []
    for case in range(CASES):
        prefill = replay.make_case(routes, vectors, scales, (case, 0, layer))
        single = replay.make_case(routes, vectors, scales, (case, 1, layer))
        scenarios.extend(
            (("prefill", case, prefill, PRIMARY), ("decode", case, single, PRIMARY))
        )
        decode.append(single[0])
    concurrent = core.freeze(
        core.Case(
            np.concatenate([case.x for case in decode], axis=1),
            np.concatenate([case.ids for case in decode], axis=1),
            np.concatenate([case.gates for case in decode], axis=1),
        )
    )
    scenarios.append(("decode4", 0, [concurrent], CONCURRENT))
    return scenarios


def route_counts(cases):
    assignments = groups = b_expansions = direct = sorted_steps = same_routes = 0
    for case in cases:
        for _, ids, _ in case:
            distinct = np.unique(ids).size
            assignments += ids.size
            groups += distinct
            if not b_group.should_group(ids, b_group.MIN_REUSE):
                direct += 1
                b_expansions += ids.size
            elif (ids == ids[0]).all():
                same_routes += 1
                b_expansions += distinct
            else:
                sorted_steps += 1
                b_expansions += distinct
    return assignments, groups, b_expansions, direct, sorted_steps, same_routes


def verify_sources(root):
    scripts = Path(__file__).resolve().parent
    known = json.loads((scripts / "trace-hashes.json").read_text())
    for name, expected in known.items():
        path = (
            scripts / name
            if name
            in ("depth_replay.py", "route_analysis.py", "a_cache.py", "b_group.py")
            else root / name
        )
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"Unexpected digest: {name}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if revision != "1a39ff9e56375be188eac11900ecf7ba53c51f78":
        raise RuntimeError(f"Unexpected checkout: {revision}")
    with Path(__file__).open("rb") as stream:
        return known, revision, hashlib.file_digest(stream, "sha256").hexdigest()


def write_layer(log, phases, layer, methods, store, rng):
    for phase, case, cases, chosen in phases:
        # Keep the original numerical reference independent of the timed direct control.
        oracle = [controls.serial(part, store) for part in cases]
        assignments, groups, b_count, direct, sorted_steps, same_routes = route_counts(
            cases
        )
        expected = {
            "serial_direct": assignments,
            "group": groups,
            "b_group": b_count,
            "b_sorted": groups,
            "c_numpy1": groups,
            "c_numpy2": groups,
            "jit1": groups,
            "jit2": groups,
            "jit_fused1": 0,
            "jit_fused2": 0,
        }
        order = list(chosen)
        for rep in range(REPEATS + 1):
            rng.shuffle(order)
            for name in order:
                solver, backing, workers = methods[name]
                os.environ["MOE_WORKERS"] = str(workers)
                store.reset()
                signatures = len(product.signatures)
                start = perf_counter_ns()
                result = [solver(part, backing) for part in cases]
                elapsed = (perf_counter_ns() - start) / 1e6
                if rep and len(product.signatures) != signatures:
                    raise RuntimeError("Unexpected compilation inside timed call")
                error = max(
                    bench.validate(a, b) for a, b in zip(result, oracle, strict=True)
                )
                expanded = sum(store.counts)
                if name in expected and expanded != expected[name]:
                    raise ValueError(
                        f"Unexpected expansion count for {name}: {expanded}"
                    )
                if rep:
                    log.writerow(
                        (
                            layer,
                            case,
                            phase,
                            rep,
                            name,
                            elapsed,
                            expanded,
                            error,
                            assignments,
                            groups,
                            direct,
                            sorted_steps,
                            same_routes,
                        )
                    )


def main(root, out):
    if sys.platform == "win32":
        from run_benchmark import snapshot
    else:
        snapshot = replay.power_snapshot

    hashes, revision, script_hash = verify_sources(root)
    config = np.show_config(mode="dicts")
    info = {
        "snapshots": [snapshot()],
        "layers": replay.LAYERS,
        "primary": PRIMARY,
        "concurrent": CONCURRENT,
        "repeat": REPEATS,
        "seed": 2869,
        "slot_budget": 8,
        "worker_counts": [1, 2],
        "schedule": "round_robin",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numba": numba_version,
        "numpy_blas_build": config["Build Dependencies"]["blas"]["name"],
        "blas_pools": [
            {k: v for k, v in p.items() if k != "filepath"}
            for p in bench.threadpool_info()
        ],
        "revision": revision,
        "input_hashes": hashes,
        "runner_sha256": script_hash,
        "source": "Input activations from full IQ2_M inference with original BF16 weight banks",
    }
    routes = replay.analyze(root)
    vectors = replay.available_inputs(root / "vectors.bin")
    out.mkdir(exist_ok=False)
    os.environ["MOE_SCHEDULE"] = "round_robin"
    jit = JIT()

    def solve_jit(case, store):
        return c_parallel.solve_with(case, store, jit.worker)

    rng = random.Random(info["seed"])
    with (
        np.load(root / "scales.npz") as scales,
        (out / "raw.csv").open("w", newline="") as stream,
    ):
        log = csv.writer(stream)
        log.writerow(
            (
                "layer",
                "case",
                "phase",
                "rep",
                "method",
                "ms",
                "expanded",
                "max_error",
                "assignments",
                "groups",
                "b_direct_steps",
                "b_sorted_steps",
                "b_shared_steps",
            )
        )
        for layer in replay.LAYERS:
            banks, hashes = replay.weights_at(root, layer)
            info[f"weights_{layer}"] = hashes
            store = core.Store(banks, 8)
            raw = Packed(banks, 8)
            methods = {
                "serial_direct": (solve_direct, store, 1),
                "lru_direct": (a_cache.solve_lru, store, 1),
                "a_lfu": (solve_aging_lfu, store, 1),
                "a_cache": (a_cache.solve, store, 1),
                "group": (controls.group, store, 1),
                "b_group": (b_group.solve, store, 1),
                "b_sorted": (b_group.solve_sorted, store, 1),
                "combined": (controls.combined, store, 1),
                "c_numpy1": (c_parallel.solve, store, 1),
                "c_numpy2": (c_parallel.solve, store, 2),
                "jit1": (solve_jit, store, 1),
                "jit2": (solve_jit, store, 2),
                "jit_fused1": (solve_jit, raw, 1),
                "jit_fused2": (solve_jit, raw, 2),
            }
            phases = workloads(layer, routes, vectors, scales[str(layer)])
            rng.shuffle(phases)
            write_layer(log, phases, layer, methods, store, rng)
            stream.flush()
            info["snapshots"].append(snapshot())
            (out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
            print("Timing complete on layer", layer, flush=True)
            del phases, methods, raw, store, banks
    print("All controls complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with bench.threadpool_limits(limits=1, user_api="blas"):
        main(args.trace_root, args.out)
