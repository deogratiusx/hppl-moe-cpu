"""Paired timing on fixed depths with BF16 weights and replayed routes/vectors."""

import bench  # isort: skip
import argparse
import csv
import hashlib
import json
import os
import random
import struct
import subprocess
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import a_cache
import b_group
import numpy as np
from jit_kernel import JIT, product
from native import Packed
from route_analysis import analyze

import c_parallel
import controls
import core
from source import MED_DIR, MED_REV

LAYERS = (0, 7, 14, 22, 29)
METHODS = ("lru", "a_cache", "group", "b_group", "c_numpy2", "jit2", "jit_fused2")


def available_inputs(path):
    data = defaultdict(dict)
    with path.open("rb") as stream:
        while header := stream.read(24):
            if len(header) != 24:
                raise ValueError("Incomplete vector header")
            case, phase, layer, pos, kind, n = struct.unpack("<6i", header)
            if (kind, n) not in ((1, 2816), (2, 8)) or layer not in LAYERS:
                raise ValueError("Unexpected recorded tensor")
            item = data[case, phase, layer].get(pos, {})
            if kind in item:
                raise ValueError("Duplicate observation")
            buf = stream.read(n * 4)
            if len(buf) != n * 4:
                raise ValueError("Incomplete vector")
            f = np.frombuffer(buf, dtype="<f4")
            if not np.isfinite(f).all():
                raise ValueError("Nonfinite recorded vector")
            item[kind] = f
            data[case, phase, layer][pos] = item
    return data


def power_snapshot():
    args = ["pmset", "-g", "batt"]
    power = subprocess.check_output(args, text=True).splitlines()[0]
    policy = subprocess.check_output(["pmset", "-g"], text=True)
    saver = next((x for x in policy.splitlines() if "lowpowermode" in x), "")
    if "AC Power" not in power or saver.split()[-1:] != ["0"]:
        raise RuntimeError("Run on AC power with Low Power Mode off")
    return {"power": power, "lowpower": saver, "load": os.getloadavg()}


def weights_at(root, layer):
    path = MED_DIR if layer == 0 else root / "banks" / str(layer)
    manifest = path / ("checksums.json" if layer == 0 else "expert-hashes.json")
    hashes = json.loads(manifest.read_text())
    if hashes["revision"] != MED_REV or (layer and hashes["layer"] != layer):
        raise ValueError("Unexpected model revision or layer")
    for name in ("gate_up_proj", "down_proj"):
        with (path / (name + ".bin")).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[name]:
                raise ValueError(f"Checksum mismatch: layer={layer} bank={name}")
    return core.map_banks(path), hashes


def make_case(routes, vectors, scale, key):
    _, p, _ = key
    ids = routes[key]
    obs = vectors[key]
    if p == 0:
        middle = len(ids) // 16 * 8
        end = len(ids) // 8 * 8
        ordered = (
            list(range(16, 32))
            + list(range(middle, middle + 16))
            + list(range(end - 16, end))
        )
    else:
        ordered = list(range(24))
    n = 8 if p == 0 else 1
    if len(set(ordered)) != len(ordered) or any(
        set(obs[pos]) != {1, 2} for pos in ordered
    ):
        raise ValueError(f"Incomplete or overlapping windows {key}")
    which = ids[ordered]
    x = np.stack([obs[pos][1] for pos in ordered])
    normalized = np.stack([obs[pos][2] for pos in ordered])
    np.testing.assert_allclose(normalized.sum(axis=1), 1, rtol=1e-4, atol=1e-4)
    gates = normalized * scale[which]
    x = x.reshape(-1, n, 2816)
    which = which.reshape(-1, n, 8)
    gates = gates.reshape(-1, n, 8)
    windows = (slice(0, 2), slice(2, 4), slice(4, 6)) if p == 0 else (slice(None),)
    return [core.freeze(core.Case(x[w], which[w], gates[w])) for w in windows]


def main(root, out):
    info = {
        "snapshots": [power_snapshot()],
        "layers": LAYERS,
        "methods": METHODS,
        "numpy": np.__version__,
        "workers_c": 2,
        "slots": 8,
        "repeat": 5,
        "provenance": "Activations and routing from full IQ2_M inference; original BF16 banks for replay",
    }
    routes = analyze(root)
    vectors = available_inputs(root / "vectors.bin")
    out.mkdir(exist_ok=False)
    scales = np.load(root / "scales.npz")
    os.environ.update(MOE_WORKERS="2", MOE_SCHEDULE="round_robin")
    jit = JIT()
    rng = random.Random(2869)
    with (out / "raw.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(
            ["layer", "case", "phase", "rep", "method", "ms", "expanded", "max_error"]
        )
        for layer in LAYERS:
            banks, hashes = weights_at(root, layer)
            info[f"weights_{layer}"] = hashes
            store = core.Store(banks, 8)
            raw = Packed(banks, 8)
            methods = {
                "lru": (controls.lru, store),
                "a_cache": (a_cache.solve, store),
                "group": (controls.group, store),
                "b_group": (b_group.solve, store),
                "c_numpy2": (c_parallel.solve, store),
                "jit2": (
                    lambda case, store: c_parallel.solve_with(case, store, jit.worker),
                    store,
                ),
                "jit_fused2": (
                    lambda case, store: c_parallel.solve_with(case, store, jit.worker),
                    raw,
                ),
            }
            scenarios = [(sample, p) for sample in range(4) for p in (0, 1)]
            rng.shuffle(scenarios)
            for sample, p in scenarios:
                cases = make_case(
                    routes, vectors, scales[str(layer)], (sample, p, layer)
                )
                oracle = [controls.serial(case, store) for case in cases]
                configs = list(METHODS)
                for rep in range(6):
                    rng.shuffle(configs)
                    for name in configs:
                        solver, backing = methods[name]
                        store.reset()
                        signatures = len(product.signatures)
                        start = perf_counter_ns()
                        result = [solver(case, backing) for case in cases]
                        ms = (perf_counter_ns() - start) / 1e6
                        if rep and len(product.signatures) != signatures:
                            raise RuntimeError("Unexpected timed compilation")
                        error = max(
                            bench.validate(a, b)
                            for a, b in zip(result, oracle, strict=True)
                        )
                        if rep:
                            log.writerow(
                                [
                                    layer,
                                    sample,
                                    ("prefill", "decode")[p],
                                    rep,
                                    name,
                                    ms,
                                    sum(store.counts),
                                    error,
                                ]
                            )
                stream.flush()
            info["snapshots"].append(power_snapshot())
            (out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
            print("Timing complete on layer", layer, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with bench.threadpool_limits(limits=1, user_api="blas"):
        main(args.trace_root, args.out)
