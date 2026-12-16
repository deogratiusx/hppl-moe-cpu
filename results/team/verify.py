"""Recompute the headline speedups from raw timings using only Python's standard library."""

import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CASES = [(layer, prompt) for layer in (0, 7, 14, 22, 29) for prompt in range(4)]
METHODS = ("serial_direct", "jit2", "jit_fused2")


def read_timings(path):
    samples = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                row["phase"] not in ("prefill", "decode")
                or row["method"] not in METHODS
            ):
                continue
            key = row["phase"], int(row["layer"]), int(row["case"]), row["method"]
            rep, ms = int(row["rep"]), float(row["ms"])
            if rep in samples[key] or not isfinite(ms) or ms <= 0:
                raise ValueError(f"{path.name}: duplicate or invalid timing for {key}")
            samples[key][rep] = ms
    expected = {
        (phase, layer, prompt, method)
        for phase in ("prefill", "decode")
        for layer, prompt in CASES
        for method in METHODS
    }
    if samples.keys() != expected or any(
        set(v) != {1, 2, 3, 4, 5} for v in samples.values()
    ):
        raise ValueError(f"{path.name}: expected five rounds in every timing cell")
    return {key: median(values.values()) for key, values in samples.items()}


def main():
    with (HERE / "comparisons.csv").open(newline="") as stream:
        published = {
            (r["host"], r["phase"], r["contrast"]): float(r["speedup"])
            for r in csv.DictReader(stream)
        }

    print("CPU    Phase    Baseline        Speedup of two-worker fused Numba")
    for host in ("m5", "ryzen"):
        times = read_timings(HERE / f"{host}-raw.csv")
        for phase in ("prefill", "decode"):
            for baseline, contrast in (
                ("serial_direct", "fusion_vs_serial"),
                ("jit2", "fusion_at_2"),
            ):
                # Match on input and layer before combining the 20 time ratios.
                ratios = [
                    times[phase, layer, prompt, baseline]
                    / times[phase, layer, prompt, "jit_fused2"]
                    for layer, prompt in CASES
                ]
                speedup = median(ratios)
                if not isclose(
                    speedup, published[host, phase, contrast], rel_tol=1e-10
                ):
                    raise ValueError(f"Mismatch for {host} {phase} {contrast}")
                print(f"{host:6} {phase:8} {baseline:15} {speedup:.2f}x")


if __name__ == "__main__":
    main()
