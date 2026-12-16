"""Summarise one completed run. Compare matched measurements within this run only."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from math import isfinite
from pathlib import Path


def summarize(folder):
    if not (folder / "DONE").is_file():
        raise ValueError(f"{folder} is incomplete")
    settings = json.loads((folder / "environment.json").read_text())["args"]
    expected = {
        (workload, batch, method, repeat)
        for workload in settings["workload"]
        for batch in settings["batch"]
        for method in settings["methods"]
        for repeat in range(1, settings["repeat"] + 1)
    }
    recorded = set()
    samples = defaultdict(list)
    with (folder / "measurements.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            cell = row["workload"], int(row["batch"]), row["method"]
            key = (*cell, int(row["rep"]))
            if key not in expected or key in recorded:
                raise ValueError(f"Unexpected or repeated measurement: {key}")
            elapsed = float(row["wall_ms"])
            if not isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"Invalid elapsed time: {key}")
            recorded.add(key)
            samples[cell].append(row)
    if recorded != expected:
        raise ValueError(f"Missing measurements: {len(expected - recorded)}")
    methods = settings["methods"]
    controls = ("serial", "lru", "group", "combined")
    result = []
    for workload in settings["workload"]:
        for batch in settings["batch"]:
            times = {
                method: statistics.median(
                    float(row["wall_ms"]) for row in samples[workload, batch, method]
                )
                for method in methods
            }
            best = (
                min(controls, key=times.get)
                if all(m in times for m in controls)
                else None
            )
            for method in methods:
                rows = samples[workload, batch, method]
                elapsed = times[method]
                result.append(
                    {
                        "workload": workload,
                        "batch": batch,
                        "method": method,
                        "median_ms": round(elapsed, 4),
                        "min_ms": min(float(row["wall_ms"]) for row in rows),
                        "max_ms": max(float(row["wall_ms"]) for row in rows),
                        "expansions": statistics.median(
                            int(row["expanded"]) for row in rows
                        ),
                        "vectors_per_s": round(
                            1000 * batch * settings["steps"] / elapsed, 3
                        ),
                        "vs_serial": round(times["serial"] / elapsed, 4)
                        if "serial" in times
                        else "",
                        "best_control": best or "",
                        "vs_best": round(times[best] / elapsed, 4) if best else "",
                        "max_abs": max(float(row["max_abs_error"]) for row in rows),
                    }
                )
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    table = summarize(root)
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(
        "workload B method | ms | expansions | speedup vs serial | vs fastest control"
    )
    for row in table:
        print(
            row["workload"],
            row["batch"],
            row["method"],
            "|",
            row["median_ms"],
            "|",
            row["expansions"],
            "|",
            row["vs_serial"],
            "|",
            row["vs_best"],
        )
