"""Summarise one completed run. Compare matched measurements within this run only."""

import csv
import json
import statistics
import sys
from pathlib import Path
from collections import defaultdict


def summarize(folder):
    if not (folder / "DONE").is_file():
        raise ValueError(f"{folder} is incomplete")
    settings = json.loads((folder / "environment.json").read_text())["args"]
    samples = defaultdict(list)
    with (folder / "measurements.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            samples[(row["workload"], int(row["batch"]), row["method"])].append(row)
    result = []
    for workload in settings["workload"]:
        for batch in settings["batch"]:

            def rows(method):
                s = samples[workload, batch, method]
                if sorted(int(r["rep"]) for r in s) != list(
                    range(1, settings["repeat"] + 1)
                ):
                    raise ValueError("Missing or repeated timing")
                return s

            methods = settings["methods"]

            def med(method, key):
                return statistics.median(float(r[key]) for r in rows(method))

            times = {m: med(m, "wall_ms") for m in methods}
            controls = ("serial", "lru", "group", "combined")
            strongest = (
                min(controls, key=times.get)
                if all(m in times for m in controls)
                else None
            )
            for m in methods:
                elapsed = times[m]
                result.append(
                    dict(
                        workload=workload,
                        batch=batch,
                        method=m,
                        median_ms=round(elapsed, 4),
                        min_ms=min(float(r["wall_ms"]) for r in rows(m)),
                        max_ms=max(float(r["wall_ms"]) for r in rows(m)),
                        expansions=med(m, "expanded"),
                        vectors_per_s=round(
                            1000 * batch * settings["steps"] / elapsed, 3
                        ),
                        vs_serial=round(times["serial"] / elapsed, 4)
                        if "serial" in times
                        else "",
                        best_control=strongest or "",
                        vs_best=round(times[strongest] / elapsed, 4)
                        if strongest
                        else "",
                        max_abs=max(float(r["max_abs_error"]) for r in rows(m)),
                    )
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
