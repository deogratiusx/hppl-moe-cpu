"""Audit and summarize the shared-prefix and mixed-prefix control experiment."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

METHODS = ("lru_direct", "a_lfu", "a_cache", "group", "b_group", "b_sorted")
KEYS = {
    (w, m, rep) for w in ("mixed", "shared") for m in METHODS for rep in range(1, 6)
}
COUNTERS = (
    "expanded",
    "assignments",
    "groups",
    "a_lru_steps",
    "b_direct_steps",
    "b_sorted_steps",
    "b_shared_steps",
)


def main(root):
    data = {}
    conditions = {}
    for host in ("m5", "ryzen"):
        with (root / f"{host}-patterns.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        indexed = {(r["workload"], r["method"], int(r["rep"])): r for r in rows}
        if len(rows) != len(KEYS) or indexed.keys() != KEYS:
            raise ValueError(f"{host}: incomplete pattern benchmark")
        data[host] = indexed
        env = json.loads((root / f"{host}-patterns-environment.json").read_text())
        checks = env.pop("power")
        if len(checks) != 3:
            raise ValueError(f"{host}: power verification incomplete")
        for power in checks:
            if host == "m5":
                ok = (
                    "AC Power" in power["power"]
                    and power["lowpower"].split()[-1] == "0"
                )
            else:
                ok = power["power"] == "AC" and not power["battery_saver"]
            if not ok:
                raise ValueError(f"{host}: unexpected power state {power}")
        conditions[host] = env
    if conditions["m5"] != conditions["ryzen"]:
        raise ValueError("Different MedGemma inputs or setup")
    for key in KEYS:
        if [data["m5"][key][k] for k in COUNTERS] != [
            data["ryzen"][key][k] for k in COUNTERS
        ]:
            raise ValueError(f"Different counts at {key}")
    with (root / "patterns-summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ("host", "workload", "method", "median_ms", "min_ms", "max_ms", *COUNTERS)
        )
        for host, rows in data.items():
            for workload in ("mixed", "shared"):
                for method in METHODS:
                    experiments = [rows[workload, method, rep] for rep in range(1, 6)]
                    timings = [float(r["ms"]) for r in experiments]
                    values = {tuple(int(r[k]) for k in COUNTERS) for r in experiments}
                    if len(values) != 1:
                        raise ValueError("Counters varied on identical work")
                    writer.writerow(
                        (
                            host,
                            workload,
                            method,
                            median(timings),
                            min(timings),
                            max(timings),
                            *values.pop(),
                        )
                    )
            max_err = max(float(r["max_error"]) for r in rows.values())
            print(f"{host}: all 60 matched measurements, max error {max_err:.9g}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
