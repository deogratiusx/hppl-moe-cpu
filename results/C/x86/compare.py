"""Verify paired experimental design and compare the two CPU sessions."""

import csv
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MAC = HERE.parent / "jit"
PLATFORMS = {"Apple M5": MAC, "Colab Xeon": HERE}
METHODS = {
    "numpy": "NumPy",
    "jit": "Numba copy",
    "jit_fused": "Numba fused",
    "separate": "C++ copy",
    "fused": "C++ fused",
}
PS = (1, 2, 4, 8)
SCENARIOS = (("mixed", 8), ("mixed", 1), ("shared", 8))


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def audit():
    meta = [
        json.loads((folder / "environment.json").read_text())
        for folder in PLATFORMS.values()
    ]
    for name in ("model", "numpy", "numba", "llvmlite"):
        if meta[0][name] != meta[1][name]:
            raise ValueError(name)
    for name in ("measure.py", "native.py", "jit_kernel.py", "c_parallel.py"):
        if meta[0]["sources"][name] != meta[1]["sources"][name]:
            raise ValueError(name)
    for filename, count in [("raw.csv", 840), ("schedules.csv", 140)]:
        designs = []
        for folder in PLATFORMS.values():
            rows = read(folder / filename)
            keys = [
                tuple(
                    (k, v)
                    for k, v in r.items()
                    if k not in ("ms", "wall_ms", "cpu_ms", "error")
                )
                for r in rows
            ]
            if len(keys) != count or len(set(keys)) != count:
                raise ValueError(filename)
            designs.append(keys)
            print(
                folder.name,
                filename,
                count,
                "max abs error",
                max(float(r["error"]) for r in rows),
            )
        if designs[0] != designs[1]:
            raise ValueError("Unpaired order or groups")


def main():
    audit()
    values = {}
    for host, folder in PLATFORMS.items():
        for row in read(folder / "summary.csv"):
            if row["seed"] == "both":
                values[
                    host,
                    row["workload"],
                    int(row["batch"]),
                    row["method"],
                    int(row["p"]),
                ] = float(row["ms"])
    with (HERE / "comparison.csv").open("w") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(
            [
                "workload",
                "batch",
                "host",
                "method",
                "ms1",
                "ms2",
                "ms4",
                "ms8",
                "best_p",
                "best_ms",
                "speedup_vs_best_numpy",
                "speedup_vs_numpy_p2",
            ]
        )
        for w, b in SCENARIOS:
            for host in PLATFORMS:
                base = [values[host, w, b, "numpy", p] for p in PS]
                for m in METHODS:
                    times = [values[host, w, b, m, p] for p in PS]
                    best = min(times)
                    log.writerow(
                        [
                            w,
                            b,
                            host,
                            m,
                            *times,
                            PS[times.index(best)],
                            best,
                            round(min(base) / best, 4),
                            round(base[1] / times[1], 4),
                        ]
                    )
    with (HERE / "policies.csv").open("w") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(["host", "method", "policy", "median_ms"])
        for host, folder in PLATFORMS.items():
            rows = read(folder / "schedules.csv")
            for m, s in sorted({(r["method"], r["schedule"]) for r in rows}):
                log.writerow(
                    [
                        host,
                        m,
                        s,
                        round(
                            median(
                                float(r["ms"])
                                for r in rows
                                if r["method"] == m and r["schedule"] == s
                            ),
                            4,
                        ),
                    ]
                )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), layout="constrained")
    for ax, host in zip(axes, PLATFORMS):
        for m, color in zip(
            METHODS, ["#33455d", "#d68146", "#ae3516", "#5ca9ab", "#006a60"]
        ):
            y = [values[host, "mixed", 8, m, p] for p in PS]
            ax.plot(
                np.arange(4),
                y,
                marker="o",
                lw=2.2,
                color=color,
                label=METHODS[m] if ax == axes[0] else None,
            )
        ax.set(
            xticks=range(4),
            xticklabels=PS,
            xlabel="Python workers",
            ylabel="Median time (ms)",
            ylim=(0, None),
        )
        ax.set_title(
            host + ("   /   AC power" if ax == axes[0] else "   /   2 logical CPUs"),
            loc="left",
        )
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if ax == axes[1]:
            ax.axvspan(1.5, 3.12, color="#8996a5", alpha=0.13)
    fig.suptitle(
        "MedGemma 2   /   Layer 0 experts   ·   8 mixed inputs, 6 steps   ·   Independent time scales"
    )
    fig.legend(loc="outside lower center", ncols=5, frameon=False)
    fig.savefig(HERE / "comparison.png", dpi=170)


if __name__ == "__main__":
    main()
