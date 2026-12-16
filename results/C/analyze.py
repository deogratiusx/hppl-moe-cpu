"""Aggregate runs and plot speedup, efficiency and worker imbalance."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
config = json.loads((root / "environment.json").read_text())["args"]
if not (root / "DONE").exists():
    raise ValueError("Incomplete benchmark")


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


data = read("measurements.csv")
tasks = read("tasks.csv")
schedules = {"round_robin": "Round robin", "balanced": "Balanced"}
threads = [1, 2, 4, 8]
records = []
for workload in config["workload"]:
    for batch in config["batch"]:
        rows = [
            r for r in data if r["workload"] == workload and int(r["batch"]) == batch
        ]
        assert len({r["expanded"] for r in rows}) == 1
        times = {}
        for method in config["methods"]:
            values = [float(r["wall_ms"]) for r in rows if r["method"] == method]
            assert len(values) == config["repeat"]
            times[method] = np.percentile(values, [25, 50, 75])
        for schedule in schedules:
            base = times[schedule + "-1"][1]
            for p in threads:
                method = f"{schedule}-{p}"
                q1, wall, q3 = times[method]
                cpu = np.median(
                    [float(r["cpu_ms"]) for r in rows if r["method"] == method]
                )
                profile = [
                    r
                    for r in tasks
                    if r["workload"] == workload
                    and int(r["batch"]) == batch
                    and r["schedule"] == schedule
                    and int(r["p"]) == p
                ]
                ms = np.array([float(r["task_ms"]) for r in profile]).reshape(
                    3, p, config["steps"]
                )
                imbalance = np.median(ms.max(axis=1) / ms.mean(axis=1) - 1)
                if p == 1:
                    total = np.array(
                        [float(r["solve_ms"]) for r in profile[:: config["steps"]]]
                    )
                    serial = np.median(1 - ms.sum(axis=(1, 2)) / total)
                records.append(
                    {
                        "workload": workload,
                        "batch": batch,
                        "schedule": schedule,
                        "p": p,
                        "median_ms": wall,
                        "q1_ms": q1,
                        "q3_ms": q3,
                        "speedup": base / wall,
                        "efficiency": base / wall / p,
                        "vs_group": times["group"][1] / wall,
                        "cpu_per_wall": cpu / wall,
                        "task_ms_per_group": ms.sum()
                        / sum(int(r["groups"]) for r in profile),
                        "imbalance": imbalance,
                        "serial_fraction": serial,
                        "amdahl": 1 / (serial + (1 - serial) / p),
                    }
                )
with (root / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow(
            {
                k: round(float(v), 5) if isinstance(v, np.floating) else v
                for k, v in row.items()
            }
        )

fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, sharey="row")
for col, (load, title) in enumerate(
    zip(config["workload"], ["Distinct prompts", "Half shared", "Shared prefix"])
):
    axes[0, col].set_title(title, pad=12, weight="bold")
    for policy, color, marker in zip(schedules, ["#225892", "#bd4819"], ["o", "s"]):
        selected = [
            r
            for r in records
            if r["workload"] == load and r["schedule"] == policy and r["batch"] == 8
        ]
        base = selected[0]["median_ms"]
        for i, k in enumerate(["speedup", "efficiency"]):
            ax = axes[i, col]
            y = np.array([r[k] for r in selected])
            div = 1 if i == 0 else np.array(threads)
            lo, hi = [
                base / np.array([r[q] for r in selected]) / div
                for q in ["q3_ms", "q1_ms"]
            ]
            ax.fill_between(range(4), lo, hi, color=color, alpha=0.12)
            ax.plot(
                range(4), y, marker=marker, color=color, label=schedules[policy], lw=2
            )
    for ax in axes[:, col]:
        ax.axhline(1, color="#85909b", ls="--", lw=1)
        ax.set_xticks(range(4), threads)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1, col].set_xlabel("Worker threads")
axes[0, 0].set_ylabel("Speedup   T1 / Tp")
axes[1, 0].set_ylabel("Efficiency   T1 / (p Tp)")
axes[1, 0].set_ylim(bottom=0)
fig.suptitle(
    "MedGemma 2  ·  Layer 0 expert scheduling on CPU",
    x=0.06,
    ha="left",
    weight="bold",
    fontsize=16,
)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False
)
fig.text(
    0.06,
    0.03,
    "Batch 8   /   6 steps   /   7 repeats   ·   Each policy uses its own one-worker median. Shading varies Tp over its interquartile range.",
    fontsize=10,
)
fig.tight_layout(rect=(0.02, 0.06, 1, 0.95))
fig.savefig(root / "scaling.png", dpi=165)
