"""Regenerate the diagnostics and paired comparison from archived CSV files."""

import csv
import sys
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "diagnostics"


def read(name, n):
    with (root / name).open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(f"{name}: expected {n} measurements")
    return rows


def med(rows, metric, **filters):
    return median(
        float(r[metric])
        for r in rows
        if all(r[k] == str(v) for k, v in filters.items())
    )


def clean(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


memory = read("memory.csv", 238)
blas = read("blas.csv", 180)
comparison = read("comparison.csv", 560)
blue, orange, green = "#215998", "#c65119", "#007568"
fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.6))
sizes = np.arange(15, 29)
threads = [1, 2, 4, 8]
for kernel, color, label in [("copy", blue, "Copy"), ("expand", orange, "BF16 → FP32")]:
    a.plot(
        2.0 ** (sizes - 20),
        [
            med(memory, "logical_GB_s", kernel=kernel, target_bytes=2**i, workers=1)
            for i in sizes
        ],
        "-o",
        ms=4,
        color=color,
        label=label,
    )
    b.plot(
        range(4),
        [
            med(memory, "logical_GB_s", kernel=kernel, target_bytes=2**28, workers=p)
            for p in threads
        ],
        "-o",
        color=color,
    )
a.set_xscale("log", base=2)
a.set_xticks(
    [0.0625, 0.25, 1, 4, 16, 64, 256], ["1/16", "1/4", "1", "4", "16", "64", "256"]
)
a.axvspan(6, 16, color="#92a8bd", alpha=0.2)
a.legend(frameon=False, loc="lower center", ncol=2, fontsize=9)
a.set_ylim(bottom=0)
b.set_xticks(range(4), threads)
b.set_ylim(bottom=0)
clean(a, "Working set · 1 worker", "Input + output (MiB)", "Logical GB/s")
clean(b, "Streaming · 256 MiB", "Workers", "Logical GB/s")
matrix = np.array(
    [
        [
            med(blas, "wall_ms", outer=p, kernel="moe", requested=k)
            for k in ("1", "2", "4", "auto")
        ]
        for p in threads
    ]
)
c.imshow(matrix, cmap="Blues", aspect="auto", vmin=110, vmax=185)
for (i, j), v in np.ndenumerate(matrix):
    c.text(
        j,
        i,
        f"{v:.1f}",
        ha="center",
        va="center",
        color="white" if v > 155 else "#132d43",
    )
c.set_xticks(range(4), ["1", "2", "4", "auto"])
c.set_yticks(range(4), threads)
c.set_xlabel("Requested BLAS limit")
c.set_ylabel("Outer workers")
c.set_title("MedGemma 2 · median ms", loc="left", weight="bold", pad=12)
fig.suptitle(
    "Apple M5   /   memory and threading", x=0.06, ha="left", fontsize=16, weight="bold"
)
fig.text(
    0.06,
    0.03,
    "Shaded band spans cluster L2 sizes (6 and 16 MiB). Logical rates count payload bytes. Model timing uses six steps and eight distinct prompts.",
    fontsize=10,
)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(root / "hardware.png", dpi=160)
plt.close(fig)

summary = []
for w, batch in dict.fromkeys((r["workload"], r["batch"]) for r in comparison):
    scenario = [r for r in comparison if r["workload"] == w and r["batch"] == batch]
    assert len({r["expanded"] for r in scenario}) == 1
    for policy, cap in sorted({(r["policy"], r["cap"]) for r in scenario}):
        rows = [r for r in scenario if r["policy"] == policy and r["cap"] == cap]
        assert len(rows) == 7 and len({r["step_workers"] for r in rows}) == 1
        q1, t, q3 = np.percentile([float(r["wall_ms"]) for r in rows], [25, 50, 75])
        summary.append(
            {
                "workload": w,
                "batch": batch,
                "policy": policy,
                "cap": cap,
                "median_ms": t,
                "q1": q1,
                "q3": q3,
                "cpu_ms": med(rows, "cpu_ms"),
                "workers": rows[0]["step_workers"],
            }
        )
with (root / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
policies = ["round_robin", "balanced", "adaptive"]
labels = []
for ax, metric, title in zip(
    axes, ["median_ms", "cpu_ms"], ["Elapsed time", "Process CPU time"]
):
    for i, (policy, color, label) in enumerate(
        zip(policies, [blue, orange, green], ["Round robin", "Balanced", "Adaptive"])
    ):
        rows = [r for r in summary if r["policy"] == policy and r["cap"] == "8"]
        y = np.arange(len(rows)) + (i - 1) * 0.21
        ax.barh(y, [r[metric] for r in rows], height=0.19, color=color, label=label)
        if metric == "median_ms":
            ax.hlines(
                y,
                [r["q1"] for r in rows],
                [r["q3"] for r in rows],
                color="#172738",
                lw=1.6,
            )
    labels = [r["workload"] + " · B" + r["batch"] for r in rows]
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xlabel("Median ms per six steps")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
axes[0].invert_yaxis()
fig.suptitle(
    "MedGemma 2   /   Layer 0   /   CPU", x=0.04, ha="left", weight="bold", fontsize=16
)
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False
)
fig.text(
    0.04,
    0.03,
    "Apple M5    ·    dev positions 7–12    ·    8-worker cap    ·    7 repeats    ·    dark lines show elapsed-time quartiles",
)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(root / "comparison.png", dpi=160)
