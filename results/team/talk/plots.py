"""Reproduce the CPU benchmarks in the talk with Matplotlib and the archived CSVs."""

import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
BLUE, RED, INK = "#165991", "#B84415", "#172C41"
HOSTS = {"m5": "Apple M5", "ryzen": "Ryzen 5 5600U"}
plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 14,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#DCE2E7",
        "grid.linewidth": 0.75,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
    }
)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def time_to_text():
    fig, ax = plt.subplots(figsize=(6, 3.8))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.22, top=0.9)
    rows = read(HERE / "full-model.csv")
    for x, n in enumerate([501, 4096]):
        v = [
            float(r["first_visible_ms"]) / 1000
            for r in rows
            if int(r["prompt_tokens"]) == n
        ]
        ax.scatter([x - 0.07, x, x + 0.07], v, s=58, color=BLUE)
        ax.hlines(median(v), x - 0.18, x + 0.18, color=INK, lw=2)
        ax.text(
            x,
            median(v) + 6,
            f"{median(v):.1f} s",
            ha="center",
            weight="bold",
            fontsize=16,
        )
    ax.set(
        ylim=(0, 100),
        xlim=(-0.48, 1.48),
        ylabel="First visible text (s)",
        xlabel="Input length (tokens)",
    )
    ax.set_xticks([0, 1], ["501", "4,096"])
    ax.xaxis.grid(False)
    save(fig, "wait")


def grouping():
    rows = read(DATA / "held-out/measurements.csv")
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    fig.subplots_adjust(left=0.16, right=0.95, top=0.92, bottom=0.19)
    for method, marker, color, label in [
        ("serial", "o", INK, "Direct loop"),
        ("group", "s", BLUE, "Dictionary"),
        ("b_group", "^", RED, "Stable sort"),
    ]:
        batches = [1, 4, 8]
        values = [
            [
                float(r["wall_ms"])
                for r in rows
                if r["workload"] == "mixed"
                and r["method"] == method
                and int(r["batch"]) == b
            ]
            for b in batches
        ]
        if any(len(v) != 7 for v in values):
            raise ValueError("Expected seven repeats per batch")
        low, mid, high = np.percentile(values, [0, 50, 100], axis=1)
        ax.errorbar(
            batches,
            mid,
            yerr=[mid - low, high - mid],
            color=color,
            marker=marker,
            lw=2.2,
            markersize=10 if method == "group" else 7,
            markerfacecolor="white" if method == "group" else color,
            label=label,
            capsize=5,
            linestyle="--" if method == "b_group" else "-",
        )
    ax.set(
        xticks=batches,
        xlim=(0.5, 8.5),
        ylim=(0, 730),
        xlabel="Inputs per batch",
        ylabel="Time for 12 steps (ms)",
    )
    ax.legend(loc="upper left", fontsize=13)
    save(fig, "grouping")


def scaling():
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.77, bottom=0.2, wspace=0.10)
    for ax, path, cpu in zip(
        axes,
        [DATA.parent / "C/jit/raw.csv", HERE / "ryzen-scaling.csv"],
        HOSTS.values(),
        strict=True,
    ):
        rows = read(path)
        for method, color, marker, label in [
            ("numpy", INK, "o", "NumPy"),
            ("jit", RED, "s", "Numba with copy"),
            ("jit_fused", BLUE, "^", "Numba fused"),
        ]:
            workers = [1, 2, 4, 8]
            times = [
                [
                    float(r["wall_ms"])
                    for r in rows
                    if r["method"] == method
                    and int(r["p"]) == p
                    and r["workload"] == "mixed"
                    and r["batch"] == "8"
                ]
                for p in workers
            ]
            if any(len(v) != 14 for v in times):
                raise ValueError("Expected 14 measurements per worker count")
            ratios = median(times[0]) / np.asarray(times)
            low, high = np.percentile(ratios, [25, 75], axis=1)
            mid = median(times[0]) / np.median(times, axis=1)
            ax.errorbar(
                workers,
                mid,
                yerr=[mid - low, high - mid],
                capsize=4,
                lw=2.2,
                marker=marker,
                color=color,
                label=label,
            )
        ax.set(
            title=cpu,
            xlabel="CPU workers",
            xticks=workers,
            xlim=(0.65, 8.35),
            ylim=(0.6, 3.4),
        )
    axes[0].set_ylabel("Speedup vs one worker")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=14
    )
    save(fig, "scaling")


def depth_plot():
    rows = read(DATA / "paired.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.77, bottom=0.2, wspace=0.1)
    layers = [0, 7, 14, 22, 29]
    for ax, phase, title in zip(
        axes,
        ["prefill", "decode"],
        ["Input processing", "Single-token generation"],
        strict=True,
    ):
        for (host, cpu), color, m in zip(
            HOSTS.items(), [BLUE, RED], ["o", "s"], strict=True
        ):
            values = [
                [
                    float(r["speedup"])
                    for r in rows
                    if r["host"] == host
                    and r["phase"] == phase
                    and r["contrast"] == "fusion_at_2"
                    and int(r["layer"]) == l
                ]
                for l in layers
            ]
            if any(len(v) != 4 for v in values):
                raise ValueError("Expected four prompts per layer")
            low, mid, high = np.percentile(values, [0, 50, 100], axis=1)
            ax.errorbar(
                layers,
                mid,
                yerr=[mid - low, high - mid],
                lw=2.1,
                marker=m,
                color=color,
                label=cpu,
                capsize=5,
            )
        ax.set(
            xticks=layers,
            ylim=(0, 8.5),
            yticks=[0, 2, 4, 6, 8],
            title=title,
            xlabel="Text layer index",
        )
        ax.axhline(1, ls="--", color=INK, lw=1)
    axes[0].set_ylabel("Speedup vs full copy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2)
    save(fig, "speedups")


if __name__ == "__main__":
    time_to_text()
    grouping()
    scaling()
    depth_plot()
