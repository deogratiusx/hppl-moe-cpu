"""Build a figure from the benchmark summary. Requires matplotlib and NumPy."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    with (folder / "summary.csv").open(newline="") as f:
        data = {(r["workload"], int(r["batch"]), r["method"]): r
                for r in csv.DictReader(f)}
    args = json.loads((folder / "environment.json").read_text())["args"]
    label = {
        "tiny": "tiny · синтетические данные",
        "gemma_routes_synthetic_weights": "Маршруты Gemma 4 · синтетические веса полного размера",
        "medgemma": "MedGemma 2",
        "gemma": "Gemma 4",
    }[args["mode"]]
    cells = [(w, b) for b in [1, 4, 8] for w in ["mixed", "half", "shared"]]
    def values(method, key):
        return np.array([float(data[w, b, method][key]) for w, b in cells])

    times = values("b_group", "median_ms")
    reuse = values("serial", "expansions") / values("group", "expansions")
    speedup = values("b_group", "vs_serial")
    relative = times / values("group", "median_ms")
    navy, muted, teal, blue = "#172d43", "#455d71", "#007969", "#345cb1"
    plt.rcParams.update({"text.color": navy, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": navy, "font.size": 11})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 6.65))
    fig.subplots_adjust(left=.25, right=.96, top=.75, bottom=.17, wspace=.20)
    y = np.arange(len(cells))
    fig.text(.04, .926, "Группировка экспертов на CPU", fontsize=22, weight="bold")
    fig.text(.04, .865, f"{label}   /   dev    •    шагов {args['steps']}    •    повторов {args['repeat']}    •    медианы", fontsize=12, color=muted)
    for ax in (left, right):
        ax.set_yticks(y)
        ax.set_ylim(len(cells)-.42, -.58)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.grid(axis="x", color="#e1e8ec", linewidth=.8)
        ax.set_axisbelow(True)
        for pos in (2.5, 5.5):
            ax.axhline(pos, color="#d3dfe6")
        ax.axvline(1, lw=1.2, color="#607689", ls="--")
    left.set_title("Ускорение к serial  ·  больше лучше", fontsize=12, weight="bold", pad=16, loc="left")
    left.set_yticklabels([f"B={b}    {w:<6}    R={r:.2f}" for (w, b),r in zip(cells,reuse)],
                         fontfamily="DejaVu Sans Mono", fontsize=10)
    left.set_xlim(0, max(3, speedup.max() * 1.23))
    left.barh(y, speedup, color=teal, height=.48)
    for i, value in enumerate(speedup):
        left.text(value+.07, i, f"{value:.2f}×", va="center", fontsize=10, color=teal, weight="bold")
    right.set_title("Время к group  ·  меньше лучше", fontsize=12, weight="bold", pad=16, loc="left")
    right.set_yticklabels([])
    lo, hi = min(.98, relative.min()), max(1.0, relative.max())
    span = hi - lo
    right.set_xlim(lo - .30 * span, hi + .15 * span)
    right.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    right.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    right.hlines(y,relative,1, color="#b5cfea", lw=4)
    right.scatter(relative,y,s=55,color=blue,zorder=3)
    for i,value in enumerate(relative):
        right.text(value-.035*span, i, f"{100*value:.1f}%", ha="right", va="center",
                   fontsize=10, color=blue, weight="bold")
    fig.text(.04,.07,"R = все назначения / сумма числа разных экспертов по шагам. При B=1 алгоритм пропускает сортировку.",fontsize=10.5)
    fig.text(.04,.028,"100% означает равное время с group. Диапазоны повторов приведены в summary.csv.",fontsize=10.5,color=muted)
    fig.savefig(folder / "grouping.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
