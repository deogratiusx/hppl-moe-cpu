"""Reconstruct paired expert timings and report every result against one control."""

from statistics import median

import numpy as np
from plots import BLUE, DATA, HOSTS, INK, RED, plt, read, save

METHODS = {
    "a_cache": "Adaptive cache",
    "b_group": "Savva’s grouping",
    "c_numpy2": "Grouped NumPy, 2 workers",
    "jit2": "Grouped Numba, full copy",
    "jit_fused2": "Grouped Numba, fused",
}
PHASES = {"prefill": "Input processing", "decode": "Single-token steps"}


def pairs(rows, host, phase, method, control="serial_direct"):
    """Match the two methods on machine, phase, layer and prompt before division."""

    def selected(name):
        cells = {}
        for r in rows:
            if (r["host"], r["phase"], r["method"]) == (host, phase, name):
                key = (int(r["layer"]), int(r["case"]))
                if key in cells:
                    raise ValueError(f"Duplicate measurement for {name} at {key}")
                cells[key] = float(r["median_ms"])
        return cells

    baseline, candidate = selected(control), selected(method)
    expected = {(layer, case) for layer in (0, 7, 14, 22, 29) for case in range(4)}
    if baseline.keys() != expected or candidate.keys() != expected:
        raise ValueError(f"Incomplete {host} {phase} comparison")
    return [baseline[k] / candidate[k] for k in sorted(expected)]


def impact():
    rows = read(DATA / "cell-medians.csv")
    published = read(DATA / "comparisons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.65, 4.0), sharey=True)
    fig.subplots_adjust(left=0.275, right=0.98, bottom=0.2, top=0.765, wspace=0.12)
    for ax, (phase, title) in zip(axes, PHASES.items(), strict=True):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.set_xlim(0.7, 23)
        ax.set_ylim(4.55, -0.55)
        ax.axvline(1, ls="--", color=INK, lw=1)
        ax.yaxis.grid(False)
        ax.set_title(title)
        ax.set_xlabel("Speedup vs serial loop")
        ax.set_yticks(range(len(METHODS)), METHODS.values(), fontsize=13)
        for (host, cpu), offset, color, marker in zip(
            HOSTS.items(), [-0.145, 0.145], [BLUE, RED], ["o", "s"], strict=True
        ):
            for i, method in enumerate(METHODS):
                values = pairs(rows, host, phase, method)
                lo, mid, hi = np.percentile(values, [25, 50, 75])
                ax.errorbar(
                    mid,
                    i + offset,
                    xerr=[[mid - lo], [hi - mid]],
                    fmt=marker,
                    color=color,
                    ms=6,
                    capsize=4,
                    lw=2,
                    label=cpu if i == 0 else None,
                )
                if method == "jit_fused2":
                    ax.text(
                        mid * 0.77,
                        i + offset,
                        f"{mid:.2f}×",
                        ha="right",
                        va="center",
                        color=color,
                        fontsize=11.5,
                        weight="bold",
                    )
            for contrast, method, control in [
                ("fusion_vs_serial", "jit_fused2", "serial_direct"),
                ("group_with_lru_vs_group", "combined", "group"),
            ]:
                check = [
                    float(r["speedup"])
                    for r in published
                    if (r["host"], r["phase"], r["contrast"]) == (host, phase, contrast)
                ]
                np.testing.assert_allclose(
                    check,
                    [median(pairs(rows, host, phase, method, control))],
                    rtol=1e-10,
                )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2)
    save(fig, "impact")


if __name__ == "__main__":
    impact()
