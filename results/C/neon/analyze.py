import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(d):
    rows = list(csv.DictReader((d / "raw.csv").open()))
    methods = ["numpy", "separate", "fused"]
    ps = [1, 2, 4, 8]
    tab = {}
    if len(rows) != 504:
        raise ValueError("expected two complete series")
    with (d / "summary.csv").open("w") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "workload",
                "batch",
                "method",
                "p",
                "q25",
                "ms",
                "q75",
                "speedup",
                "efficiency",
                "cpu_ms",
                "max_error",
            ]
        )
        for seed in ["301", "702", "both"]:
            for w, b in [("mixed", "8"), ("mixed", "1"), ("shared", "8")]:
                for m in methods:
                    for p in ps:
                        r = [
                            x
                            for x in rows
                            if (seed == "both" or x["seed"] == seed)
                            and (x["workload"], x["batch"], x["method"], int(x["p"]))
                            == (w, b, m, p)
                        ]
                        keys = {(x["seed"], x["rep"]) for x in r}
                        if len(keys) != (14 if seed == "both" else 7):
                            raise ValueError("incomplete")
                        lo, ms, hi = np.percentile(
                            [float(x["wall_ms"]) for x in r], [25, 50, 75]
                        )
                        if p == 1:
                            base = ms
                        s = base / ms
                        out.writerow(
                            [
                                seed,
                                w,
                                b,
                                m,
                                p,
                                *[
                                    round(v, 5)
                                    for v in (
                                        lo,
                                        ms,
                                        hi,
                                        s,
                                        s / p,
                                        np.median([float(x["cpu_ms"]) for x in r]),
                                    )
                                ],
                                max(float(x["error"]) for x in r),
                            ]
                        )
                        if seed == "both" and (w, b) == ("mixed", "8"):
                            tab[m, p] = (lo, ms, hi, s)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for m, label, color in zip(
        methods,
        ["NumPy", "NEON + full copy", "NEON fused"],
        ["#485671", "#b65a15", "#007869"],
    ):
        lo, y, hi, s = np.array([tab[m, p] for p in ps]).T
        axes[0].errorbar(
            ps,
            y,
            yerr=[y - lo, hi - y],
            capsize=4,
            color=color,
            marker="o",
            label=label,
            lw=2,
        )
        axes[1].plot(ps, s, color=color, marker="o", lw=2)
    for ax, title in zip(
        axes, ["Time for six steps (ms)", "Speedup relative to own 1 worker"]
    ):
        ax.set(xticks=ps, xlabel="Workers", ylim=(0, None))
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(
        "MedGemma 2   /   Layer 0 experts   ·   Apple M5   ·   8 mixed inputs   ·   Median and IQR",
        fontsize=13,
    )
    fig.savefig(d / "scaling.png", dpi=170)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
