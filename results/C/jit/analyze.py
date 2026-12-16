import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def comparisons(rows, d):
    # Stratified resampling of entire shuffled rounds, preserving paired inputs.
    rng = np.random.default_rng(928)
    indices = np.hstack([rng.integers(7, size=(10000, 7)) + shift for shift in (0, 7)])
    values = {
        (
            x["workload"],
            x["batch"],
            x["method"],
            int(x["p"]),
            x["seed"],
            str(x["rep"]),
        ): float(x["wall_ms"])
        for x in rows
    }
    with (d / "ratios.csv").open("w") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(
            [
                "workload",
                "batch",
                "numerator",
                "denominator",
                "p",
                "ratio",
                "low95",
                "high95",
            ]
        )
        for w, b in [("mixed", "8"), ("mixed", "1"), ("shared", "8")]:
            for a, z in [
                ("numpy", "jit_fused"),
                ("jit", "jit_fused"),
                ("numpy", "fused"),
                ("separate", "fused"),
                ("jit_fused", "fused"),
            ]:

                def times(m, w=w, b=b):
                    return np.array(
                        [
                            [
                                values[w, b, m, p, seed, str(r)]
                                for seed in ("301", "702")
                                for r in range(1, 8)
                            ]
                            for p in (1, 2, 4, 8)
                        ]
                    )

                x, y = times(a), times(z)

                def ratio(xx, yy):
                    first, second = [np.median(v, axis=-1) for v in (xx, yy)]
                    return np.concatenate(
                        [
                            first / second,
                            np.expand_dims(first.min(axis=0) / second.min(axis=0), 0),
                        ]
                    )

                point = ratio(x, y)
                lo, hi = np.percentile(
                    ratio(x[:, indices], y[:, indices]), [2.5, 97.5], axis=1
                )
                for p, val, l, h in zip([1, 2, 4, 8, "best"], point, lo, hi):
                    log.writerow(
                        [w, b, a, z, p, round(val, 4), round(l, 4), round(h, 4)]
                    )


def main(d):
    rows = list(csv.DictReader((d / "raw.csv").open()))
    methods = ["numpy", "jit", "jit_fused", "separate", "fused"]
    ps = [1, 2, 4, 8]
    tab = {}
    if len(rows) != 840:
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
    comparisons(rows, d)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for m, label, color in zip(
        methods,
        ["NumPy", "Numba copy", "Numba fused", "C++ copy", "C++ fused"],
        ["#33455d", "#d68146", "#ae3516", "#5ca9ab", "#006a60"],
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
    fig.legend(loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle(
        "MedGemma 2   /   Layer 0 experts   ·   8 mixed inputs   ·   Median and IQR",
        fontsize=13,
    )
    fig.savefig(d / "scaling.png", dpi=170)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
