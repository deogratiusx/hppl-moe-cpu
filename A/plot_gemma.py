"""Rebuild Task A figures and summaries from the Apple M4 Gemma dev runs."""

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "mac_gemma"
METHODS = {
    "lru": "LRU",
    "lru_direct": "Direct LRU",
    "lfu_4": "Aging LFU (4)",
    "adaptive_4": "Adaptive Aging LFU (4)",
}
COLORS = {
    "lru": "#666666",
    "lru_direct": "#997700",
    "lfu_4": "#4379a8",
    "adaptive_4": "#00796b",
}


def read_run(name):
    with (DATA / name / "measurements.csv").open() as f:
        return list(csv.DictReader(f))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["slots"]), r["workload"], int(r["batch"]), r["method"])].append(r)
    result = {}
    for key, rs in groups.items():
        times = [float(r["wall_ms"]) for r in rs]
        misses = {int(r["expanded"]) for r in rs}
        assert len(misses) == 1
        n = int(rs[0]["steps"]) * key[2] * 8
        m = misses.pop()
        result[key] = (
            st.median(times),
            min(times),
            max(times),
            m,
            100 * (1 - m / n),
            len(rs),
        )
    return result


def write_summary(out, name, s):
    with (out / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "slots",
                "memory_mib",
                "workload",
                "batch",
                "method",
                "median_ms",
                "min_ms",
                "max_ms",
                "expanded",
                "hit_rate_pct",
                "repeat",
                "speedup_vs_lru",
                "speedup_vs_direct_lru",
            ]
        )
        for (c, load, b, m), v in sorted(s.items()):
            w.writerow(
                [
                    c,
                    c * 22.6875,
                    load,
                    b,
                    m,
                    *v,
                    s[(c, load, b, "lru")][0] / v[0],
                    s[(c, load, b, "lru_direct")][0] / v[0],
                ]
            )


def plot(s, kind, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    cs = [4, 8, 16]
    mem = [c * 22.6875 for c in cs]
    for ax, (load, b) in zip(
        axes.flat, [("mixed", 1), ("mixed", 8), ("shared", 1), ("shared", 8)]
    ):
        for m, label in METHODS.items():
            if kind == "hit_rate" and m == "lru_direct":
                continue  # identical counts
            vals = [
                s[c, load, b, m][4]
                if kind == "hit_rate"
                else s[c, load, b, "lru"][0] / s[c, load, b, m][0]
                for c in cs
            ]
            ax.plot(mem, vals, "o-", label=label, color=COLORS[m], lw=2)
        ax.set_title(f"{load.capitalize()}, B={b}")
        ax.grid(alpha=0.22)
        ax.set_xticks(mem, ["90.75", "181.5", "363"])
        if kind == "hit_rate":
            ax.set_ylim(0, 100)
            ax.set_ylabel("Hit rate (%)")
        else:
            ax.set_ylabel("Speedup vs LRU (×)")
            ax.axhline(1, color="0.8", ls="--", lw=1)
    for ax in axes[-1]:
        ax.set_xlabel("FP32 slot budget (MiB)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Gemma 4 dev • Apple M4 • 12 steps • 3 repeats", fontsize=14)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out / f"gemma_{kind}.png", dpi=180)
    plt.close(fig)


def confirm(rows, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, load in zip(axs, ["mixed", "shared"]):
        for m, label in METHODS.items():
            rr = sorted(
                [r for r in rows if r["workload"] == load and r["method"] == m],
                key=lambda r: int(r["rep"]),
            )
            ax.plot(
                [int(r["rep"]) for r in rr],
                [float(r["wall_ms"]) for r in rr],
                "o-",
                label=label,
                color=COLORS[m],
            )
        ax.set_title(load.capitalize())
        ax.set_xlabel("Repeat")
        ax.set_ylabel("Wall time (ms)")
        ax.grid(alpha=0.2)
    fig.legend(
        *axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.suptitle("Gemma 4 dev • 8 slots • B=8 • confirmation")
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    fig.savefig(out / "gemma_confirmation.png", dpi=180)
    plt.close(fig)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    sweep = summarize(
        [row for slots in (4, 8, 16) for row in read_run(f"sweep_gemma{slots}")]
    )
    write_summary(out, "sweep_summary.csv", sweep)
    plot(sweep, "hit_rate", out)
    plot(sweep, "speedup", out)
    confirmation = read_run("gemma_confirm8")
    write_summary(out, "confirmation_summary.csv", summarize(confirmation))
    confirm(confirmation, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/a-gemma-figures"))
    main(parser.parse_args().out)
