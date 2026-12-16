"""Replay the analysis from CSV, without weights or a Hugging Face account."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARCHIVE = Path(__file__).resolve().parent
BLUE = "#205693"
ORANGE = "#b9471b"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def decisions(folder):
    groups = defaultdict(list)
    for row in read(folder / "steps.csv"):
        groups[row["workload"], int(row["B"]), int(row["position"])].append(row)
    cases = [
        ("mixed", 8),
        ("mixed", 4),
        ("half", 8),
        ("half", 4),
        ("shared", 4),
        ("shared", 8),
        ("mixed", 1),
        ("shared", 1),
    ]
    if set(groups) != {(w, b, t) for w, b in cases for t in range(7, 13)}:
        raise ValueError("Expected all 48 scenario-position pairs")
    summary = []
    differences = []
    for w, b in cases:
        for pos in range(7, 13):
            rows = groups[w, b, pos]
            chosen = int(rows[0]["chosen"])
            if sorted(int(r["rep"]) for r in rows) != list(range(1, 12)) or any(
                int(r["chosen"]) != chosen for r in rows
            ):
                raise ValueError("Missing replicates or inconsistent selection")
            two, eight = (
                [float(r[key]) for r in rows] for key in ("two_ms", "eight_ms")
            )
            a, b8 = median(two), median(eight)
            winner = 2 if a < b8 else 8 if b8 < a else 0
            delta = [100 * (x / y - 1) for x, y in zip(two, eight)]
            if chosen == 2:
                differences.extend(delta)
            summary.append(
                {
                    "workload": w,
                    "batch": b,
                    "position": pos,
                    "chosen": chosen,
                    "median_two_ms": a,
                    "median_eight_ms": b8,
                    "faster": winner,
                    "eight_wins": sum(x > 0 for x in delta),
                    "median_paired_delta_pct": round(median(delta), 5),
                }
            )
    write(folder / "decisions.csv", summary)
    for p in (2, 8):
        print(
            "Chosen",
            p,
            sum(r["chosen"] == p for r in summary),
            "faster",
            sum(r["faster"] == p for r in summary),
        )
    print("Hits", sum(r["chosen"] == r["faster"] for r in summary), "/", len(summary))
    if differences:
        print(
            "When 2 chosen: 8 faster",
            sum(v > 0 for v in differences),
            "/",
            len(differences),
            "median paired penalty (%)",
            round(median(differences), 3),
        )
    return summary


def scaling(folder):
    def selected(filename):
        return [
            r
            for r in read(ARCHIVE.parent / filename)
            if r["workload"] == "mixed" and r["batch"] == "8"
        ]

    tasks = selected("tasks.csv")
    measurements = selected("measurements.csv")
    data = []
    for policy in ("round_robin", "balanced"):
        fractions = []
        for rep in range(3):
            group = [
                r
                for r in tasks
                if r["schedule"] == policy and r["p"] == "1" and int(r["rep"]) == rep
            ]
            if sorted(int(r["step"]) for r in group) != list(range(6)):
                raise ValueError("Incomplete serial profile")
            fractions.append(
                1
                - sum(float(r["task_ms"]) for r in group) / float(group[0]["solve_ms"])
            )
        f = median(fractions)
        for p in (1, 2, 4, 8):
            samples = [
                float(r["wall_ms"])
                for r in measurements
                if r["method"] == f"{policy}-{p}"
            ]
            if len(samples) != 7:
                raise ValueError("Incomplete timing series")
            wall = median(samples)
            if p == 1:
                base = wall
            speedup = base / wall
            data.append(
                {
                    "policy": policy,
                    "p": p,
                    "ms": wall,
                    "external_fraction": f,
                    "idealized": 1 / (f + (1 - f) / p),
                    "observed": speedup,
                    "efficiency": speedup / p,
                    "karp_flatt": (1 / speedup - 1 / p) / (1 - 1 / p) if p > 1 else "",
                }
            )
    write(folder / "scaling.csv", data)
    return data


def plot(folder, steps, scale):
    fig, (ax, grid) = plt.subplots(
        1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1, 1.32]}
    )
    rr = [r for r in scale if r["policy"] == "round_robin"]
    for key, color, label in (
        ("idealized", BLUE, "Idealized Amdahl"),
        ("observed", ORANGE, "Observed"),
    ):
        ax.plot(
            [r["p"] for r in rr],
            [r[key] for r in rr],
            marker="o",
            color=color,
            lw=2,
            label=label,
        )
        ax.text(
            8.2,
            rr[-1][key],
            f"{rr[-1][key]:.2f}×",
            color=color,
            va="center",
            weight="bold",
        )
    ax.set(
        xlim=(0.6, 9.8),
        ylim=(0, 8.6),
        xticks=[1, 2, 4, 8],
        xlabel="Worker limit",
        ylabel="Speedup vs one worker",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Round robin  /  mixed · B8  /  dev 1–6", loc="left", pad=14)
    grid.set_title(
        "Adaptive  /  chosen vs faster task count  /  dev 7–12", loc="left", pad=14
    )
    for i, r in enumerate(steps):
        row, col = divmod(i, 6)
        hit = r["chosen"] == r["faster"]
        grid.add_patch(
            plt.Rectangle(
                (col - 0.48, row - 0.475),
                0.96,
                0.95,
                color="#e4eef7" if hit else "#fbe4d9",
                lw=0,
            )
        )
        text = str(r["chosen"]) if hit else f"{r['chosen']} → {r['faster'] or '='}"
        grid.text(
            col,
            row,
            text,
            ha="center",
            va="center",
            color=BLUE if hit else ORANGE,
            weight="normal" if hit else "bold",
        )
    grid.set(xlim=(-0.5, 5.5), ylim=(7.5, -0.5), xlabel="Token position")
    grid.set_xticks(range(6), range(7, 13))
    grid.set_yticks(range(8), [f"{r['workload']} · B{r['batch']}" for r in steps[::6]])
    grid.spines[:].set_visible(False)
    grid.tick_params(length=0, pad=6)
    fig.suptitle(
        "MedGemma 2    /    Layer 0    /    Apple M5",
        x=0.05,
        ha="left",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.05,
        0.035,
        "Left: median of 7 runs.     Right: 11 pairs per cell in a warm pool. A single number marks agreement. Arrows show chosen → faster.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94), w_pad=3)
    fig.savefig(folder / "review.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=ARCHIVE,
        help="Folder with steps.csv. Scaling uses the original C measurements.",
    )
    path = parser.parse_args().folder
    plot(path, decisions(path), scaling(path))
