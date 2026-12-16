"""Rebuild the figures for the HPPL talk from the checked-in measurements."""

import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
INK, PURPLE, GREY = "#1B1530", "#7624F2", "#57536A"
PALE, GRID = "#E8DCFC", "#DDDCE4"
HOSTS = {"m5": "Apple M5", "ryzen": "Ryzen 5 5600U"}
plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 16,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GREY,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def time_to_text():
    samples = read(HERE / "full-model.csv")
    times = {}
    for size in (501, 4096):
        group = [
            float(r["first_visible_ms"]) / 1000
            for r in samples
            if int(r["prompt_tokens"]) == size
        ]
        if len(group) != 3:
            raise ValueError(
                f"Expected three full-model measurements for {size} tokens"
            )
        times[size] = median(group)
    fig, ax = plt.subplots(figsize=(7.1, 3.25))
    fig.subplots_adjust(left=0.26, right=0.9, top=0.92, bottom=0.25)
    bars = ax.barh([1, 0], list(times.values()), color=[GREY, PURPLE], height=0.45)
    ax.set_yticks([1, 0], ["501 tokens", "4,096 tokens"])
    ax.set_xticks(range(0, 81, 20))
    ax.set_xlim(0, 94)
    ax.set_xlabel("Seconds to first visible text", labelpad=10)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.bar_label(
        bars, labels=[f"{t:.1f} s" for t in times.values()], padding=6, fontsize=16
    )
    save(fig, "wait")


def speedups(name, methods, phase="prefill"):
    # Each row of paired.csv is a ratio of two medians for the same prompt and layer.
    rows = read(DATA / "paired.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.235, right=0.98, bottom=0.19, top=0.8, wspace=0.15)
    for ax, (host, cpu) in zip(axes, HOSTS.items(), strict=True):
        ax.set_title(cpu, color=INK, fontsize=18, weight="bold", pad=10)
        for i, (metric, label) in enumerate(methods):
            values = [
                float(r["speedup"])
                for r in rows
                if (r["host"], r["phase"], r["contrast"]) == (host, phase, metric)
            ]
            if len(values) != 20:
                raise ValueError(f"Missing comparisons for {metric}")
            mid = median(values)
            y = len(methods) - 1 - i
            color = PURPLE if i == len(methods) - 1 else GREY
            ax.hlines(y, min(values), max(values), color=color, lw=2.5)
            ax.plot(mid, y, "o", markersize=10, color=color)
            ax.annotate(
                f"{mid:.2f}×",
                (mid, y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
                fontsize=16,
            )
        ax.axvline(1, color=GREY, ls="--", zorder=0, lw=1.2)
        ax.set_yticks(range(len(methods)), [label for _, label in reversed(methods)])
        ax.set_ylim(-0.48, len(methods) - 0.34)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        if name == "grouping":
            ax.set_xticks([1, 1.5, 2, 2.5])
            ax.set_xlim(0.7, 2.6)
        else:
            ax.set_xticks([1, 2, 3, 4, 5, 6])
            ax.set_xlim(0.4, 6.5)
    save(fig, name)


def cache():
    counts = {}
    for row in read(DATA / "patterns-summary.csv"):
        key = row["workload"], row["method"]
        n = int(row["expanded"])
        if counts.setdefault(key, n) != n:
            raise ValueError("Cache counters differ between platforms")
    methods = ["lru_direct", "a_lfu", "a_cache"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.55), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.225, right=0.97, bottom=0.18, top=0.81, wspace=0.15)
    for ax, workload, title in zip(
        axes, ("mixed", "shared"), ("Different prompts", "Shared prefix"), strict=True
    ):
        values = [counts[workload, m] for m in methods]
        bars = ax.barh([2, 1, 0], values, height=0.54, color=[GREY, "#ADA1C8", PURPLE])
        ax.bar_label(bars, padding=6, fontsize=16)
        ax.set_title(title, fontsize=18, weight="bold", pad=12)
        ax.set_yticks([2, 1, 0], ["Recency (LRU)", "Frequency", "Adaptive cache"])
        ax.tick_params(length=0, pad=9)
        ax.set_xlim(0, 555)
        ax.set_xticks([0, 200, 400])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
    save(fig, "cache")


def diagram():
    fig = plt.figure(figsize=(11.2, 3.35))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1120), ylim=(335, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, accent=False, size=18, bold=False, align="center"):
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        ha=align,
        va="center",
        color=PURPLE if accent else INK,
        weight="bold" if bold else "regular",
        linespacing=1.3,
    )


def arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "->", "lw": 2, "color": GREY},
    )


def group_example():
    fig, ax = diagram()
    for x, title in [
        (128, "Token order"),
        (540, "Group by expert"),
        (970, "Restore order"),
    ]:
        label(ax, x, 34, title, bold=True)
    for y, token, left, right in [(130, "A", 2, 7), (237, "B", 7, 5)]:
        label(ax, 3, y, f"Token {token}", align="left", size=17)
        for x, e in [(158, left), (231, right)]:
            label(ax, x, y, f"E{e}", e == 7, bold=e == 7)
        label(ax, 970, y, f"E{left}     E{right}", size=18)
    for y, e, tokens in [(102, 2, "A"), (184, 7, "A and B"), (266, 5, "B")]:
        label(ax, 438, y, f"E{e}", e == 7, bold=True)
        label(ax, 613, y, tokens, e == 7, bold=e == 7)
    arrow(ax, (290, 184), (360, 184))
    arrow(ax, (735, 184), (813, 184))
    save(fig, "group-example")


def eviction():
    fig, ax = diagram()
    label(ax, 25, 48, "Requests", bold=True, align="left")
    for x, e in zip([267, 361, 455, 549, 643], [7, 7, 7, 2, 5], strict=True):
        label(ax, x, 48, f"E{e}", e == 7, 22, True)
    label(ax, 741, 48, "Two slots, then E5 arrives", size=16, align="left")
    for y, rule, victim, keep in [
        (152, "Recency", "Evict E7", "E2    E5"),
        (254, "Frequency", "Evict E2", "E7    E5"),
    ]:
        label(ax, 25, y, rule, align="left", bold=True)
        label(ax, 355, y, "E7    E2")
        arrow(ax, (461, y), (555, y))
        label(ax, 680, y, victim, size=17)
        arrow(ax, (789, y), (876, y))
        label(ax, 1000, y, keep, True, bold=True)
    save(fig, "eviction")


def parallelism():
    fig, ax = diagram()
    label(ax, 120, 168, "Expert groups", bold=True)
    for y, worker, groups in [(78, 1, "E2 and E7"), (254, 2, "E5 and E9")]:
        arrow(ax, (240, 168), (342, y))
        label(ax, 450, y, f"Worker {worker}", True, bold=True)
        label(ax, 667, y, groups)
        arrow(ax, (772, y), (862, 168))
    label(ax, 989, 168, "Sum results\nfor each token", bold=True)
    save(fig, "workers")


def weight_path():
    fig, ax = diagram()
    label(ax, 12, 76, "Separate copy", bold=True, align="left")
    label(ax, 12, 241, "Fused loop", bold=True, align="left")
    for y in [76, 241]:
        label(ax, 313, y, "16-bit\nweight")
        arrow(ax, (389, y), (473, y))
        arrow(ax, (802, y), (879, y))
    label(ax, 638, 76, "Write a full\n32-bit matrix")
    label(ax, 638, 241, "Convert one value\nas the loop needs it", True, bold=True)
    label(ax, 1008, 76, "Read back\nand multiply")
    label(ax, 1008, 241, "Multiply\nimmediately", True, bold=True)
    save(fig, "fusion")


def expert_path():
    fig, ax = diagram()
    label(ax, 116, 65, "One token", bold=True)
    label(ax, 530, 65, "Eight selected experts", bold=True)
    label(ax, 993, 65, "One output", bold=True)
    label(ax, 116, 187, "Router")
    arrow(ax, (192, 187), (288, 187))
    for i in range(8):
        x = 349 + i * 52
        ax.scatter(x, 187, s=835, color=PURPLE if i == 3 else PALE)
    arrow(ax, (775, 187), (858, 187))
    label(ax, 993, 187, "Weighted sum")
    label(ax, 530, 280, "One expert holds 11.3 MiB of 16-bit weights", True, 18, True)
    save(fig, "expert-path")


def hand_check():
    fig, ax = diagram()
    for x, title in [
        (137, "Expert output"),
        (519, "Coefficient"),
        (940, "Contribution"),
    ]:
        label(ax, x, 34, title, bold=True)
    for y, vector, weight, term in [
        (100, "(20, 20)", "0.50", "(10, 10)"),
        (166, "(20, 0)", "0.25", "(5, 0)"),
        (232, "(0, 20)", "0.75", "(0, 15)"),
    ]:
        for x, t in [(137, vector), (327, "×"), (519, weight), (721, "="), (940, term)]:
            label(ax, x, y, t)
    ax.hlines(265, 815, 1065, color=GREY, lw=1)
    label(ax, 940, 302, "(15, 25)", True, 20, True)
    save(fig, "hand-check")


def profile_breakdown():
    times = {
        row["function"]: float(row["cumulative_seconds"])
        for row in read(HERE / "profile.csv")
    }
    # unpack and project are disjoint calls from serial, so their times can be added.
    share = 100 * times["unpack"] / times["serial"]
    fig, ax = plt.subplots(figsize=(6, 3.35))
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.24, top=0.89)
    for width, left, color, name in [
        (share, 0, PURPLE, "Prepare weights"),
        (100 - share, share, GREY, "Other work"),
    ]:
        ax.barh([0], [width], height=0.52, left=left, color=color)
        ax.text(
            left + width / 2,
            0,
            f"{width:.0f}%",
            color="white",
            ha="center",
            va="center",
            weight="bold",
            fontsize=20,
        )
        ax.text(left + width / 2, 0.47, name, ha="center", va="center", fontsize=16)
    ax.set_ylim(-0.5, 0.75)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Share of serial execution time", labelpad=12)
    save(fig, "profile")


if __name__ == "__main__":
    profile_breakdown()
    expert_path()
    hand_check()
    time_to_text()
    group_example()
    speedups(
        "grouping",
        [("dictionary_vs_serial", "Dictionary"), ("savva_vs_serial", "Stable sort")],
    )
    eviction()
    cache()
    parallelism()
    weight_path()
    speedups(
        "speedups",
        [
            ("numpy_threads", "Two workers\nvs one"),
            ("fusion_at_2", "Fused loop\nvs full copy"),
        ],
    )
