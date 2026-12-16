"""Audit identical work across hosts and summarize the matched timing sessions."""

import argparse
import csv
import json
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HOSTS = {"m5": "Apple M5", "ryzen": "Ryzen 5 5600U"}
PHASES = {
    "prefill": "Prefill · 8 tokens",
    "decode": "Decode · 1 stream",
    "decode4": "Decode · 4 streams",
}
CONTRASTS = (
    ("cache_vs_serial", "serial_direct", "a_cache"),
    ("lru_vs_serial", "serial_direct", "lru_direct"),
    ("cache_policy", "lru_direct", "a_cache"),
    ("cache_switch", "a_lfu", "a_cache"),
    ("dictionary_vs_serial", "serial_direct", "group"),
    ("savva_vs_serial", "serial_direct", "b_group"),
    ("savva_vs_dict", "group", "b_group"),
    ("savva_dispatch", "b_sorted", "b_group"),
    ("group_with_lru_vs_group", "group", "combined"),
    ("group_with_lru_vs_serial", "serial_direct", "combined"),
    ("numpy1_vs_dictionary", "group", "c_numpy1"),
    ("numpy_threads", "c_numpy1", "c_numpy2"),
    ("numba_with_copy_vs_numpy", "c_numpy2", "jit2"),
    ("numba_with_copy_threads", "jit1", "jit2"),
    ("fused_threads", "jit_fused1", "jit_fused2"),
    ("fusion_at_1", "jit1", "jit_fused1"),
    ("fusion_at_2", "jit2", "jit_fused2"),
    ("fusion_vs_numpy2", "c_numpy2", "jit_fused2"),
    ("fusion_vs_serial", "serial_direct", "jit_fused2"),
    ("fusion_vs_dictionary", "group", "jit_fused2"),
    ("fusion_vs_group_with_lru", "combined", "jit_fused2"),
)
COUNTERS = (
    "expanded",
    "assignments",
    "groups",
    "b_direct_steps",
    "b_sorted_steps",
    "b_shared_steps",
)


def load(root, host):
    env = json.loads((root / f"{host}-environment.json").read_text())
    with (root / f"{host}-raw.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {}
    for row in rows:
        layer, case, rep = (int(row[k]) for k in ("layer", "case", "rep"))
        key = (layer, row["phase"], case, row["method"], rep)
        counts = tuple(int(row[k]) for k in COUNTERS)
        elapsed, error = (float(row[k]) for k in ("ms", "max_error"))
        if (
            key in data
            or any(n < 0 for n in counts)
            or not isfinite(elapsed)
            or elapsed <= 0
            or not isfinite(error)
            or error < 0
        ):
            raise ValueError(f"{host}: invalid or duplicate measurement {row}")
        data[key] = (elapsed, error, counts)
    expected = {
        (layer, phase, case, method, rep)
        for layer in env["layers"]
        for phase in PHASES
        for case in range(1 if phase == "decode4" else 4)
        for method in env["concurrent" if phase == "decode4" else "primary"]
        for rep in range(1, env["repeat"] + 1)
    }
    if data.keys() != expected or len(expected) != 2575:
        raise ValueError(f"{host}: incomplete timing session")
    return env, data


def write_csv(out, name, table):
    with (out / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def audit(envs, runs, out):
    apple, amd = (envs[host] for host in HOSTS)
    keys = (
        "layers",
        "primary",
        "concurrent",
        "repeat",
        "seed",
        "slot_budget",
        "worker_counts",
        "schedule",
        "numpy",
        "numba",
        "revision",
        "input_hashes",
        "runner_sha256",
        "source",
    ) + tuple(f"weights_{layer}" for layer in apple["layers"])
    for key in keys:
        if apple[key] != amd[key]:
            raise ValueError(f"Different setup across hosts: {key}")
    local = out / "benchmark" / "compare_replay.py"
    if local.exists():
        with local.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != apple["runner_sha256"]:
                raise ValueError("Archived script differs from the executed source")
    for host, env in envs.items():
        snapshots = env["snapshots"]
        if len(snapshots) != 6:
            raise ValueError(f"{host}: missing power check")
        for power in snapshots:
            if host == "m5":
                ok = (
                    "AC Power" in power["power"]
                    and power["lowpower"].split()[-1] == "0"
                )
            else:
                ok = power["power"] == "AC" and not power["battery_saver"]
            if not ok:
                raise ValueError(f"{host}: unexpected power state {power}")
    for key, row in runs["m5"].items():
        if row[2] != runs["ryzen"][key][2]:
            raise ValueError(f"Different workload/counters across hosts at {key}")
    print(
        "Both complete sessions used identical workload and counter values in all 2575 matches."
    )


def calculate(data, env):
    pairs, groups, summaries = [], [], []
    for host, rows in data.items():
        for phase in PHASES:
            methods = env["concurrent" if phase == "decode4" else "primary"]
            cases = {}
            for layer in env["layers"]:
                for case in range(1 if phase == "decode4" else 4):
                    times = {}
                    for method in methods:
                        matches = [
                            rows[layer, phase, case, method, rep]
                            for rep in range(1, env["repeat"] + 1)
                        ]
                        times[method] = [r[0] for r in matches]
                        counts = {r[2] for r in matches}
                        if len(counts) != 1:
                            raise ValueError("Work counters changed across repeats")
                        med = median(times[method])
                        groups.append(
                            dict(
                                host=host,
                                phase=phase,
                                layer=layer,
                                case=case,
                                method=method,
                                median_ms=med,
                                min_ms=min(times[method]),
                                max_ms=max(times[method]),
                                **dict(zip(COUNTERS, counts.pop(), strict=True)),
                            )
                        )
                    for label, base, candidate in CONTRASTS:
                        if base not in times or candidate not in times:
                            continue
                        x, y = times[base], times[candidate]
                        control, measured = median(x), median(y)
                        wins = sum(a > b for a, b in zip(x, y, strict=True))
                        detail = {
                            "host": host,
                            "phase": phase,
                            "layer": layer,
                            "case": case,
                            "contrast": label,
                            "control": base,
                            "candidate": candidate,
                            "control_ms": control,
                            "candidate_ms": measured,
                            "speedup": control / measured,
                            "wins": wins,
                        }
                        cases.setdefault(label, []).append(detail)
                        pairs.append(detail)
            for label, comparisons in cases.items():
                speedups = [x["speedup"] for x in comparisons]
                summaries.append(
                    {
                        "host": host,
                        "phase": phase,
                        "contrast": label,
                        "speedup": median(speedups),
                        "min_speedup": min(speedups),
                        "max_speedup": max(speedups),
                        "wins": sum(x["wins"] for x in comparisons),
                        "rounds": len(comparisons) * env["repeat"],
                        "case_wins": sum(x["speedup"] > 1 for x in comparisons),
                        "cases": len(comparisons),
                    }
                )
    return groups, pairs, summaries


def plot_b(out, groups, phase, count):
    methods = {
        "serial_direct": "Direct serial",
        "group": "Dictionary",
        "b_group": "Savva's method",
    }
    labels = list(methods.values())
    colors = ("#8a949d", "#3676a7", "#21715c")
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.5), sharey=True, layout="constrained"
    )
    fig.suptitle("MedGemma 2 · Expert grouping on identical inputs", fontweight="bold")
    for ax, (host, name) in zip(axes, HOSTS.items(), strict=True):
        base = {k: [] for k in methods}
        for row in groups:
            if row["host"] == host and row["phase"] == phase and row["method"] in base:
                base[row["method"]].append(row)
        values = [
            median(r["expanded" if count else "median_ms"] for r in rs)
            for rs in base.values()
        ]
        bars = ax.barh(labels, values, height=0.56, color=colors)
        ax.set_title(name)
        ax.set_xlabel(
            "Median full weight expansions per window set"
            if count
            else "Median time, ms per window set"
        )
        ax.set_xlim(0, max(values) * 1.22)
        formatted = [f"{n:.0f}" if count else f"{n:.1f}" for n in values]
        ax.bar_label(bars, labels=formatted, padding=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.xaxis.grid(alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.savefig(
        out / ("savva-prefill-expansions.png" if count else "savva-prefill.png"),
        dpi=180,
    )
    plt.close(fig)


def plot_team(out, results):
    contrasts = (
        ("cache_policy", "A · Adaptive cache / direct LRU"),
        ("savva_vs_serial", "B · Savva / direct serial"),
        ("savva_vs_dict", "B · Savva / dictionary"),
        ("numpy_threads", "C · NumPy, 2 workers / 1"),
        ("fusion_at_2", "C · Fused / copy, same 2 workers"),
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.8), sharex=True, sharey=True, layout="constrained"
    )
    for ax, phase in zip(axes, ("prefill", "decode"), strict=True):
        ax.axvline(1, color="#9aa5ae", lw=1, ls="--")
        for j, (host, color) in enumerate(
            zip(HOSTS, ("#3676a7", "#b25326"), strict=True)
        ):
            x, low, high = [], [], []
            for key, _ in contrasts:
                row = next(
                    r
                    for r in results
                    if (r["host"], r["phase"], r["contrast"]) == (host, phase, key)
                )
                mid = row["speedup"]
                x.append(mid)
                low.append(mid - row["min_speedup"])
                high.append(row["max_speedup"] - mid)
            position = np.arange(len(contrasts)) + (-0.12 if j == 0 else 0.12)
            ax.errorbar(
                x,
                position,
                xerr=(low, high),
                fmt="o",
                capsize=3,
                color=color,
                label=HOSTS[host],
            )
        ax.set_title(PHASES[phase])
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 4, 8], labels=["1×", "2×", "4×", "8×"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Speedup within each computer, log scale")
        ax.set_yticks(range(len(contrasts)), labels=[label for _, label in contrasts])
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("MedGemma 2 · Same replay, matched controls", fontweight="bold")
    fig.savefig(out / "team-controls.png", dpi=180)
    plt.close(fig)


def main(out):
    envs, data = {}, {}
    for host in HOSTS:
        envs[host], data[host] = load(out, host)
    audit(envs, data, out)
    groups, pairs, summaries = calculate(data, envs["m5"])
    for name, table in (
        ("cell-medians.csv", groups),
        ("paired.csv", pairs),
        ("comparisons.csv", summaries),
    ):
        write_csv(out, name, table)
    plot_b(out, groups, "prefill", count=False)
    plot_b(out, groups, "prefill", count=True)
    plot_team(out, summaries)
    for host, measurements in data.items():
        print(
            host, "maximum absolute error", max(row[1] for row in measurements.values())
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
