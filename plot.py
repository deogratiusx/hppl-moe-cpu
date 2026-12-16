"""Plot matched speedups with raw repeat ranges. No graphics packages required."""

import json
import sys
from pathlib import Path

from report import summarize

COLORS = {
    "serial": "#475569",
    "lru": "#467c96",
    "group": "#007d70",
    "combined": "#264784",
    "a_cache": "#a84d24",
    "b_group": "#7a459e",
    "c_parallel": "#ae3053",
    "jit_copy": "#956413",
    "jit_fused": "#1559a0",
}


def plot(folder):
    table = summarize(folder)
    if any(row["vs_serial"] == "" for row in table):
        raise SystemExit("Include serial in --methods to plot matched speedups.")
    batches = sorted({row["batch"] for row in table})
    methods = list(dict.fromkeys(row["method"] for row in table))
    loads = list(dict.fromkeys(row["workload"] for row in table))
    width = max(880, 204 + 320 * len(loads))
    panel = (width - 195) / len(loads)
    step = 65 + 31 * len(methods)
    height = 130 + len(batches) * step + 48
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#192d42">',
    ]

    def label(x, y, value, size=15, bold=False):
        weight = "bold" if bold else "normal"
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{value}</text>'
        )

    mode = json.loads((folder / "environment.json").read_text())["args"]["mode"]
    model = {
        "medgemma": "MedGemma 2 26B-A4B-it · Layer 0",
        "gemma": "Gemma 4 26B-A4B-it · Layer 0 · Reference",
        "tiny": "Synthetic test",
    }.get(mode, mode.replace("_", " "))
    label(26, 40, f"{model} · Expert reuse on CPU", 26, True)
    label(26, 70, "Speedup vs serial  /  higher is faster  /  dashed line = 1×", 17)
    key = {(r["batch"], r["workload"], r["method"]): r for r in table}
    for i, load in enumerate(loads):
        label(170 + panel * i, 108, load.upper(), 16, True)
    for j, batch in enumerate(batches):
        top = 143 + j * step
        label(26, top, f"Batch {batch}", 17, True)
        rows = [r for r in table if r["batch"] == batch]
        ratios = [
            key[batch, r["workload"], "serial"]["median_ms"] / r["min_ms"] for r in rows
        ]
        scale = (panel - 95) / max(1.3, max(ratios))
        for k, method in enumerate(methods):
            y = top + 32 + k * 31
            label(26, y + 5, method)
            for i, load in enumerate(loads):
                left = 170 + panel * i
                row = key[batch, load, method]
                base = key[batch, load, "serial"]["median_ms"]
                value = row["vs_serial"]
                lo, hi = [
                    left + scale * base / row[name] for name in ("max_ms", "min_ms")
                ]
                svg.append(
                    f'<rect x="{left}" y="{y - 9}" width="{value * scale}" height="18" rx="3" fill="{COLORS.get(method, "#64748b")}"/>'
                )
                svg.append(
                    f'<path d="M {lo} {y} H {hi} M {lo} {y - 4} v 8 M {hi} {y - 4} v 8" stroke="#122334" stroke-width="1.5"/>'
                )
                label(hi + 9, y + 5, f"{value:.2f}×", 14)
        for i in range(len(loads)):
            x = 170 + panel * i + scale
            svg.append(
                f'<path d="M {x} {top + 15} v {31 * len(methods)}" stroke="#909baa" stroke-dasharray="4 3"/>'
            )
    label(
        26,
        height - 23,
        "Bars = median serial time / median method time. Whiskers use method min and max. Scale varies by batch.",
        14,
    )
    svg.append("</g></svg>")
    (folder / "speedup.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
