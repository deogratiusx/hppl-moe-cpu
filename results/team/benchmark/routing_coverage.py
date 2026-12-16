"""Count which branches of the measured cache and grouping policies can execute."""

import argparse
import csv
from pathlib import Path

import numpy as np
from compare_replay import route_counts, workloads
from depth_replay import LAYERS, analyze, available_inputs


def main(root, output):
    routes = analyze(root)
    vectors = available_inputs(root / "vectors.bin")
    with np.load(root / "scales.npz") as scales, output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "layer",
                "phase",
                "case",
                "steps",
                "a_lru_steps",
                "a_decay_steps",
                "max_distinct_experts",
                "min_distinct_experts",
                "b_direct_steps",
                "b_sorted_steps",
                "b_shared_steps",
            ]
        )
        for layer in LAYERS:
            for phase, case, windows, _ in workloads(
                layer, routes, vectors, scales[str(layer)]
            ):
                same_window = [
                    [np.unique(step).size for step in w.ids] for w in windows
                ]
                prev = [n for window in same_window for n in window[:-1]]
                distinct = [n for window in same_window for n in window]
                n_decay = sum((len(w) - 1) // 4 for w in same_window)
                writer.writerow(
                    [
                        layer,
                        phase,
                        case,
                        len(distinct),
                        sum(n <= 8 for n in prev),
                        n_decay,
                        max(distinct),
                        min(distinct),
                        *route_counts(windows)[3:],
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace_root", type=Path)
    p.add_argument("csv", type=Path)
    options = p.parse_args()
    main(options.trace_root, options.csv)
