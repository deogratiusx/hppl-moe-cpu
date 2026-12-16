"""Analyze routing across all layers before interpreting kernel timings."""

import argparse
import csv
import itertools
from collections import OrderedDict, defaultdict
from pathlib import Path
from statistics import median

import numpy as np


def measure(ids, size):
    full = ids.shape[0] // size
    groups = [len(set(block.flat)) for block in np.split(ids[: full * size], full)]
    resident = OrderedDict()
    misses = 0
    for expert in ids[: full * size].flat:
        if expert in resident:
            resident.move_to_end(expert)
        else:
            misses += 1
            if len(resident) == 8:
                resident.popitem(last=False)
            resident[expert] = None
    jaccard = []
    for left, right in itertools.pairwise(ids):
        x, y = set(left), set(right)
        jaccard.append(len(x & y) / len(x | y))
    assignments = full * size * 8
    return assignments, sum(groups), misses, median(groups), median(jaccard)


def analyze(root):
    data = defaultdict(list)
    with (root / "routes.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = tuple(int(r[key]) for key in ("case", "phase", "layer"))
            pos = int(r["position"])
            values = [int(r[f"e{k}"]) for k in range(8)]
            if (
                pos != len(data[key])
                or len(set(values)) != 8
                or not all(0 <= v < 128 for v in values)
            ):
                raise ValueError(f"Bad route at {key}, {pos}")
            data[key].append(values)
    if len(data) != 4 * 2 * 30:
        raise ValueError("Incomplete traces")
    prefill_counts = {c: len(data[c, 0, 0]) for c in range(4)}
    assert prefill_counts[0] == 501 and prefill_counts[1] == 4096, prefill_counts
    size = {0: 8, 1: 1}
    with (root / "routing-summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "phase",
                "layer",
                "positions",
                "unique_experts",
                "counted_assignments",
                "groups",
                "reuse_factor",
                "lru8_misses",
                "lru8_hit_fraction",
                "median_groups_per_batch",
                "median_neighbor_jaccard",
            ]
        )
        for c, p, l in sorted(data):
            ids = np.array(data[c, p, l])
            assert len(ids) == len(data[c, p, 0])
            assert len(ids) >= size[p]
            n, groups, misses, mid, jaccard = measure(ids, size[p])
            writer.writerow(
                [
                    c,
                    ("prefill", "decode")[p],
                    l,
                    len(ids),
                    len(set(ids.flat)),
                    n,
                    groups,
                    n / groups,
                    misses,
                    1 - misses / n,
                    mid,
                    jaccard,
                ]
            )
    print("All 30 layers covered for both phases and four prompts.")
    print("Pre-fill lengths:", prefill_counts)
    print("Decode lengths:", {c: len(data[c, 1, 0]) for c in range(4)})
    return {k: np.asarray(v, dtype=np.int32) for k, v in data.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
