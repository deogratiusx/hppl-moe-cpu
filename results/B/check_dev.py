"""Exercise varied schedules and all 12 pinned dev positions with small test weights."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench
import numpy as np
import b_group
import controls
from core import Case, Store, as_bf16, freeze, replay
from source import ROOT
from weights import sha


def cases(rng):
    # Exact expert IDs and gates, short feature dimension for quick regression checks.
    for batch in (1, 4, 8):
        for load in ("mixed", "half", "shared"):
            raw = replay(load, batch, 12, "dev")
            yield freeze(Case(raw.x[:, :, :32], raw.ids, raw.gates))
    for i in range(100):
        b, k = int(rng.integers(1, 10)), int(rng.choice([1, 2, 3, 4, 8]))
        ids = np.empty((4, b, k), dtype=np.uint8)
        ids[0] = rng.choice(128, k, replace=False)  # Common routes, distinct vectors.
        ids[1] = rng.permuted(ids[0], axis=1)
        ids[2] = rng.choice(128, (b, k), replace=False)
        for r in range(b):
            ids[3, r] = rng.choice(k + i % 27, k, replace=False)
        x = rng.standard_normal((4, b, 32), dtype=np.float32)
        gates = rng.random(ids.shape, dtype=np.float32) * 1.5
        gates[0, 0, 0] = 0
        yield freeze(Case(x, ids, gates))


def run():
    expected = json.loads((ROOT / "checksums.json").read_text())["trace.npz"]
    if sha(ROOT / "trace.npz") != expected:
        raise ValueError("Unexpected trace")
    rng = np.random.default_rng(7301)
    weights = tuple(as_bf16(rng.standard_normal(s, dtype=np.float32) / 8)
                    for s in ((128, 32, 32), (128, 32, 16)))
    count, errors = 0, []
    for i, case in enumerate(cases(rng)):
        reference = controls.serial(case, Store(weights, 1))
        store = Store(weights, [1, 4, 8, 16, 32][i % 5])
        for solver in (b_group.solve_sorted, b_group.solve):
            store.reset()
            answer = solver(case, store)
            errors.append(bench.validate(answer, reference))
            expected_count = 0
            for ids in case.ids:
                u = np.unique(ids).size
                plain = len(ids) == 1 or ids.size / u < b_group.MIN_REUSE
                expected_count += ids.size if solver is b_group.solve and plain else u
            if store.counts != [expected_count] + [0] * (store.capacity - 1):
                raise ValueError((i, solver.__name__, store.counts, expected_count))
        count += 1
    print(json.dumps(dict(cases=count, solver_checks=len(errors), max_abs=max(errors),
                          pinned_dev_cases=9, random_cases=100, synthetic_dim=32,
                          reference="serial", seed=7301, trace_sha256=expected), indent=2))


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        run()
