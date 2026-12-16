"""Audit a completed dev benchmark and validate all 12 dev steps independently."""
import argparse
import csv
import json
import math
import re
import sys
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench
import numpy as np
import b_group
from core import Store, load_weights, replay, selection
from report import summarize
from source import ROOT, GEMMA, REV, MED_DIR, MEDGEMMA, MED_REV
from weights import sha


def require(ok, label):
    if not ok:
        raise ValueError(f"Verification failed: {label}")


def misses(stream, slots):
    recent = []
    count = 0
    for expert in stream:
        if expert in recent:
            recent.remove(expert)
        else:
            count += 1
        recent.insert(0, expert)
        del recent[slots:]
    return count


def counts(ids, slots):
    steps = [step.ravel().tolist() for step in ids]
    groups = [list(dict.fromkeys(step)) for step in steps]
    unique = sum(map(len, groups))
    adaptive = sum(len(step) if len(ids[0]) == 1 or len(step) < 1.10 * len(group)
                   else len(group) for step, group in zip(steps, groups))
    return dict(serial=ids.size, group=unique, b_sorted=unique, b_group=adaptive,
                b_previous=adaptive, lru=misses(sum(steps, []), slots),
                combined=misses(sum(groups, []), slots))


def audit(folder, mixed8=False):
    require((folder / "DONE").read_text().strip() == "All measured arrays passed validation.", "DONE")
    env = json.loads((folder / "environment.json").read_text())
    a, model = env["args"], env["model"]
    root, repo, rev = {"gemma": (ROOT, GEMMA, REV),
                       "medgemma": (MED_DIR, MEDGEMMA, MED_REV)}[a["mode"]]
    manifest = json.loads((root / "checksums.json").read_text())
    require((model["repo"], model["revision"]) == (repo, rev), "model revision")
    require(model == dict({"repo": repo, "revision": rev}, **manifest), "manifest")
    for key in ("gate_up_proj", "down_proj", "trace.npz", "oracle.npz"):
        require(re.fullmatch("[0-9a-f]{64}", manifest[key]), key)
    require(sha(root / "trace.npz") == model["trace.npz"], "route data")
    require(env["atol"] == env["rtol"] == 2e-5 and a["split"] == "dev", "protocol")
    require(a["slots"] == 8 and a["repeat"] > 0 and 1 <= a["steps"] <= 12, "settings")
    workloads = ["mixed"] if mixed8 else ["half", "mixed", "shared"]
    batches = [8] if mixed8 else [1, 4, 8]
    require(sorted(a["workload"]) == workloads and
            sorted(a["batch"]) == batches, "workload × batch")
    expected = {}
    for w, b in product(a["workload"], a["batch"]):
        ids = replay(w, b, a["steps"], "dev", root).ids
        require(ids.shape == (a["steps"], b, 8), "route shape")
        expected[w, b] = counts(ids, a["slots"])
        if mixed8:
            for name in ("b_sorted", "b_previous"):
                del expected[w, b][name]
        require(sorted(a["methods"]) == sorted(expected[w, b]), "methods")
    pending = set(product(expected, a["methods"], range(1, a["repeat"] + 1)))
    total = len(pending)
    with (folder / "measurements.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["workload"], int(row["batch"])
            method = row["method"]
            pending.remove((key, method, int(row["rep"])))
            require(all(row[k] == str(a[k]) for k in ("mode", "split", "slots", "steps")), "run mix")
            require(int(row["expanded"]) == expected[key][method], (key, method, "unpacks"))
            require(0 < float(row["wall_ms"]) < math.inf and
                    0 <= float(row["max_abs_error"]) < math.inf, "numeric fields")
    require(not pending, "missing samples")
    table = summarize(folder)
    with (folder / "summary.csv").open(newline="") as f:
        require(list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in table],
                "summary differs from raw samples")
    ours = [r for r in table if r["method"] == "b_group"]
    return dict(verified=True, repo=repo, revision=rev, split="dev", measurements=total,
                summary_rows=len(table), repeats=a["repeat"], steps=a["steps"],
                max_abs_b=max(r["max_abs"] for r in ours),
                speedup_b8_vs_serial={r["workload"]: r["vs_serial"] for r in ours if r["batch"] == 8})


def validate_full_dev(folder, mixed8=False):
    """Recheck all dev positions with one FP32 slot. No timing or threshold tuning."""
    results = audit(folder, mixed8)
    env = json.loads((folder / "environment.json").read_text())
    mode = env["args"]["mode"]
    root, _ = bench.verify_files(mode)
    require(sha(ROOT / "b_group.py") == env["scripts"]["b_group.py"], "solver changed")
    with np.load(root / "oracle.npz", allow_pickle=False) as data:
        oracle = data["values"]
    store = Store(load_weights(mode), 1)
    checks = []
    for w, batch in product(env["args"]["workload"], env["args"]["batch"]):
        case = replay(w, batch, 12, "dev", root)
        gold = oracle[selection(w, batch, 12, "dev")].swapaxes(0, 1)
        store.reset()
        answer = b_group.solve(case, store)
        error = bench.validate(answer, gold)
        expected = counts(case.ids, 1)["b_group"]
        require(store.counts == [expected], (w, batch, "one slot"))
        checks.append(dict(workload=w, batch=batch, steps=12, expanded=expected,
                           outputs=answer.size, max_abs=error))
    results.update(full_dev=checks, max_abs_12_steps=max(r["max_abs"] for r in checks),
                   sha256_verified=True, reference="Transformers oracle.npz")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mixed8", action="store_true", help="Verify the targeted rerun only.")
    args = parser.parse_args()
    with bench.threadpool_limits(limits=1, user_api="blas"):
        print(json.dumps(validate_full_dev(args.folder, args.mixed8), indent=2))
