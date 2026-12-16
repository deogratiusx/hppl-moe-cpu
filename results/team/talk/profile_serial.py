"""Profile the direct NumPy baseline outside the timed comparison."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import bench  # isort: skip

import cProfile
import csv
import pstats

import numpy as np

import controls
import core


def profile():
    root, _ = bench.verify_files("medgemma")
    case = core.replay("mixed", 8, 12, "dev", root)
    with np.load(root / "oracle.npz") as archive:
        gold = archive["values"][core.selection("mixed", 8, 12, "dev")].swapaxes(0, 1)
    store = core.Store(core.load_weights("medgemma"), 8)
    bench.validate(controls.serial(case, store), gold)
    timer = cProfile.Profile()
    for _ in range(3):
        store.reset()
        answer = timer.runcall(controls.serial, case, store)
        bench.validate(answer, gold)
    stats = pstats.Stats(timer)
    with (HERE / "profile.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["function", "calls", "cumulative_seconds"])
        for function in (controls.serial, core.Store.unpack, core.project):
            code = function.__code__
            key = code.co_filename, code.co_firstlineno, code.co_name
            calls, _, _, cumulative, _ = stats.stats[key]
            writer.writerow([code.co_name, calls, cumulative])


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        profile()
