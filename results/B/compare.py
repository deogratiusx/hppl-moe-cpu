"""Shared dev harness plus two B baselines. Does not touch the final split."""

import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench  # Configure BLAS before NumPy.
import b_group
import previous

BASELINES = {"b_previous": previous.solve, "b_sorted": b_group.solve_sorted}
_check_output = subprocess.check_output


def cpu_fallback(command, *args, **kwargs):
    """Keep the run usable if macOS denies the optional CPU metadata query."""
    try:
        return _check_output(command, *args, **kwargs)
    except (OSError, subprocess.CalledProcessError):
        if command == ["sysctl", "-n", "machdep.cpu.brand_string"]:
            return "unknown (sysctl unavailable)"
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["tiny", "gemma", "medgemma"], default="tiny")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--steps", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--mixed8", action="store_true",
                        help="Repeat the mixed batch of eight with four controls and b_group.")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("positive repeat count required")
    args.split = "dev"
    args.batch = [1, 4, 8]
    args.workload = ["mixed", "half", "shared"]
    args.slots = 8
    args.methods = [*bench.CONTROLS, *BASELINES, "b_group"]
    if args.mixed8:
        args.batch = [8]
        args.workload = ["mixed"]
        args.methods = [*bench.CONTROLS, "b_group"]
    del args.mixed8
    with (patch.dict(bench.CONTROLS, BASELINES),
          patch.object(subprocess, "check_output", cpu_fallback),
          bench.threadpool_limits(limits=1, user_api="blas")):
        bench.run(args)


if __name__ == "__main__":
    main()
