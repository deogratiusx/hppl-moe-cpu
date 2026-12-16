"""Verify the frozen cross-platform replay and collect Windows power state."""
import ctypes
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import bench
import depth_replay


class PowerStatus(ctypes.Structure):
    _fields_ = [
        ("ac_status", ctypes.c_ubyte),
        ("battery_flag", ctypes.c_ubyte),
        ("charge_percent", ctypes.c_ubyte),
        ("battery_saver", ctypes.c_ubyte),
        ("life_seconds", ctypes.c_uint32),
        ("full_seconds", ctypes.c_uint32),
    ]


def snapshot():
    status = PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise ctypes.WinError()
    if status.ac_status != 1 or status.battery_saver != 0:
        raise RuntimeError("The benchmark requires AC power with battery saver disabled")
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "power": "AC",
        "battery_percent": status.charge_percent,
        "battery_saver": bool(status.battery_saver),
    }


def main(root, out):
    expected = json.loads((root / "trace-hashes.json").read_text())
    for name, sha in expected.items():
        with (root/name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != sha:
            raise ValueError(f"{name} differs from the Mac benchmark")
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if revision != "1a39ff9e56375be188eac11900ecf7ba53c51f78":
        raise RuntimeError(f"Unexpected benchmark revision: {revision}")
    if not (root/"banks-verified.json").exists():
        raise FileNotFoundError("Verified BF16 weights required")
    print("Trace, scales, A/B modules and benchmark sources verified",flush=True)
    depth_replay.power_snapshot = snapshot
    with bench.threadpool_limits(limits=1, user_api="blas"):
        blas = [{k:v for k,v in x.items() if k != "filepath"} for x in bench.threadpool_info()]
        depth_replay.main(root, out)
    meta_file = out/"environment.json"
    meta = json.loads(meta_file.read_text())
    meta.update({
        "blas":blas,
        "revision":revision,
        "python":sys.version.split()[0],
        "trace_hashes":expected,
    })
    meta_file.write_text(json.dumps(meta,indent=2)+"\n")
    print("Ryzen timing complete",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
