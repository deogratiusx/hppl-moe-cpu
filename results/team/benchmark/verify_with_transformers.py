"""Cross-check one recorded row per phase/depth with Transformers."""

import bench  # isort: skip
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

import controls
import core
from source import MED_DIR

LAYERS = (0, 7, 14, 22, 29)
PLACES = {
    (phase, layer, 16 if phase == 0 else 0) for phase in (0, 1) for layer in LAYERS
}


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    cfg = Gemma4TextConfig(
        **json.loads((MED_DIR / "config.json").read_text())["text_config"]
    )
    cfg._experts_implementation = "eager"
    indices = {}
    with (root / "routes.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["case"] != "0":
                continue
            key = tuple(int(record[k]) for k in ("phase", "layer", "position"))
            if key in PLACES:
                indices[key] = np.asarray(
                    [int(record[f"e{i}"]) for i in range(8)], dtype=np.int32
                )
    values = {}
    with (root / "vectors.bin").open("rb") as stream:
        while header := stream.read(24):
            case, phase, layer, pos, kind, n = struct.unpack("<6i", header)
            key = phase, layer, pos
            if case == 0 and key in PLACES:
                values.setdefault(key, {})[kind] = np.frombuffer(
                    stream.read(n * 4), dtype="<f4"
                )
            else:
                stream.seek(n * 4, 1)
    assert set(values) == set(indices) == PLACES
    scale = np.load(root / "scales.npz")
    with (root / "transformers-check.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layer", "phase", "row", "max_absolute_error"])
        for layer in LAYERS:
            banks = core.map_banks(
                MED_DIR if layer == 0 else root / "banks" / str(layer)
            )
            store = core.Store(banks, 1)
            for phase in (0, 1):
                pos = 16 if phase == 0 else 0
                key = phase, layer, pos
                expert_ids = indices[key]
                x = values[key][1].copy().reshape(1, 1, -1)
                g = (values[key][2] * scale[str(layer)][expert_ids]).reshape(1, 1, -1)
                case = core.Case(x, expert_ids.reshape(1, 1, 8), g)
                reference = controls.serial(case, store)
                active, inverse = np.unique(expert_ids, return_inverse=True)
                cfg.num_experts = len(active)
                with torch.device("meta"):
                    experts = Gemma4TextExperts(cfg)
                for name, bank in zip(
                    ("gate_up_proj", "down_proj"), banks, strict=True
                ):
                    param = torch.from_numpy(bank[active]).view(torch.bfloat16).float()
                    setattr(
                        experts, name, torch.nn.Parameter(param, requires_grad=False)
                    )
                expected = experts(
                    torch.from_numpy(x[0]),
                    torch.from_numpy(inverse.reshape(1, 8)),
                    torch.from_numpy(g[0]),
                ).numpy()[None]
                error = bench.validate(expected, reference)
                writer.writerow([layer, ("prefill", "decode")[phase], pos, error])
    print("10 Transformers checks passed")


if __name__ == "__main__":
    with bench.threadpool_limits(limits=1, user_api="blas"):
        run(Path(sys.argv[1]))
