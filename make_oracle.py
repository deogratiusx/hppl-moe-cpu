"""Reproduce the reference routed branch with Hugging Face's eager Gemma4TextExperts."""

import json
import numpy as np
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

from core import load_weights
from source import ROOT
from make_trace import small_file


@torch.inference_mode()
def run(root=ROOT, banks=None):
    torch.set_num_threads(2)
    config = Gemma4TextConfig(
        **json.loads(
            (
                small_file("config.json") if root == ROOT else root / "config.json"
            ).read_text()
        )["text_config"]
    )
    config._experts_implementation = "eager"
    with np.load(root / "trace.npz", allow_pickle=False) as data:
        x = torch.from_numpy(data["inputs"])
        ids = torch.from_numpy(data["ids"].astype("int64"))
        gates = torch.from_numpy(data["gates"])
    weights = load_weights("gemma") if banks is None else banks
    # Compact only the expert axis. The ordered active indices preserve expert loop order.
    result = []
    for vectors, chosen, coefficients in zip(x, ids, gates):
        active, local = torch.unique(chosen, sorted=True, return_inverse=True)
        config.num_experts = len(active)
        with torch.device("meta"):
            experts = Gemma4TextExperts(config)
        for key, bank in zip(("gate_up_proj", "down_proj"), weights):
            data = torch.from_numpy(bank[active.numpy()]).view(torch.bfloat16).float()
            setattr(experts, key, torch.nn.Parameter(data, requires_grad=False))
        result.append(experts(vectors, local, coefficients).numpy())
        del experts, data
    values = np.stack(result)
    if not np.isfinite(values).all():
        raise ValueError("invalid reference")
    np.savez_compressed(root / "oracle.npz", values=values)
    print(values.shape, "max magnitude", float(np.max(np.abs(values))))


if __name__ == "__main__":
    run()
