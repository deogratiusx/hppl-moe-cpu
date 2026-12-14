"""Fetch only verified byte ranges of the public, pinned Gemma 4 checkpoint."""

import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
GEMMA = "google/gemma-4-26B-A4B-it"
MEDGEMMA = "google/medgemma-2-26B-A4B-it"
MED_REV = "7b3cfd24a9016d61812993108993b225c840f38e"
MED_DIR = CACHE / "medgemma" / MED_REV
URL = f"https://huggingface.co/{GEMMA}/resolve/{REV}/"
SHARD = "model-00001-of-00002.safetensors"
LAYER = "model.language_model.layers.0."
N = 128
D = 2816


def get(start, size):
    CACHE.mkdir(exist_ok=True)
    file = CACHE / f"{REV}-{start}-{size}.bin"
    if file.exists() and file.stat().st_size == size:
        return file.read_bytes()
    end = start + size - 1
    req = Request(
        URL + SHARD,
        headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
    )
    with urlopen(req, timeout=30) as resp:
        if resp.status != 206 or not resp.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{end}/"
        ):
            raise RuntimeError(f"server did not honor range {start}-{end}")
        block = resp.read(size + 1)
    if len(block) != size:
        raise IOError("incomplete data")
    file.write_bytes(block)
    return block


def metadata():
    length = int.from_bytes(get(0, 8), "little")
    if length != 129800:
        raise ValueError("unexpected checkpoint header")
    return 8 + length, json.loads(get(8, length))
