"""Fetch only the data for layer zero and regenerate both numerical fixtures on CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
import re
import time

import numpy as np
import requests
from huggingface_hub.utils import build_hf_headers

from core import map_banks
from source import CACHE, GEMMA, REV, MED_DIR, MEDGEMMA, MED_REV, D, N, LAYER, ROOT
from weights import SPECS, CHUNK, H, sha


class AccessError(Exception):
    pass


def require_layout(cfg):
    for key, value in dict(
        hidden_size=D,
        num_experts=N,
        top_k_experts=8,
        moe_intermediate_size=H,
        model_type="gemma4_text",
    ).items():
        if cfg.get(key) != value:
            raise ValueError(f"Unsupported {key}: {cfg.get(key)} (expected {value})")


class Reader:
    def __init__(self, repo, revision, root):
        self.root = root
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.root.mkdir(parents=True, exist_ok=True)
        self.headers = build_hf_headers(token=(repo == MEDGEMMA))
        self.files = json.loads(self.small("model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    def request(self, name, start=None, count=None):
        if not re.fullmatch(r"[a-zA-Z0-9._-]+\.(?:json|safetensors)", name):
            raise ValueError("Invalid checkpoint filename")
        headers = {**self.headers, "Accept-Encoding": "identity"}
        if start is not None:
            last = start + count - 1
            headers["Range"] = f"bytes={start}-{last}"
        for attempt in range(4):
            try:
                with requests.get(
                    self.base + name, headers=headers, stream=True, timeout=(15, 90)
                ) as r:
                    if r.status_code in (401, 403):
                        raise AccessError(
                            "Access denied. Check the model agreement and the HF read permission."
                        )
                    if r.status_code >= 400:
                        raise IOError(f"HTTP {r.status_code} for {name}")
                    if start is not None and (
                        r.status_code != 206
                        or not r.headers.get("Content-Range", "").startswith(
                            f"bytes {start}-{last}/"
                        )
                    ):
                        raise ValueError(
                            "Range not honored. Refusing a full shard download."
                        )
                    data = bytearray()
                    for block in r.iter_content(1024**2):
                        data.extend(block)
                        if len(data) > (count if count is not None else 64 * 1024**2):
                            raise ValueError("Unexpected response size")
                    if count is not None and len(data) != count:
                        raise IOError("Truncated checkpoint range")
                    return bytes(data)
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise RuntimeError(
                        f"Failed to fetch {name} after 4 attempts. Retry preparation."
                    ) from None
                time.sleep(2**attempt)

    def small(self, name):
        path = self.root / name
        if not path.exists():
            data = self.request(name)
            json.loads(data)
            path.write_bytes(data)
        return path

    @lru_cache(maxsize=4)
    def header(self, shard):
        n = int.from_bytes(self.request(shard, 0, 8), "little")
        if not 2 <= n <= 16 * 1024**2:
            raise ValueError("Invalid safetensors header")
        return 8 + n, json.loads(self.request(shard, 8, n))

    def locate(self, key, shape=None):
        shard = self.files[key]
        offset, header = self.header(shard)
        info = header[key]
        start, end = info["data_offsets"]
        actual = tuple(info["shape"])
        if info["dtype"] != "BF16" or (shape is not None and actual != shape):
            raise ValueError(f"Unexpected BF16 layout for {key}")
        if start < 0 or end - start != 2 * int(np.prod(actual)):
            raise ValueError(f"Invalid size of {key}")
        return shard, offset + start, end - start, actual

    def tensor(self, key):
        shard, start, size, shape = self.locate(key)
        if size > 64 * 1024**2:
            raise ValueError("Unexpectedly large attention tensor")
        return np.frombuffer(self.request(shard, start, size), dtype="<u2").reshape(
            shape
        )

    def expert(self, name, expected):
        shard, start, size, _ = self.locate(LAYER + "experts." + name, SPECS[name])
        path = self.root / (name + ".bin")
        if (
            path.exists()
            and path.stat().st_size == size
            and expected
            and sha(path) == expected
        ):
            return expected

        def chunk(i):
            length = min(CHUNK, size - i)
            part = self.root / f"{name}.{i}.part"
            if not part.exists() or part.stat().st_size != length:
                part.write_bytes(self.request(shard, start + i, length))
            return part

        tmp = path.with_suffix(".tmp")
        with ThreadPoolExecutor(max_workers=4) as pool, tmp.open("wb") as stream:
            for i, part in enumerate(pool.map(chunk, range(0, size, CHUNK))):
                stream.write(part.read_bytes())
                if i % 10 == 0:
                    print(name, i + 1, "of", (size + CHUNK - 1) // CHUNK, flush=True)
        digest = sha(tmp)
        if expected and digest != expected:
            raise ValueError(
                f"Checksum mismatch for {name}. Clear its cached parts and retry."
            )
        os.replace(tmp, path)
        for part in self.root.glob(name + ".*.part"):
            part.unlink()
        return digest


def compare_routes(root):
    with (
        np.load(root / "trace.npz") as trace,
        np.load(ROOT / "trace.npz") as base_trace,
    ):
        # Descriptive comparison on dev positions only. Ignore the order of top-k.
        ix = np.s_[:, 1:13]
        match = trace["tokens"][ix] == base_trace["tokens"][ix]
        print("Matching token IDs on dev:", int(match.sum()), "/", match.size)
        if match.all():
            a = trace["ids"][ix]
            b = base_trace["ids"][ix]
            shared = (a[..., None] == b[..., None, :]).any(axis=-1)
            overlap = shared.mean()
            print(f"Mean top-8 overlap with Gemma on dev: {overlap:.2%}")
            print(
                f"Positions with changed expert sets: {(~shared.all(axis=-1)).sum()} / {match.size}"
            )


def prepare(public=False, check=False):
    if public:
        repo, revision, root = GEMMA, REV, CACHE / "public-check" / REV
    else:
        repo, revision, root = MEDGEMMA, MED_REV, MED_DIR
    print("Source", repo, revision, flush=True)
    manifest = root / "checksums.json"
    if not public and not check and manifest.is_file():
        from bench import verify_files

        verify_files("medgemma")
        compare_routes(root)
        print("Existing local MedGemma data verified. Ready for offline use.")
        return
    reader = Reader(repo, revision, root)
    cfg = json.loads(reader.small("config.json").read_text())["text_config"]
    require_layout(cfg)
    for name, shape in SPECS.items():
        reader.locate(LAYER + "experts." + name, shape)
    embed = "model.language_model.embed_tokens.weight"
    shard, base, _, shape = reader.locate(embed, (262144, D))
    print("Access and expert layout OK", flush=True)
    if check:
        return
    from make_trace import forward, get_vectors, tokenize
    import make_oracle

    tokens = tokenize(cfg, reader.small("tokenizer.json"))
    print("Reading selected embedding rows and layer 0 attention on CPU", flush=True)
    header = {
        embed: dict(
            dtype="BF16", shape=list(shape), data_offsets=[0, 2 * int(np.prod(shape))]
        )
    }
    embeddings = get_vectors(
        tokens, base, header, lambda start, size: reader.request(shard, start, size)
    )
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    if public:
        previous = json.loads((ROOT / "checksums.json").read_text())
    hashes = dict(repo=repo, revision=revision)
    forward(cfg, tokens, embeddings, reader.tensor, root / "trace.npz")
    for name in SPECS:
        hashes[name] = reader.expert(name, previous.get(name))
    make_oracle.run(root, map_banks(root))
    for file in ("trace.npz", "oracle.npz"):
        hashes[file] = sha(root / file)
        if public:
            with np.load(ROOT / file) as original, np.load(root / file) as current:
                for key in original.files:
                    if key in ("tokens", "ids"):
                        np.testing.assert_array_equal(original[key], current[key])
                    else:
                        np.testing.assert_allclose(
                            original[key], current[key], rtol=2e-5, atol=2e-5
                        )
    compare_routes(root)
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(hashes, indent=2))
    os.replace(tmp, manifest)
    print("Preparation complete", repo, flush=True)


if __name__ == "__main__":
    from huggingface_hub.errors import LocalTokenNotFoundError

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--public-check",
        action="store_true",
        help="Validate the loader on open Gemma weights in a separate directory",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Check access and shapes without fetching expert matrices",
    )
    args = p.parse_args()
    try:
        prepare(args.public_check, args.check)
    except (LocalTokenNotFoundError, AccessError):
        raise SystemExit(
            "MedGemma access required. Accept the conditions at https://huggingface.co/google/medgemma-2-26B-A4B-it and use hf auth login or a private HF_TOKEN with read access."
        ) from None
