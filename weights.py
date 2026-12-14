"""Fetch the two BF16 tensors of the routed MLP only. Use bounded chunks and a disk cache."""

import concurrent.futures
import hashlib
import json
import os
import time
from urllib.request import Request, urlopen

from source import CACHE, D, LAYER, N, ROOT, URL, SHARD, metadata

H = 704
SPECS = {"gate_up_proj": (N, 2 * H, D), "down_proj": (N, D, H)}
CHUNK = 16 * 1024**2


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024**2), b""):
            digest.update(piece)
    return digest.hexdigest()


def download_range(start, length, output):
    last = start + length - 1
    request = Request(
        URL + SHARD,
        headers={"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"},
    )
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-{last}/"):
                    raise RuntimeError("HTTP byte range required")
                chunk = response.read(length + 1)
            if len(chunk) != length:
                raise IOError("short range")
            output.write_bytes(chunk)
            return
        except (OSError, RuntimeError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def fetch(name, offset, header, expected):
    path = CACHE / (name + ".bin")
    info = header[LAYER + "experts." + name]
    if info["dtype"] != "BF16" or tuple(info["shape"]) != SPECS[name]:
        raise ValueError("unexpected weight layout")
    start, end = info["data_offsets"]
    if path.exists() and path.stat().st_size == end - start:
        digest = sha(path)
        if expected and digest != expected:
            raise ValueError(f"Bad digest. Remove {path} and retry.")
        return digest
    chunks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = []
        for i in range(start, end, CHUNK):
            tmp = CACHE / f"{name}.{i}.part"
            count = min(CHUNK, end - i)
            chunks.append(tmp)
            if not tmp.exists() or tmp.stat().st_size != count:
                futures.append(pool.submit(download_range, offset + i, count, tmp))
        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            future.result()
            if i % 10 == 0:
                print(name, i + 1, "of", len(futures), "new chunks", flush=True)
    target = path.with_suffix(".tmp")
    with target.open("wb") as stream:
        for tmp in chunks:
            stream.write(tmp.read_bytes())
    digest = sha(target)
    if expected and digest != expected:
        raise ValueError("weight checksum mismatch, clear partial files and retry")
    os.replace(target, path)
    for tmp in chunks:
        tmp.unlink()
    return digest


if __name__ == "__main__":
    offset, header = metadata()
    file = ROOT / "checksums.json"
    hashes = json.loads(file.read_text())
    for name in SPECS:
        print(name, fetch(name, offset, header, hashes[name]), flush=True)
