"""Rotate disposable, full-size QKV1 replicas to Cake after the last raw consumer."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def rotate_scratch_store(roots, output):
    """Only hybrid_queue owns these TemporaryDirectories. Keep audit originals."""
    from benchmarks.run_hybrid import read_profile, save
    from lore.vllm.hybrid_io import cake_path, pack_cake

    start = time.perf_counter()
    record_path = output / "materialize" / "store.json"
    info = json.loads(record_path.read_text())
    fingerprint = info["profile_sha256"]
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("Invalid profile ID")
    shards = [(Path(r) / fingerprint / "bf16").resolve() for r in roots]
    index = Path(roots[0]) / "index" / fingerprint / "bf16"
    if len(roots) == 1:
        shards = [index.resolve()]
    files = sorted(index.glob("*.qkv"))
    keep = set(info["rate"]["audit_originals"])
    if not keep or len(files) != info["files"] or not keep <= {p.name for p in files}:
        raise ValueError("Incomplete ephemeral store")
    if any(p.resolve().parent not in shards or p.resolve().name != p.name for p in files):
        raise ValueError("QKV outside the private queue roots")

    def convert(p):
        raw = p.resolve(strict=True)
        dest = cake_path(raw)
        size = pack_cake(p)
        if p.name not in keep:
            # Keep the lookup path and the striped device, reclaim this QKV1
            # extent before processing the next document. Only Cake follows.
            link = raw.with_suffix(".rotate")
            os.link(dest, link)
            link.replace(raw)
        return size

    with ThreadPoolExecutor(max_workers=4) as pool:
        size = sum(pool.map(convert, files))
    layout = {
        "layout": "CAKEBF01",
        "files": len(files),
        "fetch_tokens": 128,
        "bytes": size,
        "elapsed_s": time.perf_counter() - start,
        "rate": read_profile([cake_path(p) for p in files]),
        "shared_scratch": True,
    }
    info["rate"]["cake"] = layout
    info["elapsed_s"] += time.perf_counter() - start
    save(index / ".rate.json", info["rate"])
    save(record_path, info)
