"""Isolated prefill and local file calibration. No global cache eviction."""

import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def reset(llm, connector=True):
    if not llm.reset_prefix_cache(reset_connector=connector):
        raise RuntimeError("APC reset failed")


def calibrate(llm):
    """Estimate full-model prefill milliseconds from uncached, packed inputs."""
    from vllm import SamplingParams

    samples = []
    params = SamplingParams(temperature=0, max_tokens=1)
    for n in (512, 256, 512, 1024, 2048, 4096, 8192, 16384):
        batch = min(16, max(1, 8192 // n))
        prompts = [{"prompt_token_ids": [500 + i] * n} for i in range(batch)]
        times = []
        for _ in range(3):
            reset(llm, False)
            start = time.perf_counter()
            out = llm.generate(prompts, params, use_tqdm=False)
            times.append((time.perf_counter() - start) * 1000 / batch)
            if len(out) != batch or any(x.num_cached_tokens for x in out):
                raise RuntimeError("Unexpected prefix hit during calibration")
        samples.append({"length": n, "batch": batch, "ms": times})
    x = np.array([s["length"] for s in samples[1:]], dtype=float)
    y = np.array([statistics.median(s["ms"]) for s in samples[1:]])
    a1, a2 = np.linalg.lstsq(np.stack((x, x * x), axis=1), y, rcond=None)[0]
    if a2 < 0:
        a1, a2 = (x @ y) / (x @ x), 0.0
    if a1 <= 0:
        raise ValueError("Invalid calibration")
    return {"a1_ms": float(a1), "a2_ms": float(a2), "samples": samples}


def advise(path, sync=False):
    with path.open("rb", buffering=0) as f:
        if sync:
            os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def read_profile(files):
    """Probe only our own store. Logical buffered read rate, per host."""
    probes = []
    size = 0
    for path in files:
        n = min(path.stat().st_size, 32 << 20)
        probes.append((path, n))
        size += n
        if size >= 1 << 30:
            break

    def read(item):
        path, n = item
        with path.open("rb", buffering=0) as f:
            if len(f.read(n)) != n:
                raise OSError(f"Short probe read from {path}")

    seconds = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(3):
            list(pool.map(advise, [p for p, n in probes]))
            start = time.perf_counter()
            list(pool.map(read, probes))
            seconds.append(time.perf_counter() - start)
    return {"GBps": size / statistics.median(seconds) / 1e9, "bytes": size, "seconds": seconds}


def document_profile(files):
    """Measure a real partial-layer read on one drive with the connector's request layout."""
    import torch

    from lore.vllm.conditional.io import Payload, raw_layout

    path = max(files, key=lambda p: p.stat().st_size)
    with path.open("rb", buffering=0) as f:
        tokens, geometry = raw_layout(f)
    end = tokens // 16 * 16
    if end == 0:
        raise ValueError("No restorable document in the store")
    payload = Payload(path, geometry, end)
    layers, h, d = geometry
    start = end // 64 * 16
    # Up to 8 layers per request, as in read_ranges(). Exclude allocation.
    cap = max(32768, 128 * layers) * 4 * h * d
    step = min(8, max(1, cap // ((end - start) * 4 * h * d)))
    jobs = [(i, min(i + step, layers)) for i in range(0, layers, step)]
    size = (end - start) * 4 * h * d * layers
    slots = torch.empty(
        (min(8, len(jobs)), step * (end - start) * 4 * h * d), dtype=torch.uint8, pin_memory=True
    )
    times = []
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(3):
                advise(path)
                t = time.perf_counter()
                for pos in range(0, len(jobs), len(slots)):
                    tasks = [
                        pool.submit(payload.read, slots[j], start, end, i, k)
                        for j, (i, k) in enumerate(jobs[pos : pos + len(slots)])
                    ]
                    for task in tasks:
                        task.result()
                times.append(time.perf_counter() - t)
    finally:
        payload.close()
    return {
        "GBps": size / statistics.median(times) / 1e9,
        "seconds": times,
        "bytes": size,
        "tokens": tokens,
        "begin": start,
        "end": end,
        "depth": step,
    }
