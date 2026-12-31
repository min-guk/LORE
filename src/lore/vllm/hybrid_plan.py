"""Single-device restoration policies for dense, full-attention transformers.

Cake (Jin et al., ICML 2025, Alg. 1) and CacheFlow (Nian et al.,
arXiv:2604.25080v2, Eqs. 3–5). Independent implementations.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass
from threading import Lock

import numpy as np


@dataclass(frozen=True)
class Hit:
    request: str
    path: str
    pages: tuple[int, ...]
    start: int  # local APC ends here
    end: int  # external prefix ends here
    suffix: int  # scheduled uncached input

    def boundaries(self, chunk: int) -> tuple[int, ...]:
        if chunk <= 0 or not 0 <= self.start < self.end or self.suffix < 0:
            raise ValueError("Invalid chunk or prefix interval")
        return (*range(self.start, self.end, chunk), self.end)


def _advance(dp, offsets, costs, layers, limit, width):
    """Eq. 5. Add one request, with a common upper bound for all layer cuts."""
    parents = np.zeros((layers, width), dtype=np.uint16)
    size = len(dp)
    prev = np.full(width, np.inf)
    prev[:size] = dp
    out = np.empty(width)
    for depth in range(layers):
        out.fill(np.inf)
        for j in range(limit + 1):
            off = offsets[j]
            t = costs[j]
            for x in range(size):
                v = prev[x] + t
                if v < out[x + off]:
                    out[x + off] = v
                    parents[depth, x + off] = j
        size += offsets[limit]
        prev, out = out, prev
    return prev, parents


try:
    from numba import njit
except ImportError:  # Standalone CPU oracle, never the timed implementation.
    njit = None
else:
    _advance = njit(cache=True, nogil=True)(_advance)


def warm_planner():
    if njit is None:
        raise RuntimeError("Install numba for the timed CacheFlow planner")
    _advance(np.zeros(1), np.array([0, 1], dtype=np.int64), np.zeros(2), 2, 1, 3)


def cacheflow(
    hits: list[Hit],
    layers: int,
    chunk: int,
    layer_token_bytes: int,
    bandwidth: float,
    prefill_seconds: Callable[[int, int], float],
    *,
    other_suffix_s: float = 0.0,
    encoder_seconds=None,
    metrics=None,
) -> list[tuple[int, ...]]:
    """Plan the complete scheduler batch before partitioning any execution buffers.

    A request pays for the encoder once if its longest replay intersects a media
    span. Enumerating constant-price ranges of that maximum preserves Eq. 5
    within each range. Sorting the recovered cuts is valid for dense layers.
    """
    if (
        not hits
        or min(layers, layer_token_bytes, bandwidth) <= 0
        or not math.isfinite(bandwidth)
        or not math.isfinite(other_suffix_s)
        or other_suffix_s < 0
    ):
        raise ValueError("Invalid CacheFlow batch or calibration")
    rows = [h.boundaries(chunk) for h in hits]
    # Use exact states for small batches. Like CacheFlow, quantize transfer
    # savings (never the actual reads) at up to one chunk for large batches.
    unit = math.gcd(chunk, *(h.end - h.start for h in hits))
    total = layers * sum(h.end - h.start for h in hits)
    while total > 32768 * unit and unit < chunk:
        unit = min(chunk, unit * 2)
    dp = np.zeros(1)
    history = []
    suffix = other_suffix_s
    for h, ends in zip(hits, rows, strict=True):
        offsets = np.array([(e - h.start + unit // 2) // unit for e in ends], dtype=np.int64)
        costs = np.array([0.0] + [prefill_seconds(e, h.start) / layers for e in ends[1:]])
        fixed = [0.0] + [float(encoder_seconds(h, e)) if encoder_seconds else 0.0 for e in ends[1:]]
        suffix += prefill_seconds(h.end + h.suffix, h.end)
        if not all(math.isfinite(s) and s >= 0 for s in [*costs, *fixed, suffix]) or any(
            b < a for a, b in itertools.pairwise(fixed)
        ):
            raise ValueError("Invalid prefill or encoder time")
        # For each distinct fixed cost, optimize with all boundaries up to
        # that cost allowed. A smaller actual maximum also has its cheaper run.
        tiers = [j for j, t in enumerate(fixed) if j == len(fixed) - 1 or fixed[j + 1] != t]
        width = int(len(dp) + offsets[-1] * layers)
        best = np.full(width, np.inf)
        tier = np.zeros(width, dtype=np.uint16)
        traces = []
        for i, j in enumerate(tiers):
            value, parents = _advance(dp, offsets, costs, layers, j, width)
            value += fixed[j]
            better = value < best
            tier[better] = i
            np.minimum(best, value, out=best)
            traces.append(parents)
        dp = best
        history.append((tier, traces, offsets))

    transfer = np.maximum(0, total - np.arange(len(dp)) * unit) * (layer_token_bytes / bandwidth)
    objective = np.maximum(dp + suffix, transfer + suffix / layers)
    x = int(np.argmin(objective))
    result = []
    for ends in reversed(rows):
        tier, traces, offsets = history.pop()
        parents = traces[tier[x]]
        chosen = []
        for depth in range(layers - 1, -1, -1):
            j = int(parents[depth, x])
            x -= int(offsets[j])
            chosen.append(ends[j])
        result.append(tuple(sorted(chosen, reverse=True)))
    assert x == 0
    result.reverse()

    def score(plan):
        seconds = suffix
        count = 0
        for h, row in zip(hits, plan, strict=True):
            if row[0] > h.start and encoder_seconds:
                seconds += encoder_seconds(h, row[0])
            for e in row:
                if e > h.start:
                    seconds += prefill_seconds(e, h.start) / layers
                count += h.end - e
        return max(seconds, count * layer_token_bytes / bandwidth + suffix / layers)

    # Round-off on short final chunks should not disqualify either endpoint.
    if total > 0:
        choices = [result, [(h.start,) * layers for h in hits], [(h.end,) * layers for h in hits]]
        scores = [score(p) for p in choices]
        result = choices[int(np.argmin(scores))]
        if metrics is not None:
            metrics.update(
                dp_unit=unit,
                dp_states=len(dp),
                prediction_s=min(scores),
                estimate_load_s=scores[1],
                estimate_compute_s=scores[2],
            )
    return result


def read_ranges(hits, plan, depth_limit=8):
    """Coalesce adjacent equal cuts, still issuing shallower layers first."""
    jobs = []
    if depth_limit < 1:
        raise ValueError("Expected a positive layer count")
    for h, row in zip(hits, plan, strict=True):
        first = 0
        while first < len(row):
            lo = row[first]
            last = first + 1
            while last < min(first + depth_limit, len(row)) and row[last] == lo:
                last += 1
            if lo < h.end:
                jobs.append((first, last, h, lo))
            first = last
    return sorted(jobs, key=lambda job: job[0])


def cake(
    hits: list[Hit],
    chunk: int,
    pool: Executor,
    read,
    compute,
    install,
    *,
    fetch_chunk=128,
    release=None,
) -> int:
    """Race the GPU prefix with backwards I/O, publishing each ready tail immediately.

    'reserved' is the end of the GPU work in flight, 'left' its completed end.
    The I/O thread must never scatter to the reserved pages. If a read already
    started when the GPU claims its interval we trim it on completion.
    """
    if min(chunk, fetch_chunk) < 1 or any(not 0 <= h.start < h.end for h in hits):
        raise ValueError("Invalid Cake chunk or interval")
    left = [h.start for h in hits]
    reserved = left.copy()
    right = [h.end for h in hits]
    lock = Lock()

    def fetch(i):
        discarded = 0
        while True:
            with lock:
                hi = right[i]
                if hi <= reserved[i]:
                    return discarded
                lo = max(left[i], hi - fetch_chunk)
            value = read(hits[i], lo, hi)
            try:
                with lock:
                    used = min(hi, max(reserved[i], lo))
                    right[i] = lo
                discarded += used - lo
                if used < hi:
                    install(hits[i], used, hi, value if lo == used else value[:, :, used - lo :])
            finally:
                if release is not None:
                    release(value)

    futures = [pool.submit(fetch, i) for i in range(len(hits))]
    try:
        while True:
            with lock:
                remaining = chunk
                batch = []
                for i, h in enumerate(hits):
                    if left[i] < right[i]:
                        hi = min(right[i], left[i] + remaining)
                        batch.append((i, h, left[i], hi))
                        reserved[i] = hi
                        remaining -= hi - left[i]
                        if not remaining:
                            break
            if not batch:
                break
            compute([(h, lo, hi) for _, h, lo, hi in batch])
            with lock:
                for i, _, _, hi in batch:
                    left[i] = hi
    except BaseException:
        with lock:
            left[:] = [h.end for h in hits]
        raise
    finally:
        from concurrent.futures import wait

        wait(futures)
    return sum(f.result() for f in futures)
