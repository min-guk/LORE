"""Independent CacheFlow-style dynamic program and common planned cut validation."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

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
    metrics=None,
) -> list[tuple[int, ...]]:
    """Plan the complete scheduler batch before partitioning any execution buffers.

    Transfer savings are quantized for large batches. The selected cuts
    are re-scored with exact bytes before comparing to both endpoints.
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
        suffix += prefill_seconds(h.end + h.suffix, h.end)
        if not all(math.isfinite(s) and s >= 0 for s in [*costs, suffix]):
            raise ValueError("Invalid prefill time")
        width = int(len(dp) + offsets[-1] * layers)
        dp, parents = _advance(dp, offsets, costs, layers, len(ends) - 1, width)
        history.append((parents, offsets))

    transfer = np.maximum(0, total - np.arange(len(dp)) * unit) * (layer_token_bytes / bandwidth)
    objective = np.maximum(dp + suffix, transfer + suffix / layers)
    x = int(np.argmin(objective))
    result = []
    for ends in reversed(rows):
        parents, offsets = history.pop()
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


def join_decision(hits, hints, layers, block):
    """Validate an optional SQL plan. APC has priority over the planned replay.

    'pending_s' is the estimated tail *outside* the submitted generate call.
    The scheduler model already accounts for the current step. Only the first
    request for an anchor may advertise pending work.
    """
    if not hints:
        return None, 0.0, "cf"
    if set(hints) != {h.request for h in hits}:
        raise ValueError("Missing join plan")
    modes = {x["mode"] for x in hints.values()}
    if len(modes) != 1 or not modes <= {"cf", "stats", "cuts"}:
        raise ValueError("Mixed restore policies")
    (mode,) = modes
    extra = 0.0
    plan = []
    for h in hits:
        hint = hints[h.request]
        n = hint["end"]
        if n != h.end:
            raise ValueError("Stored prefix differs from the selected anchor")
        pending = hint["pending_s"]
        if pending < 0 or not math.isfinite(pending):
            raise ValueError("Invalid conditional estimate")
        if mode == "stats":
            extra += pending
        if mode == "cuts":
            row = hint["cuts"]
            if (
                not row
                or len(row) != layers
                or any(type(x) is not int or x < 0 or x > n or x % block for x in row)
                or any(b > a for a, b in itertools.pairwise(row))
            ):
                raise ValueError("Noncausal or unaligned replay boundary")
            plan.append(tuple(max(x, h.start) for x in row))
    return plan or None, extra, mode
