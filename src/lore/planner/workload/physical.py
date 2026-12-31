"""Plan physical range reads. Coordinates are half-open and object-local."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby

from ..optimizer import StorageTierProfile


@dataclass(frozen=True, order=True)
class Extent:
    # Include model, version and layout identity in object_id.
    object_id: str
    start: int
    end: int

    def __post_init__(self):
        if (
            not self.object_id
            or not isinstance(self.start, int)
            or not isinstance(self.end, int)
            or not 0 <= self.start < self.end
        ):
            raise ValueError("Expected a nonempty half-open byte range")

    @property
    def size(self) -> int:
        return self.end - self.start


def union(parts: Iterable[Extent], *, adjacent: bool = True) -> tuple[Extent, ...]:
    out = []
    for p in sorted(parts):
        if (
            out
            and p.object_id == out[-1].object_id
            and (p.start < out[-1].end or (adjacent and p.start == out[-1].end))
        ):
            last = out.pop()
            p = Extent(p.object_id, last.start, max(p.end, last.end))
        out.append(p)
    return tuple(out)


def volume(parts: Iterable[Extent]) -> int:
    return sum(p.size for p in union(parts))


def covers(stored: Iterable[Extent], needed: Iterable[Extent]) -> bool:
    return all(
        any(s.object_id == p.object_id and s.start <= p.start and s.end >= p.end for s in stored)
        for p in needed
    )


def _validate(tier):
    if (
        not all(math.isfinite(x) for x in (tier.agg_bps, tier.conn_bps, tier.alpha_s))
        or min(tier.agg_bps, tier.conn_bps) <= 0
        or tier.alpha_s < 0
        or not isinstance(tier.connections, int)
        or tier.connections < 1
        or not isinstance(tier.chunk_bytes, int)
        or tier.chunk_bytes < 1
    ):
        raise ValueError("Invalid storage tier")


def transfer_ns(tier: StorageTierProfile, nbytes: int, requests: int) -> int:
    """One group of requests. Fit throughput and startup on compatible traces."""
    _validate(tier)
    if nbytes == requests == 0:
        return 0
    if not 0 < requests <= nbytes:
        raise ValueError("Inconsistent bytes and requests")
    waves = (requests + tier.connections - 1) // tier.connections
    rate = min(tier.agg_bps, min(requests, tier.connections) * tier.conn_bps)
    return math.ceil(1e9 * (waves * tier.alpha_s + nbytes / rate))


@dataclass(frozen=True)
class ReadPlan:
    spans: tuple[Extent, ...]
    requested_bytes: int
    transferred_bytes: int
    requests: int
    io_ns: int

    def chunks(self, tier: StorageTierProfile):
        """Yield actual subrequests for the same tier used when planning."""
        for p in self.spans:
            for start in range(p.start, p.end, tier.chunk_bytes):
                yield Extent(p.object_id, start, min(p.end, start + tier.chunk_bytes))


def plan_reads(
    tier: StorageTierProfile,
    parts: Iterable[Extent],
    *,
    max_gap: int = 4 << 20,
    max_span: int = 128 << 20,
) -> ReadPlan:
    """Optimal ordered coalescing over non-overlapping base intervals.

    Merges across a gap require the caller to have permission to read the gap.
    Oversize individual ranges stay legal and are split into requests. States
    with distinct request counts cannot be pruned by byte count alone.
    """
    _validate(tier)
    if max_gap < 0 or max_span < 1:
        raise ValueError("Invalid coalescing limits")
    raw = union(parts, adjacent=False)
    n = len(raw)
    # rows[i][q] -> least bytes for first i intervals, predecessor and old q
    rows = [{0: (0, 0, 0)}]
    for i, b in enumerate(raw, 1):
        row = {}
        for j in range(i - 1, -1, -1):
            a = raw[j]
            size = b.end - a.start
            if j < i - 1 and (
                a.object_id != b.object_id or size > max_span or raw[j + 1].start - a.end > max_gap
            ):
                break
            r = (size + tier.chunk_bytes - 1) // tier.chunk_bytes
            for q, (used, _, _) in rows[j].items():
                if q + r not in row or row[q + r][0] > used + size:
                    row[q + r] = (used + size, j, q)
        rows.append(row)
    time, total, count = min(
        (transfer_ns(tier, val[0], q), val[0], q) for q, val in rows[n].items()
    )
    spans = []
    i, q = n, count
    while i:
        _, j, q = rows[i][q]
        spans.append(Extent(raw[j].object_id, raw[j].start, raw[i - 1].end))
        i = j
    return ReadPlan(tuple(reversed(spans)), sum(p.size for p in raw), total, count, time)


def atoms(parts: Iterable[Extent]) -> tuple[Extent, ...]:
    """Partition required storage at all endpoints, excluding unrequested gaps."""
    out = []
    for obj, batch in groupby(sorted(parts), lambda x: x.object_id):
        ends = {}
        for p in batch:
            ends[p.start] = ends.get(p.start, 0) + 1
            ends[p.end] = ends.get(p.end, 0) - 1
        active = prev = 0
        for x in sorted(ends):
            if active:
                out.append(Extent(obj, prev, x))
            active += ends[x]
            prev = x
    return tuple(out)


def fit_bandwidth(
    tier: StorageTierProfile, samples: Iterable[tuple[int, int, float]]
) -> StorageTierProfile:
    """Robust effective throughput for a comparable group of completed reads.

    Inputs are transferred bytes, request count and observed service seconds.
    Keep the connection cap and startup fixed. Skip unsaturated groups and
    observations for which no positive transfer time can be identified.
    """
    from dataclasses import replace
    from statistics import median

    _validate(tier)
    speeds = []
    for b, q, elapsed in samples:
        if not 0 < q <= b or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid service observation")
        net = elapsed - tier.alpha_s * ((q + tier.connections - 1) // tier.connections)
        if net > 0 and min(q, tier.connections) * tier.conn_bps >= tier.agg_bps:
            speeds.append(b / net)
    return replace(tier, agg_bps=median(speeds)) if speeds else tier
