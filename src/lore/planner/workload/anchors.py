"""Alternative execution modes for independent anchors with private probe groups."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from dataclasses import dataclass

from .model import Action, Event, Infeasible, Plan, Task, graph
from .physical import Extent, covers, union


@dataclass(frozen=True)
class _Group:
    io: int
    gpu: int
    head: int
    stages: tuple[tuple[str, Action], ...]

    def order_key(self):
        # Johnson's pairwise test applied to the adjusted times. The first
        # adjusted time can be negative. The adjacent-interchange proof still
        # holds because only differences and minima enter the comparison.
        if self.io <= self.gpu:
            return (0, self.io - self.head)
        return (1, self.head - self.gpu)


def schedule_anchors(
    tasks: Iterable[Task],
    *,
    stored: Iterable[Extent] | None = None,
    page_limit: int | None = None,
    max_vectors: int | None = None,
    stats: dict | None = None,
) -> Plan:
    """Exact scheduling for a forest of depth one, or a certified bounded search.

    A root may be recomputed, restored or split. Its consumers must be
    GPU-only terminal tasks with one parent. They are bundled after their
    anchor. All reads can be prefetched from time zero. Enumerate mode vectors
    in increasing dual penalty, optimizing order by adjacent interchange.
    """
    nodes, deps, children, _ = graph(tasks)
    if (max_vectors is not None and (not isinstance(max_vectors, int) or max_vectors < 1)) or (
        page_limit is not None and (not isinstance(page_limit, int) or page_limit < 0)
    ):
        raise ValueError("Invalid vector limit or page budget")
    kept = None if stored is None else union(stored)
    options = []
    peak = 0
    for i, t in enumerate(nodes):
        if deps[i]:
            if len(deps[i]) > 1 or children[i] or any(a.parts or a.io_ns for a in t.actions):
                raise ValueError("Expected private GPU-only leaves directly below each anchor")
            continue
        probes = tuple(
            (nodes[j].key, min(nodes[j].actions, key=lambda a: a.gpu_ns)) for j in children[i]
        )
        peak = max(peak, t.pages + max((nodes[j].pages for j in children[i]), default=0))
        suffix = sum(a.gpu_ns for _, a in probes)
        modes = [
            _Group(a.io_ns, a.gpu_ns + suffix, a.head_ns, ((t.key, a), *probes))
            for a in t.actions
            if kept is None or covers(kept, a.parts)
        ]
        if not modes:
            raise Infeasible("An anchor lacks a feasible mode")
        options.append(modes)
    if page_limit is not None and peak > page_limit:
        raise Infeasible("Anchor and consumer cannot coexist in the page budget")

    # Last anchor with io > gpu leaves at least gpu-head on the critical
    # path after its read. Later groups contribute >= their read times.
    # If all are GPU-heavy, the aggregate GPU excess gives a second case.
    tails = [a.gpu - a.head for row in options for a in row if a.io > a.gpu]
    slack = [min((a.gpu - a.io for a in row if a.io <= a.gpu), default=None) for row in options]
    if None not in slack:
        tails.append(sum(slack))
    tail = min(tails)
    den = 1 << 36

    def price(a, k):
        return k * a.gpu + (den - k) * a.io

    lo, hi = 0, den
    while lo < hi:
        mid = (lo + hi) // 2
        modes = [min(row, key=lambda a, w=mid: price(a, w)) for row in options]
        if sum(a.gpu - a.io for a in modes) > tail:
            lo = mid + 1
        else:
            hi = mid
    k = lo
    for row in options:
        row.sort(key=lambda a: price(a, k))
    base = (den - k) * tail + sum(price(row[0], k) for row in options)
    # Every vector has one path of nondecreasing changed indices. A queue
    # item bounds its complete subtree because all increments are nonnegative.
    queue = [(base, (0,) * len(options), 0)]
    best = None
    count = 0
    winner = None

    def evaluate(indices):
        nonlocal best, winner, count
        groups = sorted((row[j] for row, j in zip(options, indices)), key=_Group.order_key)
        count += 1
        io = gpu = 0
        for a in groups:
            io += a.io
            gpu = max(gpu, io - a.head) + a.gpu
        if best is None or gpu < best:
            best = gpu
            winner = groups

    # Small mode changes near a dual tie can have a large impact on
    # resource balance. Seed the upper bound before exploring equal-price
    # combinations. Keep the original search queue for the lower bound.
    if any(len(row) > 2 for row in options):
        seed = queue[0][1]
        for i, row in enumerate(options):
            for j in range(1, len(row)):
                if max_vectors is not None and count >= max_vectors // 4:
                    break
                evaluate(seed[:i] + (j,) + seed[i + 1 :])
    while queue:
        lower = (queue[0][0] + den - 1) // den
        if best is not None and (
            lower >= best or (max_vectors is not None and count >= max_vectors)
        ):
            break
        value, indices, start = heapq.heappop(queue)
        evaluate(indices)
        for i in range(start, len(options)):
            row = options[i]
            j = indices[i]
            if j + 1 == len(row):
                continue
            delta = price(row[j + 1], k) - price(row[j], k)
            if (value + delta + den - 1) // den >= best:
                continue
            nxt = indices[:i] + (j + 1,) + indices[i + 1 :]
            heapq.heappush(queue, (value + delta, nxt, i))
    lower = min(best, (queue[0][0] + den - 1) // den) if queue else best
    if stats is not None:
        stats.update(
            evaluated_vectors=count, tail_bound_ns=tail, dual_lower_ns=(base + den - 1) // den
        )
    events = []
    io = gpu = 0
    for group in winner:
        for key, mode in group.stages:
            start = max(gpu, io + mode.io_ns - mode.head_ns)
            gpu = start + mode.gpu_ns
            events.append(Event(key, mode, io, start, gpu))
            io += mode.io_ns
    if gpu != best:
        raise ArithmeticError("Inconsistent bundled schedule")
    return Plan(best, lower, tuple((e.key, e.action) for e in events), tuple(events), peak)
