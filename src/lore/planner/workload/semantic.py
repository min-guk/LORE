"""Schedule semantic pipelines with shared anchors and explicit consumer edges."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .model import Event, Infeasible, Plan, Task, graph
from .physical import Extent, covers, union


@dataclass(slots=True)
class _Label:
    done: int
    gpu: int
    io: int
    peak: int
    prev: _Label | None
    event: Event | None


class SearchLimit(RuntimeError):
    """A bounded search ran out of states. This does not prove infeasibility."""


def schedule(
    tasks: Iterable[Task],
    *,
    stored: Iterable[Extent] | None = None,
    page_limit: int | None = None,
    beam: int | None = None,
) -> Plan:
    """Optimize GPU task order, actions and prefetches.

    Reads are known at time zero, use one I/O resource and may be buffered
    until installation. Each task has one contiguous GPU interval. Precedence
    governs GPU starts. Retain outputs through their final consumer, inclusive.
    A bounded search reports a global lower bound including discarded states.
    """
    nodes, deps, children, order = graph(tasks)
    if (beam is not None and (not isinstance(beam, int) or beam < 1)) or (
        page_limit is not None and (not isinstance(page_limit, int) or page_limit < 0)
    ):
        raise ValueError("Invalid beam or page limit")
    kept = None if stored is None else union(stored)
    actions = [tuple(a for a in t.actions if kept is None or covers(kept, a.parts)) for t in nodes]
    if any(not m for m in actions):
        raise Infeasible("A task has no executable action")
    pred = [sum(1 << i for i in d) for d in deps]
    consumers = [sum(1 << i for i in d) for d in children]
    n = len(nodes)
    min_gpu = [min(a.gpu_ns for a in row) for row in actions]
    min_io = [min(a.io_ns for a in row) for row in actions]
    # Valid dual bounds for any weight. Include all-compute and all-I/O prices.
    den = 1024

    def price(k, a):
        return k * a.gpu_ns + (den - k) * a.io_ns

    lo, hi = 0, den
    while lo < hi:
        k = (lo + hi) // 2
        picked = [min(row, key=lambda a, w=k: price(w, a)) for row in actions]
        if sum(a.gpu_ns - a.io_ns for a in picked) > 0:
            lo = k + 1
        else:
            hi = k
    weight = lo
    dual = [min(price(weight, a) for a in row) for row in actions]
    # Only a tie breaker in the bounded search. Depth never changes a bound.
    path = [0] * n
    for i in reversed(order):
        path[i] = min_gpu[i] + max((path[j] for j in children[i]), default=0)

    def remaining(mask):
        return [i for i in range(n) if not mask >> i & 1]

    def priority(label, remaining_cost):
        g, r, v, depth = remaining_cost
        lower = max(
            label.gpu + g,
            label.io + r,
            (weight * label.gpu + (den - weight) * label.io + v + den - 1) // den,
        )
        return lower, depth, label.gpu, label.io

    states = {0: [_Label(0, 0, 0, 0, None, None)]}
    discarded = None
    for _ in range(n):
        next_states = {}
        for mask, labels in states.items():
            live = sum(
                t.pages for i, t in enumerate(nodes) if mask >> i & 1 and consumers[i] & ~mask
            )
            for i in remaining(mask):
                if pred[i] & ~mask:
                    continue
                used = live + nodes[i].pages
                if page_limit is not None and used > page_limit:
                    continue
                nxt = mask | 1 << i
                row = next_states.setdefault(nxt, [])
                for old in labels:
                    for a in actions[i]:
                        io = old.io + a.io_ns
                        start = max(old.gpu, io - a.head_ns)
                        end = start + a.gpu_ns
                        if any(x.gpu <= end and x.io <= io for x in row):
                            continue
                        row[:] = [x for x in row if x.gpu < end or x.io < io]
                        event = Event(nodes[i].key, a, old.io, start, end)
                        row.append(_Label(nxt, end, io, max(used, old.peak), old, event))
        if not next_states:
            if discarded is not None:
                raise SearchLimit("Beam exhausted, retry with a wider or unbounded search")
            raise Infeasible("No order meets the page budget without eviction")
        if beam is not None and sum(map(len, next_states.values())) > beam:
            ranked = []
            for mask, row in next_states.items():
                left = remaining(mask)
                rem = (
                    sum(min_gpu[j] for j in left),
                    sum(min_io[j] for j in left),
                    sum(dual[j] for j in left),
                    max((path[j] for j in left), default=0),
                )
                ranked.extend((priority(x, rem), x) for x in row)
            ranked.sort(key=lambda pair: pair[0])
            lb = ranked[beam][0][0]
            discarded = lb if discarded is None else min(discarded, lb)
            next_states = {}
            for _, label in ranked[:beam]:
                next_states.setdefault(label.done, []).append(label)
        states = next_states
    last = min(states[(1 << n) - 1], key=lambda x: (x.gpu, x.io))
    events = []
    cur = last
    while cur.event is not None:
        events.append(cur.event)
        cur = cur.prev
    events.reverse()
    lb = last.gpu if discarded is None else min(discarded, last.gpu)
    return Plan(last.gpu, lb, tuple((e.key, e.action) for e in events), tuple(events), last.peak)
