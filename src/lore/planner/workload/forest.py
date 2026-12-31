"""Pareto DP on a shared prefix forest. One item per distinct KV segment."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .model import Infeasible, Plan, Task, graph
from .physical import Extent, covers, union


@dataclass(frozen=True)
class Frontier:
    tasks: tuple[Task, ...]
    width: int
    quantum_ns: int
    # rounded-down I/O units, GPU time, actual I/O time, packed action IDs
    labels: tuple[tuple[int, int, int, int], ...]

    def solve(self, fixed_ns: int = 0, tail_ns: int = 0, *, deadline_ns: int | None = None) -> Plan:
        """Charge the constant suffix once, including any last-block tail."""
        if not (
            isinstance(fixed_ns, int) and isinstance(tail_ns, int) and 0 <= tail_ns <= fixed_ns
        ):
            raise ValueError("Require 0 <= tail_ns <= fixed_ns")
        lb = min(max(fixed_ns + w, tail_ns + u * self.quantum_ns) for u, w, _, _ in self.labels)
        options = ((max(fixed_ns + w, tail_ns + r), r, k) for _, w, r, k in self.labels)
        if deadline_ns is None:
            t, _, code = min(options)
        else:
            pick = min(((r, t, k) for t, r, k in options if t <= deadline_ns), default=None)
            if pick is None:
                raise Infeasible("No retained frontier label meets the deadline")
            _, t, code = pick
        mask = (1 << self.width) - 1
        decoded = tuple(
            (v.key, v.actions[(code >> (i * self.width)) & mask]) for i, v in enumerate(self.tasks)
        )
        return Plan(t, lb, decoded)


def tree_frontier(
    tasks: Iterable[Task],
    *,
    stored: Iterable[Extent] | None = None,
    require_loaded_parent: bool = True,
    quantum_ns: int = 1,
) -> Frontier:
    """Compose node-local read groups, allowing ideal overlap with the GPU.

    A skip jumps past the whole subtree under ancestor closure. With
    require_loaded_parent=False a recomputed parent is sufficient. Rounding
    each read down for pruning preserves a lower bound. Executable choices
    are always scored on their original costs.
    """
    nodes, deps, children, _ = graph(tasks)
    if any(len(p) > 1 for p in deps):
        raise ValueError("Use schedule for multi-parent dependencies")
    if not isinstance(quantum_ns, int) or quantum_ns < 1:
        raise ValueError("Positive integer time quantum required")
    kept = None if stored is None else union(stored)
    width = max(1, (max((len(t.actions) for t in nodes), default=1) - 1).bit_length())
    stack = [i for i in reversed(range(len(nodes))) if not deps[i]]
    order = []
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(reversed(children[v]))
    n = len(order)
    sizes = [1] * n
    for i in reversed(order):
        sizes[i] += sum(sizes[c] for c in children[i])

    users = Counter(p + sizes[i] for p, i in enumerate(order))
    forced = [None] * n
    # Forest DP over preorder positions. Discard a frontier after its last use.
    labels = {n: ((0, 0, 0, 0),)}
    for pos in reversed(range(n)):
        v = order[pos]
        end = pos + sizes[v]
        skip = min(
            ((a.gpu_ns, j << (v * width)) for j, a in enumerate(nodes[v].actions) if not a.parts),
            default=None,
        )
        if skip is not None and all(forced[c] is not None for c in children[v]):
            forced[v] = (
                skip[0] + sum(forced[c][0] for c in children[v]),
                skip[1] + sum(forced[c][1] for c in children[v]),
            )
        row = {}

        def merge(source, w, r, k, dest=row):
            step = r // quantum_ns
            for u, g, t, code in source:
                idx = u + step
                val = (g + w, t + r, code | k)
                if idx not in dest or val < dest[idx]:
                    dest[idx] = val

        if require_loaded_parent and forced[v] is not None:
            w, code = forced[v]
            merge(labels[end], w, 0, code)
        for j, a in enumerate(nodes[v].actions):
            if require_loaded_parent and not a.parts:
                continue
            if kept is None or covers(kept, a.parts):
                merge(labels[pos + 1], a.gpu_ns, a.io_ns, j << (v * width))
        best = None
        out = []
        for u in sorted(row):
            w, r, k = row[u]
            if best is None or w < best:
                out.append((u, w, r, k))
                best = w
        labels[pos] = tuple(out)
        users[end] -= 1
        for dest in {end, pos + 1}:
            if not users[dest]:
                labels.pop(dest, None)
    if not labels[0]:
        raise Infeasible("No ancestor-feasible plan for the stored ranges")
    return Frontier(nodes, width, quantum_ns, labels[0])
