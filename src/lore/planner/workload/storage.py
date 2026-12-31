"""Certify actual per-query plans against full-store lower bounds."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import Literal

from .anchors import schedule_anchors
from .forest import tree_frontier
from .model import Action, Event, Infeasible, Plan, Task, graph
from .physical import Extent, atoms, covers, union, volume
from .semantic import schedule


@dataclass(frozen=True)
class Query:
    name: str
    tasks: tuple[Task, ...]
    kind: Literal["tree", "dag", "anchors"] = "tree"
    fixed_ns: int = 0
    tail_ns: int = 0
    require_loaded_parent: bool = True  # tree only
    quantum_ns: int = 1
    page_limit: int | None = None  # DAG only
    beam: int | None = None  # DAG only

    max_vectors: int | None = None  # independent anchors only

    def __post_init__(self):
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if self.kind != "anchors" and self.max_vectors is not None:
            raise ValueError("Vector limit is for independent anchors")
        if self.kind != "dag" and self.beam is not None:
            raise ValueError("Beam width is for general DAGs")
        if not self.name or self.kind not in ("tree", "dag", "anchors"):
            raise ValueError("Need a named tree or DAG query")
        if self.kind != "tree" and (self.fixed_ns or self.tail_ns or self.quantum_ns != 1):
            raise ValueError("Explicitly model DAG suffixes as GPU tasks")
        if self.kind == "tree" and (self.page_limit is not None or self.beam is not None):
            raise ValueError("Memory constraints and beam are DAG options")

    def solve(self, stored=None, cache=None):
        if self.kind == "anchors":
            return schedule_anchors(
                self.tasks, stored=stored, page_limit=self.page_limit, max_vectors=self.max_vectors
            )
        if self.kind == "dag":
            return schedule(self.tasks, stored=stored, page_limit=self.page_limit, beam=self.beam)
        return self._frontier(stored, cache).solve(self.fixed_ns, self.tail_ns)

    def _frontier(self, stored, cache):
        key = (self.tasks, self.quantum_ns, self.require_loaded_parent)
        if stored is None and cache is not None and key in cache:
            return cache[key]
        f = tree_frontier(
            self.tasks,
            stored=stored,
            quantum_ns=self.quantum_ns,
            require_loaded_parent=self.require_loaded_parent,
        )
        if stored is None and cache is not None:
            cache[key] = f
        return f


def replay(query: Query, choices: Iterable[tuple[str, Action]], stored=None) -> Plan:
    """Independently reconstruct the time, residency and physical requirements."""
    nodes, _, children, _ = graph(query.tasks)
    ordered = tuple(choices)
    chosen = dict(ordered)
    if len(chosen) != len(ordered) or set(chosen) != {t.key for t in nodes}:
        raise ValueError("Missing, unknown or duplicate decisions")
    kept = None if stored is None else union(stored)
    for t in nodes:
        a = chosen[t.key]
        if a not in t.actions:
            raise ValueError("Unrecognized action")
        if kept is not None and not covers(kept, a.parts):
            raise Infeasible("Required KV bytes absent")
        if query.kind == "tree":
            if len(t.parents) > 1:
                raise ValueError("Not a forest")
            if (
                query.require_loaded_parent
                and a.parts
                and any(not chosen[p].parts for p in t.parents)
            ):
                raise Infeasible("Missing ancestor read")
    if query.kind == "tree":
        t = max(
            query.fixed_ns + sum(a.gpu_ns for a in chosen.values()),
            query.tail_ns + sum(a.io_ns for a in chosen.values()),
        )
        return Plan(t, 0, ordered)
    by_key = {t.key: t for t in nodes}
    uses = {t.key: len(children[i]) for i, t in enumerate(nodes)}
    gpu = io = live = peak = 0
    events = []
    seen = set()
    for key, a in ordered:
        task = by_key[key]
        if not set(task.parents) <= seen:
            raise Infeasible("Consumer precedes its producer")
        peak = max(peak, live + task.pages)
        if query.page_limit is not None and peak > query.page_limit:
            raise Infeasible("Page limit exceeded")
        if uses[key]:
            live += task.pages
        for p in task.parents:
            uses[p] -= 1
            if uses[p] == 0:
                live -= by_key[p].pages
        seen.add(key)
        start = max(gpu, io + a.io_ns - a.head_ns)
        gpu = start + a.gpu_ns
        events.append(Event(key, a, io, start, gpu))
        io += a.io_ns
    return Plan(gpu, 0, ordered, tuple(events), peak)


@dataclass(frozen=True)
class Witness:
    name: str
    reference: Plan
    deadline_ns: int
    execution: Plan


@dataclass(frozen=True)
class Certificate:
    stored: tuple[Extent, ...]
    full_bytes: int
    storage_lower_bytes: int
    minimum_proved: bool
    witnesses: tuple[Witness, ...]

    @property
    def stored_bytes(self):
        return volume(self.stored)


class Uncertified(RuntimeError):
    """Tighten full-store bounds before promising a smaller loss."""


def _byte_bound(query, deadline):
    # Relax dependencies and I/O. The minimum storage for a GPU budget is
    # bounded below by fractional choices on each task's lower convex hull.
    # Never sum bytes of shared physical regions across separate tasks.
    task_parts = [union(p for a in t.actions for p in a.parts) for t in query.tasks]
    if sum(volume(row) for row in task_parts) != volume(p for row in task_parts for p in row):
        return 0
    edges = []
    need = query.fixed_ns - deadline
    total = 0
    for t in query.tasks:
        hull = []
        for x, y in sorted((volume(a.parts), a.gpu_ns) for a in t.actions):
            if hull and y >= hull[-1][1]:
                continue
            while len(hull) > 1:
                x0, y0 = hull[-2]
                x1, y1 = hull[-1]
                if (y0 - y1) * (x - x1) > (y1 - y) * (x1 - x0):
                    break
                hull.pop()
            hull.append((x, y))
        total += hull[0][0]
        need += hull[0][1]
        for (x, y), (u, v) in pairwise(hull):
            edges.append((Fraction(y - v, u - x), u - x, y - v))
    for _, width, saving in sorted(edges, reverse=True):
        if need <= 0:
            break
        gain = min(need, saving)
        total += (gain * width + saving - 1) // saving
        need -= gain
    return total


def _compact(query, plan, deadline):
    # Try replacing one read by a proper subset. The old GPU order is replayed.
    # Only feasible substitutions survive. This is an upper bound, not a proof
    # of minimum footprint.
    choices = list(plan.choices)
    table = {t.key: t for t in query.tasks}
    for i, (key, old) in enumerate(choices):
        if not old.parts:
            continue
        for a in sorted(table[key].actions, key=lambda x: volume(x.parts)):
            if volume(a.parts) >= volume(old.parts) or not covers(old.parts, a.parts):
                continue
            choices[i] = (key, a)
            try:
                trial = replay(query, choices)
            except Infeasible:
                continue
            if trial.time_ns <= deadline:
                break
        else:
            choices[i] = (key, old)
    return replay(query, choices)


def materialize(queries: Iterable[Query], epsilon: float, *, exact_limit: int = 10) -> Certificate:
    """Minimize the interval union exactly on small instances, certify on large ones.

    A finite query catalogue is the contract. Modes and costs do not change
    upon omission. Any coalesced gap is charged as stored in the action.
    """
    qs = tuple(queries)
    if not qs or len({q.name for q in qs}) != len(qs) or exact_limit < 0:
        raise ValueError("Provide distinct queries and a nonnegative enumeration limit")
    rate = 1 + Fraction(str(epsilon))
    if rate < 1:
        raise ValueError("Negative loss tolerance")

    def budget(t):
        return (t * rate.numerator) // rate.denominator

    all_parts = atoms(p for q in qs for t in q.tasks for a in t.actions for p in a.parts)
    cache = {}
    refs = [q.solve(cache=cache) for q in qs]
    targets = [budget(r.lower_ns) for r in refs]
    minimum = max(_byte_bound(q, budget(r.time_ns)) for q, r in zip(qs, refs))
    picks = []
    for q, r, d in zip(qs, refs, targets):
        if r.time_ns > d:
            raise Uncertified(
                f"{q.name}: full-store gap exceeds tolerance. Reduce quantum or widen beam."
            )
        options = [r]
        if q.kind == "tree":
            options.append(q._frontier(None, cache).solve(q.fixed_ns, q.tail_ns, deadline_ns=d))
        picks.append([_compact(q, plan, d) for plan in options])

    def kept(plans):
        return union(p for plan in plans for p in plan.parts)

    # Compare the whole catalogue when substituting a cheaper local plan.
    best = list(refs)
    for j, options in enumerate(picks):
        best[j] = min(
            [best[j], *options],
            key=lambda plan, i=j: volume(kept(best[:i] + [plan] + best[i + 1 :])),
        )
    store = kept(best)
    exact = all(q.quantum_ns == 1 and q.beam is None and q.max_vectors is None for q in qs)
    if exact and len(all_parts) <= exact_limit:
        candidates = []
        for mask in range(1 << len(all_parts)):
            candidate = tuple(p for j, p in enumerate(all_parts) if mask >> j & 1)
            size = sum(p.size for p in candidate)
            if minimum <= size < volume(store):
                candidates.append((size, candidate))
        for _, candidate in sorted(candidates):
            trial = []
            for q, limit in zip(qs, targets):
                try:
                    plan = q.solve(candidate)
                except Infeasible:
                    break
                if plan.time_ns > limit:
                    break
                trial.append(plan)
            else:
                best = trial
                store = kept(best)
                break
        minimum = volume(store)
    witnesses = []
    for q, r, d, pick in zip(qs, refs, targets, best):
        run = replay(q, pick.choices, store)
        if run.time_ns > d or run.time_ns != pick.time_ns or minimum > volume(store):
            raise ArithmeticError("Storage certificate validation failed")
        witnesses.append(Witness(q.name, r, d, run))
    return Certificate(
        store, volume(all_parts), minimum, minimum == volume(store), tuple(witnesses)
    )
