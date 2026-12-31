"""Shared actions for forest planning, semantic schedules, and range retention."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from ..optimizer import DocumentCostSpec, LOREPlanner
from .physical import Extent, plan_reads, union


def ns(seconds: float) -> int:
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Seconds must be finite and nonnegative")
    return math.ceil(seconds * 1e9)


@dataclass(frozen=True)
class Action:
    name: str
    gpu_ns: int
    io_ns: int = 0
    parts: tuple[Extent, ...] = ()
    # Prefix replay can hide this much of the read before the GPU install.
    head_ns: int = 0

    def __post_init__(self):
        if (
            not self.name
            or any(not isinstance(v, int) or v < 0 for v in (self.gpu_ns, self.io_ns, self.head_ns))
            or self.head_ns > self.gpu_ns
            or (self.io_ns and not self.parts)
        ):
            raise ValueError("Invalid action time, head, or storage requirement")
        object.__setattr__(self, "parts", union(self.parts, adjacent=False))


@dataclass(frozen=True)
class Task:
    key: str
    actions: tuple[Action, ...]
    parents: tuple[str, ...] = ()
    pages: int = 0

    def __post_init__(self):
        object.__setattr__(self, "parents", tuple(self.parents))
        object.__setattr__(self, "actions", tuple(self.actions))
        if (
            not self.key
            or not self.actions
            or len({a.name for a in self.actions}) != len(self.actions)
            or len(set(self.parents)) != len(self.parents)
            or not isinstance(self.pages, int)
            or self.pages < 0
        ):
            raise ValueError("Invalid key, duplicate action or dependency, or invalid pages")


@dataclass(frozen=True)
class Event:
    key: str
    action: Action
    io_start_ns: int
    gpu_start_ns: int
    end_ns: int


@dataclass(frozen=True)
class Plan:
    time_ns: int
    lower_ns: int
    choices: tuple[tuple[str, Action], ...]
    events: tuple[Event, ...] = ()
    peak_pages: int = 0

    @property
    def parts(self):
        return union(p for _, a in self.choices for p in a.parts)

    @property
    def exact(self):
        return self.lower_ns == self.time_ns


class Infeasible(ValueError):
    """No plan in the current feasible set."""


def prefix_task(
    planner: LOREPlanner,
    doc: DocumentCostSpec,
    *,
    parent: str | None = None,
    extent: Extent | None = None,
    tile_tokens: int | None = None,
    layout=None,
    pages: int = 0,
) -> Task:
    """Build replay, full-read and legal split actions from a LORE profile.

    extent describes an independently readable segment. With tile_tokens,
    estimate a compact token-major layout if real BF16E8 Layout is unavailable.
    A real Layout is layer-major and relative to the start of this segment.
    The encoder charge applies to every nonempty head.
    """
    hw = planner.hardware
    length = doc.prefix_tokens - doc.shared_tokens
    if length <= 0 or doc.shared_tokens < 0 or doc.encoder_s < 0:
        raise ValueError("Invalid prefix interval or encoder time")
    if doc.parent_idx is not None and parent is None:
        raise ValueError("Translate parent_idx to its task key")
    if extent is not None and doc.stored_bytes is not None and extent.size != doc.stored_bytes:
        raise ValueError("Extent and stored size disagree")
    parents = () if parent is None else (parent,)

    def replay(x):
        return (
            ns(
                hw.incremental_prefill_seconds(doc.shared_tokens + x, doc.shared_tokens)
                + doc.encoder_s
            )
            if x
            else 0
        )

    actions = [Action("recompute", replay(length))]
    if layout is not None:
        if (
            layout.tokens != length
            or layout.layers != hw.num_layers
            or tile_tokens not in (None, layout.tile)
        ):
            raise ValueError("Tile geometry mismatch")
        tile_tokens = layout.tile
        if extent is None:
            extent = Extent(doc.doc_id, 0, layout.size)
        if layout.size != extent.size or doc.stored_bytes not in (None, extent.size):
            raise ValueError("Layout size mismatch")
    if extent is None and doc.stored_bytes is not None:
        extent = Extent(doc.doc_id, 0, doc.stored_bytes)
    if extent is not None:
        tier = planner.tiers[doc.tier]
        step = length if tile_tokens is None else tile_tokens
        if step < 1 or extent.size < (length + step - 1) // step:
            raise ValueError("No valid tile partition")
        for x in range(0, length, step):
            if layout is None:
                start = extent.start + extent.size * x // length
                pieces = [Extent(extent.object_id, start, extent.end)]
            else:
                pieces = []
                for layer in range(layout.layers):
                    lo, hi, *_ = layout.interval(layer, x, length)
                    if not 0 <= lo < hi <= extent.size:
                        raise ValueError("Out-of-bounds tile")
                    pieces.append(Extent(extent.object_id, extent.start + lo, extent.start + hi))
            read = plan_reads(tier, pieces)
            head = replay(x)
            gpu = head + ns(hw.paged_restore_gpu_seconds(length - x))
            actions.append(Action(f"split:{x}" if x else "load", gpu, read.io_ns, read.spans, head))
    return Task(doc.doc_id, tuple(actions), parents, pages)


def graph(tasks: Iterable[Task]):
    values = tuple(tasks)
    by_id = {v.key: i for i, v in enumerate(values)}
    if len(by_id) != len(values):
        raise ValueError("Duplicate task key")
    deps = []
    children = [[] for _ in values]
    for i, v in enumerate(values):
        if not set(v.parents) <= by_id.keys():
            raise ValueError(f"Unknown dependency of {v.key}")
        parents = tuple(by_id[p] for p in v.parents)
        deps.append(parents)
        for p in parents:
            children[p].append(i)
    pending = [len(d) for d in deps]
    order = [i for i, d in enumerate(deps) if not d]
    for i in order:
        for j in children[i]:
            pending[j] -= 1
            if not pending[j]:
                order.append(j)
    if len(order) != len(values):
        raise ValueError("Dependency cycle")
    return values, deps, children, order


def branch_tasks(
    planner: LOREPlanner,
    tree,
    *,
    tier: str,
    extents: dict[int, Extent],
    tile_tokens: int | None = None,
    layouts=None,
) -> tuple[Task, ...]:
    """Adapt a TokenBranchTree. Only supplied segments have external reads.

    IDs in extents must identify immutable objects for this model and prefix.
    Use layout manifests for layer-major tiles. Without layouts, setting
    tile_tokens is an explicit token-major storage model assumption.
    """
    segments = {s.node_id: s for s in tree.segments}
    if (
        len(segments) != len(tree.segments)
        or not extents.keys() <= segments.keys()
        or (layouts is not None and not layouts.keys() <= extents.keys())
        or tree.page_tokens < 1
    ):
        raise ValueError("Invalid tree or unknown manifest segment")
    tasks = []
    for key, s in segments.items():
        parent = None
        if s.parent_id is not None:
            prev = segments.get(s.parent_id)
            if prev is None or prev.end_tok != s.start_tok:
                raise ValueError("Disconnected prefix history")
            parent = str(prev.node_id)
        elif s.start_tok:
            raise ValueError("A root must begin at zero")
        doc = DocumentCostSpec(str(key), s.end_tok, tier=tier, shared_tokens=s.start_tok)
        pages = (s.end_tok - s.start_tok + tree.page_tokens - 1) // tree.page_tokens
        tasks.append(
            prefix_task(
                planner,
                doc,
                parent=parent,
                extent=extents.get(key),
                pages=pages,
                tile_tokens=tile_tokens,
                layout=(layouts or {}).get(key),
            )
        )
    graph(tasks)
    return tuple(tasks)
