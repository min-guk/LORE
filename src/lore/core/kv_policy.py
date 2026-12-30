"""Deterministic single-tier KV selection and bounded materialization (`lore-kv`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from lore.core.types import lore_env

STATIC = ("recompute_only", "load_all", "per_record", "batch_static")


def selector() -> str:
    """Return the explicit experiment policy, or keep the existing engine plan."""
    name = lore_env("LORE_KV_SELECTOR", "native") or "native"
    if name not in (*STATIC, "guarded", "native"):
        raise ValueError(f"Unknown LORE_KV_SELECTOR {name!r}")
    return name


def lookahead() -> int:
    """Count extra positions after the first crossing, including rejected groups."""
    raw = lore_env("LORE_KV_CONTRACT_LOOKAHEAD", "1")
    count = int(raw if raw is not None else "1")
    if count < 0:
        raise ValueError("LORE_KV_CONTRACT_LOOKAHEAD must be nonnegative")
    return count


@dataclass(frozen=True)
class Batch:
    """Price every active node, including nodes without a stored copy."""

    prefill: tuple[float, ...]
    restore: tuple[float, ...]
    sizes: tuple[float, ...]
    parents: tuple[int | None, ...]
    groups: tuple[tuple[int, ...], ...]

    @classmethod
    def price(cls, prefill, restore, sizes, parents=None) -> "Batch":
        """Fix the order without consulting bandwidth, suffix work or availability."""
        n = len(prefill)
        parents = (None,) * n if parents is None else tuple(parents)
        if len(parents) != n or len(restore) != n or len(sizes) != n:
            raise ValueError("Unequal cost vector lengths")
        if any(
            not math.isfinite(x) or x < 0
            for xs in (prefill, restore, sizes)
            for x in xs
        ):
            raise ValueError("Costs must be finite and nonnegative")
        done = set()
        for i in range(n):
            path = set()
            while i is not None and i not in done:
                if i in path or not 0 <= i < n:
                    raise ValueError("Invalid parent or cycle")
                path.add(i)
                i = parents[i]
            done.update(path)
        savings = [p - g for p, g in zip(prefill, restore, strict=True)]
        if any(p is not None for p in parents):
            from lore.core.kv_branch_store import solve_tree_lagrangian

            _, _, bundles = solve_tree_lagrangian(
                parents, savings, [max(1, round(b)) for b in sizes]
            )
            groups = []
            # Separate unrelated roots at a tied density. Keep every dependency
            # inside a component or an earlier group.
            for bundle in bundles:
                parts: dict[int, list[int]] = {}
                roots: dict[int, int] = {}
                for i in bundle.node_ids:
                    par_i = parents[i]
                    root = roots.get(par_i, i) if par_i is not None else i
                    roots[i] = root
                    parts.setdefault(root, []).append(i)
                groups.extend(
                    tuple(part)
                    for part in parts.values()
                    if sum(savings[i] for i in part) > 0
                )
        else:
            order = sorted(
                (i for i in range(n) if savings[i] > 0),
                key=lambda i: (-savings[i] / max(sizes[i], 1e-30), i),
            )
            groups = [(i,) for i in order]
        return cls(tuple(prefill), tuple(restore), tuple(sizes), parents, tuple(groups))

    def saving(self, nodes) -> float:
        """Return GPU seconds saved by restoring the selected nodes."""
        return sum(self.prefill[i] - self.restore[i] for i in nodes)

    def volume(self, nodes) -> float:
        """Return total bytes for the selected nodes."""
        return sum(self.sizes[i] for i in nodes)

    def horizon(self, q, bandwidth, extra) -> int:
        """Return the crossing-inclusive prefix length plus bounded lookahead."""
        if (
            not math.isfinite(q)
            or q < 0
            or not math.isfinite(bandwidth)
            or bandwidth <= 0
        ):
            raise ValueError("Invalid fixed GPU time or bandwidth")
        if not isinstance(extra, int) or extra < 0:
            raise ValueError("Lookahead must be a nonnegative integer")
        gpu = sum(self.prefill) + q
        size = 0.0
        for k, group in enumerate(self.groups, 1):
            gpu -= self.saving(group)
            size += self.volume(group)
            if size / bandwidth >= gpu:
                return min(len(self.groups), k + extra)
        return len(self.groups)

    def materialize(self, q_cap, bw_cap, extra) -> set[int]:
        """Store every candidate the bounded selector can inspect under both caps."""
        end = self.horizon(q_cap, bw_cap, extra)
        return {i for group in self.groups[:end] for i in group}

    def feasible(self, available) -> set[int]:
        """Drop every node missing a required ancestor."""
        present = set(available)
        result: set[int] = set()
        blocked: set[int] = set()
        for i in sorted(present):
            if not 0 <= i < len(self.parents):
                raise ValueError("Unknown candidate")
            path = []
            while i in present and i not in result and i not in blocked:
                path.append(i)
                i = self.parents[i]  # type: ignore[assignment]
            if i is None or i in result:
                result.update(path)
            else:
                blocked.update(path)
        return result

    def choose(self, q, bandwidth, extra, available=None) -> set[int]:
        """Admit complete feasible groups only on a strict ideal time improvement."""
        end = self.horizon(q, bandwidth, extra)
        present = set(range(len(self.parents))) if available is None else set(available)
        gpu = sum(self.prefill) + q
        size = 0.0
        chosen: set[int] = set()
        for group in self.groups[:end]:
            members = set(group)
            if not members <= present or any(
                p is not None and p not in chosen and p not in members
                for p in (self.parents[i] for i in group)
            ):
                continue
            after = gpu - self.saving(group)
            volume = size + self.volume(group)
            if max(after, volume / bandwidth) < max(gpu, size / bandwidth):
                chosen.update(group)
                gpu, size = after, volume
        return chosen

    def tail_bound(self, chosen, q, bandwidth, extra) -> float:
        """Bound ideal seconds saved by continuing the same full-store scan."""
        end = self.horizon(q, bandwidth, extra)
        remaining = sum(self.saving(group) for group in self.groups[end:])
        gpu = q + sum(self.prefill) - self.saving(sorted(chosen))
        io = self.volume(sorted(chosen)) / bandwidth
        return min(remaining, max(0.0, gpu - io))

    def select(self, policy, available, q, bandwidth, extra) -> set[int]:
        """Apply one fixed policy on the same active set and read prices."""
        valid = self.feasible(available)
        if policy == "recompute_only":
            return set()
        if policy == "load_all":
            return valid
        if policy == "per_record":
            return self.feasible(
                i
                for i in valid
                if self.prefill[i] > self.restore[i] + self.sizes[i] / bandwidth
            )
        if policy == "batch_static":
            return self.choose(q, bandwidth, extra, valid)
        raise ValueError(f"Unknown static policy {policy!r}")


def decide(
    batch: Batch,
    available,
    q: float,
    bandwidth: float,
    policy: str,
    *,
    read_cost,
    extra: int,
    prior=None,
    pending: float = 0.0,
    setup: float = 0.0,
    dispatch: float = 0.0,
    ids=None,
):
    """Score legal alternatives before any read on one storage tier."""
    if any(x < 0 or not math.isfinite(x) for x in (pending, setup, dispatch)):
        raise ValueError("Invalid read overhead")
    available = set(available)
    valid = batch.feasible(available)
    required = batch.materialize(q, bandwidth, extra)
    full = batch.choose(q, bandwidth, extra)
    choices: dict[str, set[int]] = {}
    if policy == "guarded":
        choices["recompute_only"] = set()
        if prior is not None:
            choices["engine"] = batch.feasible(valid.intersection(prior))
        choices["batch_static"] = batch.choose(q, bandwidth, extra, valid)
        if required - valid:
            choices["available_scan"] = batch.choose(
                q, bandwidth, len(batch.groups), valid
            )
        choices["per_record"] = batch.select("per_record", valid, q, bandwidth, extra)
        choices["load_all"] = valid
    else:
        choices[policy] = batch.select(policy, valid, q, bandwidth, extra)

    def score(nodes):
        gpu = q + sum(
            batch.restore[i] if i in nodes else p for i, p in enumerate(batch.prefill)
        )
        io = pending + (read_cost(nodes) if nodes else 0.0)
        host = setup + len(nodes) * dispatch if nodes else 0.0
        if not math.isfinite(io) or io < 0:
            raise ValueError("Invalid predicted I/O")
        return dict(gpu_s=gpu, io_s=io, host_s=host, predicted_s=host + max(gpu, io))

    scores = {name: score(nodes) for name, nodes in choices.items()}
    winner = min(
        choices, key=lambda name: (scores[name]["predicted_s"], len(choices[name]))
    )
    chosen = choices[winner]
    ids = range(len(batch.parents)) if ids is None else ids
    trace = dict(
        selector=policy,
        winner=winner,
        active=len(ids),
        available=len(available),
        feasible=len(valid),
        missing_parents=len(available - valid),
        full_static_count=len(full),
        uncovered_nodes=len(required - valid),
        ideal_tail_bound_s=batch.tail_bound(full, q, bandwidth, extra),
        inspected_groups=batch.horizon(q, bandwidth, extra),
        full_static_ids=[ids[i] for i in sorted(full)] if full != chosen else None,
        full_static_match=chosen == full if policy == "batch_static" else None,
        fixed_gpu_s=q,
        bandwidth_Bps=bandwidth,
        extra_groups=extra,
        chosen_ids=[ids[i] for i in sorted(chosen)],
        scores=scores,
        **scores[winner],
    )
    return chosen, trace
