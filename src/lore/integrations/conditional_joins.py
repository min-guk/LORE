"""One causal join executor for local labels, controlled inference and live inference.

Only the predict callback observes predicate values. Each call completes a
barrier. Documents with identical text retain distinct relational identities.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from itertools import islice

from quail_b.queries import FILTER_SELECTIVITY_ESTIMATES as FILTER
from quail_b.queries import JOIN_SELECTIVITY_ESTIMATES as JOIN
from quail_b.substrait import Filter, Join

from lore.planner.workload.conditional import GateHistory, Wave, stochastic
from lore.planner.workload.probes import block, branch_menu, charge, hit_rank, policy_for, price

STARS = ("FEV-7", "FEV-8", "FEV-9", "BIO-4", "IMDB-8", "IMDB-9", "IMDB-10")
SINGLES = ("CUAD-13", "CUAD-14", "LEP-3", "LEP-4", "LEP-5")


@dataclass(frozen=True)
class Arm:
    restore: str  # cf | stats | ordered | matched | joint | mean | risk
    route: str = "full"  # full | gate | resume | pilot | priced
    online: bool = False

    @property
    def mode(self):
        if self.restore in ("joint", "risk", "mean"):
            return "cuts"
        return "cf" if self.restore == "cf" else "stats"


ARMS = {
    "cf": Arm("cf"),
    "stats": Arm("stats"),
    "ordered": Arm("ordered"),
    "joint": Arm("joint"),
    "matched": Arm("matched"),
    "online": Arm("joint", online=True),
    "mean": Arm("mean", online=True),
    "risk": Arm("risk", online=True),
    "cf_gate": Arm("cf", "gate"),
    "cf_resume": Arm("cf", "resume"),
    "stats_resume": Arm("stats", "resume"),
    "ordered_resume": Arm("ordered", "resume"),
    "joint_gate": Arm("joint", "gate"),
    "joint_resume": Arm("joint", "resume"),
    "matched_resume": Arm("matched", "resume"),
    "ordered_pilot": Arm("ordered", "pilot"),
    "joint_pilot": Arm("joint", "pilot"),
    "ordered_priced": Arm("ordered", "priced"),
    "joint_priced": Arm("joint", "priced"),
}


def default_arm(query_id):
    """The default is independent of labels, hardware and comparison settings."""
    if query_id in SINGLES:
        return "joint"
    if query_id in STARS:
        return "joint_resume"
    raise ValueError(f"Unsupported conditional join {query_id!r}")


def supports(spec):
    """Guard the exact ID-projection shapes verified on QUAIL-B."""
    if getattr(spec, "id", None) not in SINGLES + STARS:
        return False
    info = spec.info
    joins = info.joins
    names = {r.alias for r in info.relations}
    if (
        info.tail
        or any(op.on for op in joins)
        or any(not isinstance(op, (Join, Filter)) for op in info.operators)
        or len(info.relations) != len(joins) + 1
        or set(info.select) != {f"{r.alias}.id" for r in info.relations}
        or len(info.select) != len(info.relations)
        or len(names) != len(info.relations)
        or {a for op in joins for a in op.relations} != names
        or any(f.relation not in names for f in info.filters)
        or len({op.id for op in info.operators}) != len(info.operators)
    ):
        return False
    # A filter on a fresh alias can be evaluated before a previous, unrelated
    # join. Moving a filter past a join on its own alias would change calls.
    joined = set()
    for op in info.operators:
        if isinstance(op, Join):
            joined.update(op.relations)
        elif op.relation in joined:
            return False
    if spec.id in SINGLES:
        return len(joins) == 1
    if len(joins) not in (2, 3) or joins[-2].relations[0] != joins[-1].relations[0]:
        return False
    return len(joins) == 2 or joins[0].relations[1] == joins[1].relations[1]


def aliases(op):
    return op.relations if isinstance(op, Join) else (op.relation,)


def documents(spec, tables):
    return {
        r.alias: dict(
            zip(
                map(str, tables[r.table]["id"].to_pylist()),
                tables[r.table][r.text_column].to_pylist(),
                strict=True,
            )
        )
        for r in spec.info.relations
    }


def active_pairs(edges):
    """Exact support of every factor in a two-edge star or three-edge path."""
    if len(edges) == 1:
        return edges
    a, b = edges[-2:]
    common = {i for i, _ in a} & {i for i, _ in b}
    if len(edges) == 2:
        return [{(i, j) for i, j in side if i in common} for side in (a, b)]
    leaf = edges[0]
    allowed = {j for _, j in leaf}
    a = {(i, j) for i, j in a if i in common and j in allowed}
    centers = {i for i, _ in a}
    keys = {j for _, j in a}
    return [{(i, j) for i, j in leaf if j in keys}, a, {(i, j) for i, j in b if i in centers}]


def batches(items, n):
    it = iter(items)
    while batch := list(islice(it, n)):
        yield batch


def evidence(edges):
    """Support + cardinality determines the bag of all-ID rows in these trees."""
    return _evidence(active_pairs(edges))


def _evidence(exact):
    if len(exact) == 1:
        rows = len(exact[0])
    else:
        right = Counter(i for i, _ in exact[-1])
        leaf = Counter(j for _, j in exact[0]) if len(exact) == 3 else None
        rows = sum(right[i] * (leaf[j] if leaf is not None else 1) for i, j in exact[-2])
    digest = hashlib.sha256(json.dumps([sorted(e) for e in exact]).encode()).hexdigest()
    return {"rows": rows, "support_sha256": digest, "support_sizes": list(map(len, exact))}


class Query:
    """Precompute only token lengths and relation metadata, including potential partners."""

    def __init__(self, spec, tables, prompts=None):
        info = spec.info
        if not supports(spec):
            raise ValueError("Unsupported join shape")
        self.spec = spec
        self.priced = prompts is not None
        self.docs = docs = (
            documents(spec, tables)
            if self.priced
            else {
                r.alias: dict.fromkeys(map(str, tables[r.table]["id"].to_pylist()))
                for r in info.relations
            }
        )
        if any(len(docs[r.alias]) != len(tables[r.table]) for r in info.relations):
            raise ValueError("IDs must be unique within each input")
        if not self.priced:
            self.lengths = {a: dict.fromkeys(d, 0) for a, d in docs.items()}
            self.tails = {
                op.id: dict.fromkeys(docs[op.relations[1]] if isinstance(op, Join) else [None], 1)
                for op in info.operators
            }
            return
        self.lengths = {
            a: {i: len(prompts.prefix(t)) for i, t in d.items()} for a, d in docs.items()
        }
        self.tails = {}
        self.maximum = 0
        for op in info.operators:
            a, *b = aliases(op)
            # Use the same renderer as inference. Blank left text cancels its prefix.
            right = docs[b[0]] if b else {None: None}
            tail = {
                j: len(prompts.request(op, "", t or "")["prompt_token_ids"]) - len(prompts.head)
                for j, t in right.items()
            }
            self.tails[op.id] = tail
            self.maximum = max(
                self.maximum,
                max(self.lengths[a].values(), default=0) + max(tail.values(), default=0),
            )


class Executor:
    def __init__(self, query, profile, predict, *, arm=None, width=32, size=8, resume_us=0):
        if arm is None:
            arm = ARMS[default_arm(query.spec.id)]
        if query.priced != (profile is not None):
            raise ValueError("Supply prompts and a cost profile together")
        if profile is None and arm.route == "priced":
            raise ValueError("A measured profile is required to price resumption")
        if min(width, size) <= 0:
            raise ValueError("Positive wave and probe sizes required")
        self.q, self.p, self.a, self.predict = query, profile, arm, predict
        self.width, self.size = width, size
        self.prefix_budget = getattr(predict, "prefix_budget", None) if query.priced else None
        if self.prefix_budget is not None and self.prefix_budget <= 0:
            raise ValueError("Positive prefix token budget required")
        self.resume_us = resume_us
        self.info = query.spec.info
        self.domains = {a: list(d) for a, d in query.docs.items()}
        self.edges = {j.id: set() for j in self.info.joins}
        self.calls, self.phases = Counter(), Counter()
        self.plans = []
        self.resumes = self.pilots = self.switches = 0
        self.planning_s = 0
        self.hints = {}

    def join_waves(self, alias, ids):
        """Bound the repeated anchors of a cyclic scan before any arm reorders them.

        A large anchor still gets its own wave. Retain the original width boundary
        so a split cannot change the membership of unrelated later waves.
        """
        for group in batches(ids, self.width):
            if self.prefix_budget is None:
                yield group
                continue
            wave = []
            tokens = 0
            for i in group:
                count = self.q.lengths[alias][i] // 16 * 16
                if wave and tokens + count > self.prefix_budget:
                    yield wave
                    wave, tokens = [], 0
                wave.append(i)
                tokens += count
            yield wave

    def plan(self, alias, ids, estimate, *, chain=None, history=None):
        if self.p is None:
            self.plans.append({"n": len(ids), "order": list(range(len(ids)))})
            return ids
        start = time.perf_counter()
        lengths = [self.q.lengths[alias][i] // 16 * 16 for i in ids]
        if min(lengths) == 0:
            raise ValueError("Expected a full cache block")
        kind = self.a.restore
        order, cuts = range(len(ids)), [None] * len(ids)
        if kind in ("ordered", "joint", "risk", "mean", "matched"):
            wave = Wave(self.p, lengths)
            if kind == "ordered":
                schedule = wave.aggregate(estimate, ordered=True)
            elif chain is not None and kind in ("risk", "mean"):
                base, schedule = stochastic(
                    wave, chain, history, cap=32, survivor_limit=1 if kind == "risk" else -1
                )
                self.switches += int(base != schedule)
            else:
                schedule = wave.joint(estimate)
            order = schedule.order
            if kind not in ("ordered", "matched"):
                cuts = wave.cuts(schedule)
        self.hints = {
            i: {
                "mode": self.a.mode,
                "end": n,
                "cuts": row,
                "future_s": 0 if kind == "cf" else work / self.p.units,
            }
            for i, n, row, work in zip(ids, lengths, cuts, estimate, strict=True)
        }
        self.plans.append(
            {
                "n": len(ids),
                "prefix_tokens": sum(lengths),
                "predicted_s": sum(estimate) / self.p.units,
                "order": list(order),
                "replay_layer_tokens": sum(sum(r) for r in cuts if r),
            }
        )
        self.planning_s += time.perf_counter() - start
        return [ids[k] for k in order]

    def ask(self, op, keys, phase):
        if not keys:
            return []
        self.calls[op.id] += len(keys)
        self.phases[phase] += len(keys)
        answers = self.predict(op, keys, self.hints, phase)
        if len(answers) != len(keys):
            raise ValueError("Missing predicate responses")
        keep = [k for k, y in zip(keys, answers, strict=True) if y]
        if isinstance(op, Join):
            self.edges[op.id].update(keep)
        return keep

    def unary(self, skip=None):
        for op in self.info.filters:
            a = op.relation
            if a == skip:
                continue
            keep = set()
            for ids in batches(self.domains[a], self.width):
                t = self.q.tails[op.id][None]
                costs = (
                    [self.p.suffix(self.q.lengths[a][i], t, t * t) for i in ids]
                    if self.p is not None
                    else None
                )
                order = self.plan(a, ids, costs)
                keep.update(i for (i,) in self.ask(op, [(i,) for i in order], "unary"))
            self.domains[a] = [i for i in self.domains[a] if i in keep]

    def scan(self, op, ids, side, phase, skip=None):
        """Round-robin over anchors so one generate call contains many prefixes."""
        if not ids:
            return set()
        skip = skip or {}
        keys = ((i, j) for pos, j in enumerate(side) for i in ids if pos >= skip.get(i, 0))
        found = set()
        for part in batches(keys, self.size * self.width):
            found.update(i for i, j in self.ask(op, part, phase))
        return found

    def simple(self, op, filters):
        a, b = op.relations
        right = self.domains[b]
        if not right:
            return
        history = GateHistory([FILTER.get(f.prompt, 0.2) for f in filters])
        times = [[self.q.tails[f.id][None]] for f in filters] + [
            [self.q.tails[op.id][j] for j in right]
        ]
        lines = [charge(self.p, t) for t in times]
        for ids in self.join_waves(a, self.domains[a]):
            chain = [[x + y * self.q.lengths[a][i] for x, y in lines] for i in ids]
            weights = history.weights()
            estimate = [
                round(sum(w * v for w, v in zip(weights, row, strict=True))) for row in chain
            ]
            live = self.plan(a, ids, estimate, chain=chain if filters else None, history=history)
            depth = dict.fromkeys(ids, 0)
            for f in filters:
                live = [i for (i,) in self.ask(f, [(i,) for i in live], "filter")]
                for i in live:
                    depth[i] += 1
            self.scan(op, live, right, "join")
            if self.a.online:
                for i in ids:
                    history.observe(depth[i])

    def branches(self):
        ops = self.info.joins[-2:]
        center, b = ops[0].relations
        ids = self.domains[center]
        sides = [self.domains[op.relations[1]] for op in ops]
        route = self.a.route
        if len(self.info.joins) == 3:
            leaf = self.info.joins[0]
            self.simple(leaf, [])
            if route != "full":
                reached = {j for _, j in self.edges[leaf.id]}
                sides[0] = [j for j in self.domains[b] if j in reached]
        if not ids or (route != "full" and not all(sides)):
            return
        t0 = time.perf_counter()
        tails = [[self.q.tails[op.id][j] for j in side] for op, side in zip(ops, sides)]
        groups = block(tails, self.size)
        widths = [[len(g) for g in arm] for arm in groups]
        lines = [[charge(self.p, g) for g in arm] for arm in groups]
        rates = [JOIN.get(op.prompt, 0.2) for op in ops]
        lengths = self.q.lengths[center]
        mean = sum(lengths[i] for i in ids) / len(ids)
        samples = []
        chosen = None
        self.planning_s += time.perf_counter() - t0
        for wave in self.join_waves(center, ids):
            t0 = time.perf_counter()
            pilot = route == "pilot" and not samples
            exhaustive = route == "full" or pilot
            if exhaustive:
                x, y = charge(self.p, tails[0] + tails[1])
                k, pause = 0, False
            else:
                if chosen is None:
                    kind = "gate" if route == "gate" else "resume"
                    if route == "priced":
                        best = branch_menu(
                            widths, rates, price(lines, mean), self.resume_us * self.p.units / 1e6
                        )[0]

                        # Use the priced direction even if the unpriced policy differs.
                        def priced(n, best=best):
                            items = branch_menu(
                                widths, rates, price(lines, n), self.resume_us * self.p.units / 1e6
                            )
                            return next(
                                r.expected
                                for r in items
                                if (r.first, r.pause) == (best.first, best.pause)
                            )

                        chosen = (best.first, best.pause, priced(0), priced(1) - priced(0))
                    else:
                        rule, (u, v) = policy_for(kind, widths, rates, samples, lines, mean)
                        chosen = (
                            rule if kind == "gate" else rule.path[0],
                            kind == "resume",
                            u,
                            v - u,
                        )
                k, pause, x, y = chosen
            estimate = [round(x + y * lengths[i]) for i in wave]
            self.planning_s += time.perf_counter() - t0
            active = self.plan(center, wave, estimate)
            self.plans[-1].update(first=k, pause=pause, pilot=pilot)
            if exhaustive:
                for op, side in zip(ops, sides):
                    self.scan(op, active, side, "pilot" if pilot else "full")
                if pilot:
                    self.pilots += len(wave)
                    for i in wave:
                        ranks = [
                            next(
                                (r for r, j in enumerate(side) if (i, j) in self.edges[op.id]),
                                len(side),
                            )
                            for op, side in zip(ops, sides)
                        ]
                        samples.append(hit_rank(ranks, tails, self.size))
                continue
            self.probe(ops, sides, active, k, pause)

    def probe(self, ops, sides, active, k, pause):
        t = 1 - k
        if not pause:
            hit = self.scan(ops[k], active, sides[k], "gate")
            self.scan(ops[t], [i for i in active if i in hit], sides[t], "other")
            return
        # A witness only suspends the scan. Exhaustion proves emptiness.
        offset = {}
        waiting = active
        for start in range(0, len(sides[k]), self.size):
            chunk = sides[k][start : start + self.size]
            hits = self.scan(ops[k], waiting, chunk, "probe")
            offset.update(dict.fromkeys(hits, start + len(chunk)))
            waiting = [i for i in waiting if i not in hits]
            if not waiting:
                break
        live = self.scan(ops[t], [i for i in active if i in offset], sides[t], "other")
        again = [i for i in active if i in live and offset[i] < len(sides[k])]
        self.resumes += len(again)
        self.scan(ops[k], again, sides[k], "resume", offset)

    def evaluate(self):
        """Execute the predicates once, leaving the relation factors in self.edges."""
        if len(self.info.joins) == 1:
            (op,) = self.info.joins
            a = op.relations[0]
            self.unary(skip=a)
            self.simple(op, [f for f in self.info.filters if f.relation == a])
        else:
            self.unary()
            self.branches()

    def support(self):
        """Return only pairs participating in at least one complete output row."""
        return dict(zip(self.edges, active_pairs(list(self.edges.values())), strict=True))

    def run(self):
        self.evaluate()
        start = time.perf_counter()
        self.factors = self.support()
        result = _evidence(list(self.factors.values()))
        return dict(
            **result,
            calls=dict(self.calls),
            phases=dict(self.phases),
            pairs=sum(self.calls[op.id] for op in self.info.joins),
            resumes=self.resumes,
            pilots=self.pilots,
            switches=self.switches,
            waves=len(self.plans),
            planning_s=self.planning_s,
            evidence_s=time.perf_counter() - start,
        )
