"""Dense prefix restoration in a wave of independent, conditional probe groups.

Times are integer multiples of 1e-15 / layers seconds. The planner accepts
estimates, not outcomes. Replay or update only after completing a wave.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    linear: int
    quadratic: int
    transfer: int
    layers: int = 40
    chunk: int = 512

    def __post_init__(self):
        if min(self.linear, self.transfer, self.layers, self.chunk) <= 0 or self.quadratic < 0:
            raise ValueError("Invalid profile")

    @property
    def units(self):
        return 10**15 * self.layers

    def suffix(self, n: int, total: int, squares: int) -> int:
        return self.layers * (
            (self.linear + 2 * self.quadratic * n) * total + self.quadratic * squares
        )


@dataclass(frozen=True)
class Schedule:
    """One immutable cut vector and execution order. All reads may start at t=0."""

    order: tuple[int, ...]
    head: tuple[int, ...]
    read: tuple[int, ...]
    steps: int

    def finish(self, q):
        if len(q) != len(self.order) or any(x < 0 for x in q):
            raise ValueError("One nonnegative probe cost per anchor is required")
        r = g = 0
        for i in self.order:
            r += self.read[i]
            g = max(g + self.head[i], r) + q[i]
        return g

    def sorted_for(self, q):
        def key(i):
            delta = self.read[i] - self.head[i]
            return (0, delta) if delta <= q[i] else (1, -q[i])

        return Schedule(tuple(sorted(self.order, key=key)), self.head, self.read, self.steps)


class Wave:
    """Shared fractional frontier. Neighboring integer cuts are feasible candidates.

    A step replaces the next chunk of one layer's read by recomputation.
    The greedy crossing is exact for the linear relaxation, not for arbitrary
    integer cuts or the true dependency-constrained objective.
    """

    def __init__(self, profile: Profile, lengths):
        self.profile = profile
        self.n = tuple(lengths)
        if not self.n or any(x <= 0 for x in self.n):
            raise ValueError("Positive anchor lengths required")
        p = profile
        self.moves = sorted(
            (x + min(n, x + p.chunk), i, min(n - x, p.chunk))
            for i, n in enumerate(self.n)
            for x in range(0, n, p.chunk)
        )
        self.initial = sum(self.n) * p.transfer * p.layers
        self.span = []
        self.gpu = [0]
        span = 0
        for xy, _, size in self.moves:
            g = (p.linear + p.quadratic * xy) * size * p.layers
            self.gpu.append(self.gpu[-1] + g)
            span += g + p.transfer * size * p.layers
            self.span.append(span)
        self._cache = {}

    def _check(self, *arrays):
        for a in arrays:
            if len(a) != len(self.n) or any(x < 0 or not math.isfinite(x) for x in a):
                raise ValueError("One nonnegative time required per anchor")

    def crossing(self, total, tail):
        """Return an integer step count and a rounded-up fractional lower bound."""
        p = self.profile
        need = self.initial + tail - total
        if need <= 0:
            return 0, total
        if need > self.span[-1]:
            raise ValueError("Tail exceeds the available suffix cost")
        j = bisect_left(self.span, need)
        xy, _, size = self.moves[j]
        rem = need - (self.span[j - 1] if j else 0)
        g = (p.linear + p.quadratic * xy) * size
        d = g + p.transfer * size
        k, res = divmod(rem, d)
        # Round towards k+1 only if its additional computation beats
        # the k alternative's remaining transfer.
        steps = j * p.layers + k + int(res > g)
        return steps, total + self.gpu[j] + (rem * g + d - 1) // d

    def lower(self, q):
        self._check(q)
        return self.crossing(sum(q), min(q))[1]

    def schedule(self, steps):
        if steps in self._cache:
            return self._cache[steps]
        p = self.profile
        if not 0 <= steps <= len(self.moves) * p.layers:
            raise ValueError("Cut outside wave")
        g = [0] * len(self.n)
        r = [n * p.transfer * p.layers for n in self.n]
        for j, (xy, i, size) in enumerate(self.moves):
            count = min(p.layers, steps - j * p.layers)
            if count <= 0:
                break
            g[i] += (p.linear + p.quadratic * xy) * size * count
            r[i] -= p.transfer * size * count
        result = Schedule(tuple(range(len(self.n))), tuple(g), tuple(r), steps)
        self._cache[steps] = result
        return result

    def cuts(self, schedule):
        """Explicit per-layer replay boundaries. Recompute [0,x), read [x,n)."""
        h = self.profile.layers
        cuts = [[0] * h for _ in self.n]
        for j, (_, i, size) in enumerate(self.moves):
            for layer in range(min(h, schedule.steps - j * h)):
                cuts[i][layer] += size
        return tuple(map(tuple, cuts))

    def aggregate(self, q, *, ordered=False):
        self._check(q)
        total = sum(q)
        s = self.schedule(
            self.crossing(total, (total + self.profile.layers - 1) // self.profile.layers)[0]
        )
        return s.sorted_for(q) if ordered else s

    def candidates(self, q):
        self._check(q)
        total = sum(q)
        h = self.profile.layers
        steps = [
            self.crossing(total, t)[0]
            for t in ((total + h - 1) // h, min(q), 0, max(q), total // len(q))
        ]
        steps.extend([0, h * len(self.moves)])
        return [self.schedule(k).sorted_for(q) for k in dict.fromkeys(steps)]

    def joint(self, q):
        return min(self.candidates(q), key=lambda x: x.finish(q))

    def regret_bound(self, plan, low, high):
        """Upper-bound worst additive regret against clairvoyant grid plans.

        Use one corner per critical suffix and a common relaxation for all
        corners. Each step replaces one high cost by its low endpoint.
        """
        self._check(low, high)
        if any(a > b for a, b in zip(low, high)):
            raise ValueError("Inverted interval")
        suffix_min = [math.inf]
        for i in reversed(plan.order):
            suffix_min.append(min(high[i], suffix_min[-1]))
        q = sum(high)
        g = sum(plan.head)
        lo = math.inf
        r = 0
        tail = q
        worst = 0
        for k, i in enumerate(plan.order):
            lb = self.crossing(q, min(lo, suffix_min[-1 - k]))[1]
            if k == 0:
                worst = max(worst, g + q - lb)
            r += plan.read[i]
            g -= plan.head[i]
            worst = max(worst, r + g + tail - lb)
            tail -= high[i]
            q += low[i] - high[i]
            lo = min(lo, low[i])
        return worst

    def robust(self, q, low, high):
        """Minimize a certificate over a finite library, not over all grid plans."""
        pool = {}
        for point in (q, low, high):
            for s in self.candidates(point):
                pool.setdefault((s.steps, s.order), s)
        return min(pool.values(), key=lambda x: (self.regret_bound(x, low, high), x.finish(q)))


class GateHistory:
    """Beta-smoothed conditional survival by stage. Observe only reached gates."""

    def __init__(self, prior, strength=2.0):
        self.prior = tuple(prior)
        if not all(0 <= p <= 1 for p in self.prior) or not strength > 0:
            raise ValueError("Invalid probability or pseudo-count")
        self.strength = strength
        self.seen = [0] * len(self.prior)
        self.passed = self.seen.copy()

    def observe(self, depth):
        if not 0 <= depth <= len(self.prior):
            raise ValueError("Invalid count of passed gates")
        for j in range(min(len(self.prior), depth + 1)):
            self.seen[j] += 1
            self.passed[j] += int(j < depth)

    def weights(self):
        w = [1.0]
        for j, p in enumerate(self.prior):
            w.append(w[-1] * (self.passed[j] + self.strength * p) / (self.seen[j] + self.strength))
        return w


def idle_interval(plan: Schedule, laws, cap=64):
    """Expected GPU idle interval for independent discrete suffix laws.

    Each law is a sequence of (integer cost, probability). Use monotone
    interval propagation, merging only when a row exceeds cap. cap=None is
    exact up to floating probability arithmetic, possibly exponential.
    """
    if len(laws) != len(plan.order) or (cap is not None and cap < 1):
        raise ValueError("Invalid laws or state budget")
    states = {(0, 0): 1.0}
    for i in reversed(plan.order):
        law = laws[i]
        if any(q < 0 or not 0 <= p <= 1 for q, p in law) or not math.isclose(
            sum(p for q, p in law), 1.0, abs_tol=1e-12
        ):
            raise ValueError("Invalid suffix distribution")
        d = plan.read[i] - plan.head[i]
        acc = {}
        for q, p in law:
            if p == 0:
                continue
            for (a, b), mass in states.items():
                key = (max(0, d + max(0, a - q)), max(0, d + max(0, b - q)))
                acc[key] = acc.get(key, 0.0) + p * mass
        if cap is None or len(acc) <= cap:
            states = acc
            continue
        # Adjacent ranges are merged conservatively. Retain their full mass.
        ordered = sorted(acc.items())
        states = {}
        for j in range(cap):
            seg = ordered[j * len(acc) // cap : (j + 1) * len(acc) // cap]
            box = (seg[0][0][0], max(key[1] for key, p in seg))
            states[box] = states.get(box, 0.0) + sum(p for key, p in seg)
    return (sum(a * p for (a, b), p in states.items()), sum(b * p for (a, b), p in states.items()))


def stochastic(wave: Wave, chain, history, cap=64, *, survivor_limit=None):
    """Compare mean substitution and expected idle over the SAME candidate pool.

    A schedule replaces the point-estimate incumbent only when its expected
    upper bound beats the incumbent's expected lower bound under these laws.
    """
    weights = history.weights() + [0.0]
    if len(chain) != len(wave.n) or any(len(row) != len(weights) - 1 for row in chain):
        raise ValueError("Incompatible wave, gate history or conditional cost chain")
    laws = []
    for row in chain:
        law = []
        cost = 0
        for j, delta in enumerate(row):
            cost += delta
            law.append((cost, weights[j] - weights[j + 1]))
        laws.append(law)
    mean = [round(sum(q * p for q, p in law)) for law in laws]
    low = [row[0] for row in chain]
    pool = {}
    for candidate in wave.candidates(mean):
        pool[candidate.steps, candidate.order] = candidate
    # Additional crossing points discount work hidden behind a selective gate.
    for num in (0, 1, 2, 3):
        q = [a + (b - a) * num // 4 for a, b in zip(low, mean)]
        candidate = wave.aggregate(q).sorted_for(mean)
        pool[candidate.steps, candidate.order] = candidate
    plug = min(pool.values(), key=lambda s: s.finish(mean))
    if survivor_limit is not None and len(chain) * weights[-2] > survivor_limit:
        # Optional CPU budget heuristic. This is not an optimality certificate.
        return plug, plug
    expected_work = sum(sum(q * p for q, p in law) for law in laws)

    def interval(s):
        lower, upper = idle_interval(s, laws, cap)
        return (sum(s.head) + lower, sum(s.head) + upper)

    lb, ub = interval(plug)
    best = plug
    for s in pool.values():
        # Jensen lower bound. Allow one time unit per rounded mean.
        if s == plug or s.finish(mean) - len(mean) - expected_work >= lb:
            continue
        _, hi = interval(s)
        if hi < lb and hi < ub:
            best = s
            ub = hi
    return plug, best
