"""Two inner join branches sharing an anchor, returning all matching tuples.

No predictions may suppress output. The policy only orders chunks. After a
first match, finish the other branch. If it is empty, the rest is irrelevant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    # Which side to test on the path where every test so far has failed.
    path: tuple[int, ...]
    expected: float

    def execute(self, sizes, inspect):
        """inspect(side, chunk index) evaluates a whole chunk and records matches.

        Return the consumed prefix sizes in chunks and whether the anchor lives.
        On success the caller's complete records produce its full inner product.
        """
        done = [0, 0]

        def take(side):
            j = done[side]
            if j >= sizes[side]:
                raise ValueError("Probe past end of branch")
            done[side] += 1
            return inspect(side, j)

        if min(sizes) == 0:
            return (0, 0), False
        for side in self.path:
            if take(side):
                other = 1 - side
                live = False
                while done[other] < sizes[other]:
                    live = take(other) or live
                if live:
                    while done[side] < sizes[side]:
                        take(side)
                return tuple(done), live
            if done[side] == sizes[side]:
                return tuple(done), False
        raise ValueError("Nonterminal probe path")


def _suffix(values):
    out = [0.0] * (len(values) + 1)
    for i in reversed(range(len(values))):
        out[i] = out[i + 1] + values[i]
    return out


class FirstHits:
    """Joint survival S(i,j) = P(first_A >= i and first_B >= j), zero-based.

    Priors assume independent Bernoulli pair outcomes. Each complete pilot
    anchor contributes a joint observation. Right-censored anchors are NOT
    complete observations. No division by a tiny state probability is needed.
    """

    def __init__(self, widths, rates, samples=(), strength=2.0):
        if len(widths) != 2 or len(rates) != 2 or not strength > 0 or not math.isfinite(strength):
            raise ValueError("Two branches and a positive prior strength are required")
        if any(w < 1 for ws in widths for w in ws) or not all(0 <= p <= 1 for p in rates):
            raise ValueError("Invalid chunk or pair probability")
        x, y = map(len, widths)
        self.sizes = (x, y)
        counts = [[0] * (y + 1) for _ in range(x + 1)]
        n = 0
        for i, j in samples:
            if not 0 <= i <= x or not 0 <= j <= y:
                raise ValueError("First hits must be valid chunk ranks or end sentinels")
            counts[i][j] += 1
            n += 1
        for i in reversed(range(x + 1)):
            row = 0
            for j in reversed(range(y + 1)):
                row += counts[i][j]
                counts[i][j] = row + (counts[i + 1][j] if i < x else 0)

        def survival(ws, p):
            s = [1.0]
            for w in ws:
                s.append(s[-1] * (1 - p) ** w)
            return s

        a, b = (survival(ws, p) for ws, p in zip(widths, rates))
        self.s = [
            [(counts[i][j] + strength * a[i] * b[j]) / (n + strength) for j in range(y + 1)]
            for i in range(x + 1)
        ]

    def _costs(self, costs):
        if tuple(map(len, costs)) != self.sizes or any(
            c < 0 or not math.isfinite(c) for v in costs for c in v
        ):
            raise ValueError("Missing, negative or nonfinite chunk cost")
        a, b = map(_suffix, costs)
        x, y = self.sizes
        s = self.s

        def step(i, j, side):
            p = s[i][j]
            if side == 0:
                hit = max(0.0, p - s[i + 1][j])
                both = max(0.0, hit - (s[i][y] - s[i + 1][y]))
                return p * costs[0][i] + hit * b[j] + both * a[i + 1]
            hit = max(0.0, p - s[i][j + 1])
            both = max(0.0, hit - (s[x][j] - s[x][j + 1]))
            return p * costs[1][j] + hit * a[i] + both * b[j + 1]

        return step

    def evaluate(self, costs, path):
        """Expected cost of a fixed all-negative path under this distribution."""
        step = self._costs(costs)
        pos = [0, 0]
        total = 0.0
        for side in path:
            if not self._open(pos) or side not in (0, 1):
                raise ValueError("Invalid probe path")
            total += step(*pos, side)
            pos[side] += 1
        if self._open(pos):
            raise ValueError("Incomplete probe path")
        return total

    def _open(self, pos):
        return all(a < b for a, b in zip(pos, self.sizes))

    def optimize(self, costs):
        """Bellman recursion on the no-match lattice. Fixed order within a side."""
        step = self._costs(costs)
        x, y = self.sizes
        side = [bytearray(y) for _ in range(x)]
        line = [0.0] * (y + 1)
        for i in reversed(range(x)):
            for j in reversed(range(y)):
                a = step(i, j, 0) + line[j]
                b = step(i, j, 1) + line[j + 1]
                side[i][j] = int(a > b)
                line[j] = min(a, b)
        pos = [0, 0]
        path = []
        while self._open(pos):
            k = side[pos[0]][pos[1]]
            path.append(k)
            pos[k] += 1
        return Policy(tuple(path), line[0])

    def one_side(self, costs):
        """Strong fixed-direction comparator with the SAME resume rule."""
        if not min(self.sizes):
            return Policy((), 0.0)
        paths = [(k,) * n for k, n in enumerate(self.sizes)]
        return min((Policy(p, self.evaluate(costs, p)) for p in paths), key=lambda v: v.expected)


def direction_costs(widths, rates, costs, samples=(), strength=2.0, *, scores=False):
    """Expected costs of both undominated policies in O(chunks + pilot).

    The first-hit sentinel is len(branch). Only *fully observed* pilot
    anchors enter this estimator. The prior factorizes across both sides.
    Set scores=True to remove the common term before comparison. This keeps
    tiny but resolvable differences from disappearing in a large sum.
    """
    if len(widths) != 2 or len(rates) != 2 or len(costs) != 2 or not 0 < strength < math.inf:
        raise ValueError("Two branches and a positive prior strength are required")
    full = []
    empty = []
    test = []
    prefix = []
    for ws, prob, c in zip(widths, rates, costs):
        if len(ws) != len(c) or not 0 <= prob <= 1:
            raise ValueError("Invalid branch dimensions or probability")
        survival = 1.0
        work = 0.0
        acc = [0]
        for w, t in zip(ws, c):
            if w < 1 or t < 0 or not math.isfinite(t):
                raise ValueError("Invalid chunk width or time")
            work += survival * t
            survival *= (1 - prob) ** w
            acc.append(acc[-1] + t)
        test.append(work)
        full.append(acc[-1])
        empty.append(survival)
        prefix.append(acc[1:] + [acc[-1]])
    common = sum((1 - empty[1 - k]) * full[k] for k in (0, 1))
    value = [strength * empty[1 - k] * test[k] for k in (0, 1)]
    base = strength * common
    count = 0
    for row in samples:
        if len(row) != 2 or any(not 0 <= i <= len(ws) for i, ws in zip(row, widths)):
            raise ValueError("Invalid hit ranks")
        for k in (0, 1):
            if row[1 - k] == len(widths[1 - k]):
                value[k] += prefix[k][row[k]]
            else:
                base += full[k]
        count += 1
    return tuple(((0 if scores else base) + v) / (strength + count) for v in value)


def feedback_interval(first, costs, observed):
    """Bounds on cost(current direction) - cost(reverse) from a single trace.

    observed[k] is the first matching chunk, len(costs[k]) for a proved
    empty side, or None for the unvisited branch. Does not inspect it.
    """
    k = first
    if k not in (0, 1) or len(costs) != 2 or len(observed) != 2 or not all(costs):
        raise ValueError("Two nonempty branches required")
    if any(c < 0 or not math.isfinite(c) for side in costs for c in side):
        raise ValueError("Invalid chunk cost")
    for side, rank in zip(costs, observed):
        if rank is not None and not 0 <= rank <= len(side):
            raise ValueError("Invalid observation")
    if observed[k] is None:
        raise ValueError("The first branch must be observed")
    t = 1 - k
    if observed[k] == len(costs[k]):
        if observed[t] is not None:
            raise ValueError("An unvisited branch must be masked")
        return -sum(costs[t]), max(-costs[t][0], sum(costs[k]) - sum(costs[t]))
    if observed[t] is None:
        raise ValueError("Missing outcome from the second branch")
    d = sum(costs[k][: observed[k] + 1]) if observed[t] == len(costs[t]) else 0
    return d, d


@dataclass(frozen=True)
class BranchChoice:
    first: int
    pause: bool
    expected: float


def branch_menu(widths, rates, costs, resume_cost=0):
    """Four choices for an independent Bernoulli prior with priced continuation.

    A suspended scan keeps its prefix. A charge applies only if there are
    remaining chunks and a match on the second side triggers resumption.
    One cost is additive per resume. No concurrent HBM opportunity cost.
    """
    if resume_cost < 0 or not math.isfinite(resume_cost) or not all(widths):
        raise ValueError("Nonnegative cost and two nonempty sides required")
    base = direction_costs(widths, rates, costs)
    scores = direction_costs(widths, rates, costs, scores=True)
    full = list(map(sum, costs))
    empty = [(1 - p) ** sum(ws) for ws, p in zip(widths, rates)]
    menu = []
    for k in (0, 1):
        t = 1 - k
        early = 1 - (1 - rates[k]) ** sum(widths[k][:-1])
        penalty = early * (1 - empty[t]) * resume_cost
        # Both scores exclude the same constant, avoiding cancellation.
        gate = sum(full) - empty[k] * full[t]
        menu.append((empty[t] * full[k], BranchChoice(k, False, gate)))
        menu.append((scores[k] + penalty, BranchChoice(k, True, base[k] + penalty)))
    return tuple(x for _, x in sorted(menu, key=lambda pair: pair[0]))


def block(sides, size):
    return [[t[j : j + size] for j in range(0, len(t), size)] for t in sides]


def charge(p, tokens):
    """Store each chunk's cost as intercept+slope*prefix."""
    if p is None:
        # A predictor without KV costs can still minimize predicate evaluations.
        return len(tokens), 0
    total, sq = sum(tokens), sum(t * t for t in tokens)
    c = p.suffix(0, total, sq)
    return (c, p.suffix(1, total, sq) - c)


def price(lines, n):
    return [[a + b * n for a, b in side] for side in lines]


def hit_rank(row, sides, size):
    return tuple(
        rank // size if rank < len(t) else (len(t) + size - 1) // size
        for rank, t in zip(row, sides, strict=True)
    )


def policy_for(kind, widths, prior, samples, lines, mean):
    if kind == "resume":
        scores = direction_costs(widths, prior, price(lines, mean), samples, scores=True)
        k = int(scores[1] < scores[0])

        def expected_resume(n):
            return direction_costs(widths, prior, price(lines, n), samples)[k]

        path = (k,) * len(widths[k])
        return Policy(path, expected_resume(mean)), [expected_resume(0), expected_resume(1)]
    dist = FirstHits(widths, prior, samples)
    costs = price(lines, mean)
    if kind == "gate":
        # A full-side semijoin: decide only the first branch, then test all
        # of the other side if the first was nonempty.
        live = [1 - dist.s[-1][0], 1 - dist.s[0][-1]]

        def expected(cost, k):
            return sum(cost[k]) + live[k] * sum(cost[1 - k])

        k = min((0, 1), key=lambda key: expected(costs, key))
        return k, [expected(price(lines, n), k) for n in (0, 1)]
    choice = dist.optimize(costs)
    return choice, [dist.evaluate(price(lines, n), choice.path) for n in (0, 1)]
