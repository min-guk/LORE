"""Independent enumerations for conditional suffix schedules and inner-join probes."""

import itertools as it
import math
from random import Random

import pytest

from lore.planner.workload.conditional import (
    GateHistory,
    Profile,
    Schedule,
    Wave,
    idle_interval,
    stochastic,
)
from lore.planner.workload.probes import FirstHits, Policy, direction_costs, feedback_interval


def all_schedules(wave):
    p = wave.profile
    choices = []
    for n in wave.n:
        ends = [*range(0, n, p.chunk), n]
        choices.append(
            [
                (
                    sum(x * (p.linear + p.quadratic * x) for x in v),
                    p.transfer * (p.layers * n - sum(v)),
                )
                for v in it.combinations_with_replacement(ends, p.layers)
            ]
        )
    for vector in it.product(*choices):
        h, r = zip(*vector)
        for order in it.permutations(range(len(vector))):
            yield Schedule(order, h, r, 0)


def test_frontier_and_robust_bound_against_every_cut_and_order():
    rng = Random(14)
    for _ in range(10):
        p = Profile(rng.randrange(1, 6), rng.randrange(4), rng.randrange(2, 10), layers=2, chunk=2)
        w = Wave(p, [1, 2, 3])
        library = list(all_schedules(w))
        low = [rng.randrange(6) for i in w.n]
        high = [a + 2 for a in low]
        qbox = list(it.product(*(range(a, a + 3) for a in low)))
        costs = {q: min(candidate.finish(q) for candidate in library) for q in qbox}
        assert all(w.lower(q) <= cost for q, cost in costs.items())
        for s in w.candidates(low) + [w.robust(low, low, high)]:
            cuts = w.cuts(s)
            assert all(sorted(row, reverse=True) == list(row) for row in cuts)
            assert s.head == tuple(
                sum(x * (p.linear + p.quadratic * x) for x in row) for row in cuts
            )
            assert s.read == tuple(
                (n * p.layers - sum(row)) * p.transfer for n, row in zip(w.n, cuts)
            )
            worst = max(s.finish(q) - opt for q, opt in costs.items())
            corners = [
                tuple(high[i] if s.order.index(i) >= k else low[i] for i in range(len(low)))
                for k in range(len(low))
            ]
            assert worst == max(s.finish(q) - costs[q] for q in corners)
            assert worst <= w.regret_bound(s, low, high)
            assert w.regret_bound(s, low, low) == s.finish(low) - w.lower(low)
            for q in qbox:
                assert s.sorted_for(q).finish(q) == min(
                    Schedule(o, s.head, s.read, 0).finish(q) for o in it.permutations(s.order)
                )


def expected_idle(plan, laws):
    total = 0.0
    for vec in it.product(*laws):
        q, p = zip(*vec)
        total += math.prod(p) * (plan.finish(q) - sum(q) - sum(plan.head))
    return total


def test_probability_recursion_and_conservative_switch():
    rng = Random(1)
    for _ in range(30):
        w = Wave(Profile(1, 1, 8, layers=2, chunk=2), [2, 3, 5, 3])
        hist = GateHistory([0.25, 0.4])
        rows = [[rng.randrange(1, 6), rng.randrange(1, 4), rng.randrange(40, 400)] for _ in w.n]
        laws = [[(x, 0.75), (x + y, 0.15), (x + y + z, 0.10)] for x, y, z in rows]
        for cap in (1, 4, None):
            plug, s = stochastic(w, rows, hist, cap)
            actual = expected_idle(s, laws)
            lo, hi = idle_interval(s, laws, cap)
            assert lo - 1e-8 <= actual <= hi + 1e-8
            if cap is None:
                assert lo == pytest.approx(hi)
            assert actual + sum(s.head) <= expected_idle(plug, laws) + sum(plug.head) + 1e-7


def test_update_only_observed_gates_and_no_peek():
    history = GateHistory([0.2, 0.7])
    for depth in [0, 1, 2]:
        history.observe(depth)
    assert history.seen == [3, 2]
    assert history.passed == [2, 1]
    assert history.weights() == pytest.approx([1, 0.48, 0.288])
    with pytest.raises(ValueError):
        history.observe(3)
    from benchmarks.conditional_joins.stages import plans

    def decide(hidden):
        h = GateHistory([0.3])
        result = []
        for obs in hidden:
            w = Wave(Profile(4, 1, 7, 2, 2), [2, 2])
            chosen, *_ = plans(
                w,
                [[1, 50], [1, 50]],
                {"first1": [1, 1]},
                GateHistory([0.3]),
                h,
                GateHistory([0.2]),
                certify=True,
            )
            result.append(chosen)
            for k in obs:
                h.observe(k)
        return result

    a = decide([[0, 1], [1, 0], [0, 0]])
    b = decide([[0, 1], [0, 0], [1, 1]])
    assert a[:2] == b[:2]


def paths(x, y):
    if not x or not y:
        yield ()
        return
    for k in (0, 1):
        for tail in paths(x - int(k == 0), y - int(k == 1)):
            yield (k, *tail)


def trace(path, values, costs):
    used = [[], []]

    def take(k, j):
        assert j == len(used[k])
        used[k].append(values[k][j])
        return values[k][j]

    sizes = tuple(map(len, values))
    done, live = Policy(path, 0).execute(sizes, take)
    assert live == (any(values[0]) and any(values[1]))
    if live:
        assert done == sizes
    else:
        assert any(d == n and not any(v) for d, n, v in zip(done, sizes, used))
    cost = sum(sum(c[:n]) for c, n in zip(costs, done))
    obs = [next((i for i, t in enumerate(v) if t), len(v) if v else None) for v in used]
    return cost, obs


def test_pointwise_dominance_and_masked_feedback():
    for x, y in it.product(range(1, 4), repeat=2):
        sizes = (x, y)
        costs = ([2, 7, 4][:x], [8, 3, 5][:y])
        for bits in it.product((False, True), repeat=x + y):
            values = (bits[:x], bits[x:])
            extremes = [trace((k,) * n, values, costs) for k, n in enumerate(sizes)]
            for k, (cost, obs) in enumerate(extremes):
                lo, hi = feedback_interval(k, costs, obs)
                assert lo <= cost - extremes[1 - k][0] <= hi
            for path in paths(x, y):
                k = path[-1]
                assert extremes[k][0] <= trace(path, values, costs)[0]


def test_correlated_pilot_and_iid_prior_match_full_path_enumeration():
    rng = Random(508)
    for _ in range(18):
        widths = [[1, 2, 1], [1, 2]]
        sizes = tuple(map(len, widths))
        costs = [[rng.randint(1, 20) for _ in side] for side in widths]
        rates = [rng.choice([0, 0.1, 0.45, 1]) for _ in widths]
        pilot = [(rng.randrange(4), rng.randrange(3)) for _ in range(12)]
        dist = FirstHits(widths, rates, pilot)
        exact = {}
        for path in paths(*sizes):
            value = 0.0
            for bits in it.product((False, True), repeat=5):
                values = (bits[:3], bits[3:])
                prob = math.prod(
                    1 - (1 - p) ** m if bit else (1 - p) ** m
                    for v, ws, p in zip(values, widths, rates)
                    for bit, m in zip(v, ws)
                )
                value += 2 * prob * trace(path, values, costs)[0]
            for row in pilot:
                values = [[j == hit for j in range(n)] for hit, n in zip(row, sizes)]
                value += trace(path, values, costs)[0]
            exact[path] = value / (2 + len(pilot))
            assert dist.evaluate(costs, path) == pytest.approx(exact[path])
        assert min(exact.values()) == pytest.approx(dist.optimize(costs).expected)
        assert min(exact.values()) == pytest.approx(dist.one_side(costs).expected)
        both = direction_costs(widths, rates, costs, pilot)
        scores = direction_costs(widths, rates, costs, pilot, scores=True)
        assert min(exact.values()) == pytest.approx(min(both))
        assert both[0] - both[1] == pytest.approx(scores[0] - scores[1])


def test_empty_side_and_numerical_ties():
    d = FirstHits([[], [3]], [0.1, 0.9])
    assert d.optimize([[], [1]]).expected == 0
    assert Policy((), 0).execute((0, 1), lambda i, j: pytest.fail()) == ((0, 0), False)
    assert direction_costs([[], [3]], [0.1, 0.9], [[], [4]])[0] == 0
    large = direction_costs([[300], [500]], [0.2, 0.2], [[8], [1]], scores=True)
    assert 0 < large[0] < large[1]
    with pytest.raises(ValueError):
        feedback_interval(0, [[1], [1]], [1, 0])
    with pytest.raises(ValueError):
        FirstHits([[1], [2]], [0.1, 0.2], [(1, 2)])
    with pytest.raises(ValueError):
        Wave(Profile(1, 0, 1), [])


def test_archived_labels_and_stage_counts():
    from benchmarks.conditional_joins.stages import data, profile, replay
    from benchmarks.conditional_joins.stars import replay as star

    db = data()
    assert len(db["stages"]) == 45
    assert len(db["stars"]) == 7
    assert sum(s["outcomes"]["pairs"] for s in db["stages"]) == 3359554
    p = profile(db, 1.0)
    s = next(x for x in db["stages"] if x["query"] == "CUAD-14")
    row = replay(s, p)
    assert row["pairs"] == 297
    assert row["expected_pairs"] == pytest.approx(45 * 88 / 449 * 33)
    t = next(x for x in db["stars"] if x["query"] == "FEV-7")
    assert star(t, p, 8, -1, "resume")["calls"] == 225369


def test_pause_charge_matches_exhaustive_expectation():
    from lore.planner.workload.probes import branch_menu

    widths = [[1, 2], [2, 1, 3]]
    probs = [0.15, 0.42]
    costs = [[5, 3], [1, 6, 8]]
    for penalty in (0, 2, 50):
        menu = branch_menu(widths, probs, costs, penalty)
        for choice in menu:
            k = choice.first
            total = 0.0
            for bits in it.product((False, True), repeat=5):
                values = (bits[:2], bits[2:])
                prob = math.prod(
                    1 - (1 - p) ** w if hit else (1 - p) ** w
                    for v, ws, p in zip(values, widths, probs)
                    for hit, w in zip(v, ws)
                )
                if choice.pause:
                    price, _ = trace((k,) * len(values[k]), values, costs)
                    price += penalty * int(any(values[k][:-1]) and any(values[1 - k]))
                else:
                    price = sum(costs[k]) + sum(costs[1 - k]) * int(any(values[k]))
                total += prob * price
            assert total == pytest.approx(choice.expected)
        assert menu[0].expected == pytest.approx(min(v.expected for v in menu))
