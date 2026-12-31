"""Post-unary-filter two-branch join replay with causal pilots and true early stops."""

from __future__ import annotations

import argparse
from pathlib import Path

from lore.planner.workload.conditional import Wave
from lore.planner.workload.probes import FirstHits, Policy, direction_costs

from .stages import HERE, data, moments, order, profile, save


def block(sides, size):
    return [[t[j : j + size] for j in range(0, len(t), size)] for t in sides]


def charge(p, tokens):
    """Store each chunk's cost as intercept+slope*prefix."""
    total, sq = moments(tokens)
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


def replay(star, p, size, seed, kind, pilot=0, width=32, cold=False):
    if pilot % width:
        raise ValueError("Use whole pilot waves")
    x = star["inputs"]
    sides = x["sides"]
    prior = [0.2, 0.2] if cold else x["prior"]
    prefix = x["prefix"]
    ids = order(len(prefix), seed)
    totals = {}
    n_calls = n_live = n_saved = n_decisions = n_chunks = resumes = 0
    route = "full"

    def record(k, t):
        totals[k] = totals.get(k, 0) + t

    def bill(wave, expected, visible):
        return {
            "batch": wave.aggregate(visible),
            "stats": wave.aggregate(expected),
            "ordered": wave.aggregate(expected, ordered=True),
            "joint": wave.joint(expected),
        }

    def execute(wave, plans, actual):
        for name, plan in plans.items():
            record(name, plan.finish(actual))
        record("revealed", wave.joint(actual).finish(actual))
        record("lb", wave.lower(actual))
        record("suffix", sum(actual))
        record("head", sum(plans["joint"].head))
        record("io", sum(plans["joint"].read))

    def full_scan(lengths, t):
        nonlocal n_calls
        order_ids = order(len(lengths), seed)
        a, b = charge(p, t)
        v, w = charge(p, t[:size])
        for off in range(0, len(lengths), width):
            ns = [lengths[i] for i in order_ids[off : off + width]]
            wave = Wave(p, ns)
            cost = [a + b * n for n in ns]
            execute(wave, bill(wave, cost, [v + w * n for n in ns]), cost)
        n_calls += len(t) * len(lengths)

    if star["leaf"]:
        full_scan(star["leaf"]["prefix"], star["leaf"]["suffix"])
    if kind == "separate":
        for t in x["full"]:
            full_scan(prefix, t)
    else:
        use = x["full"] if kind == "fused" else sides
        chunks = block(use, size)
        widths = [[len(t) for t in side] for side in chunks]
        lines = [[charge(p, t) for t in side] for side in chunks]
        sizes = tuple(map(len, widths))
        full = charge(p, use[0] + use[1])
        samples = []
        for off in range(0, len(ids), width):
            group = ids[off : off + width]
            ns = [prefix[i] for i in group]
            wave = Wave(p, ns)
            exhaustive = kind == "fused" or off < pilot
            if exhaustive:
                first = 0
                predicted = [full[0] + n * full[1] for n in ns]
            else:
                if off == pilot:
                    rule, (v0, v1) = policy_for(
                        kind, widths, prior, samples, lines, sum(prefix) / len(prefix)
                    )
                    route = str(rule) if kind == "gate" else "".join(map(str, rule.path))
                first = rule if kind == "gate" else rule.path[0]
                predicted = [round(v0 + (v1 - v0) * n) for n in ns]
            a, b = lines[first][0]
            plans = bill(wave, predicted, [a + b * n for n in ns])
            actual = []
            # Only now feed the evaluator's decisions into the execution policy.
            for i, n in zip(group, ns):
                if exhaustive:
                    if off < pilot:
                        samples.append(hit_rank(star["outcomes"]["hits"][i], sides, size))
                    n_calls += sum(map(len, use))
                    actual.append(full[0] + full[1] * n)
                    n_chunks += sum(sizes)
                    continue
                rank = hit_rank(star["outcomes"]["hits"][i], sides, size)
                if kind == "gate":
                    consumed = list(sizes)
                    if rank[first] == sizes[first]:
                        consumed[1 - first] = 0
                    alive = all(r < s for r, s in zip(rank, sizes))
                else:
                    consumed, alive = rule.execute(sizes, lambda k, j, h=rank: h[k] == j)
                # All positives on live branches have been evaluated. For
                # dead anchors one branch has proof of emptiness.
                assert alive == all(r < s for r, s in zip(rank, sizes))
                if alive:
                    assert tuple(consumed) == sizes
                    resumes += int(kind == "resume" and rank[first] + 1 < sizes[first])
                else:
                    assert any(c == r == s for c, r, s in zip(consumed, rank, sizes))
                n_live += alive
                n_decisions += 1
                n_chunks += sum(consumed)
                calls = sum(min(m * size, len(t)) for m, t in zip(consumed, use))
                n_calls += calls
                n_saved += sum(map(len, use)) - calls
                actual.append(
                    sum(a + b * n for k, m in enumerate(consumed) for a, b in lines[k][:m])
                )
            execute(wave, plans, actual)
        if kind != "fused":
            assert (
                n_live + sum(all(r < s for r, s in zip(row, sizes)) for row in samples)
                == star["outcomes"]["live"]
            )
    return dict(
        query=star["query"],
        size=size,
        seed=seed,
        kind=kind,
        pilot=pilot,
        cold=int(cold),
        calls=n_calls,
        skipped_in_center=n_saved,
        decision_rows=n_decisions,
        center_chunks=n_chunks,
        resumes=resumes,
        route=route,
        output_rows=star["outcomes"]["rows"],
        **{k + "_s": v / p.units for k, v in totals.items()},
    )


def run(dest):
    db = data()
    p = profile(db, 1)
    rows = []
    for size, seed in [(8, -1), (1, -1), (32, -1)] + [(8, i) for i in range(10)]:
        for star in db["stars"]:
            for kind in ("separate", "fused", "gate", "resume", "dp"):
                for pilot in [0] if kind in ("separate", "fused") else [0, 32]:
                    rows.append(replay(star, p, size, seed, kind, pilot))
            if size == 8:
                for pilot in (0, 32):
                    rows.append(replay(star, p, size, seed, "resume", pilot, cold=True))
            ref = sum(d["outcomes"]["pairs"] for d in db["stages"] if d["query"] == star["query"])
            assert all(
                v["calls"] == ref
                for v in rows
                if v["query"] == star["query"] and v["kind"] in ("separate", "fused")
            )
        print(size, seed, len(rows), flush=True)
    save(dest / "stars.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    run(ap.parse_args().output)
