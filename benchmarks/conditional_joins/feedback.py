"""Compare spending a pilot against using only what a stopped execution saw."""

from __future__ import annotations

import argparse
from pathlib import Path

from lore.planner.workload.probes import (
    Policy,
    block,
    charge,
    direction_costs,
    feedback_interval,
    hit_rank,
    price,
)

from .stages import HERE, data, order, profile, save


def decisions(star, p, seed, cold, size=8, budget=32):
    x = star["inputs"]
    sides = x["sides"]
    prefix = x["prefix"]
    chunks = block(sides, size)
    widths = [[len(t) for t in side] for side in chunks]
    sizes = tuple(map(len, widths))
    lines = [[charge(p, t) for t in side] for side in chunks]
    rates = [0.2, 0.2] if cold else x["prior"]
    costs = price(lines, sum(prefix) / len(prefix))
    prior = direction_costs(widths, rates, costs, scores=True)
    first = int(prior[1] < prior[0])
    policies = [Policy((k,) * sizes[k], direction_costs(widths, rates, costs)[k]) for k in (0, 1)]
    ids = order(len(prefix), seed)
    leaf = star["leaf"]
    leaf_calls = len(leaf["prefix"]) * len(leaf["suffix"]) if leaf else 0

    def play(i, k, collect=False):
        actual = hit_rank(star["outcomes"]["hits"][i], sides, size)
        obs = [None, None]

        def test(side, j):
            if actual[side] == j:
                obs[side] = j
                return True
            if j + 1 == sizes[side] and obs[side] is None:
                obs[side] = sizes[side]
            return False

        done, alive = policies[k].execute(sizes, test)
        assert alive == all(r < m for r, m in zip(actual, sizes))
        calls = sum(min(m * size, len(t)) for t, m in zip(sides, done))
        interval = feedback_interval(k, price(lines, prefix[i]), obs) if collect else (0, 0)
        return calls, interval

    # Replay the no-extra-work arm without exposing skipped ranks.
    begin, lo, hi = 0, 0, 0
    for i in ids[:budget]:
        c, (a, b) = play(i, first, True)
        begin += c
        lo += a
        hi += b
    after = 1 - first if lo > 0 else first
    # Only the independent, fully charged arm receives both ranks.
    pilot = [hit_rank(star["outcomes"]["hits"][i], sides, size) for i in ids[:budget]]
    post = direction_costs(widths, rates, costs, pilot, scores=True)
    k_full = int(post[1] < post[0])
    # Audit both alternatives after both decisions have been frozen.
    rest = [sum(play(i, k)[0] for i in ids[budget:]) for k in (0, 1)]
    extra = budget * sum(map(len, sides)) - begin
    return {
        "query": star["query"],
        "seed": seed,
        "cold": int(cold),
        "size": size,
        "budget": budget,
        "initial": first,
        "passive": after,
        "full": k_full,
        "lower_s": lo / p.units,
        "upper_s": hi / p.units,
        "extra_pilot_pairs": extra,
        "prior_calls": leaf_calls + begin + rest[first],
        "passive_calls": leaf_calls + begin + rest[after],
        "full_calls": leaf_calls + begin + extra + rest[k_full],
    }


def run(dest):
    db = data()
    p = profile(db, 1)
    rows = [
        decisions(star, p, seed, cold)
        for seed in range(-1, 10)
        for cold in (False, True)
        for star in db["stars"]
    ]
    save(dest / "feedback.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    run(ap.parse_args().output)
