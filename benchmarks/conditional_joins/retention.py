"""Cost of resuming a paused branch with KV still resident. Same costs for all arms."""

import argparse
from functools import lru_cache
from pathlib import Path

from lore.planner.workload.conditional import Wave
from lore.planner.workload.probes import Policy, branch_menu

from .stages import HERE, data, profile, save
from .stars import block, charge, hit_rank, price


def case(star, p, ms, size=8):
    x = star["inputs"]
    sides = x["sides"]
    chunks = block(sides, size)
    widths = [list(map(len, side)) for side in chunks]
    lines = [[charge(p, t) for t in side] for side in chunks]
    sizes = tuple(map(len, widths))
    price_per_resume = round(ms * p.units / 1000)

    @lru_cache(None)
    def choices(n):
        menu = branch_menu(widths, x["prior"], price(lines, n), price_per_resume)
        return {
            "priced": menu[0],
            "gate": next(a for a in menu if not a.pause),
            "pause": next(a for a in menu if a.pause),
        }

    results = []
    for mode in ("gate", "pause", "priced"):
        pauses = resumes = calls = total = first_b = 0
        for start in range(0, len(x["prefix"]), 32):
            ns = x["prefix"][start : start + 32]
            wave = Wave(p, ns)
            selected = [choices(n)[mode] for n in ns]
            plan = wave.joint([round(a.expected) for a in selected])
            q = []
            for i, (n, a) in enumerate(zip(ns, selected), start):
                first = a.first
                first_b += first
                ranks = hit_rank(star["outcomes"]["hits"][i], sides, size)
                overhead = 0
                if a.pause:
                    pauses += 1
                    path = (first,) * sizes[first]
                    used, live = Policy(path, a.expected).execute(
                        sizes, lambda k, j, r=ranks: r[k] == j
                    )
                    if live and ranks[first] + 1 < sizes[first]:
                        resumes += 1
                        overhead = price_per_resume
                else:
                    used = list(sizes)
                    if ranks[first] == sizes[first]:
                        used[1 - first] = 0
                calls += sum(min(m * size, len(t)) for t, m in zip(sides, used))
                cost = sum(b + c * n for k, m in enumerate(used) for b, c in lines[k][:m])
                q.append(cost + overhead)
            total += plan.finish(q)
        results.append(
            {
                "query": star["query"],
                "mode": mode,
                "overhead_ms": ms,
                "anchors": len(x["prefix"]),
                "first_b": first_b,
                "can_pause": pauses,
                "resumes": resumes,
                "center_calls": calls,
                "center_s": total / p.units,
            }
        )
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    args = ap.parse_args()
    db = data()
    rows = [
        r
        for ms in [0, 0.1, 1, 10, 100]
        for star in db["stars"]
        for r in case(star, profile(db, 1), ms)
    ]
    save(args.output / "retention.csv", rows)
