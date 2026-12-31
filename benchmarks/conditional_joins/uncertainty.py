"""Ablate mean substitution and explicit idle risk on the 23 gated stages."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lore.planner.workload.conditional import GateHistory, Wave, stochastic

from .stages import HERE, data, moments, order, profile, save


def simulate(stage, p, seed, cap=64):
    x = stage["inputs"]
    gates = x["gates"]
    prefixes = x["prefix"]
    stats = GateHistory([rate for t, rate in gates])
    online = GateHistory(stats.prior)
    cold = GateHistory([0.2] * len(gates))
    which = order(len(prefixes), seed)
    groups = list(map(moments, x["partners"]))
    times = defaultdict(int)
    changes = defaultdict(int)
    for start in range(0, len(which), 32):
        ix = which[start : start + 32]
        wave = Wave(p, [prefixes[i] for i in ix])
        rows = []
        for i in ix:
            n = prefixes[i]
            rows.append(
                [p.suffix(n, t, t * t) for t, r in gates]
                + [p.suffix(n, *groups[i if len(groups) > 1 else 0])]
            )
        policies = {}
        for name, hist in (("stats", stats), ("online", online), ("cold", cold)):
            first, second = stochastic(wave, rows, hist, cap=cap)
            policies[name + "_mean"] = first
            policies[name + "_risk"] = second
            changes[name + "_changed"] += int(first != second)
        depth = [stage["outcomes"]["depth"][i] for i in ix]
        actual = [sum(row[: d + 1]) for row, d in zip(rows, depth)]
        for name, plan in policies.items():
            times[name] += plan.finish(actual)
        times["lower"] += wave.lower(actual)
        for d in depth:
            cold.observe(d)
            online.observe(d)
    return {
        "query": stage["query"],
        "op": stage["op"],
        "seed": seed,
        "cap": cap,
        **changes,
        **{name + "_s": v / p.units for name, v in times.items()},
    }


def run(args):
    db = data()
    p = profile(db, 1.0)
    jobs = []
    for seed in args.seeds:
        for s in db["stages"]:
            if s["inputs"]["gates"]:
                jobs.append((s, p, seed, args.cap))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        fs = [ex.submit(simulate, *job) for job in jobs]
        for future in fs:
            rows.append(future.result())
            if len(rows) % 23 == 0:
                print(rows[-1]["seed"], len(rows), flush=True)
    save(args.output / "uncertainty.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(-1, 10)))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cap", type=int, default=32)
    run(ap.parse_args())
