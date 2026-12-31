"""Single-process CPU costs. No storage/GPU times are measured here."""

import argparse
import statistics
import time
from pathlib import Path

from lore.planner.workload.conditional import GateHistory, Wave, stochastic

from .stages import HERE, data, moments, profile, save


def timed(stage, p, repeat=3):
    x = stage["inputs"]
    gates = x["gates"]
    prefixes = x["prefix"]
    stats = GateHistory([rate for t, rate in gates])
    groups = list(map(moments, x["partners"]))
    common = []
    for i, n in enumerate(prefixes):
        common.append(
            [p.suffix(n, t, t * t) for t, r in gates]
            + [p.suffix(n, *groups[i if len(groups) > 1 else 0])]
        )
    rows = []
    for mode, limit in (("mean", 0), ("sparse", 1), ("all", None)):
        records = []
        for trial in range(repeat):
            total = ms = active = changed = 0
            for start in range(0, len(prefixes), 32):
                part = common[start : start + 32]
                t = time.process_time_ns()
                wave = Wave(p, prefixes[start : start + 32])
                plug, choice = stochastic(wave, part, stats, cap=32, survivor_limit=limit)
                ms += (time.process_time_ns() - t) * 1e-6
                active += int(limit is None or len(part) * stats.weights()[-1] <= limit)
                changed += int(plug != choice)
                actual = [
                    sum(row[: d + 1])
                    for row, d in zip(part, stage["outcomes"]["depth"][start : start + 32])
                ]
                total += choice.finish(actual)
            records.append(ms)
        rows.append(
            {
                "query": stage["query"],
                "op": stage["op"],
                "mode": mode,
                "active": active,
                "changed": changed,
                "modeled_s": total / p.units,
                "cpu_median_ms": statistics.median(records),
                "cpu_min_ms": min(records),
                "cpu_max_ms": max(records),
                "runs": repeat,
            }
        )
    return rows


def run(dest):
    db = data()
    p = profile(db, 1)
    rows = []
    for s in db["stages"]:
        if s["inputs"]["gates"]:
            rows.extend(timed(s, p))
            print(
                s["query"], s["op"], [round(r["cpu_median_ms"], 2) for r in rows[-3:]], flush=True
            )
    save(dest / "planning_time.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    run(ap.parse_args().output)
