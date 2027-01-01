"""Run a common launch and replay model with different visibility and policies."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

from lore.planner.workload.conditional import GateHistory, Profile, Wave

HERE = Path(__file__).resolve().parent


def data():
    return json.loads(gzip.decompress((HERE / "sf01.json.gz").read_bytes()))


def profile(db, speed, *, layers=40):
    h = db["hardware"]
    tt, tp, pp, ty, py = [h[k] for k in ("tt", "tp", "pp", "ty", "py")]
    det = tt * pp - tp**2
    return Profile(
        round(1e15 * (ty * pp - py * tp) / det),
        round(1e15 * (py * tt - ty * tp) / det / 2),
        round(1e15 * (layers * 4096) / (db["bandwidth"] * speed)),
        layers=layers,
    )


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def moments(values):
    return sum(values), sum(t * t for t in values)


def order(n, seed):
    ids = list(range(n))
    if seed >= 0:
        random.Random(seed).shuffle(ids)
    return ids


def plans(wave, chain, visible, prior, online, cold, *, certify):
    """All inputs to this call precede current-wave outcomes."""

    def estimate(hist):
        weights = hist.weights()
        return [round(sum(t * p for t, p in zip(row, weights, strict=True))) for row in chain]

    q = estimate(prior)
    q1 = estimate(online)
    base = estimate(cold)
    low = [row[0] for row in chain]
    high = list(map(sum, chain))
    result = {name: wave.aggregate(v) for name, v in visible.items()}
    result.update(
        stats=wave.aggregate(q),
        ordered=wave.aggregate(q, ordered=True),
        joint=wave.joint(q),
        online_cf=wave.aggregate(q1),
        online_order=wave.aggregate(q1, ordered=True),
        online=wave.joint(q1),
        cold=wave.joint(base),
        no_prior=wave.joint(estimate(GateHistory([0.2] * (len(chain[0]) - 1)))),
    )
    if certify:
        result["guard"] = wave.robust(q1, low, high)
    return result, q, q1, low, high


def replay(stage, p, width=32, seed=-1, certify=True):
    x = stage["inputs"]
    prefix = x["prefix"]
    gates = x["gates"]
    partners = x["partners"]
    ids = order(len(prefix), seed)
    priors = [v for t, v in gates]
    prior = GateHistory(priors)
    online = GateHistory(priors)
    cold = GateHistory([0.2] * len(priors))
    counts = defaultdict(int)
    visits = defaultdict(int)
    total = 0
    pred_pairs = online_pairs = 0
    # Each group is either one shared vector or one vector per source ID.
    windows = (1, 8, 32, 512)
    features = [(len(t), moments(t), [moments(t[:k]) for k in windows]) for t in partners]
    for offset in range(0, len(ids), width):
        group = ids[offset : offset + width]
        wave = Wave(p, [prefix[i] for i in group])
        visible = {f"first{k}": [] for k in windows}
        chain = []
        pairs = []
        for i in group:
            n = prefix[i]
            fan, all_probes, first = features[i if len(features) > 1 else 0]
            pairs.append(fan)
            row = [p.suffix(n, t, t * t) for t, _ in gates] + [p.suffix(n, *all_probes)]
            chain.append(row)
            for key, m in zip(visible, first):
                visible[key].append(row[0] if gates else p.suffix(n, *m))
        pred_pairs += sum(pairs) * prior.weights()[-1]
        online_pairs += sum(pairs) * online.weights()[-1]
        chosen, q, q1, low, high = plans(wave, chain, visible, prior, online, cold, certify=certify)
        bounds = {}
        if certify:
            for name in ("online", "guard"):
                bounds[name] = wave.regret_bound(chosen[name], low, high)
                counts[name + "_cert"] += bounds[name]
                floor = wave.lower(low)
                visits[name + "_1pct"] += int(100 * bounds[name] <= floor)
        # Only the evaluator can read outcomes. These labels are never used by plans().
        depth = [stage["outcomes"]["depth"][i] for i in group]
        actual = [sum(row[: d + 1]) for row, d in zip(chain, depth)]
        counts["suffix"] += sum(actual)
        counts["forecast_abs"] += abs(sum(q) - sum(actual))
        counts["online_abs"] += abs(sum(q1) - sum(actual))
        counts["lb"] += wave.lower(actual)
        chosen.update(
            revealed_cf=wave.aggregate(actual),
            revealed_order=wave.aggregate(actual, ordered=True),
            revealed_joint=wave.joint(actual),
        )
        times = {name: s.finish(actual) for name, s in chosen.items()}
        best = min(times.values())
        assert best >= wave.lower(actual)
        counts["best_seen"] += best
        for name, t in times.items():
            counts[name] += t
            if name in bounds:
                assert t - best <= bounds[name]
        for name in ("first1", "stats", "joint", "online"):
            s = chosen[name]
            counts[name + "_io"] += sum(s.read)
            counts[name + "_head"] += sum(s.head)
        for d, m in zip(depth, pairs):
            online.observe(d)
            cold.observe(d)
            total += m * int(d == len(gates))
        visits["waves"] += 1
    assert total == stage["outcomes"]["pairs"]
    return dict(
        query=stage["query"],
        op=stage["op"],
        kind=stage["kind"],
        anchors=len(prefix),
        gates=len(gates),
        pairs=total,
        expected_pairs=pred_pairs,
        online_pairs=online_pairs,
        **visits,
        **{k + "_s": v / p.units for k, v in counts.items()},
    )


def run(dest):
    db = data()
    rows = []
    for speed, width, seed in [
        (1, 32, -1),
        (0.5, 32, -1),
        (2, 32, -1),
        (1, 8, -1),
        (1, 128, -1),
    ] + [(1, 32, i) for i in range(10)]:
        p = profile(db, speed)
        for stage in db["stages"]:
            r = replay(stage, p, width, seed, certify=(seed == -1))
            rows.append(dict(speed=speed, width=width, seed=seed, **r))
        print(speed, width, seed, len(rows), flush=True)
    save(dest / "stages.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    run(ap.parse_args().output)
