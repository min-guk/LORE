"""Reconcile raw replay CSVs and the published summary using the standard library."""

import argparse
import csv
import json
import math
from pathlib import Path

from .stages import HERE, data


def verify(folder):
    def load(name):
        with (folder / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    db = data()
    stages = load("stages")
    base = [
        x for x in stages if float(x["speed"]) == 1 and x["width"] == "32" and x["seed"] == "-1"
    ]
    assert len(base) == 45 and len({r["query"] for r in base}) == 34
    assert sum(int(r["pairs"]) for r in base) == 3359554
    assert all(
        int(a["outcomes"]["pairs"]) == int(b["pairs"])
        and a["query"] == b["query"]
        and a["op"] == b["op"]
        for a, b in zip(db["stages"], base, strict=True)
    )
    names = [
        "first1",
        "first8",
        "first32",
        "first512",
        "stats",
        "ordered",
        "joint",
        "online",
        "guard",
        "lb",
    ]

    def sums(rows, labels=names):
        return {u: sum(float(r[u + "_s"]) for r in rows) for u in labels}

    totals = sums(base)
    assert all(float(r["best_seen_s"]) >= float(r["lb_s"]) - 1e-9 for r in stages)
    assert len(stages) == 675
    gated = [r for r in base if int(r["gates"])]
    assert len(gated) == 23
    p = load("planning_time")
    risk = load("uncertainty")
    assert len(risk) == 23 * 11 and len(p) == 23 * 3
    cpu = {}
    for name, key in [
        ("mean", "stats_mean_s"),
        ("all", "stats_risk_s"),
        ("sparse", "stats_risk_s"),
    ]:
        v = [x for x in p if x["mode"] == name]
        for r, t in zip(v, [q for q in risk if q["seed"] == "-1"], strict=True):
            assert (r["query"], r["op"]) == (t["query"], t["op"])
            assert math.isclose(float(r["modeled_s"]), float(t[key]), abs_tol=1e-9)
        cpu[name] = {
            k: sum(float(r[k]) for r in v)
            for k in ["active", "changed", "modeled_s", "cpu_median_ms"]
        }
    star = load("stars")
    assert len(star) == 882
    lookup = {(r["query"], r["size"], r["seed"], r["kind"], r["cold"], r["pilot"]): r for r in star}
    assert len(lookup) == len(star)
    summary = {}
    for kind in ("separate", "fused", "gate", "resume", "dp"):
        rows = [lookup[(q["query"], "8", "-1", kind, "0", "0")] for q in db["stars"]]
        summary[kind] = {
            "calls": sum(int(r["calls"]) for r in rows),
            **sums(rows, ["batch", "stats", "ordered", "joint"]),
        }
    for row in star:
        if row["kind"] == "dp":
            a = lookup[(row["query"], row["size"], row["seed"], "resume", "0", row["pilot"])]
            assert row["calls"] == a["calls"] and math.isclose(
                float(row["joint_s"]), float(a["joint_s"])
            )
    assert [summary[k]["calls"] for k in ("fused", "gate", "resume")] == [1610803, 1457310, 1415775]
    feedback = load("feedback")
    assert len(feedback) == 154
    for row in feedback:
        for col, n in (("prior_calls", "0"), ("full_calls", "32")):
            a = lookup[(row["query"], "8", row["seed"], "resume", row["cold"], n)]
            assert a["calls"] == row[col]
    hold = load("retention")
    assert len(hold) == 105
    for row in hold:
        if float(row["overhead_ms"]) == 0 and row["mode"] in ("gate", "pause"):
            name = "gate" if row["mode"] == "gate" else "resume"
            stage = lookup[(row["query"], "8", "-1", name, "0", "0")]
            item = next(x for x in db["stars"] if x["query"] == row["query"])
            leaf = item["leaf"]
            n = len(leaf["prefix"]) * len(leaf["suffix"]) if leaf else 0
            assert int(row["center_calls"]) + n == int(stage["calls"])
    return {"stages_seconds": totals, "gated_seconds": sums(gated), "cpu": cpu, "stars": summary}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    dest = ap.parse_args().output
    result = json.dumps(verify(dest), indent=2) + "\n"
    (dest / "summary.json").write_text(result)
    print(result)
