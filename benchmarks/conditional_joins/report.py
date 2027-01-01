"""Paired summaries. Reject partial runs and suppress mismatched comparisons."""

from __future__ import annotations

import csv
import json
import math
import random
from statistics import median

from .experiment import MODEL_LAYERS, MODEL_SPEC, audit_modes, digest, write

# Ordered pairs. True requires the identical ordered input and batch trace.
CONTRASTS = [
    ("cf", "stats", True),
    ("cf", "joint", False),
    ("stats", "ordered", False),
    ("ordered", "joint", False),
    ("matched", "joint", True),
    ("joint", "online", False),
    ("online", "mean", False),
    ("mean", "risk", False),
    ("cf", "cf_gate", False),
    ("cf_gate", "cf_resume", False),
    ("cf", "cf_resume", False),
    ("cf_resume", "stats_resume", True),
    ("stats_resume", "ordered_resume", False),
    ("ordered_resume", "joint_resume", False),
    ("matched_resume", "joint_resume", True),
    ("joint_gate", "joint_resume", False),
    ("cf", "joint_resume", False),
    ("joint_resume", "joint_pilot", False),
    ("ordered_pilot", "joint_pilot", False),
    ("joint_resume", "joint_priced", False),
    ("ordered_priced", "joint_priced", False),
]


def ledger(folder, cfg):
    for t in range(cfg["trials"]):
        for q in cfg["environment"]["inputs"]["queries"]:
            names = cfg["arms"][q]
            pos = t % len(names)
            for name in names[pos:] + names[:pos]:
                yield q, t, name, folder / f"{q}.{t:02d}.{name}.json"


def interval(ratios):
    if len(ratios) < 5:
        return None, None
    rng = random.Random(59)
    sample = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    return sample[49], sample[1949]


def summarize(folder):
    cfg = json.loads((folder / "config.json").read_bytes())
    audit = json.loads((folder / "audit.json").read_bytes())
    if (
        len(audit) != len(audit_modes(cfg["arms"]))
        or not audit[0]["verified_layer_tokens"]
        or not audit[1]["recomputed_layer_tokens"]
    ):
        raise ValueError("Missing GPU audit")
    inputs = cfg["environment"]["inputs"]
    model = inputs.get("model", MODEL_SPEC)
    layers = MODEL_LAYERS[model]
    if (
        inputs.get("layers", layers) != layers
        or cfg.get("profile", {}).get("layers", layers) != layers
    ):
        raise ValueError("Join profile does not match the recorded model")
    run = digest(cfg)
    records = {}
    for q, t, name, path in ledger(folder, cfg):
        r = json.loads(path.read_bytes())
        if (r["query"], r["trial"], r["arm"], r["config_sha256"]) != (q, t, name, run):
            raise ValueError(f"Unexpected trial identity {path}")
        if not math.isfinite(r["seconds"]) or r["seconds"] <= 0:
            raise ValueError("Invalid measured duration")
        w = r["worker"]
        if (
            not w["external_tokens"]
            or w["external_tokens"] * layers
            != w["loaded_layer_tokens"] + w["recomputed_layer_tokens"]
            or w["resume_checked"] != r["resumes"]
            or w["resume_resident"] > r["resumes"]
            or sum(r["calls"].values()) != r["inference"]["generations"]
        ):
            raise ValueError(f"Invalid telemetry {path}")
        records[q, t, name] = r
    rows = []
    for q, names in cfg["arms"].items():
        if len(names) == 1:
            (name,) = names
            runs = [records[q, t, name] for t in range(cfg["trials"])]
            controlled = cfg["mode"] == "controlled"
            mismatches = (
                sum(r["support_sha256"] != cfg["reference"][q] for r in runs)
                if controlled
                else None
            )
            rows.append(
                {
                    "query": q,
                    "smoke": inputs["smoke"],
                    "sample_rows": inputs.get("sample_rows", 32 if inputs["smoke"] else None),
                    "model": model,
                    "mode": cfg["mode"],
                    "candidate": name,
                    "baseline": None,
                    "speedup": None,
                    "trials": len(runs),
                    "candidate_s": median(r["seconds"] for r in runs),
                    "candidate_pairs": median(r["pairs"] for r in runs),
                    "candidate_bytes": median(r["worker"]["fetched_bytes"] for r in runs),
                    "candidate_planner_s": median(
                        r["planning_s"] + r["worker"]["plan_s"] for r in runs
                    ),
                    "rows": [r["rows"] for r in runs],
                    "distinct_results": len({r["support_sha256"] for r in runs}),
                    "result_mismatches": mismatches,
                    "valid": mismatches == 0 if controlled else None,
                }
            )
            continue
        comparisons = [c for c in CONTRASTS if c[0] in names and c[1] in names]
        comparisons.extend(
            ("cf", name, False)
            for name in names
            if name != "cf" and not any(c[1] == name for c in comparisons)
        )
        for before, after, strict in comparisons:
            ratios = []
            mismatches = 0
            trace_changes = 0
            raw = []
            for trial in range(cfg["trials"]):
                a, b, ref = (records[q, trial, x] for x in (before, after, "cf"))
                same = all(
                    (x["rows"], x["support_sha256"]) == (ref["rows"], ref["support_sha256"])
                    for x in (a, b)
                )
                if cfg["mode"] == "controlled":
                    same &= ref["support_sha256"] == cfg["reference"][q]
                if not same:
                    mismatches += 1
                if a["dispatch_sha256"] != b["dispatch_sha256"]:
                    trace_changes += 1
                ratios.append(a["seconds"] / b["seconds"])
                raw.append((a, b))
            valid = not mismatches and (not strict or not trace_changes)
            lo, hi = interval(ratios) if valid else (None, None)
            resume = sum(b["resumes"] for a, b in raw)
            rows.append(
                {
                    "query": q,
                    "smoke": inputs["smoke"],
                    "sample_rows": inputs.get("sample_rows", 32 if inputs["smoke"] else None),
                    "model": model,
                    "mode": cfg["mode"],
                    "baseline": before,
                    "candidate": after,
                    "trials": len(raw),
                    "result_mismatches": mismatches,
                    "trace_changes": trace_changes,
                    "requires_identical_trace": strict,
                    "valid": valid,
                    "baseline_s": median(a["seconds"] for a, b in raw),
                    "candidate_s": median(b["seconds"] for a, b in raw),
                    "speedup": median(ratios) if valid else None,
                    "ci_low": lo,
                    "ci_high": hi,
                    "baseline_pairs": median(a["pairs"] for a, b in raw),
                    "candidate_pairs": median(b["pairs"] for a, b in raw),
                    "candidate_resume_fraction": (
                        sum(b["worker"]["resume_resident"] for a, b in raw) / resume
                        if resume
                        else None
                    ),
                    "candidate_bytes": median(b["worker"]["fetched_bytes"] for a, b in raw),
                    "candidate_planner_s": median(
                        b["planning_s"] + b["worker"]["plan_s"] for a, b in raw
                    ),
                }
            )
    if not rows:
        raise ValueError("No runs to summarize")
    write(folder / "summary.json", rows)
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(folder / "summary.csv", len(rows), "summaries")
    if any(row["valid"] is False for row in rows):
        raise ValueError(
            "Invalid comparison(s) suppressed. Inspect summary.csv before publication."
        )
    return rows
