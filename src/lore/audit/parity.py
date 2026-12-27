"""Compare repeated, matched queries. A pass covers the supplied workload only."""

from __future__ import annotations

import math
import re
from statistics import median
from typing import Any

_DIGEST = re.compile("[0-9a-f]{64}")


def _index(report: dict[str, Any]) -> dict[str, dict]:
    cases = {}
    for case in report["cases"]:
        key = case["id"]
        if not isinstance(key, str) or not key or key in cases:
            raise ValueError(f"Invalid or duplicate case ID {key!r}")
        cases[key] = case
    return cases


def _samples(case: dict) -> tuple[list[float], set[tuple]]:
    if not _DIGEST.fullmatch(case["input_sha256"]):
        raise ValueError(f"{case['id']}: missing input fingerprint")
    times = []
    outputs = set()
    for run in case["runs"]:
        wall = run["wall_s"]
        if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
            raise ValueError(f"{case['id']}: expected positive finite seconds")
        if (not _DIGEST.fullmatch(run["output_sha256"])
                or type(run["outputs"]) is not int or run["outputs"] < 0
                or type(run["calls"]) is not int or run["calls"] <= 0):
            raise ValueError(f"{case['id']}: invalid outputs or request count")
        times.append(wall)
        outputs.add((run["output_sha256"], run["outputs"], run["calls"]))
    return times, outputs


def compare_runs(reference: dict, candidate: dict) -> dict:
    """Check exact results and per-query median and p95 without a slowdown allowance.

    Conditions contain a declared query list. Neither missing rows nor an
    intersection of two incomplete runs can satisfy the declared suite.
    """
    if reference["runtime"] != "reference" or candidate["runtime"] != "standalone":
        raise ValueError("Expected reference and standalone runs in that order")
    for report in (reference, candidate):
        conditions = report["conditions"]
        if report["kind"] != "measured" or conditions["mode"] in ("mock", "materialize"):
            raise ValueError("Only measured inference runs can establish performance parity")
        for name in ("mode", "tier", "hardware", "model", "versions", "timer", "queries"):
            if not conditions[name]:
                raise ValueError(f"Missing experiment condition {name}")
        if conditions["warmup"] < 1:
            raise ValueError("At least one warmup is required")
    if reference["conditions"] != candidate["conditions"]:
        raise ValueError("Experiment conditions differ")
    expected = reference["conditions"]["queries"]
    if not isinstance(expected, list) or len(set(expected)) != len(expected):
        raise ValueError("Expected a unique list of query IDs")
    left, right = _index(reference), _index(candidate)
    if set(expected) != set(left) or set(expected) != set(right):
        raise ValueError("Missing or unexpected queries")
    failures = []
    rows = []
    for qid in expected:
        ref, cand = left[qid], right[qid]
        t0, result0 = _samples(ref)
        t1, result1 = _samples(cand)
        if len(t0) < 3 or len(t1) != len(t0):
            raise ValueError(f"{qid}: need equal sample counts and at least three repetitions")
        if ref["input_sha256"] != cand["input_sha256"]:
            raise ValueError(f"{qid}: different input data")
        rank = math.ceil(0.95 * len(t0)) - 1
        row = dict(
            id=qid, results_equal=len(result0 | result1) == 1,
            median_ratio=median(t1) / median(t0), p95_ratio=sorted(t1)[rank] / sorted(t0)[rank],
            samples=len(t0),
        )
        if not row["results_equal"] or row["median_ratio"] > 1 or row["p95_ratio"] > 1:
            failures.append(qid)
        rows.append(row)
    return {"passed": not failures, "failed_queries": failures, "queries": rows}
