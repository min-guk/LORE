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


def _samples(case: dict, timer: str) -> tuple[list[float], set[tuple]]:
    if not _DIGEST.fullmatch(case["input_sha256"]):
        raise ValueError(f"{case['id']}: missing input fingerprint")
    times = []
    outputs = set()
    for run in case["runs"]:
        wall = run[timer]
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
    """Check exact results and per-query time and device memory without a regression allowance.

    Conditions contain a declared query list. Neither missing rows nor an
    intersection of two incomplete runs can satisfy the declared suite.
    """
    if reference["runtime"] != "reference" or candidate["runtime"] != "standalone":
        raise ValueError("Expected reference and standalone runs in that order")
    for report in (reference, candidate):
        conditions = report["conditions"]
        if report["kind"] != "measured" or conditions["mode"] not in {"load_all", "lore", "recompute", "lmcache_official"}:
            raise ValueError("Only measured inference runs can establish performance parity")
        for name in ("mode", "tier", "hardware", "model", "versions", "timer", "queries",
                     "query_code", "profile", "revision", "store", "cache_policy"):
            if not conditions[name]:
                raise ValueError(f"Missing experiment condition {name}")
        sampler = conditions["hbm_sampler"]
        if (sampler["scope"] != "nvml_device_0" or type(sampler["period_ms"]) is not int
                or sampler["period_ms"] < 1):
            raise ValueError("Expected device-wide NVML memory sampling")
        if conditions["mode"] in {"lore", "load_all"}:
            if not any(run.get("kv_stats", {}).get("loaded_bytes", 0) > 0
                       for case in report["cases"] for run in case["runs"]):
                raise ValueError("No evidence of external KV reads across the run")
        if type(conditions["warmup"]) is not int or conditions["warmup"] < 1:
            raise ValueError("At least one warmup is required")
    if reference["conditions"] != candidate["conditions"]:
        raise ValueError("Experiment conditions differ")
    expected = reference["conditions"]["queries"]
    if not isinstance(expected, list) or len(set(expected)) != len(expected):
        raise ValueError("Expected a unique list of query IDs")
    left, right = _index(reference), _index(candidate)
    if expected != list(left) or expected != list(right):
        raise ValueError("Missing or unexpected queries")
    failures = []
    rows = []
    for qid in expected:
        ref, cand = left[qid], right[qid]
        t0, result0 = _samples(ref, "wall_s")
        t1, result1 = _samples(cand, "wall_s")
        q0, _ = _samples(ref, "query_s")
        q1, _ = _samples(cand, "query_s")
        if len(t0) < 3 or len(t1) != len(t0):
            raise ValueError(f"{qid}: need equal sample counts and at least three repetitions")
        if ref["input_sha256"] != cand["input_sha256"]:
            raise ValueError(f"{qid}: different input data")
        for run in ref["runs"] + cand["runs"]:
            if (type(run.get("peak_device_bytes")) is not int or run["peak_device_bytes"] <= 0
                    or type(run.get("device_samples")) is not int or run["device_samples"] < 2):
                raise ValueError(f"{qid}: missing device memory samples")
        ref_peak = max(run["peak_device_bytes"] for run in ref["runs"])
        cand_peak = max(run["peak_device_bytes"] for run in cand["runs"])
        rank = math.ceil(0.95 * len(t0)) - 1
        row = dict(
            id=qid, results_equal=len(result0 | result1) == 1,
            median_ratio=median(t1) / median(t0), p95_ratio=sorted(t1)[rank] / sorted(t0)[rank],
            query_median_ratio=median(q1) / median(q0),
            query_p95_ratio=sorted(q1)[rank] / sorted(q0)[rank],
            reference_peak_device_bytes=ref_peak, candidate_peak_device_bytes=cand_peak,
            peak_device_ratio=cand_peak / ref_peak, samples=len(t0),
        )
        if not row["results_equal"] or any(v > 1 for k, v in row.items() if k.endswith("_ratio")):
            failures.append(qid)
        rows.append(row)
    return {"passed": not failures, "failed_queries": failures, "queries": rows}
