"""Validate matched CUDA QCOL2 stage measurements, including a sampled device peak."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

SHA = re.compile("[a-f0-9]{64}")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _check_conditions(ref, cand, queries):
    if ref["mode"] != "reference" or cand["mode"] != "standalone":
        raise ValueError("Expected reference then standalone")
    if not queries or len(set(queries)) != len(queries):
        raise ValueError("Supply the full ordered list of unique query IDs")
    fields = ("kind", "revision", "gpu", "uuid", "cuda", "torch", "vllm", "loader",
              "codec", "row_group", "suffix_budget", "batch_invariant", "answer_ids",
              "positive_indices", "warmup", "repeat", "driver_sha256", "config_sha256",
              "hbm_period_ms", "storage_device")
    conditions = {k: ref[k] for k in fields}
    for k, value in conditions.items():
        if not value or cand[k] != value:
            raise ValueError(f"Missing or different {k}")
    if (ref["kind"] != "qcol2_stage" or ref["batch_invariant"] != "1"
            or type(ref["hbm_period_ms"]) is not int or ref["hbm_period_ms"] < 1
            or not all(SHA.fullmatch(ref[k]) for k in ("config_sha256", "driver_sha256"))
            or type(ref["repeat"]) is not int or ref["repeat"] < 3
            or type(ref["warmup"]) is not int or ref["warmup"] < 1):
        raise ValueError("Need matched QCOL2 runs, batch invariance, warmup and 3+ samples")
    for report in (ref, cand):
        if [case["query"] for case in report["cases"]] != queries:
            raise ValueError("Missing, reordered or unexpected query")
    conditions["device_sha256"] = _digest(conditions.pop("uuid"))
    return conditions


def _samples(case, n):
    runs, answers = case["runs"], case["decisions"]
    if (len(runs) != n or len(answers) != case["calls"] or not answers
            or any(type(x) is not bool for x in answers)):
        raise ValueError("Incomplete runs or decisions")
    for r in runs:
        if (type(r["wall_s"]) not in (float, int) or not math.isfinite(r["wall_s"])
                or r["wall_s"] <= 0 or type(r["peak_allocated_bytes"]) is not int
                or type(r["peak_device_bytes"]) is not int or r["peak_device_bytes"] <= 0
                or type(r["device_samples"]) is not int or r["device_samples"] < 2
                or r["peak_allocated_bytes"] <= 0 or type(r["loaded_bytes"]) is not int
                or r["loaded_bytes"] <= 0 or not SHA.fullmatch(r["logits_sha256"])
                or r["output_sha256"] != _digest(answers) or r["positive"] != sum(answers)):
            raise ValueError(f"{case['query']}: invalid or inconsistent run")
    times = [r["wall_s"] for r in runs]
    return dict(seconds=times, median_s=median(times), p95_s=sorted(times)[math.ceil(n * .95)-1],
                peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in runs),
                peak_device_bytes=max(r["peak_device_bytes"] for r in runs),
                device_samples=[r["device_samples"] for r in runs],
                positives=sum(answers), output_sha256=runs[0]["output_sha256"],
                logits_sha256=sorted({r["logits_sha256"] for r in runs}),
                loaded_bytes=sorted({r["loaded_bytes"] for r in runs}))


def compare(ref, cand, queries):
    conditions = _check_conditions(ref, cand, queries)
    results = []
    for a, b in zip(ref["cases"], cand["cases"], strict=True):
        fmt = a.get("prompt_format", "raw")
        if fmt != b.get("prompt_format", "raw") or fmt not in {"raw", "quail-qwen3"}:
            raise ValueError("Missing or mismatched prompt format")
        row = {"prompt_format": fmt}
        for k in ("query", "documents", "calls", "batches", "prefix_tokens", "suffix_tokens",
                  "longest_prompt", "store_bytes", "input_sha256", "manifest_sha256", "store_signature"):
            if (a[k] != b[k] or not a[k] or (k not in {"query", "store_signature"}
                    and not k.endswith("sha256") and (type(a[k]) is not int or a[k] <= 0))):
                raise ValueError(f"{a['query']}: inconsistent {k}")
            row[k] = a[k]
        if not all(SHA.fullmatch(row[k]) for k in ("input_sha256", "manifest_sha256", "store_signature")):
            raise ValueError("Invalid input or store fingerprint")
        x, y = _samples(a, ref["repeat"]), _samples(b, ref["repeat"])
        checks = dict(
            decisions_equal=a["decisions"] == b["decisions"],
            logits_equal=len(set(x["logits_sha256"] + y["logits_sha256"])) == 1,
            reads_equal=len(set(x["loaded_bytes"] + y["loaded_bytes"])) == 1,
            median_no_slower=y["median_s"] <= x["median_s"],
            p95_no_slower=y["p95_s"] <= x["p95_s"],
            peak_allocation_no_larger=y["peak_allocated_bytes"] <= x["peak_allocated_bytes"],
            peak_device_no_larger=y["peak_device_bytes"] <= x["peak_device_bytes"],
        )
        row.update(reference=x, standalone=y, checks=checks, passed=all(checks.values()),
                   flips=sum(i != j for i, j in zip(a["decisions"], b["decisions"], strict=True)),
                   median_change_pct=100 * (y["median_s"] / x["median_s"] - 1))
        results.append(row)
    return dict(conditions=conditions, cases=results, passed=all(r["passed"] for r in results))


def compare_orders(ref, cand, cand_first, ref_last, queries):
    """Pool equal-sized AB and BA runs and retain failures in either individual order."""
    ab = compare(ref, cand, queries)
    ba = compare(ref_last, cand_first, queries)
    if ab["conditions"] != ba["conditions"]:
        raise ValueError("Different conditions between execution orders")

    def combine(x, y):
        cases = []
        for old, new in zip(x["cases"], y["cases"], strict=True):
            for k in ("prompt_format", "input_sha256", "manifest_sha256", "store_signature",
                      "calls", "batches", "documents", "prefix_tokens", "suffix_tokens",
                      "store_bytes", "longest_prompt", "decisions"):
                if old.get(k) != new.get(k):
                    raise ValueError(f"{old['query']}: {k} changed between orders")
            if old["runs"] == new["runs"]:
                raise ValueError("Identical samples cannot serve as an independent second run")
            cases.append(dict(old, runs=old["runs"] + new["runs"]))
        return dict(x, cases=cases, repeat=x["repeat"] + y["repeat"])

    pooled = compare(combine(ref, ref_last), combine(cand, cand_first), queries)
    pooled["pooled_passed"] = pooled["passed"]
    pooled["passed"] &= ab["passed"] and ba["passed"]
    pooled["orders"] = {"reference_first": ab, "standalone_first": ba}
    return pooled


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("standalone", type=Path)
    p.add_argument("--reverse", nargs=2, type=Path, metavar=("STANDALONE", "REFERENCE"),
                   help="Include a second pair measured in reverse order")
    p.add_argument("--queries", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    reports = [json.loads(path.read_text()) for path in
               (args.reference, args.standalone, *(args.reverse or []))]
    data = (compare_orders if args.reverse else compare)(*reports, queries=args.queries)
    with args.out.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in data["cases"]:
        print(row["query"], f"{row['median_change_pct']:+.2f}%", row["checks"])
    if args.reverse:
        print("Order-specific checks", {k: v["passed"] for k, v in data["orders"].items()})
    return 0 if data["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
