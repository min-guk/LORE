"""Audit archive coverage and compare local smoke replays with complete input/output hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(lore, clore):
    original = lore / "aws_final_metrics.json"
    forecast = lore / "projected_v3_estimates.json"
    h100 = clore / "aws_p5_h100_measured.json"
    data = read(original)
    qb, sb = data["quailb"]["queries"], data["sembench"]["queries"]
    tasks = {}
    for name, queries in (("quailb", qb), ("sembench", sb)):
        tasks[name] = {
            "queries": len(queries),
            "model": data[name].get("model") or data[name]["profile"]["model"],
            "slower_than_recompute_in_archive": {
                tier: sum(q[key] > q["rec_s"] for q in queries.values())
                for tier, key in (("dram", "dr_lo_s"), ("nvme", "nv_lo_s"), ("s3", "s3_lo_s"))
            },
        }
    f1 = {k: [q["f1_rec"], q["f1_lore"]] for k, q in qb.items()
          if None not in (q.get("f1_rec"), q.get("f1_lore"))}
    tasks["quailb"]["paired_f1"] = len(f1)
    tasks["quailb"]["different_f1_rec_lore"] = {k: x for k, x in f1.items() if x[0] != x[1]}
    files = sorted((clore / "columnar").glob("*.json"))
    rows = []
    for path in files:
        payload = read(path)
        if isinstance(payload, list):
            rows.extend(r for r in payload if isinstance(r, dict) and "runtime_s" in r)
    if not rows or not qb or not sb:
        raise ValueError("Missing archived cases")
    tasks["clore"] = {
        "columnar_files": len(files), "records_with_runtime_field": len(rows),
        "accuracy_missing_or_null": sum(r.get("accuracy") is None for r in rows),
        "status": dict(Counter(r.get("status") for r in rows)),
        "long_28k_3p5gb_failures": [r["mode"] for r in read(h100)["long_28k_3p5gb"]
                                    if r.get("status") == "failed"],
    }
    return {
        "kind": "archive_inventory", "tasks": tasks, "excluded_projection": forecast.name,
        "sha256": {p.name: sha(p) for p in (original, forecast, h100, *files)},
    }


def check_replay(lore, oracle, reference, candidate):
    paper = read(lore / "aws_final_metrics.json")
    a, b = read(reference), read(candidate)
    qb = read(oracle)
    if (qb["kind"] != "oracle" or qb["model_inference"] or not qb["passed"]
            or [q["id"] for q in qb["queries"]] != list(paper["quailb"]["queries"])
            or not all(q["passed"] for q in qb["queries"])):
        raise ValueError("QUAIL-B replay incomplete")
    if (a["kind"] != "smoke" or b["kind"] != "smoke" or a["conditions"] != b["conditions"]
            or a["conditions"]["mode"] != "mock"
            or (a["runtime"], b["runtime"]) != ("reference", "standalone")):
        raise ValueError("Expected matched reference and standalone SemBench smoke runs")
    expected = paper["sembench"]["queries"]
    if set(expected) != set(a["conditions"]["queries"]) or len(expected) != len(a["conditions"]["queries"]):
        raise ValueError("SemBench workload differs from the archive")
    def signatures(report):
        if [c["id"] for c in report["cases"]] != report["conditions"]["queries"]:
            raise ValueError("Missing or reordered cases")
        rows = {}
        for c in report["cases"]:
            results = {(r["calls"], r["outputs"], r["output_sha256"]) for r in c["runs"]}
            if len(results) != 1:
                raise ValueError("Empty or nondeterministic smoke output")
            calls, outputs, output_sha256 = results.pop()
            rows[c["id"]] = dict(input_sha256=c["input_sha256"], output_sha256=output_sha256,
                                 calls=calls, outputs=outputs)
        return rows

    left, right = signatures(a), signatures(b)
    if left != right:
        raise ValueError(f"Smoke mismatches: {[k for k in left if left[k] != right[k]]}")
    return {
        "kind": "functional_replay", "model_inference": False,
        "quailb": {"queries": len(qb["queries"]), "labels": qb["label_sets"],
                   "factorized_joins": sum("edge_digests" in q for q in qb["queries"])},
        "sembench": {
            "queries": len(left), "outputs": sum(row["outputs"] for row in left.values()),
            "calls": sum(row["calls"] for row in left.values()),
            "different_call_counts_mock_archive": {k: [row["calls"], expected[k]["calls"]]
                for k, row in left.items() if row["calls"] != expected[k]["calls"]},
            "matching_signatures": left,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lore", type=Path, required=True, help="KVReuse paper data directory")
    parser.add_argument("--clore", type=Path, required=True, help="CLORE paper data directory")
    parser.add_argument("--replay", type=Path, nargs=3, metavar=("ORACLE", "REF", "CAND"))
    args = parser.parse_args()
    result = archive(args.lore, args.clore)
    if args.replay:
        result["replay"] = check_replay(args.lore, *args.replay)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
