"""Summarize completed, paired checkpoints without treating missing runs as zero."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

METHODS = ("recompute", "cake", "cacheflow", "lore")
PLANNERS = ("lore_cf_doc", "lore_cf_grid", "lore_split")
CONTROLS = ("cacheflow_read", "lore_raw")


def provenance(job, cfg):
    """Verify the self-contained evidence even after temporary KV files are removed."""
    expected = cfg.get("profile_sha256")
    if not expected:
        return {"profile_sha256": None}  # Older control experiments.
    bundle = json.loads((job / "profile.json").read_text())
    payload = json.dumps(bundle, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Profile does not match {job}")
    evidence = {"profile_sha256": expected, "stores": {}}
    for phase, codec in (("materialize", "bf16"), ("materialize_lore", "bf16e8")):
        path = job / phase / "store.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        if record["profile_sha256"] != expected or record["codec"] != codec:
            raise ValueError(f"Store does not match {job}")
        evidence["stores"][codec] = {
            k: record[k] for k in ("files", "keys_sha256", "bytes", "elapsed_s", "rate")
        }
    stores = list(evidence["stores"].values())
    if len(stores) == 2:
        evidence["same_store_keys"] = all(
            stores[0][k] == stores[1][k] for k in ("files", "keys_sha256")
        )
    return evidence


def metric(result):
    acc = result.get("quality", {}).get("output_accuracy") or {}
    for name in ("f1", "precision_at_k"):
        if name in acc:
            return name, acc[name]
    return None, None


def same(q, ref, key):
    if q.get(key) is not None and ref.get(key) is not None:
        return q[key] == ref[key]
    return None


def compare(result, reference):
    kv = result["kv"]
    loaded = kv.get("loaded_layer_tokens", 0)
    total = loaded + kv.get("recomputed_layer_tokens", 0)
    partial = kv.get("partial") or {}
    plans = kv.get("wave_plans") or []
    splits = [p["split"] for p in plans if "split" in p]
    if partial.get("expected_layer_tokens", 0) != (
        partial.get("loaded_layer_tokens", 0) + partial.get("recomputed_layer_tokens", 0)
    ):
        raise ValueError("Incomplete partial KV coverage")
    if any(s["makespan_s"] > min(s["load_s"], s["recompute_s"]) + 1e-9 for s in splits):
        raise ValueError("Inconsistent LORE split prediction")
    name, score = metric(result)
    t = result["query_s"]
    if not math.isfinite(t) or t <= 0:
        raise ValueError("Invalid query duration")
    io = result.get("io", {})
    disks = [v for k, v in io.items() if ":" in k]
    tokens = result.get("tokens", {})
    base = reference.get("tokens", {})
    # num_cached_tokens may include connector matches. Only use the plain
    # vLLM control to estimate how much uncached prefill the query requires.
    uncached = None
    if base and not base["unknown_cached"]:
        uncached = base["prompt"] - base["cached"]
    added = removed = None
    if "filter_ids" in result and "filter_ids" in reference:
        actual, expected = set(result["filter_ids"]), set(reference["filter_ids"])
        added = sorted(actual - expected)
        removed = sorted(expected - actual)
    return {
        "id": result["id"],
        "profile_sha256": result.get("profile_sha256"),
        "codec": result.get("codec"),
        "mode": result["mode"],
        "query_s": t,
        "operator_s": result["operator_s"],
        "baseline_s": reference["query_s"],
        "speedup": reference["query_s"] / t,
        "calls": result["calls"],
        "prompt_tokens": tokens.get("prompt"),
        "generated_tokens": tokens.get("generated"),
        "vllm_cached_tokens": tokens.get("cached") if not tokens.get("unknown_cached") else None,
        "baseline_uncached_prompt_tokens": uncached,
        "baseline_generated_tokens": base.get("generated"),
        "rows": result["rows"],
        "comparison": result["comparison"],
        "same_calls": result["calls"] == reference["calls"],
        "same_multiset": same(result, reference, "multiset_sha256"),
        "added_ids": added,
        "removed_ids": removed,
        "same_order": same(result, reference, "ordered_sha256"),
        "same_inputs": same(result, reference, "inputs_sha256"),
        "same_answers": same(result, reference, "answers_sha256"),
        "same_quality": same(result, reference, "quality"),
        "span_token_f1": ((result.get("quality") or {}).get("span_accuracy") or {}).get("token_f1"),
        "metric": name,
        "score": score,
        "baseline_score": metric(reference)[1],
        "matched_tokens": kv.get("external_tokens"),
        "loaded_layer_tokens": loaded if total else None,
        "recomputed_layer_tokens": total - loaded if total else None,
        "loaded_fraction": loaded / total if total else None,
        "discarded_layer_tokens": kv.get("discarded_layer_tokens"),
        "lore_loaded_tokens": kv.get("loaded_tokens"),
        "lore_loaded_bytes": kv.get("loaded_bytes"),
        "lore_fallback_documents": kv.get("fallback_documents"),
        "payload_bytes": kv.get("read_payload_bytes"),
        "planner_s": kv.get("plan_s"),
        "observed_read_bytes": kv.get("fetched_bytes", kv.get("loaded_bytes", 0))
        + partial.get("read_bytes", 0),
        "fetched_bytes": kv.get("fetched_bytes"),
        "dma_bytes": kv.get("dma_bytes"),
        "scatter_calls": kv.get("scatters"),
        "encoder_calls": kv.get("encoded_media"),
        "read_union_s": kv.get("read_union_s"),
        "staircases": kv.get("staircases"),
        "waves": len(plans),
        "planned_partial": sum(p.get("planned_partial", 0) for p in plans),
        "planned_interior_splits": sum(s["start"] < s["cut"] < s["end"] for s in splits),
        "split_candidates": sum(s["candidates"] for s in splits),
        "split_cuts": [(s["start"], s["cut"], s["end"]) for s in splits],
        "partial_requests": partial.get("requests"),
        "partial_staircases": partial.get("staircases"),
        "partial_loaded_layer_tokens": partial.get("loaded_layer_tokens"),
        "partial_recomputed_layer_tokens": partial.get("recomputed_layer_tokens"),
        "partial_read_bytes": partial.get("read_bytes"),
        "process_read_bytes": io.get("process_read_bytes"),
        "store_devices_cgroup_read_bytes": sum(disks) if disks else None,
    }


def paired(rows):
    seconds = sum(r["query_s"] for r in rows)
    base = sum(r["baseline_s"] for r in rows)
    return {
        "n": len(rows),
        "seconds": seconds,
        "baseline_s": base,
        "speedup": base / seconds,
        "geomean": statistics.geometric_mean(r["speedup"] for r in rows),
        "matching_row_or_edge_sets": sum(bool(r["same_multiset"]) for r in rows),
        "same_calls": sum(r["same_calls"] for r in rows),
        "different_ids": [r["id"] for r in rows if not r["same_multiset"]],
    }


def summarize(root):
    rows = []
    report = {}
    seen = set()
    for manifest in sorted(root.glob("*/config.json")):
        cfg = json.loads(manifest.read_text())
        job = manifest.parent
        if cfg.get("preview"):
            continue
        summary = {
            "suite": cfg["suite"],
            **provenance(job, cfg),
            "expected": len(cfg["queries"]),
            "completed": {},
            "vs_recompute": {},
        }
        data = {m: {} for m in METHODS}
        for q in cfg["queries"]:
            if q in seen:
                raise ValueError(f"Duplicate query in the same run: {q}")
            seen.add(q)
            for mode in METHODS:
                p = job / mode / (q + ".json")
                if not p.is_file():
                    continue
                r = json.loads(p.read_text())
                if (r["mode"], r["id"], r["kind"]) != (mode, q, "measured"):
                    raise ValueError(f"Checkpoint does not match {p}")
                if r.get("profile_sha256") != cfg.get("profile_sha256"):
                    raise ValueError(f"Mixed calibration in {p}")
                data[mode][q] = r
        for mode, values in data.items():
            section = []
            for q, result in values.items():
                if q not in data["recompute"]:
                    continue
                ref = data["recompute"][q]
                if result.get("corpus_sha256") != ref.get("corpus_sha256"):
                    raise ValueError(f"Different source documents in {q}")
                section.append({"job": job.name, "suite": cfg["suite"], **compare(result, ref)})
            summary["completed"][mode] = len(values)
            if section:
                summary["vs_recompute"][mode] = paired(section)
            rows.extend(section)
        shared = set.intersection(*(set(v) for v in data.values()))
        summary["complete_queries"] = [q for q in cfg["queries"] if q in shared]
        summary["all_methods"] = {}
        if shared:
            for mode in METHODS:
                summary["all_methods"][mode] = paired(
                    [
                        compare(data[mode][q], data["recompute"][q])
                        for q in summary["complete_queries"]
                    ]
                )
        report[job.name] = summary
    return report, rows


def planner_rows(root, preview=False):
    """One row per measurement. A trial must be paired with its own vLLM run."""
    for manifest in sorted(root.glob("*/config.json")):
        cfg = json.loads(manifest.read_text())
        if bool(cfg.get("preview")) != preview:
            continue
        job = manifest.parent
        evidence = provenance(job, cfg)
        if evidence.get("same_store_keys") is False:
            raise ValueError(f"Different corpus keys in {job}")
        for q in cfg["queries"]:
            primary = job / "recompute"
            baseline = [
                primary / (q + ".json"),
                *sorted(primary.glob("trials/native/*/" + q + ".json")),
            ]
            for refpath in baseline:
                if not refpath.exists():
                    continue
                relative = refpath.relative_to(primary)
                reference = json.loads(refpath.read_text())
                native = job / "lore" / relative
                base = json.loads(native.read_text()) if native.exists() else None
                for mode in METHODS + PLANNERS + CONTROLS:
                    p = job / mode / relative
                    if not p.exists():
                        continue
                    result = json.loads(p.read_text())
                    for check, label in [(result, mode), (reference, "recompute"), (base, "lore")]:
                        if check is None:
                            continue
                        if (
                            check["mode"] != label
                            or check["id"] != q
                            or check["kind"] != ("preview" if preview else "measured")
                            or check.get("profile_sha256") != cfg.get("profile_sha256")
                            or check.get("corpus_sha256") != reference.get("corpus_sha256")
                        ):
                            raise ValueError(f"Non-comparable measurement for {p}")
                    yield {
                        "job": job.name,
                        "suite": cfg["suite"],
                        "preview": cfg.get("preview", 0),
                        "trial": 0 if refpath.parent == primary else int(refpath.parent.name) + 1,
                        "vs_lore": base["query_s"] / result["query_s"] if base else None,
                        **compare(result, reference),
                    }


def median_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["job"], row["id"], row["mode"]), []).append(row)
    for (job, qid, mode), items in groups.items():
        times = [i["query_s"] for i in items]
        yield {
            "job": job,
            "id": qid,
            "mode": mode,
            "n": len(times),
            "median_s": statistics.median(times),
            "min_s": min(times),
            "max_s": max(times),
            "median_paired_speedup": statistics.median([i["speedup"] for i in items]),
            "median_paired_vs_lore": statistics.median([i["vs_lore"] for i in items])
            if all(i["vs_lore"] for i in items)
            else None,
            "same_multiset_n": sum(i["same_multiset"] is True for i in items),
            "same_answers_n": sum(i["same_answers"] is True for i in items)
            if any(i["same_answers"] is not None for i in items)
            else None,
            "median_process_read_bytes": statistics.median([i["process_read_bytes"] for i in items])
            if all(i["process_read_bytes"] is not None for i in items)
            else None,
        }


def batch_sweep_rows(root):
    """Link each controlled classification to the actual scheduled token counts."""
    for path in sorted(root.glob("*/batch_probe/*.json")):
        job = path.parent.parent
        cfg = json.loads((job / "config.json").read_text())
        trial = json.loads(path.read_text())
        if trial["kind"] != "untimed" or trial["profile_sha256"] != cfg["profile_sha256"]:
            raise ValueError(f"Batch probe does not match {job}")
        for case in trial["cases"]:
            for pid, item in case["targets"].items():
                steps = item["steps"]
                yield {
                    "job": job.name,
                    "query": trial["query"],
                    "mode": trial["mode"],
                    "case": case["case"],
                    "product_id": pid,
                    "answer": item["answer"],
                    "logp_true_minus_false": item["true_minus_false"],
                    "submitted_requests": case["batch"],
                    "prompt_tokens": item["prompt_tokens"],
                    "cached_tokens": item["cached"],
                    "step_requests": [s["requests"] for s in steps],
                    "step_tokens": [s["tokens"] for s in steps],
                    "target_tokens": [s["target"] for s in steps],
                    "prompt_sha256": item["prompt_sha256"],
                    "profile_sha256": trial["profile_sha256"],
                }


def write_csv(path, rows):
    if rows:
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    report, rows = summarize(args.root)
    args.out.mkdir(exist_ok=True, parents=True)
    for job, record in report.items():
        print(job, "/".join(str(n) for n in record["completed"].values()), "of", record["expected"])
        for mode, pair in record["vs_recompute"].items():
            print(
                f"  {mode:11} {pair['seconds']:.2f}s {pair['speedup']:.3f}x matches {pair['matching_row_or_edge_sets']}/{pair['n']}"
            )
    write_csv(args.out / "queries.csv", rows)
    all_runs = list(planner_rows(args.root))
    write_csv(args.out / "trials.csv", all_runs)
    write_csv(args.out / "medians.csv", list(median_rows(all_runs)))
    write_csv(args.out / "preview.csv", list(planner_rows(args.root, preview=True)))
    write_csv(args.out / "batch_probe.csv", list(batch_sweep_rows(args.root)))
    tmp = args.out / "summary.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out / "summary.json")


if __name__ == "__main__":
    main()
