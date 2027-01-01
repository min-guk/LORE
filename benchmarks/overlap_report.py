"""Check complete counterbalanced native Quail and vLLM RUNS-1 series."""

import argparse
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path

# This reporting script can also run directly from a result archive without torch.
ARMS = ("auto", "all")
HASHES = ("inputs_sha256", "answers_sha256", "multiset_sha256", "ordered_sha256")


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def hash_fields(query):
    if query == "EComm-Q13":
        return ("corpus_sha256", "multiset_sha256", "ordered_sha256")
    return HASHES


def forecast(plans):
    """Latest conditional forecast, with elapsed time counted exactly once."""
    if not plans:
        return None, None, None
    if all("snapshot_s" in plan for plan in plans):
        last = plans[-1]
        elapsed = last["snapshot_s"] - plans[0]["snapshot_s"]
        all_s = last["scores_s"]["all"]
        return (
            elapsed + last["makespan_s"],
            elapsed + all_s if all_s is not None else None,
            last["elapsed_gap_s"] + last["buffer_gap_s"],
        )
    # Quail and historical traces recorded disjoint per-wave budgets.
    return (
        sum(p["makespan_s"] for p in plans),
        sum(p["scores_s"]["all"] for p in plans)
        if all(p["scores_s"]["all"] is not None for p in plans) else None,
        sum(p["buffer_gap_s"] for p in plans),
    )


def decode(engine, trial, reference, profile_hash):
    mode = trial["overlap_mode"]
    epoch = trial["overlap_round"]
    if trial["profile_sha256"] != profile_hash:
        raise ValueError(f"{engine} {mode} round {epoch} uses a different profile")
    fields = hash_fields(reference["id"])
    if (
        trial["id"] != reference["id"]
        or trial["calls"] != reference["calls"]
        or trial[fields[0]] != reference[fields[0]]
    ):
        raise ValueError("Inconsistent inputs")
    kv = trial["kv"]
    waves = [kv.get("initial_selection") or {}] if engine == "quail" else kv["wave_plans"]
    plans = [w["overlap"] for w in waves if w.get("overlap")]
    if mode not in ARMS:
        raise ValueError(f"Unknown comparison mode {mode!r}")
    if not plans or len(plans) != len(waves):
        raise ValueError(f"Missing finite-buffer plan for {engine} {mode}")
    if any("all" not in p["scores_s"] for p in plans):
        raise ValueError("No Load All score")
    if mode == "all":
        if kv["loaded_documents"] != reference["calls"] or kv.get("fallback_documents", 0):
            raise ValueError("Load All entered the fallback path")
        if any(p["choice"] != "all" for p in plans):
            raise ValueError("Incorrect Load All plan")
    if engine == "quail":
        upload = kv["upload_capacity_gb"] * 1e9
        pinned = kv["pinned_capacity"]
        gaps = kv["read_gap_s"]
        controls = kv["overlap_caps"]
    else:
        bufs = kv["buffer_stats"]
        upload = max((b["upload_bytes"] for b in bufs), default=0)
        pinned = max((b["pinned_bytes"] for b in bufs), default=0)
        gaps = sum(b["gap_s"] for b in bufs)
        controls = kv.get("pacing_deferrals", 0)
    io = trial["io"]
    actual = io["process_read_bytes"]
    node = sum(v for k, v in io.items() if ":" in k)
    prediction, all_prediction, pred = forecast(plans)
    return {
        "engine": engine,
        "round": epoch,
        "mode": mode,
        "started": trial["started"],
        "query_s": trial["query_s"],
        "rows": trial["rows"],
        "loaded": kv["loaded_documents"],
        "uploaded": kv["uploaded_documents"],
        "loaded_tokens": kv["loaded_tokens"],
        "loaded_bytes": kv["loaded_bytes"],
        "read_bytes": actual,
        "node_read_bytes": node,
        "other_read_bytes": max(0, node - actual),
        "pinned_gib": pinned / 2**30,
        "upload_gib": upload / 2**30,
        "read_gap_s": gaps,
        "slot_wait_s": kv["slot_wait_s"],
        "query_wait_s": kv["wait_s"],
        "plan_waves": len(waves),
        "pred_gap_s": pred,
        "abs_gap_error_s": abs(pred - gaps) if plans else None,
        "pred_s": prediction,
        "order_changes_enabled": int(
            any(w.get("overlap_read_order") for w in waves) or bool(kv.get("overlap_read_order"))
        ),
        "controls": controls,
        "fallback": kv.get("fallback_documents", 0),
        "choices": "+".join(p["choice"] for p in plans),
        "planned": sum(p["planned_reads"] for p in plans) if plans else None,
        "score_all_s": all_prediction,
        "all_evaluated": int(bool(plans) and all("all" in p["scores_s"] for p in plans)),
        **{k: trial[k] for k in fields},
        "matches_reference": int(all(trial[k] == reference[k] for k in fields)),
        "extra_ids": "|".join(
            sorted(set(trial.get("filter_ids", ())) - set(reference.get("filter_ids", ())))
        ),
        "missing_ids": "|".join(
            sorted(set(reference.get("filter_ids", ())) - set(trial.get("filter_ids", ())))
        ),
        "profile": profile_hash,
    }


def load_engine(engine, path, rounds, query="RUNS-1"):
    native = engine == "quail"
    root = path / "overlap" if native else path / "lore" / "overlap"
    control = root / "0" / "recompute" if native else path / "recompute"
    reference = read(control / (query + ".json"))
    if native:
        reference.setdefault("id", "RUNS-1")
    profile = read(path / "profile.json")
    profile_hash = digest(profile)
    if profile_hash != reference["profile_sha256"]:
        raise ValueError(f"{engine} reference is from a different profile")
    if native:
        manifest = read(path / "environment.json")
        if digest(manifest["environment"]) != profile["environment"]:
            raise ValueError("Quail environment changed")
        if profile["calibration_load"]["loaded_documents"] != reference["calls"]:
            raise ValueError("Incomplete Quail restore calibration")
        tokens = (
            sum(profile["prefix_tokens"]) + len(profile["prefix_tokens"]) * profile["suffix_tokens"]
        )
    else:
        if (
            digest(profile["environment"]) != profile["fingerprint"]
            or digest(profile["measurements"]) != profile["measurements_sha256"]
        ):
            raise ValueError("vLLM profile changed")
        tokens = reference["tokens"]["prompt"]
    rows = []
    for i in range(rounds + 1):
        trial_rows = []
        for mode in ARMS:
            obj = read(root / str(i) / mode / (query + ".json"))
            if native:
                obj.setdefault("id", "RUNS-1")
            if (obj["overlap_round"], obj["overlap_mode"]) != (i, mode):
                raise ValueError("Unexpected measurement cell")
            if not native and obj["tokens"]["prompt"] != tokens:
                raise ValueError("vLLM prompt changed")
            trial_rows.append(decode(engine, obj, reference, profile_hash))
        pos = i % len(ARMS)
        if (
            tuple(t["mode"] for t in sorted(trial_rows, key=lambda t: t["started"]))
            != ARMS[pos:] + ARMS[:pos]
        ):
            raise ValueError("Unexpected order")
        if i:
            rows.extend(trial_rows)
    return rows, reference, tokens


def summarize(rows):
    groups = {(t["engine"], t["round"]): t for t in rows if t["mode"] == "all"}
    summary = []
    for engine in sorted({t["engine"] for t in rows}):
        for mode in ARMS:
            subset = [t for t in rows if (t["engine"], t["mode"]) == (engine, mode)]
            pairs = [groups[engine, t["round"]]["query_s"] / t["query_s"] for t in subset]

            def median(name, subset=subset):
                data = [t[name] for t in subset if t[name] is not None]
                return statistics.median(data) if data else None

            summary.append(
                {
                    "engine": engine,
                    "mode": mode,
                    "n": len(subset),
                    "min_s": min(t["query_s"] for t in subset),
                    "median_s": median("query_s"),
                    "max_s": max(t["query_s"] for t in subset),
                    "speedup_reference": "all",
                    "median_paired_speedup": statistics.median(pairs),
                    "paired_wins": sum(x > 1 for x in pairs),
                    "exact": sum(t["matches_reference"] for t in subset),
                    "all_evaluated": sum(t["all_evaluated"] for t in subset),
                    **{
                        "median_" + k: median(k)
                        for k in (
                            "loaded",
                            "uploaded",
                            "read_bytes",
                            "upload_gib",
                            "pinned_gib",
                            "read_gap_s",
                            "slot_wait_s",
                            "query_wait_s",
                            "plan_waves",
                            "pred_gap_s",
                            "abs_gap_error_s",
                            "pred_s",
                            "fallback",
                            "controls",
                            "score_all_s",
                        )
                    },
                    "max_other_reads": max(t["other_read_bytes"] for t in subset),
                }
            )
    return summary


def write_csv(target, rows):
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quail", type=Path)
    ap.add_argument("--vllm", type=Path)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--query", choices=("RUNS-1", "EComm-Q13"), default="RUNS-1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not (args.quail or args.vllm) or args.rounds < 1:
        ap.error("Provide at least one series and a positive round count")
    if args.query != "RUNS-1" and args.quail:
        ap.error("The native driver supports only RUNS-1")
    fields = hash_fields(args.query)
    trials, controls, inputs = [], {}, set()
    for engine, path in (("quail", args.quail), ("vllm", args.vllm)):
        if path:
            rows, ref, tokens = load_engine(engine, path, args.rounds, args.query)
            inputs.add((tokens, ref[fields[0]]))
            trials.extend(rows)
            controls[engine] = {
                "tokens": tokens,
                "query_s": ref["query_s"],
                **{k: ref[k] for k in fields},
            }
    if len(inputs) != 1:
        raise ValueError("Different engine inputs")
    ordered = sorted(trials, key=lambda t: t["started"])
    for a, b in itertools.pairwise(ordered):
        if a["started"] + a["query_s"] > b["started"]:
            raise ValueError("Concurrent timed trials")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "trials.csv", trials)
    write_csv(args.out / "summary.csv", summarize(trials))
    (args.out / "controls.json").write_text(json.dumps(controls, indent=2) + "\n")
    matched = sum(t["matches_reference"] for t in trials)
    print(f"{matched}/{len(trials)} exact matches against same-engine recompute")
    if len(controls) > 1:
        same = len({tuple(r[k] for k in fields) for r in controls.values()}) == 1
        print("Equal control hashes", same)


if __name__ == "__main__":
    main()
