"""Aggregate 4-way Multimodal LORE experiment JSON outputs (`recompute`, `lmcache`,
`load_all`, `lore`) into paper-ready per-benchmark / per-scenario latency & speedup tables.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from typing import Any


def _group_key(rec: dict[str, Any]) -> tuple[str, str]:
    bm = rec.get("benchmark", "SemBench")
    if bm == "UDA-Bench":
        return ("UDA-Bench", rec.get("domain", "all"))
    if bm == "Stretto":
        return ("Stretto", rec.get("domain", "all"))
    qid = rec.get("query_id", "")
    sc = qid.split("-", 1)[0] if "-" in qid else "SemBench"
    return ("SemBench", sc)


def summarize_directory(results_dir: str, out_json: str = "") -> dict[str, Any]:
    by_mode_group: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "queries": 0,
                "wall_s": 0.0,
                "calls": 0,
                "loaded_docs": 0,
                "loaded_bytes": 0,
                "fallback_docs": 0,
            }
        )
    )

    for fp in sorted(glob.glob(os.path.join(results_dir, "*_results.json"))):
        records = json.load(open(fp))
        if not isinstance(records, list):
            continue
        for rec in records:
            mode = rec.get("mode", "unknown")
            if mode in ("mock", "materialize"):
                continue
            gk = _group_key(rec)
            cs = rec.get("kv_stats") or rec.get("connector_stats") or {}
            for key in (gk, (gk[0], "ALL")):
                slot = by_mode_group[key][mode]
                slot["queries"] += 1
                slot["wall_s"] += float(
                    rec.get("total_operator_wall_s", rec.get("wall_s", 0.0))
                )
                slot["calls"] += int(rec.get("total_llm_calls", 0))
                slot["loaded_docs"] += int(
                    cs.get("loaded_documents", cs.get("loaded_docs", 0))
                )
                slot["loaded_bytes"] += int(cs.get("loaded_bytes", 0))
                slot["fallback_docs"] += int(
                    cs.get("fallback_documents", cs.get("fallback_docs", 0))
                )

    rows_out = []
    print(
        f"{'Benchmark':10s} {'Scenario':10s} {'Queries':>7s} | "
        f"{'Recomp(s)':>9s} {'LMCache(s)':>10s} {'LoadAll(s)':>10s} {'LORE(s)':>9s} | "
        f"{'vs Recomp':>9s} {'vs LoadAll':>10s}"
    )
    print("-" * 98)
    for (bm, sc), modes in sorted(by_mode_group.items()):
        q_n = max((int(m["queries"]) for m in modes.values()), default=0)
        rc = modes.get("recompute", {}).get("wall_s", 0.0)
        lm = modes.get("lmcache", {}).get("wall_s", 0.0)
        la = modes.get("load_all", {}).get("wall_s", 0.0)
        lo = modes.get("lore", {}).get("wall_s", 0.0)
        sp_rc = (rc / lo) if (rc > 0 and lo > 0) else 0.0
        sp_la = (la / lo) if (la > 0 and lo > 0) else 0.0
        print(
            f"{bm:10s} {sc:10s} {q_n:7d} | "
            f"{rc:9.2f} {lm:10.2f} {la:10.2f} {lo:9.2f} | "
            f"{sp_rc:8.2f}x {sp_la:9.2f}x"
        )
        rows_out.append(
            {
                "benchmark": bm,
                "scenario": sc,
                "queries": q_n,
                "modes": dict(modes),
                "speedup_vs_recompute": round(sp_rc, 4),
                "speedup_vs_load_all": round(sp_la, 4),
            }
        )

    summary = {"results_dir": results_dir, "groups": rows_out}
    if out_json:
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    out_j = args.out_json or os.path.join(args.results_dir, "summary_4way.json")
    summarize_directory(args.results_dir, out_j)


if __name__ == "__main__":
    main()
