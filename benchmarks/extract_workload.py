"""Create the aggregate replay fixture from local artifacts. No input text or tokens are exported."""

import argparse
import csv
import json
from pathlib import Path

from lore.core.kv_branch_store import build_token_branch_tree


def extract(evidence, aws, paper):
    docs = json.loads((evidence / "cuad12-inputs.json").read_text())["docs"]
    tree = build_token_branch_tree([d["prefix"] for d in docs], model="cuad", page_tokens=16)
    with (evidence / "block-index-4b.csv").open(encoding="utf-8-sig") as f:
        index = {r["doc"]: r for r in csv.DictReader(f)}
    objects = []
    for d in docs:
        r = index[d["key"]]
        assert r["checked"] == "True" and len(d["prefix"]) == int(r["tokens"])
        objects.append([int(r["tokens"]), r["slab"], int(r["offset"]), int(r["length"])])
    original = json.loads((paper / "data/workloads/prefix_length_cdf.json").read_text())
    assert sorted(tie[0] for tie in objects) == original["curves"]["CUAD"]["sorted_samples"]
    controls = json.loads((evidence / "control-inputs4.json").read_text())
    assert all(controls["contracts"][d["key"]] == d["prefix"] for d in docs)
    profile = json.loads((paper / "data/workloads/qwen3_14b_h100.json").read_text())
    profile.pop("source", None)
    net = json.loads((aws / "s3_profile_v2_node1_crt.json").read_text())
    s3 = {
        k: net[k]
        for k in ("alpha_s", "beta_conn_Bps", "beta_agg_Bps", "connections", "chunk", "single")
    }
    traces = []
    excluded = []
    scenarios = {}
    for path in sorted(
        (aws / "quailb_14b_s3max").glob("*/runs/*/step5_full_lore/r0.kvstats.jsonl")
    ):
        for idx, line in enumerate(path.read_text().splitlines()):
            d = json.loads(line)
            name = path.parts[-3]
            if name in ("CUAD-5", "CUAD-11", "CUAD-13"):
                pred = d["prediction"]
                total = d["fresh_tokens"] + d["loaded_tokens"]
                assert pred["active_documents"] == len(docs)
                assert total == tree.total_doc_tokens + len(docs) * pred["suffix_tokens"]
                scenarios[name] = [pred["suffix_tokens"], pred["suffix_squares"]]
            measured = (d.get("tier_reads") or {}).get("s3")
            if not measured or not d["s3_requests"] or measured["seconds"] <= 0:
                excluded.append([name, idx, "missing"])
            elif d["s3_bytes"] != measured["bytes"]:
                excluded.append([name, idx, "byte mismatch"])
            else:
                m = d["read_model"]
                assert all(
                    m[a] == s3[b]
                    for a, b in [
                        ("agg_Bps", "beta_agg_Bps"),
                        ("conn_Bps", "beta_conn_Bps"),
                        ("alpha_s", "alpha_s"),
                        ("connections", "connections"),
                    ]
                )
                traces.append([name, idx, d["s3_bytes"], d["s3_requests"], measured["seconds"]])
    return {
        "source": "Qwen3-14B H100 profile, v2_node1 CRT and quailb_14b_s3max r0 read aggregates. "
        "CUAD token lengths from cuad12-inputs, probes from control-inputs4. "
        "Physical extents are a separate 4B block-index, used for range grouping only.",
        "hardware": profile,
        "s3": s3,
        "suffixes": scenarios,
        "reads": traces,
        "excluded": excluded,
        "extent_columns": ["tokens", "object", "offset", "size"],
        "extents4b": objects,
        "probe_lengths": [len(x) for x in controls["tails"].values()],
        "segments": [[s.node_id, s.parent_id, s.start_tok, s.end_tok] for s in tree.segments],
        "page_tokens": tree.page_tokens,
        "leaf_ids": [path[-1] for path in tree.doc_paths],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("evidence", "aws", "paper", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    out = extract(args.evidence, args.aws, args.paper)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
