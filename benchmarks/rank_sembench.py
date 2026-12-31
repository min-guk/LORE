"""Estimate distinct anchor tokens before running the actual SemBench timing suite."""

import argparse
import csv
from functools import cache
from pathlib import Path

from benchmarks.multimodal.sembench_all55 import (
    SemBenchLoader,
    execute_sembench_query,
    list_all_55_queries,
)
from lore.runtime.multimodal import LORESemanticRuntime, MockDeterministicBackend


class AnchorTrace(MockDeterministicBackend):
    """Count each first-side document once. Mock answers can affect downstream joins."""

    def __init__(self, count):
        super().__init__()
        self.count = count
        self.anchors = {}
        self.max_output = 0

    def generate_batch(self, docs, suffixes, partner_docs=None, max_tokens=16, choices=None):
        for doc in docs:
            if doc.doc_id not in self.anchors:
                self.anchors[doc.doc_id] = doc.estimate_cost_profile(self.count)[0]
        self.max_output = max(self.max_output, max_tokens)
        return super().generate_batch(docs, suffixes, partner_docs, max_tokens, choices)


def rank(loader, count):
    rows = []
    for qid in list_all_55_queries():
        trace = AnchorTrace(count)
        result = execute_sembench_query(LORESemanticRuntime(trace), loader, qid)
        rows.append(
            {
                "query": qid,
                "estimated_anchor_tokens": sum(trace.anchors.values()),
                "anchors": len(trace.anchors),
                "mock_calls": result["total_llm_calls"],
                "max_output_per_call": trace.max_output,
            }
        )
    return sorted(rows, key=lambda r: (-r["estimated_anchor_tokens"], r["max_output_per_call"]))


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--omni", type=Path, required=True)
    ap.add_argument("--sem-data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tokenizer = Tokenizer.from_file(str(args.omni / "tokenizer.json"))

    @cache
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    rows = rank(SemBenchLoader(args.sem_data), count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
