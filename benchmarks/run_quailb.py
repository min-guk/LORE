"""Replay the 85 QUAIL-B plans without the Quail engine.

The benchmark's official quail_b package supplies Substrait plans, rendering
and scoring. In oracle mode saved answers replace every model evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from quail_b import get_query, load_ground_truth, relational, scoring
from lore.integrations.quailb import execute, join_edges, edge_join_count
from quailb_cache import DEFAULT_COLLECTION, local_labels


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


def canonical(table):
    # Keep duplicates. SQL without ORDER BY can legally return any row order.
    return sorted(json.loads(table.to_json(orient="records", double_precision=15)), key=lambda r: json.dumps(r, sort_keys=True))


def answer_labels(gt, op, ids):
    predicate = gt.predicates[gt.key_for_template(op.prompt)]
    return [predicate.answer(*key) for key in ids]


def run(args):
    metrics = json.loads(args.metrics.read_text())["quailb"]
    query_ids = args.queries or list(metrics["queries"])
    if not args.queries and len(query_ids) != 85:
        raise ValueError("Expected the 85-query archive")
    if len(set(query_ids)) != len(query_ids) or set(query_ids) - metrics["queries"].keys():
        raise ValueError("Duplicate or unknown query ID")
    specs = [get_query(qid) for qid in query_ids]
    required = {op.prompt for spec in specs for op in spec.info.operators if hasattr(op, "prompt")}
    with tempfile.TemporaryDirectory() as tmp:
        root = args.labels or local_labels(args.cache, Path(tmp), args.collection)
        truth = load_ground_truth(root, collection_id=args.collection, scale_factor=args.scale, templates=required)
    files = {r.table: args.data / (r.table + ".parquet") for spec in specs for r in spec.info.relations}
    data = {k: pq.read_table(v) for k, v in files.items()}
    hashes = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in files.items()}
    result = dict(kind="oracle", collection=truth.collection_id, model_inference=False,
                  scale_factor=truth.scale_factor, label_sets=len(truth.predicates),
                  table_hashes=hashes, queries=[])
    for spec in specs:
        def predict(op, keys):
            return answer_labels(truth, op, keys)
        if len(spec.info.joins) > 1:
            # All aliases are returned. Exact equality of each filtered edge
            # relation implies exact equality of their natural join.
            edges, calls = join_edges(spec, data, predict)
            domains = scoring.expected_survivors(spec, truth, data)
            reference = []
            for pairs in scoring._expected_pairs(spec, truth, data):
                frame = pairs.to_pandas()
                for alias in frame:
                    frame = frame[frame[alias].isin(domains[alias])]
                reference.append(frame)
            actual = [digest(canonical(edge)) for edge in edges]
            expected = [digest(canonical(edge)) for edge in reference]
            count = edge_join_count(edges)
            ok = actual == expected
            result["queries"].append(dict(id=spec.id, rows=count, calls=calls, passed=ok,
                plan_sha256=hashlib.sha256(spec.plan_bytes).hexdigest(),
                edge_digests=actual, expected_edge_digests=expected))
            print(spec.id, count, "factorized", ok, flush=True)
            continue
        rows, calls = execute(spec, data, predict)
        expected = (relational.expected_result(spec, truth, data) if spec.info.relational
                    else scoring.expected_rows(spec, truth, data)).to_pandas()
        actual_rows, expected_rows = canonical(rows), canonical(expected)
        ordered = any(type(step).__name__ == "Sort" for step in spec.info.tail)
        ok = actual_rows == expected_rows and sorted(rows.columns) == sorted(expected.columns)
        if ordered:
            ok &= rows.to_dict("records") == expected.to_dict("records")
        result["queries"].append(dict(id=spec.id, rows=len(rows), calls=calls,
            plan_sha256=hashlib.sha256(spec.plan_bytes).hexdigest(),
            row_sha256=digest(actual_rows), expected_sha256=digest(expected_rows), passed=ok))
        print(spec.id, len(rows), len(expected), ok, flush=True)
    if "quail" in sys.modules:
        raise RuntimeError("Quail engine unexpectedly imported")
    result["passed"] = all(q["passed"] for q in result["queries"])
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/quail-b")
    parser.add_argument("--labels", type=Path, help="Local QUAIL-B bucket mirror instead of cache")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--scale", type=float, default=0.1)
    parser.add_argument("--queries", nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh --output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
