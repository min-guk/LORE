"""Map measured decisions back to QUAIL-B IDs and compare the returned rows to labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from quail_b import get_query, load_ground_truth, rendering, scoring
from quail_b.substrait import Filter, Join
from transformers import AutoTokenizer

from benchmarks.bench_qcol_cuda import digest, partition, tokenize
from benchmarks.prepare_binary import format_group
from benchmarks.quailb_cache import DEFAULT_COLLECTION, local_labels
from lore.integrations.quailb import execute


def score(case, data, truth, tokenizer, budget, margins=None):
    spec = get_query(case["query"])
    if spec.info.tail or sum(isinstance(op, (Filter, Join)) for op in spec.info.operators) != 1:
        raise ValueError("Expected one binary operation")
    texts = {}
    for r in spec.info.relations:
        table = data[r.table]
        texts[r.alias] = dict(zip(map(str, table["id"].to_pylist()),
                                 table[r.text_column].to_pylist(), strict=True))
    counts = scoring.BinaryCounts()
    hf_counts = scoring.BinaryCounts()

    def predict(op, keys):
        if not isinstance(op, (Filter, Join)):
            raise ValueError("Only filters and joins are supported")
        aliases = op.relations if isinstance(op, Join) else [op.relation]
        groups = {}
        for i, key in enumerate(keys):
            args = tuple(texts[a][k] for a, k in zip(aliases, key, strict=True))
            prompt = (rendering.render_filter_prompt(op.prompt, args[0]) if isinstance(op, Filter)
                      else rendering.render_join_prompt(op.prompt, args))
            doc = rendering.SHARED_PRE + args[0]
            if not prompt.startswith(doc):
                raise ValueError("Non-document-first prompt")
            groups.setdefault(doc, []).append((i, prompt[len(doc):]))
        rows = [format_group(spec.id, op, d, [v for _, v in items], case.get("prompt_format", "raw"))
                for d, items in groups.items()]
        # Grouped prompt order can differ from relation order, especially for duplicate documents.
        rows_hash = digest(partition(tokenize(rows, tokenizer), budget))
        if rows_hash != case["input_sha256"] or any(
                r["output_sha256"] != digest(case["decisions"]) for r in case["runs"]):
            raise ValueError(f"{spec.id}: cannot match these predictions to the rendered inputs")
        labels = truth.predicates[truth.key_for_template(op.prompt)]
        result = [None] * len(keys)
        positions = (i for items in groups.values() for i, _ in items)
        for i, value in zip(positions, case["decisions"], strict=True):
            result[i] = value
            expected = labels.answer(*keys[i])
            if margins is not None:
                hf_counts.add(margins[counts.evaluated] > 0, expected)
            counts.add(value, expected)
        return result

    predicted, _ = execute(spec, data, predict)
    expected = scoring.expected_rows(spec, truth, data).to_pandas()
    columns = sorted(expected.columns)

    def ids(frame):
        return sorted(list(row) for row in frame[columns].astype(str).itertuples(index=False, name=None))

    actual, target = ids(predicted), ids(expected)
    metrics = counts.as_dict()
    matched = len({tuple(row) for row in actual}.intersection(tuple(row) for row in target))
    if ((matched, len(actual) - matched, len(target) - matched, counts.evaluated)
            != (counts.true_positive, counts.false_positive, counts.false_negative, case["calls"])):
        raise ValueError("Predicate predictions disagree with the selected ID rows")
    if margins is not None:
        if len(margins) != counts.evaluated or not all(map(math.isfinite, margins)):
            raise ValueError("Expected one finite margin per decision")
        metrics["hf_full_prompt"] = dict(
            output_sha256=digest([v > 0 for v in margins]), **hf_counts.as_dict(),
        )
    return dict(query=spec.id, plan_sha256=hashlib.sha256(spec.plan_bytes).hexdigest(),
                input_sha256=case["input_sha256"], output_sha256=digest(case["decisions"]),
                row_sha256=digest(actual), expected_row_sha256=digest(target),
                predicted=len(actual), expected=len(target), matched=matched, **metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/quail-b")
    p.add_argument("--collection", default=DEFAULT_COLLECTION)
    p.add_argument("--scale", type=float, default=0.1)
    p.add_argument("--hf-margins", type=Path, nargs="+", help="Optional independent HF margin files")
    a = p.parse_args()
    report = json.loads(a.report.read_text())
    specs = [get_query(c["query"]) for c in report["cases"]]
    if (report["kind"] != "qcol2_stage" or report["mode"] not in {"reference", "standalone"}
            or not specs or len({s.id for s in specs}) != len(specs)):
        p.error("Expected a measured QCOL2 run with unique IDs")
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    tables = {r.table for s in specs for r in s.info.relations}
    data = {t: pq.read_table(a.data / f"{t}.parquet") for t in tables}
    templates = {op.prompt for s in specs for op in s.info.operators if isinstance(op, (Join, Filter))}
    with tempfile.TemporaryDirectory() as tmp:
        root = local_labels(a.cache, Path(tmp), a.collection)
        truth = load_ground_truth(root, collection_id=a.collection, scale_factor=a.scale, templates=templates)
    margins = {}
    for path in a.hf_margins or ():
        saved = json.loads(path.read_text())
        if (saved["kind"] != "hf_margin" or any(
                saved[k] != report[k] for k in ("revision", "answer_ids", "positive_indices"))):
            raise ValueError("Mismatched HF model or answer tokens")
        for row in saved["cases"]:
            if row["input_sha256"] in margins:
                raise ValueError("Duplicate HF record")
            margins[row["input_sha256"]] = row["margins"]
    results = [score(c, data, truth, tok, report["suffix_budget"],
                     margins[c["input_sha256"]] if a.hf_margins else None) for c in report["cases"]]
    with a.out.open("x") as stream:
        json.dump(dict(collection=a.collection, scale=a.scale, revision=report["revision"],
                       cases=results), stream, indent=2, allow_nan=False)
        stream.write("\n")
    for case in results:
        print(case["query"], case["matched"], case["expected"], case["f1"])


if __name__ == "__main__":
    main()
