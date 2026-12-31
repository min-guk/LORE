"""QUAIL-B SF 0.1 for the standalone LORE SQL adapter and vLLM V1."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from quail_b import load_ground_truth, rendering, scoring
from quail_b.substrait import Classify, Extract, Filter, Join, Score

from benchmarks.prepare_binary import QWEN3_CLOSE, QWEN3_OPEN
from benchmarks.quailb_cache import DEFAULT_COLLECTION, local_labels
from lore.integrations.quailb import edge_join_count, execute, join_edges

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/validation/quailb-oracle.json"
CATALOG = json.loads(ARCHIVE.read_text())
QUERIES = {q["id"]: q["plan_sha256"] for q in CATALOG["queries"]}


def tables_for(specs, data):
    tables = {}
    for spec in specs:
        if hashlib.sha256(spec.plan_bytes).hexdigest() != QUERIES[spec.id]:
            raise ValueError(f"Unexpected query plan: {spec.id}")
        for r in spec.info.relations:
            if r.table not in tables:
                path = data / (r.table + ".parquet")
                if (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    != CATALOG["table_hashes"][r.table]
                ):
                    raise ValueError(f"Unexpected SF 0.1 table: {path}")
                tables[r.table] = pq.read_table(path)
    return tables


def truth_for(specs, cache):
    prompts = {op.prompt for spec in specs for op in spec.info.operators if hasattr(op, "prompt")}
    with tempfile.TemporaryDirectory() as tmp:
        labels = local_labels(cache, Path(tmp))
        return load_ground_truth(
            labels, collection_id=DEFAULT_COLLECTION, scale_factor=0.1, templates=prompts
        )


def aliases(op):
    return op.relations if isinstance(op, (Join, Classify)) else (op.relation,)


def documents(spec, tables):
    return {
        r.alias: dict(
            zip(
                map(str, tables[r.table]["id"].to_pylist()),
                tables[r.table][r.text_column].to_pylist(),
                strict=True,
            )
        )
        for r in spec.info.relations
    }


def anchors(specs, tables):
    """Include only input documents that can lead an inference prompt."""
    for spec in specs:
        docs = documents(spec, tables)
        for alias in sorted(
            {aliases(op)[0] for op in spec.info.operators if hasattr(op, "prompt")}
        ):
            yield from docs[alias].values()


def copied_span(text, doc):
    phrase = text.strip().strip('"')
    for match in reversed(list(re.finditer(r"\w+|[^\w\s]", phrase))):
        part = phrase[: match.end()]
        pattern = (
            (r"(?<!\w)" if part[0].isalnum() else "")
            + r"\s+".join(map(re.escape, part.split()))
            + (r"(?!\w)" if part[-1].isalnum() else "")
        )
        found = re.search(pattern, doc) or re.search(pattern, doc, re.IGNORECASE)
        if found:
            return found.group()
    return None


class Prompts:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.encode = lru_cache(maxsize=32768)(
            lambda text: tokenizer.encode(text, add_special_tokens=False)
        )
        self.head = self.encode(QWEN3_OPEN + rendering.SHARED_PRE)
        self.true, self.false = rendering.true_false_ids(tokenizer)
        if not self.true or not self.false or self.true & self.false:
            raise ValueError("Ambiguous TRUE/FALSE tokens")
        self.choices = sorted(self.true | self.false)

    def prefix(self, doc):
        return self.head + self.encode(doc or "")

    def request(self, op, doc, partner=None):
        encode = self.encode
        if isinstance(op, Join):
            tail = (
                encode(rendering.render_join_frame(op.prompt, 0))
                + encode(rendering.join_label(1))
                + encode(partner)
                + encode(rendering.ANSWER_CUE + QWEN3_CLOSE)
            )
        elif isinstance(op, Extract):
            tail = encode(
                rendering.EXTRACT_QUESTION_LABEL
                + op.prompt
                + "\n\n"
                + rendering.EXTRACT_INSTRUCTION
                + "\n"
                + rendering.EXTRACT_FORMAT
                + "\nPhrase: <copied words>"
                + QWEN3_CLOSE
                + "Phrase:"
            )
        else:
            if isinstance(op, Classify):
                raw = rendering.render_classify_prompt(
                    op.prompt, "", op.labels, op.descriptions, partner=partner
                )
            elif isinstance(op, (Filter, Score)):
                raw = rendering.render_filter_prompt(op.prompt, "")
            else:
                raise TypeError(op)
            if not raw.startswith(rendering.SHARED_PRE):
                raise ValueError("Expected document-first prompts")
            tail = encode(raw[len(rendering.SHARED_PRE) :] + QWEN3_CLOSE)
        return {"prompt_token_ids": self.prefix(doc) + tail}

    def params(self, op):
        from vllm import SamplingParams

        if isinstance(op, (Join, Filter)):
            return SamplingParams(
                temperature=0, max_tokens=1, allowed_token_ids=self.choices, detokenize=False
            )
        if isinstance(op, Score):
            return SamplingParams(
                temperature=0, max_tokens=1, logprob_token_ids=self.choices, detokenize=False
            )
        limit = (
            1 + max(len(self.encode(" " + x)) for x in op.labels)
            if isinstance(op, Classify)
            else 64
        )
        return SamplingParams(temperature=0, max_tokens=limit)

    def decode(self, op, out, doc):
        if isinstance(op, (Join, Filter)):
            [token] = out.token_ids
            if token not in self.choices:
                raise ValueError("Invalid binary token")
            return token in self.true
        if isinstance(op, Score):
            scores = out.logprobs[0]
            yes, no = [max(scores[i].logprob for i in group) for group in (self.true, self.false)]
            if not math.isfinite(yes - no):
                raise ValueError("Invalid candidate logprobs")
            return 1 / (1 + math.exp(min(700, no - yes)))
        if isinstance(op, Classify):
            text = re.sub(r"^(?:thought\s+)?(?:answer:\s*)?", "", out.text.strip().casefold())
            return max(
                (x for x in op.labels if text.startswith(x.casefold())), key=len, default=None
            )
        return copied_span(out.text, doc)

    def generate(self, llm, docs, op, keys, batch_size):
        params = self.params(op)
        results = []
        for i in range(0, len(keys), batch_size):
            items = [
                tuple(docs[a][str(k)] or "" for a, k in zip(aliases(op), key, strict=True))
                for key in keys[i : i + batch_size]
            ]
            prompts = [self.request(op, *item) for item in items]
            outputs = llm.generate(prompts, params, use_tqdm=False)
            results.extend(
                self.decode(op, output.outputs[0], item[0])
                for output, item in zip(outputs, items, strict=True)
            )
        return results


def row_hash(table):
    raw = json.loads(table.to_json(orient="records", double_precision=15))
    rows = [hashlib.sha256(json.dumps(r, sort_keys=True).encode()).digest() for r in raw]
    return hashlib.sha256(b"".join(sorted(rows))).hexdigest(), hashlib.sha256(
        b"".join(rows)
    ).hexdigest()


def run_query(spec, tables, truth, predict):
    """Run inference first. Score only after all operators have completed."""
    by_id = defaultdict(list)
    elapsed = 0.0

    def tracked(op, keys):
        nonlocal elapsed
        start = time.perf_counter()
        values = predict(op, keys)
        elapsed += time.perf_counter() - start
        if len(keys) != len(values):
            raise RuntimeError("Incomplete answer batch")
        by_id[op.id].append((keys, values))
        return values

    start = time.perf_counter()
    factorized = len(spec.info.joins) > 1
    if factorized:
        edges, calls = join_edges(spec, tables, tracked)
        count = edge_join_count(edges)
        rows = None
    else:
        rows, calls = execute(spec, tables, tracked)
        count = len(rows)
    query_s = time.perf_counter() - start
    if factorized:
        # Equal edge sets imply equal results. A differing edge may be filtered out.
        multiset = hashlib.sha256(json.dumps([row_hash(e)[0] for e in edges]).encode()).hexdigest()
        ordered = None
    else:
        multiset, ordered = row_hash(rows)
    answers = {}
    inputs_digest, answers_digest = hashlib.sha256(), hashlib.sha256()
    for op in spec.info.operators:
        if not hasattr(op, "prompt"):
            continue
        group = type(op).__name__.lower() + "_answers"
        field = (
            "label" if isinstance(op, Classify) else "score" if isinstance(op, Score) else "answer"
        )
        dtype = (
            pa.bool_()
            if isinstance(op, (Filter, Join))
            else pa.float64()
            if isinstance(op, Score)
            else pa.string()
        )
        cols = {
            a: pa.array([str(key[i]) for keys, _ in by_id[op.id] for key in keys], pa.string())
            for i, a in enumerate(aliases(op))
        }
        # IDs plus the archived plan/table hashes identify the ordered input rows.
        inputs_digest.update(str(op.id).encode())
        answers_digest.update(str(op.id).encode())
        for col in cols.values():
            inputs_digest.update(json.dumps(col.to_pylist()).encode())
        cols[field] = pa.array([v for _, vs in by_id[op.id] for v in vs], dtype)
        answers_digest.update(json.dumps(cols[field].to_pylist()).encode())
        answers.setdefault(group, {})[op.id] = pa.table(cols)
    output = scoring.RunOutput(
        rows=None if rows is None else pa.Table.from_pandas(rows, preserve_index=False),
        **{"filter_answers": {}, "join_answers": {}, **answers},
    )
    result = scoring.evaluate(spec, output, truth, tables) if truth is not None else {}
    if truth is not None and result["output_accuracy"] is None:
        raise ValueError(f"No result labels for {spec.id}")
    return {
        "query_s": query_s,
        "operator_s": elapsed,
        "calls": sum(calls.values()),
        "rows": count,
        "multiset_sha256": multiset,
        "inputs_sha256": inputs_digest.hexdigest(),
        "answers_sha256": answers_digest.hexdigest(),
        "ordered_sha256": ordered,
        "comparison": "edges" if factorized else "rows",
        "quality": {
            k: result[k]
            for k in ("output_accuracy", "answer_accuracy", "span_accuracy", "label_accuracy")
            if k in result
        },
    }
