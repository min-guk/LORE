"""QUAIL-B SF 0.1 for the standalone LORE SQL adapter and vLLM V1."""

from __future__ import annotations

import hashlib
import json
import tempfile
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq
from quail_b import load_ground_truth, rendering
from quail_b.substrait import Classify, Filter, Join

from benchmarks.prepare_binary import QWEN3_CLOSE, QWEN3_OPEN
from benchmarks.quailb_cache import DEFAULT_COLLECTION, local_labels

ARCHIVE = Path(__file__).resolve().parents[2] / "docs/validation/quailb-oracle.json"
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
        elif isinstance(op, Filter):
            raw = rendering.render_filter_prompt(op.prompt, "")
            if not raw.startswith(rendering.SHARED_PRE):
                raise ValueError("Expected document-first prompts")
            tail = encode(raw[len(rendering.SHARED_PRE) :] + QWEN3_CLOSE)
        else:
            raise TypeError(op)
        return {"prompt_token_ids": self.prefix(doc) + tail}

    def params(self, op):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=0, max_tokens=1, allowed_token_ids=self.choices, detokenize=False
        )

    def decode(self, op, out, doc):
        [token] = out.token_ids
        if token not in self.choices:
            raise ValueError("Invalid binary token")
        return token in self.true
