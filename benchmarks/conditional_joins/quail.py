"""QUAIL-B SF 0.1 for the standalone LORE SQL adapter and vLLM V1."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from quail_b import load_ground_truth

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
