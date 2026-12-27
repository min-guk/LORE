"""Expose already downloaded QUAIL-B objects to the benchmark's local reader.

No network access is needed. Only temporary symbolic links are created.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from quail_b._files import GROUND_TRUTH_ROOT

DEFAULT_COLLECTION = "gt_349c059f13738eaeb76d230361f3c219"


def local_labels(cache: Path, dst: Path, collection: str = DEFAULT_COLLECTION) -> Path:
    root = dst / GROUND_TRUTH_ROOT
    objects = {}
    for file in cache.iterdir():
        if not re.fullmatch("[0-9a-f]{64}", file.name) or file.stat().st_size > 8 << 20:
            continue
        with file.open("rb") as f:
            if f.read(1) != b"{":
                continue
            f.seek(0)
            obj = json.load(f)
        for key, family in (("collection_id", "collections"), ("label_set_id", "label_sets"),
                            ("corpus_id", "corpora")):
            if key in obj:
                name = obj[key]
                if not re.fullmatch("(gt|ls|c)_[0-9a-f]+", name):
                    raise ValueError(f"Invalid manifest ID {name!r}")
                objects[name] = obj
                target = root / family / name
                target.mkdir(parents=True, exist_ok=True)
                (target / "manifest.json").symlink_to(file.resolve())
                break
    if collection not in objects:
        raise FileNotFoundError(f"Missing QUAIL-B collection {collection}")
    wanted = set(objects[collection]["label_sets"].values())
    for file in cache.glob("*.parquet"):
        pf = pq.ParquetFile(file)
        if "label_set_id" not in pf.schema_arrow.names or not pf.metadata.num_rows:
            continue
        batch = next(pf.iter_batches(batch_size=1, columns=["label_set_id"]))
        name = batch.column(0)[0].as_py()
        if name in wanted and name in objects and objects[name]["rows"] == pf.metadata.num_rows:
            target = root / "label_sets" / name / "labels.parquet"
            target.symlink_to(file.resolve())
            wanted.remove(name)
    return dst
