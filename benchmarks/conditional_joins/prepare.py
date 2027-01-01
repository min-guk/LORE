"""Stage original SF 0.1 Parquet bytes. Network access requires --download."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

from quail_b import get_query, load_benchmark
from quail_b._files import GROUND_TRUTH_ROOT, PUBLIC_BUCKET, _cached_file, download_cache
from quail_b.data import PUBLISHED_CORPORA

from benchmarks.conditional_joins.quail import CATALOG, tables_for, truth_for
from benchmarks.quailb_cache import DEFAULT_COLLECTION
from lore.integrations.conditional_joins import SINGLES, STARS


def stage(tables, cache, download=False, *, with_labels=False):
    specs = [get_query(q) for q in SINGLES + STARS]
    if download and with_labels:
        with download_cache(cache):
            load_benchmark(
                [s.id for s in specs], scale_factor=0.1, collection_id=DEFAULT_COLLECTION
            )
    tables.mkdir(parents=True, exist_ok=True)
    for name in sorted({r.table for s in specs for r in s.info.relations}):
        file = tables / (name + ".parquet")
        if file.exists():
            continue
        path = f"{GROUND_TRUTH_ROOT}/corpora/{PUBLISHED_CORPORA[0.1]}/{file.name}"
        src = cache / hashlib.sha256(f"{PUBLIC_BUCKET}/{path}".encode()).hexdigest()
        if download and not src.exists():
            with download_cache(cache):
                src = _cached_file(None, path)
        if not src.exists():
            raise FileNotFoundError(
                f"Missing {file.name} in {cache}. Stage the published cache or use --download"
            )
        if hashlib.sha256(src.read_bytes()).hexdigest() != CATALOG["table_hashes"][name]:
            raise ValueError(f"Unexpected {file.name} in the download cache")
        with src.open("rb") as a, file.open("xb") as b:
            shutil.copyfileobj(a, b)
    tables_for(specs, tables)
    if not with_labels:
        print("Checked tables for", len(specs), "queries")
        return
    truth = truth_for(specs, cache)
    for s in specs:
        for op in s.info.operators:
            truth.key_for_template(op.prompt)
    print("Checked tables and labels for", len(specs), "queries", DEFAULT_COLLECTION)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tables",
        type=Path,
        default=Path(os.getenv("JOIN_TABLES", "/tmp/quailb_sf01_cache/sf0.1")),
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=Path(os.getenv("JOIN_LABELS", str(Path.home() / ".cache/quail-b"))),
    )
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--with-labels", action="store_true", help="Also stage replay and controlled labels"
    )
    args = p.parse_args()
    stage(args.tables, args.cache, args.download, with_labels=args.with_labels)


if __name__ == "__main__":
    main()
