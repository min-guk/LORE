"""Build anonymized fixtures from the local QUAIL-B 0.7.0 SF0.1 snapshot.

The planning section contains no outcome of a pending predicate. Multiway
fixtures start after unary filtering and, in chains, one completed leaf.
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from quail_b import get_query, rendering
from quail_b.queries import FILTER_SELECTIVITY_ESTIMATES as FILTER
from quail_b.queries import IN_LIST_SELECTIVITY_ESTIMATES as IN_LIST
from quail_b.queries import JOIN_SELECTIVITY_ESTIMATES as JOIN
from quail_b.queries import SELECTIVITY_ESTIMATE_COLLECTION
from quail_b.substrait import Classify, ColumnTest, Filter, InList, Join
from tokenizers import Tokenizer

from benchmarks.conditional_joins.quail import (
    CATALOG,
    QUERIES,
    QWEN3_CLOSE,
    QWEN3_OPEN,
    documents,
    tables_for,
    truth_for,
)
from benchmarks.quailb_cache import DEFAULT_COLLECTION
from lore.integrations.quailb import join_edges

HERE = Path(__file__).resolve().parent


def archive_hash(frame):
    # Match benchmarks/run_quailb.py canonical() and digest().
    rows = json.loads(frame.to_json(orient="records", double_precision=15))
    rows.sort(key=lambda r: json.dumps(r, sort_keys=True))
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


def active_pairs(edges):
    """Exact support of every factor in a two-edge star or three-edge path."""
    a, b = edges[-2:]
    common = {i for i, _ in a} & {i for i, _ in b}
    if len(edges) == 2:
        return [{(i, j) for i, j in side if i in common} for side in (a, b)]
    leaf = edges[0]
    allowed = {j for _, j in leaf}
    a = {(i, j) for i, j in a if i in common and j in allowed}
    centers = {i for i, _ in a}
    keys = {j for _, j in a}
    return [{(i, j) for i, j in leaf if j in keys}, a, {(i, j) for i, j in b if i in centers}]


def extract(args):
    specs = [get_query(q) for q in QUERIES if get_query(q).info.joins]
    tables = tables_for(specs, args.tables)
    truth = truth_for(specs, args.cache)
    catalog = {q["id"]: q for q in CATALOG["queries"]}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    @lru_cache(None)
    def length(text):
        return len(tokenizer.encode(text or "", add_special_tokens=False).ids)

    def answer(op, *ids):
        return truth.predicates[truth.key_for_template(op.prompt)].answer(*ids)

    head = length(QWEN3_OPEN + rendering.SHARED_PRE)
    stages, stars = [], []
    for spec in specs:
        q, info = spec.id, spec.info
        docs = documents(spec, tables)
        fields = {
            r.alias: tables[r.table]
            .to_pandas()
            .assign(id=lambda df: df["id"].astype(str))
            .set_index("id")
            for r in info.relations
        }
        domains, gates, depth = {}, {}, {}
        for alias in fields:
            ids = list(docs[alias])
            checks = []
            for op in info.operators:
                if isinstance(op, Join) and alias in op.relations:
                    break
                if getattr(op, "relation", None) != alias:
                    continue
                if isinstance(op, ColumnTest):
                    assert op.comparison == "="
                    ids = [i for i in ids if fields[alias].at[i, op.column] == op.value]
                if isinstance(op, Filter):
                    raw = rendering.render_filter_prompt(op.prompt, "")
                    checks.append((op, raw, FILTER.get(op.prompt, 0.2), None))
                if isinstance(op, Classify):
                    (gate,) = (
                        k
                        for k in info.operators
                        if isinstance(k, InList) and k.relation == alias and k.output == op.output
                    )
                    accepted = frozenset(gate.accepted)
                    raw = rendering.render_classify_prompt(
                        op.prompt, "", op.labels, op.descriptions
                    )
                    checks.append((op, raw, IN_LIST.get((op.prompt, accepted), 0.2), accepted))
            domains[alias], gates[alias], depth[alias] = ids, [], dict.fromkeys(ids, 0)
            for k, (op, raw, p, accepted) in enumerate(checks):
                assert raw.startswith(rendering.SHARED_PRE)
                gates[alias].append([length(raw[len(rendering.SHARED_PRE) :] + QWEN3_CLOSE), p])
                keys = [i for i in ids if depth[alias][i] == k]
                assert len(keys) == catalog[q]["calls"][op.id]
                for i in keys:
                    value = answer(op, i)
                    if value in accepted if accepted is not None else value:
                        depth[alias][i] += 1

        def survivors(a, domains=domains, depth=depth, gates=gates):
            return [i for i in domains[a] if depth[a][i] == len(gates[a])]

        def prefix(a, i, docs=docs):
            return head + length(docs[a][i])

        def suffix(op, j, docs=docs):
            return (
                length(rendering.render_join_frame(op.prompt, 0))
                + length(rendering.join_label(1))
                + length(docs[op.relations[1]][j])
                + length(rendering.ANSWER_CUE + QWEN3_CLOSE)
            )

        for op in info.joins:
            a, b = op.relations
            partners = survivors(b)
            lengths = [suffix(op, j) for j in partners]
            rows = domains[a]
            groups = []
            if op.on:

                def key(alias, i, side, fields=fields, op=op):
                    return tuple(
                        i if cols[side] == "id" else fields[alias].at[i, cols[side]]
                        for cols in op.on
                    )

                lookup = {}
                for j, t in zip(partners, lengths):
                    lookup.setdefault(key(b, j, 1), []).append(t)
                # A right-side hash table is complete before the left-side scan.
                rows = [i for i in rows if key(a, i, 0) in lookup]
                groups = [lookup[key(a, i, 0)] for i in rows]
            else:
                groups = [lengths]
            obs = [depth[a][i] for i in rows]
            count = sum(
                len(groups[k if op.on else 0]) for k, x in enumerate(obs) if x == len(gates[a])
            )
            assert count == catalog[q]["calls"][op.id], (q, op.id, count)
            stages.append(
                {
                    "query": q,
                    "op": op.id,
                    "kind": "keyed" if op.on else "cross",
                    "inputs": {
                        "prefix": [prefix(a, i) for i in rows],
                        "gates": gates[a],
                        "partners": groups,
                    },
                    "outcomes": {"depth": obs, "pairs": count},
                }
            )

        if len(info.joins) > 1:
            # Keep ID tuple relations local. Export ranks of first hits, never the text.
            def predict(op, keys):
                pred = truth.predicates[truth.key_for_template(op.prompt)]
                return [pred.answer(*key) for key in keys]

            frames, calls = join_edges(spec, tables, predict)
            assert calls == catalog[q]["calls"]
            digests = [archive_hash(e) for e in frames]
            assert digests == catalog[q]["expected_edge_digests"], q
            edges = [set(f.itertuples(index=False, name=None)) for f in frames]
            assert all(len(e) == len(f) for e, f in zip(edges, frames))
            first, second = info.joins[-2:]
            c, b = first.relations
            assert second.relations[0] == c and second.relations[1] != b
            shared = set(survivors(b))
            extra = None
            if len(edges) == 3:
                leaf, rb = info.joins[0].relations
                assert rb == b and leaf != c
                shared.intersection_update(j for _, j in edges[0])
                extra = {
                    "prefix": [prefix(leaf, i) for i in survivors(leaf)],
                    "suffix": [suffix(info.joins[0], j) for j in survivors(b)],
                }
            centers = survivors(c)
            ls, hits, full = [], [], []
            retained = edges[:-2].copy()
            for pos, op in enumerate((first, second)):
                side = survivors(op.relations[1])
                full.append([suffix(op, j) for j in side])
                if pos == 0:
                    side = [j for j in side if j in shared]
                ls.append([suffix(op, j) for j in side])
                assert ls[-1]
                rank = {j: k for k, j in enumerate(side)}
                seen = {i: len(rank) for i in centers}
                keep = set()
                for i, j in edges[-2 + pos]:
                    if j in rank:
                        seen[i] = min(seen[i], rank[j])
                        keep.add((i, j))
                hits.append([seen[i] for i in centers])
                retained.append(keep)
            live = {i for i, x, y in zip(centers, *hits) if x < len(ls[0]) and y < len(ls[1])}
            reduced = retained[:-2] + [{(i, j) for i, j in e if i in live} for e in retained[-2:]]
            exact = active_pairs(edges)
            assert active_pairs(reduced) == exact
            # Count join tuples by multiplicity without expanding up to 128M rows.
            counts = Counter(j for _, j in edges[0]) if extra else None
            by_center = Counter(i for i, _ in exact[-1])
            nrows = sum(by_center[i] * (counts[j] if counts else 1) for i, j in exact[-2])
            assert nrows == catalog[q]["rows"]
            stars.append(
                {
                    "query": q,
                    "leaf": extra,
                    "inputs": {
                        "prefix": [prefix(c, i) for i in centers],
                        "sides": ls,
                        "full": full,
                        "prior": [JOIN[o.prompt] for o in (first, second)],
                    },
                    "outcomes": {
                        "hits": list(zip(*hits)),
                        "rows": nrows,
                        "live": len(live),
                        "supports": [len(e) for e in exact],
                        "digests": digests,
                    },
                }
            )
        print(q, sum(x["outcomes"]["pairs"] for x in stages if x["query"] == q), flush=True)

    profile = json.loads((HERE.parent / "data/workload_cuad.json").read_text())
    data = {
        "source": {
            "version": version("quail-b"),
            "label_set": DEFAULT_COLLECTION,
            "prior_set": SELECTIVITY_ESTIMATE_COLLECTION,
            "tokenizer": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
            "plans": {s.id: QUERIES[s.id] for s in specs},
        },
        "hardware": profile["hardware"],
        "bandwidth": profile["s3"]["beta_agg_Bps"],
        "stages": stages,
        "stars": stars,
    }
    assert len(stages) == 45 and len(stars) == 7
    args.output.write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tables", type=Path, default=Path("/tmp/quailb_sf01_cache/sf0.1"))
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/quail-b")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "sf01.json.gz")
    extract(p.parse_args())
