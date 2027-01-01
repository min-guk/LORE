"""QUAIL-B plan execution driven by batched predictions indexed by document IDs.

The optional quail_b benchmark package is independent of Quail's engine.
"""
from __future__ import annotations

import operator
from collections import Counter

import duckdb
import pandas as pd
from quail_b import relational
from quail_b.substrait import Classify, ColumnTest, Extract, Filter, InList, Join, Score, output_name


def join_edges(spec, tables, predict, batch_size=8192):
    """Produce one edge relation per predicate for all-ID multiway joins."""
    from itertools import islice, product

    info = spec.info
    aliases = {r.alias for r in info.relations}
    if (info.tail or set(info.select) != {f"{a}.id" for a in aliases}
            or any(j.on for j in info.joins)
            or any(not isinstance(op, (Filter, Join)) for op in info.operators)):
        raise ValueError("Expected a graph of unary filters and cross-pair predicates")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    domains = {r.alias: list(map(str, tables[r.table]["id"].to_pylist())) for r in info.relations}
    calls = {}
    for f in info.filters:
        keys = [(item,) for item in domains[f.relation]]
        mask = predict(f, keys)
        calls[f.id] = len(keys)
        domains[f.relation] = [key[0] for key, keep in zip(keys, mask, strict=True) if keep]
    edges = []
    for j in info.joins:
        a, b = j.relations
        candidates = product(domains[a], domains[b])
        calls[j.id] = len(domains[a]) * len(domains[b])
        kept = []
        while batch := list(islice(candidates, batch_size)):
            mask = predict(j, batch)
            kept.extend(key for key, keep in zip(batch, mask, strict=True) if keep)
        edges.append(pd.DataFrame(kept, columns=[a, b], dtype="string"))
    return edges, calls


def edge_join_count(edges):
    """Count every resulting ID tuple without materializing the final product."""
    with duckdb.connect(config={"threads": 2}) as con:
        names = []
        for i, edge in enumerate(edges):
            name = f"edge{i}"
            con.register(name, edge)
            names.append(name)
        return con.execute("SELECT count(*) FROM " + " NATURAL JOIN ".join(names)).fetchone()[0]


def execute(spec, tables, predict):
    """Return all SQL rows. Supported ID joins use the same causal executor as vLLM.

    Plain two-argument predicates expose no measured token costs. Minimize
    predicate work, preserving the complete-edge API for reference scorers.
    """
    from lore.integrations.conditional_joins import Executor, Query, supports

    if supports(spec):
        query = Query(spec, tables)
        executor = Executor(query, None, lambda op, keys, hints, phase: predict(op, keys))
        executor.evaluate()
        factors = executor.support()
        rows = None
        for op in spec.info.joins:
            columns = [f"{alias}.id" for alias in op.relations]
            frame = pd.DataFrame(sorted(factors[op.id]), columns=columns, dtype="string")
            rows = frame if rows is None else rows.merge(frame, how="inner")
        return _project(rows, spec), dict(executor.calls)

    return _execute_relational(spec, tables, predict)


def _execute_relational(spec, tables, predict):
    """General relational plans, including keyed joins, scores and non-ID projections."""
    info = spec.info
    groups = {}
    for rel in info.relations:
        frame = tables[rel.table].to_pandas()
        frame["id"] = frame["id"].map(str)
        if frame["id"].duplicated().any():
            raise ValueError(f"{rel.table}: duplicate document ID")
        groups[rel.alias] = frame.add_prefix(f"{rel.alias}.")
    calls = Counter()
    for op in info.operators:
        if isinstance(op, Join):
            a, b = op.relations
            left, right = groups[a], groups[b]
            if left is right:
                merged = left
                for x, y in op.on:
                    merged = merged[merged[f"{a}.{x}"] == merged[f"{b}.{y}"]]
            else:
                if op.on:
                    lk = [f"{a}.{x}" for x, _ in op.on]
                    rk = [f"{b}.{y}" for _, y in op.on]
                    keys = left[[f"{a}.id", *[k for k in lk if k != f"{a}.id"]]].drop_duplicates()
                    rhs = right[[f"{b}.id", *[k for k in rk if k != f"{b}.id"]]].drop_duplicates()
                    pairs = keys.dropna(subset=lk).merge(rhs.dropna(subset=rk), left_on=lk, right_on=rk)
                else:
                    pairs = left[[f"{a}.id"]].drop_duplicates().merge(
                        right[[f"{b}.id"]].drop_duplicates(), how="cross")
                merged = pairs[[f"{a}.id", f"{b}.id"]]
            ids = list(merged[[f"{a}.id", f"{b}.id"]].itertuples(index=False, name=None))
            mask = predict(op, ids)
            calls[op.id] += len(ids)
            keep = merged.loc[mask]
            if left is not right:
                keep = left.merge(keep, on=f"{a}.id").merge(right, on=f"{b}.id")
            for name, group in groups.items():
                if group is left or group is right:
                    groups[name] = keep
            continue
        alias = op.relation
        current = groups[alias]
        if isinstance(op, ColumnTest):
            compare = {"=": operator.eq, ">=": operator.ge, "<=": operator.le}[op.comparison]
            new = current[compare(current[f"{alias}.{op.column}"], op.value).fillna(False)]
        elif isinstance(op, InList):
            new = current[current[f"{alias}.{op.output}"].isin(op.accepted)]
        else:
            inputs = op.relations if isinstance(op, Classify) else (alias,)
            ids = list(current[[f"{r}.id" for r in inputs]].itertuples(index=False, name=None))
            values = predict(op, ids)
            calls[op.id] += len(ids)
            if isinstance(op, Filter):
                new = current.loc[values]
            elif isinstance(op, (Score, Extract, Classify)):
                new = current.copy()
                if isinstance(op, Score):
                    values = list(map(float, values))
                new[f"{alias}.{op.output}"] = values
            else:
                raise NotImplementedError(op.id)
        for name, group in groups.items():
            if group is current:
                groups[name] = new

    if len({id(group) for group in groups.values()}) != 1:
        raise ValueError(f"{spec.id}: disconnected relations")
    return _project(next(iter(groups.values())), spec), dict(calls)


def _project(frame, spec):
    result = relational.apply_tail(frame, spec)
    fields = relational.scored_fields(spec)
    result = result[fields].rename(columns={field: output_name(field) for field in fields})
    if not spec.info.relational:
        result = result.drop_duplicates()
    return result
