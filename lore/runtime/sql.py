"""`lore.runtime.sql`: Vectorized PyArrow DuckDB SQL frontend & lightweight Python backends for LORE.

Registers the 5 declarative semantic operators (`sem_filter`, `sem_classify`, `sem_map`,
`sem_score`, `sem_join_pred`) as **PyArrow-vectorized DuckDB UDFs** (`type="arrow"`), so
DuckDB relational pushdowns and column scans dispatch whole Arrow chunks as a single batched
`LORESemanticRuntime` wave rather than row-at-a-time loops.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import duckdb
import pyarrow as pa

from lore.runtime.multimodal import (
    LORESemanticRuntime,
    MediaItem,
    MultimodalBackendBase,
    MultimodalDocument,
)

BatchGeneratorFn = Callable[
    [
        Sequence[MultimodalDocument],
        Sequence[str],
        Sequence[MultimodalDocument | None] | None,
        int,
        Sequence[str] | None,
    ],
    list[str],
]


class CallableMultimodalBackend(MultimodalBackendBase):
    """Lightweight in-process backend wrapping any Python / PyTorch / `CLORELayerRunner` callable."""

    def __init__(
        self,
        generator_fn: BatchGeneratorFn,
        *,
        token_counter: Callable[[str], int] | None = None,
        patch_factor: int = 28,
    ) -> None:
        self.generator_fn = generator_fn
        self._token_counter = token_counter or (lambda s: max(1, len(s.split())))
        self.patch_factor = int(patch_factor)
        self.calls: int = 0

    def count_text_tokens(self, text: str) -> int:
        return int(self._token_counter(text))

    def reset_query_state(self) -> dict[str, Any]:
        calls = self.calls
        self.calls = 0
        return {"backend": "callable", "requests": calls}

    def generate_batch(
        self,
        docs: Sequence[MultimodalDocument],
        suffixes: Sequence[str],
        partner_docs: Sequence[MultimodalDocument | None] | None = None,
        max_tokens: int = 16,
        choices: Sequence[str] | None = None,
    ) -> list[str]:
        self.calls += len(docs)
        return self.generator_fn(docs, suffixes, partner_docs, max_tokens, choices)


def _arrow_col_to_str_list(arr: Any) -> list[str]:
    if isinstance(arr, pa.ChunkedArray):
        vals = arr.to_pylist()
    elif isinstance(arr, pa.Array):
        vals = arr.to_pylist()
    else:
        vals = list(arr)
    return ["" if v is None else str(v) for v in vals]


def _texts_to_docs(texts: Sequence[str], prefix: str = "sql") -> list[MultimodalDocument]:
    return [
        MultimodalDocument(
            doc_id=f"{prefix}_{idx}",
            items=(MediaItem(modality="text", text=txt),),
        )
        for idx, txt in enumerate(texts)
    ]


class LORESQLSession:
    """Engine-decoupled DuckDB SQL + 5-Operator Semantic Analytics Session."""

    def __init__(
        self,
        backend: MultimodalBackendBase,
        con: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        self.runtime = LORESemanticRuntime(backend)
        self.con = con if con is not None else self.runtime.con
        self.register_udfs()

    def register_udfs(self) -> None:
        """Register PyArrow-vectorized `sem_filter`, `sem_classify`, `sem_map`, `sem_score`, `sem_join_pred`."""
        rt = self.runtime

        def _udf_sem_filter(doc_col: Any, question_col: Any) -> pa.Array:
            texts = _arrow_col_to_str_list(doc_col)
            questions = _arrow_col_to_str_list(question_col)
            if not texts:
                return pa.array([], type=pa.bool_())
            docs = _texts_to_docs(texts, "flt")
            q_arg: str | list[str] = (
                questions[0] if len(set(questions)) == 1 else questions
            )
            res = rt.sem_filter(docs, q_arg)
            return pa.array(res, type=pa.bool_())

        def _udf_sem_classify(doc_col: Any, inst_col: Any, cats_col: Any) -> pa.Array:
            texts = _arrow_col_to_str_list(doc_col)
            insts = _arrow_col_to_str_list(inst_col)
            cats_raw = _arrow_col_to_str_list(cats_col)
            if not texts:
                return pa.array([], type=pa.string())
            docs = _texts_to_docs(texts, "cls")
            categories = [c.strip() for c in cats_raw[0].split(",") if c.strip()]
            res = rt.sem_classify(docs, insts[0], categories)
            return pa.array(res, type=pa.string())

        def _udf_sem_map(doc_col: Any, inst_col: Any) -> pa.Array:
            texts = _arrow_col_to_str_list(doc_col)
            insts = _arrow_col_to_str_list(inst_col)
            if not texts:
                return pa.array([], type=pa.string())
            docs = _texts_to_docs(texts, "map")
            i_arg: str | list[str] = insts[0] if len(set(insts)) == 1 else insts
            res = rt.sem_map(docs, i_arg)
            return pa.array(res, type=pa.string())

        def _udf_sem_score(doc_col: Any, rubric_col: Any) -> pa.Array:
            texts = _arrow_col_to_str_list(doc_col)
            rubrics = _arrow_col_to_str_list(rubric_col)
            if not texts:
                return pa.array([], type=pa.float64())
            docs = _texts_to_docs(texts, "scr")
            r_arg: str | list[str] = rubrics[0] if len(set(rubrics)) == 1 else rubrics
            res = rt.sem_score(docs, r_arg)
            return pa.array(res, type=pa.float64())

        def _udf_sem_join_pred(left_col: Any, right_col: Any, pred_col: Any) -> pa.Array:
            lefts = _arrow_col_to_str_list(left_col)
            rights = _arrow_col_to_str_list(right_col)
            preds = _arrow_col_to_str_list(pred_col)
            if not lefts:
                return pa.array([], type=pa.bool_())
            # Deduplicate unique left and right documents so LORE reuses anchors across pairs!
            u_left_map: dict[str, int] = {}
            u_left_texts: list[str] = []
            u_right_map: dict[str, int] = {}
            u_right_texts: list[str] = []
            cand_pairs: list[tuple[int, int]] = []
            for l_txt, r_txt in zip(lefts, rights):
                li = u_left_map.get(l_txt)
                if li is None:
                    li = len(u_left_texts)
                    u_left_map[l_txt] = li
                    u_left_texts.append(l_txt)
                ri = u_right_map.get(r_txt)
                if ri is None:
                    ri = len(u_right_texts)
                    u_right_map[r_txt] = ri
                    u_right_texts.append(r_txt)
                cand_pairs.append((li, ri))
            matched, _ = rt.sem_join(
                _texts_to_docs(u_left_texts, "jl"),
                _texts_to_docs(u_right_texts, "jr"),
                preds[0],
                candidate_pairs=cand_pairs,
            )
            matched_set = set(matched)
            return pa.array([ij in matched_set for ij in cand_pairs], type=pa.bool_())

        for fn_name, fn, in_types, ret_type in [
            ("sem_filter", _udf_sem_filter, ["VARCHAR", "VARCHAR"], "BOOLEAN"),
            ("sem_classify", _udf_sem_classify, ["VARCHAR", "VARCHAR", "VARCHAR"], "VARCHAR"),
            ("sem_map", _udf_sem_map, ["VARCHAR", "VARCHAR"], "VARCHAR"),
            ("sem_score", _udf_sem_score, ["VARCHAR", "VARCHAR"], "DOUBLE"),
            ("sem_join_pred", _udf_sem_join_pred, ["VARCHAR", "VARCHAR", "VARCHAR"], "BOOLEAN"),
        ]:
            try:
                self.con.remove_function(fn_name)
            except Exception:
                pass
            self.con.create_function(
                fn_name,
                fn,
                in_types,
                ret_type,
                type="arrow",
            )

    def register_table(self, name: str, table: Any) -> None:
        """Register a PyArrow Table, Pandas DataFrame, or list-of-dicts as a DuckDB view."""
        if isinstance(table, list):
            table = pa.Table.from_pylist(table)
        self.con.register(name, table)

    def sql(self, query: str) -> tuple[pa.Table, dict[str, Any]]:
        """Execute a DuckDB SQL query with semantic operators and return `(arrow_table, metrics)`."""
        self.runtime.begin_query()
        arrow_res = self.con.execute(query).to_arrow_table()
        metrics = self.runtime.end_query()
        return arrow_res, metrics
