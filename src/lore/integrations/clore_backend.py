"""`lore.integrations.clore_backend`: Connects `LORESemanticRuntime` & DuckDB SQL directly to `CLOREEngine`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from lore.clore.engine import CLOREEngine
from lore.format.stores import QCOL2Dataset
from lore.runtime.multimodal import MultimodalBackendBase, MultimodalDocument


class CLORESemanticBackend(MultimodalBackendBase):
    """Runs DuckDB SQL & 5-Operator Multimodal Semantic Queries directly on `CLOREEngine`
    over a `QCOL2Dataset` (0 vLLM EngineCore process, 0 Quail, O(1) 2-layer KV footprint).
    """

    def __init__(
        self,
        engine: CLOREEngine,
        *,
        encode_tokens: Callable[[str], list[int]],
        decode_token: Callable[[int], str] | None = None,
        choice_token_map: dict[str, int] | None = None,
    ) -> None:
        self.engine = engine
        self._encode = encode_tokens
        self._decode_tok = decode_token or (lambda tid: str(tid))
        self._choice_map = dict(choice_token_map or {})
        self.patch_factor = 28
        self._last_stats: dict[str, Any] = {}

    def count_text_tokens(self, text: str) -> int:
        return max(1, len(self._encode(text)))

    def doc_prefix_tokens(self, doc: MultimodalDocument) -> list[int]:
        body = "\n".join(it.text or f"<{it.modality}:{it.content_hash()[:12]}>" for it in doc.items)
        toks = self._encode(body)
        return toks if toks else [1]

    def materialize_qcol2(
        self,
        docs: Sequence[MultimodalDocument],
        dst_dir: str | Path,
        *,
        codec: str = "bf16zc",
        row_group_tokens: int = 16384,
    ) -> QCOL2Dataset:
        prefixes = [self.doc_prefix_tokens(d) for d in docs]
        return self.engine.materialize(
            prefixes,
            dst_dir,
            codec=codec,
            row_group_tokens=row_group_tokens,
        )

    def reset_query_state(self) -> dict[str, Any]:
        snap = dict(self._last_stats)
        self._last_stats = {}
        return snap

    def generate_batch(
        self,
        docs: Sequence[MultimodalDocument],
        suffixes: Sequence[str],
        partner_docs: Sequence[MultimodalDocument | None] | None = None,
        max_tokens: int = 16,
        choices: Sequence[str] | None = None,
    ) -> list[str]:
        del max_tokens
        if not docs:
            return []
        partners = partner_docs or [None] * len(docs)

        # Group consecutive requests sharing the same anchor document into a single
        # CacheLine multi-partner entry so `CLOREEngine` reads each anchor's KV ONCE!
        grouped_anchors: list[list[int]] = []
        grouped_suffixes: list[list[list[int]]] = []
        prev_doc_id: str | None = None

        for d, sfx, ptr in zip(docs, suffixes, partners):
            full_sfx = sfx
            if ptr is not None:
                ptr_txt = "\n".join(it.text or f"<{it.modality}>" for it in ptr.items)
                full_sfx = f"{sfx}\nPARTNER:\n{ptr_txt}"
            sfx_ids = self._encode(full_sfx) or [2]
            if prev_doc_id == d.doc_id and grouped_suffixes:
                grouped_suffixes[-1].append(sfx_ids)
            else:
                grouped_anchors.append(self.doc_prefix_tokens(d))
                grouped_suffixes.append([sfx_ids])
                prev_doc_id = d.doc_id

        cand_ids: list[int] | None = None
        choice_labels: list[str] | None = None
        if choices:
            choice_labels = list(choices)
            cand_ids = []
            for ch in choice_labels:
                if ch in self._choice_map:
                    cand_ids.append(int(self._choice_map[ch]))
                else:
                    enc = self._encode(ch)
                    cand_ids.append(int(enc[0]) if enc else 0)

        res = self.engine.execute(
            grouped_anchors,
            grouped_suffixes,
            candidate_token_ids=cand_ids,
        )
        self._last_stats = {
            "engine": "clore_2layer",
            "wall_s": res.wall_s,
            "loaded_anchors": res.loaded_anchors,
            "recomputed_anchors": res.recomputed_anchors,
            "columnar_stats": res.stats.to_dict() if hasattr(res.stats, "to_dict") else {},
        }

        if choice_labels is not None:
            return [choice_labels[idx] for idx in res.predictions]
        return [self._decode_tok(idx) for idx in res.predictions]
