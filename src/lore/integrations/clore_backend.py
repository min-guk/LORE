"""`lore.integrations.clore_backend`: Connects `LORESemanticRuntime` & DuckDB SQL directly to `CLOREEngine`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from lore.clore.engine import CLOREEngine
from lore.core.early_exit import TrieUniqueBranchStopper
from lore.format.stores import QCOL2Dataset
from lore.runtime.multimodal import MultimodalBackendBase, MultimodalDocument


class CLORESemanticBackend(MultimodalBackendBase):
    """Text SQL backend. Media inputs require a backend with the model's media encoders."""

    def __init__(
        self,
        engine: CLOREEngine,
        *,
        encode_tokens: Callable[[str], list[int]],
        decode_token: Callable[[int], str] | None = None,
        choice_token_map: dict[str, int] | None = None,
        decode_tokens: Callable[[list[int]], str] | None = None,
        stop_ids: Sequence[int] = (),
    ) -> None:
        self.engine = engine
        self._encode = encode_tokens
        decode_one = decode_token or str
        self._decode_tokens = decode_tokens or (lambda ids: "".join(map(decode_one, ids)))
        self._stop_ids = tuple(stop_ids)
        self.model_name = engine.pipeline.model_name or "clore-text"
        self._choice_map = dict(choice_token_map or {})
        self.patch_factor = 28
        self._last_stats: dict[str, Any] = {}

    def count_text_tokens(self, text: str) -> int:
        return max(1, len(self._encode(text)))

    @staticmethod
    def _text(doc: MultimodalDocument) -> str:
        if any(it.modality != "text" for it in doc.items):
            raise ValueError("CLORE text backend cannot encode media. Use VLLMMultimodalBackend.")
        return "\n".join(it.text or "" for it in doc.items)

    def doc_prefix_tokens(self, doc: MultimodalDocument) -> list[int]:
        toks = self._encode(self._text(doc))
        if not toks:
            raise ValueError("Document tokenization produced an empty prefix")
        return toks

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
        if len(docs) != len(suffixes) or (partner_docs is not None and len(partner_docs) != len(docs)):
            raise ValueError("Expected one suffix and optional partner per document")
        if not docs:
            return []
        partners = partner_docs if partner_docs is not None else [None] * len(docs)
        prompts = [
            self._encode(s if partner is None else f"{s}\nPARTNER:\n{self._text(partner)}")
            for s, partner in zip(suffixes, partners)
        ]
        prefixes = [self.doc_prefix_tokens(doc) for doc in docs]
        labels = list(choices or ())
        sequences = [[self._choice_map[c]] if c in self._choice_map else self._encode(c) for c in labels]
        if any(not seq for seq in sequences) or len(set(map(tuple, sequences))) != len(sequences):
            raise ValueError("Each choice must have a distinct nonempty token sequence")

        if not labels or any(len(seq) > 1 for seq in sequences):
            trie = None
            if labels:
                if max(map(len, sequences)) > max_tokens:
                    raise ValueError("max_tokens cannot truncate a choice")
                if any(a == b[:len(a)] for a in sequences for b in sequences if len(a) < len(b)):
                    raise ValueError("Prefix-ambiguous choices require an explicit end token")
                trie = TrieUniqueBranchStopper(sequences)
            decoded = self.engine.decode(prefixes, prompts, max_tokens=max_tokens,
                                         stop_ids=() if trie else self._stop_ids, trie_stopper=trie)
            self._last_stats = {
                "engine": "clore_decode",
                "wall_s": decoded.wall_s,
                "recomputed": decoded.recomputed,
                "waves": [wave.as_dict() for wave in decoded.waves],
            }
            if labels:
                lookup = {tuple(tokens): label for label, tokens in zip(labels, sequences)}
                return [lookup[tuple(ids)] for ids in decoded.token_ids]
            return [self._decode_tokens(ids) for ids in decoded.token_ids]

        # Group by actual prefix tokens. A repeated SQL row ID need not have identical text.
        groups: dict[tuple[int, ...], list[int]] = {}
        for i, prefix in enumerate(prefixes):
            groups.setdefault(tuple(prefix), []).append(i)
        result = self.engine.execute(
            list(groups),
            [[prompts[i] for i in indices] for indices in groups.values()],
            candidate_token_ids=[seq[0] for seq in sequences],
        )
        self._last_stats = {
            "engine": "clore_2layer",
            "wall_s": result.wall_s,
            "loaded_anchors": result.loaded_anchors,
            "recomputed_anchors": result.recomputed_anchors,
            "columnar_stats": result.stats.as_dict(),
        }
        answers = [""] * len(docs)
        order = (i for indices in groups.values() for i in indices)
        for i, prediction in zip(order, result.predictions, strict=True):
            answers[i] = labels[prediction]
        return answers
