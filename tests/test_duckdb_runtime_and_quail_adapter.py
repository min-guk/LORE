"""Tests for `lore.runtime` (DuckDB + 5 Multimodal Semantic Operators) and `lore.quail` adapter."""

from __future__ import annotations

import io
import os
import tempfile
import wave
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from lore.core import kv_store
from lore.core.types import KVArenaLite
from lore.quail import LOREQuailPlugin
from lore.runtime import (
    CallableMultimodalBackend,
    LORESQLSession,
    LORESemanticRuntime,
    MediaItem,
    MultimodalDocument,
)


def _make_png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav_bytes(duration_s: float = 0.25, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    samples = (np.sin(np.linspace(0, 20.0, int(sr * duration_s))) * 8000).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_5_multimodal_semantic_operators_and_cross_modal_join_flip():
    def _mock_gen(docs, suffixes, partners, max_tokens, choices):
        out = []
        for idx, d in enumerate(docs):
            txt = " ".join(it.text or it.modality for it in d.items)
            sfx = suffixes[idx]
            p = partners[idx] if partners else None
            if p is not None:
                ptxt = " ".join(it.text or it.modality for it in p.items)
                match = ("red" in txt.lower() and "red" in ptxt.lower()) or (
                    "blue" in txt.lower() and "blue" in ptxt.lower()
                )
                out.append("TRUE" if match else "FALSE")
            elif choices == ["TRUE", "FALSE"]:
                out.append("TRUE" if "defect" in txt.lower() else "FALSE")
            elif choices and "DEFECT" in choices:
                out.append("DEFECT" if "defect" in txt.lower() else "OK")
            elif choices and "5" in choices:
                out.append("5" if "defect" in txt.lower() else "2")
            else:
                out.append(f"summary:{d.doc_id}:{len(sfx)}")
        return out

    backend = CallableMultimodalBackend(_mock_gen)
    rt = LORESemanticRuntime(backend)
    rt.begin_query()

    mm_docs = [
        MultimodalDocument(
            doc_id="d1",
            items=(
                MediaItem(modality="image", raw_bytes=_make_png_bytes((255, 0, 0))),
                MediaItem(modality="text", text="Red jacket with stitching defect"),
            ),
        ),
        MultimodalDocument(
            doc_id="d2",
            items=(
                MediaItem(modality="audio", raw_bytes=_make_wav_bytes()),
                MediaItem(modality="text", text="Blue shirt passes quality check"),
            ),
        ),
    ]

    assert rt.sem_filter(mm_docs, "Has defect?") == [True, False]
    assert rt.sem_classify(mm_docs, "Classify", ["DEFECT", "OK"]) == ["DEFECT", "OK"]
    assert rt.sem_score(mm_docs, "Severity 1..5") == [5.0, 2.0]
    mapped = rt.sem_map(mm_docs, "Summarize record")
    assert mapped[0].startswith("summary:d1:")

    # Cross-modal SEM_JOIN: left is short text, right is heavy multimodal (image + long text).
    # Cost-based choose_join_anchor_side should flip anchor to 'right' automatically!
    short_left = [
        MultimodalDocument(doc_id="l0", items=(MediaItem(modality="text", text="red item"),)),
        MultimodalDocument(doc_id="l1", items=(MediaItem(modality="text", text="green item"),)),
    ]
    heavy_right = [
        MultimodalDocument(
            doc_id="r0",
            items=(
                MediaItem(modality="image", raw_bytes=_make_png_bytes((255, 0, 0))),
                MediaItem(modality="text", text="red flagship coat " * 80),
            ),
        ),
        MultimodalDocument(
            doc_id="r1",
            items=(
                MediaItem(modality="image", raw_bytes=_make_png_bytes((0, 0, 255))),
                MediaItem(modality="text", text="blue winter coat " * 80),
            ),
        ),
    ]
    # Default (`QUAIL_LORE_JOIN_FLIP=0`) strictly preserves written prompt order (`left`).
    pairs_strict, side_strict = rt.sem_join(
        short_left, heavy_right, "Same color?"
    )
    assert pairs_strict == [(0, 0)]
    assert side_strict == "left"

    # Opt-in logical orientation hint (`QUAIL_LORE_JOIN_FLIP=1`) flips anchor to `right`.
    from lore.core.types import scoped_lore_env

    with scoped_lore_env({"QUAIL_LORE_JOIN_FLIP": "1"}):
        pairs, chosen_side = rt.sem_join(
            short_left, heavy_right, "Same color?"
        )
    assert pairs == [(0, 0)]
    assert chosen_side == "right"
    summary = rt.end_query()
    assert summary["total_llm_calls"] == 16


def test_duckdb_vectorized_sql_session():
    def _sql_gen(docs, suffixes, partners, max_tokens, choices):
        res = []
        for idx, d in enumerate(docs):
            t = (d.items[0].text or "").lower()
            p = partners[idx] if partners else None
            if p is not None:
                pt = (p.items[0].text or "").lower()
                res.append("TRUE" if t.split()[0] == pt.split()[0] else "FALSE")
            elif choices == ["TRUE", "FALSE"]:
                res.append("TRUE" if "mismatch" in t or "missing" in t else "FALSE")
            elif choices:
                res.append("COLOR" if "mismatch" in t else "PARTS")
            else:
                res.append(t.upper())
        return res

    sess = LORESQLSession(CallableMultimodalBackend(_sql_gen))
    sess.register_table(
        "reviews",
        [
            {"id": 10, "sku": "alpha", "body": "alpha color mismatch on lid"},
            {"id": 20, "sku": "beta", "body": "beta verified clean"},
            {"id": 30, "sku": "gamma", "body": "gamma missing power cable"},
        ],
    )
    sess.register_table(
        "policies",
        [
            {"pid": 1, "rule": "alpha must match Pantone swatch"},
            {"pid": 2, "rule": "delta unrelated policy"},
        ],
    )

    out_tbl, metrics = sess.sql(
        """
        SELECT r.id,
               sem_classify(r.body, 'Issue type?', 'COLOR,PARTS') AS issue_type
        FROM reviews r
        WHERE sem_filter(r.body, 'Is there a defect?')
        ORDER BY r.id
        """
    )
    assert out_tbl.to_pylist() == [
        {"id": 10, "issue_type": "COLOR"},
        {"id": 30, "issue_type": "PARTS"},
    ]
    # Vectorized Arrow UDF batches all 3 filter rows in 1 call + 2 surviving classify rows in 1 call = 5 calls!
    assert metrics["total_llm_calls"] == 5

    join_tbl, _ = sess.sql(
        """
        SELECT r.id, p.pid
        FROM reviews r
        JOIN policies p
          ON sem_join_pred(r.body, p.rule, 'Does policy apply to product?')
        """
    )
    assert join_tbl.to_pylist() == [{"id": 10, "pid": 1}]


def test_quail_external_kv_plugin_adapter_lifecycle(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setenv("LORE_KV_STORE", td)
        monkeypatch.setenv("LORE_KV_PLAN", "all")

        arena = KVArenaLite(layers=2, num_pages=8, page_tokens=16, num_kv_heads=2, head_dim=8)
        prefix_0 = [11, 12, 13, 14, 15, 16, 17, 18]
        kv_0 = (torch.randn(2, 2, 8, 2, 8) * 0.2).to(torch.bfloat16)
        kv_store.dump_kv_tensor(
            torch, kv_0, prefix_0, dump_to=td, model="quail-spec", codec_name="bf16", async_write=False
        )

        fake_exec = SimpleNamespace(
            torch=torch,
            arena=arena,
            pipeline=SimpleNamespace(spec=SimpleNamespace(name="quail-spec")),
            prefixes=[prefix_0, [91, 92, 93, 94]],
            prefix_lengths=[8, 4],
            suffixes=[SimpleNamespace(lengths=np.array([4]))],
            label="unit_test_stage",
            tokens=12,
        )

        plugin = LOREQuailPlugin()
        assert plugin.is_enabled() is True
        planned = plugin.plan_anchors(fake_exec, resident={})
        assert planned == {0}
        assert plugin.try_execute(fake_exec) is None
        plugin.close(fake_exec)
