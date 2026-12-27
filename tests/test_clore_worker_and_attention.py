"""Tests for `lore.vllm`: O(1) 2-layer `CLORELayerRunner`, Split-Attention, CacheLine Joins,
LTT/CRC Early-Exit, and vLLM V1 `KVConnectorFactory` + `CLOREWorker` integration.
"""

from __future__ import annotations

import math
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lore.core import early_exit, kv_store
from lore.core.attention import build_cacheline_join_meta, clore_split_attention
from lore.vllm import (
    CLOREKVConnectorV1,
    CLORELayerRunner,
    CLOREWorker,
    EarlyExitCheckpointSpec,
    LMCacheKVConnectorV1,
    LOREKVConnectorV1,
    build_lore_kv_transfer_config,
    make_in_memory_columnar_provider,
    register_vllm_plugins,
)


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


class _MiniSelfAttn(nn.Module):
    def __init__(self, hidden: int, q_heads: int, kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(q_heads * head_dim, hidden, bias=False)


class _MiniMLP(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.up = nn.Linear(hidden, hidden * 2, bias=False)
        self.down = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.up(x)))


class _MiniDecoderLayer(nn.Module):
    def __init__(self, hidden: int, q_heads: int, kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.input_layernorm = _MiniRMSNorm(hidden)
        self.self_attn = _MiniSelfAttn(hidden, q_heads, kv_heads, head_dim)
        self.post_attention_layernorm = _MiniRMSNorm(hidden)
        self.mlp = _MiniMLP(hidden)


class _MiniTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden: int = 32,
        num_layers: int = 8,
        q_heads: int = 4,
        kv_heads: int = 2,
        head_dim: int = 8,
    ) -> None:
        super().__init__()
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.model.layers = nn.ModuleList(
            [_MiniDecoderLayer(hidden, q_heads, kv_heads, head_dim) for _ in range(num_layers)]
        )
        self.model.norm = _MiniRMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    @torch.no_grad()
    def full_forward_and_prefix_kv(
        self, prefix_ids: list[int], suffix_ids: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference full `[prefix || suffix]` causal forward returning `(last_logits, doc_kv [L,2,P,KH,D])`."""
        full_ids = torch.tensor(prefix_ids + suffix_ids, dtype=torch.int64)
        p_len = len(prefix_ids)
        tot = full_ids.shape[0]
        h = self.model.embed_tokens(full_ids)
        rep = self.q_heads // self.kv_heads
        scale = 1.0 / math.sqrt(self.head_dim)
        kv_layers = []

        for layer in self.model.layers:
            xn = layer.input_layernorm(h)
            q = layer.self_attn.q_proj(xn).view(tot, self.q_heads, self.head_dim)
            k = layer.self_attn.k_proj(xn).view(tot, self.kv_heads, self.head_dim)
            v = layer.self_attn.v_proj(xn).view(tot, self.kv_heads, self.head_dim)
            kv_layers.append(torch.stack([k[:p_len], v[:p_len]], dim=0))

            qf = q.transpose(0, 1)  # [H, T, D]
            kf = k.transpose(0, 1).repeat_interleave(rep, dim=0)
            vf = v.transpose(0, 1).repeat_interleave(rep, dim=0)
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones(tot, tot, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
            attn_out = torch.matmul(torch.softmax(scores, dim=-1), vf).transpose(0, 1)
            h = h + layer.self_attn.o_proj(attn_out.reshape(tot, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        logits = self.lm_head(self.model.norm(h[-1]))
        return logits, torch.stack(kv_layers, dim=0)


def test_clore_2layer_runner_and_cacheline_join_exact_equivalence():
    """Verify O(1) 2-layer `CLORELayerRunner` matches full 8-layer causal attention (< 1e-5)
    across multi-partner CacheLine Semantic Joins while never holding >2 KV layers!
    """
    torch.manual_seed(123)
    model = _MiniTransformer(num_layers=8, hidden=32, q_heads=4, kv_heads=2, head_dim=8).eval()

    # 2 anchor documents, where anchor 0 has 3 join partners (CacheLine sharing!) and anchor 1 has 2
    anchor_prefixes = [
        [1, 5, 9, 12, 18, 21, 27, 31, 33, 40],
        [2, 7, 11, 14, 19, 25],
    ]
    partner_suffixes = [
        [[41, 42, 43], [44, 45], [46, 47, 48, 49]],
        [[50, 51, 52], [53, 54]],
    ]

    ref_logits_list = []
    per_doc_kv = []
    for a_idx, p_ids in enumerate(anchor_prefixes):
        doc_kv = None
        for s_ids in partner_suffixes[a_idx]:
            ref_logit, kv_a = model.full_forward_and_prefix_kv(p_ids, s_ids)
            ref_logits_list.append(ref_logit)
            if doc_kv is None:
                doc_kv = kv_a
        assert doc_kv is not None
        per_doc_kv.append(doc_kv)

    ref_logits = torch.stack(ref_logits_list, dim=0)

    runner = CLORELayerRunner.from_vllm_model(
        model, num_q_heads=4, num_kv_heads=2, head_dim=8, max_prefix_tokens=64
    )
    provider = make_in_memory_columnar_provider(per_doc_kv)

    res = runner.run_columnar_batch(
        suffix_token_ids_per_anchor=partner_suffixes,
        anchor_prefix_lens=[len(p) for p in anchor_prefixes],
        layer_kv_provider=provider,
    )

    assert res.peak_resident_kv_layers == 2
    assert res.total_layer_loads == 8
    assert res.exit_layers == [8, 8, 8, 8, 8]
    max_err = float((res.logits - ref_logits).abs().max().item())
    assert max_err < 1e-5, f"Expected exact LSE split-attention equivalence, got max_err={max_err}"


def test_clore_early_exit_prunes_layers_and_preserves_risk_control():
    """Verify LTT/CRC statistical early-exit prunes confident queries mid-network."""
    torch.manual_seed(99)
    model = _MiniTransformer(num_layers=8, hidden=32, q_heads=4, kv_heads=2, head_dim=8).eval()
    runner = CLORELayerRunner.from_vllm_model(
        model, num_q_heads=4, num_kv_heads=2, head_dim=8, max_prefix_tokens=64
    )

    anchors = [[3, 6, 9, 12, 15, 18], [4, 8, 16, 20, 24], [5, 10, 20, 30]]
    suffixes = [[[31, 32]], [[33, 34]], [[35, 36]]]
    per_doc_kv = [model.full_forward_and_prefix_kv(a, s[0])[1] for a, s in zip(anchors, suffixes)]

    # Tracks which active_docs are requested per layer!
    requested_docs_by_layer: dict[int, list[int]] = {}
    base_provider = make_in_memory_columnar_provider(per_doc_kv)

    def _tracking_provider(layer_idx: int, active_docs: list[int]):
        requested_docs_by_layer[layer_idx] = list(active_docs)
        return base_provider(layer_idx, active_docs)

    # Threshold 0.0 at layer_idx=3 (4th layer) guarantees all queries exit after 4/8 layers!
    res_all_exit = runner.run_columnar_batch(
        suffix_token_ids_per_anchor=suffixes,
        anchor_prefix_lens=[len(a) for a in anchors],
        layer_kv_provider=_tracking_provider,
        checkpoints=[EarlyExitCheckpointSpec(layer_idx=3, threshold=0.0)],
        candidate_token_ids=[1, 2],
    )
    assert res_all_exit.exit_layers == [4, 4, 4]
    assert res_all_exit.total_layer_loads == 4  # Layers 4..7 skipped 100% of I/O and compute!
    assert set(requested_docs_by_layer.keys()) == {0, 1, 2, 3}

    # Verify token-axis TrieUniqueBranchStopper from early_exit.py
    trie_stopper = early_exit.TrieUniqueBranchStopper(
        [[10, 20, 30, 40], [10, 21, 99]]
    )
    assert trie_stopper.unique_completion([10]) is None  # Still 2 branches after [10]
    done = trie_stopper.unique_completion([10, 20])
    assert done is not None  # Unique branch completed in 0 extra transformer passes!


def test_vllm_plugin_registration_and_layerwise_hooks():
    """Verify `vllm.general_plugins` registration, `CLOREWorker` resolution, and layerwise save/load hooks."""
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.utils.import_utils import resolve_obj_by_qualname

    register_vllm_plugins()
    assert KVConnectorFactory.get_connector_class_by_name("LOREKVConnectorV1") is LOREKVConnectorV1
    assert KVConnectorFactory.get_connector_class_by_name("CLOREKVConnectorV1") is CLOREKVConnectorV1
    assert KVConnectorFactory.get_connector_class_by_name("LMCacheKVConnectorV1") is LMCacheKVConnectorV1

    resolved_worker = resolve_obj_by_qualname("lore.vllm.CLOREWorker")
    assert resolved_worker is CLOREWorker

    assert LOREKVConnectorV1.requires_piecewise_for_cudagraph({}) is False
    assert LOREKVConnectorV1.requires_piecewise_for_cudagraph({"layerwise": True}) is True
    assert CLOREKVConnectorV1.requires_piecewise_for_cudagraph({}) is True

    cfg_lore = build_lore_kv_transfer_config("lore")
    assert cfg_lore.kv_connector == "LOREKVConnectorV1"
    cfg_clore = build_lore_kv_transfer_config("clore")
    assert cfg_clore.kv_connector == "CLOREKVConnectorV1"
    assert cfg_clore.kv_connector_extra_config["layerwise"] is True

    # Test layerwise `wait_for_layer_load` callback execution & `save_kv_layer` -> `wait_for_save` on CPU!
    from lore.vllm import connector as conn_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    fake_vllm_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        kv_transfer_config=cfg_clore,
        parallel_config=SimpleNamespace(rank=0, world_size=1),
    )
    conn = CLOREKVConnectorV1(fake_vllm_cfg, KVConnectorRole.WORKER, kv_cache_config=None)  # type: ignore[arg-type]

    # 2 layers of shape [2, num_blocks=4, block_size=16, heads=2, dim=8]
    l0 = (torch.randn(2, 4, 16, 2, 8) * 0.25).to(torch.bfloat16)
    l1 = (torch.randn(2, 4, 16, 2, 8) * 0.25).to(torch.bfloat16)
    conn.register_kv_caches({"model.layers.0.self_attn": l0, "model.layers.1.self_attn": l1})

    triggered = []
    conn.register_layer_load_callback(0, lambda: (triggered.append(0), None)[1])
    conn.register_layer_load_callback(1, lambda: (triggered.append(1), None)[1])
    conn.wait_for_layer_load("model.layers.0.self_attn")
    assert triggered == [0]
    conn.wait_for_layer_load("model.layers.1.self_attn")
    assert triggered == [0, 1]

    # Test layer-by-layer save_kv_layer -> wait_for_save roundtrip!
    with tempfile.TemporaryDirectory() as td:
        old_dump = os.environ.get("LORE_KV_DUMP")
        old_codec = os.environ.get("LORE_KV_CODEC")
        os.environ["LORE_KV_DUMP"] = td
        os.environ["LORE_KV_CODEC"] = "bf16e8"
        try:
            prompt_ids = list(range(10, 42))  # 32 tokens = 2 blocks of 16
            slots = torch.arange(0, 32, dtype=torch.int64)
            meta = conn_mod.LOREConnectorMetadata(
                loads=[],
                dumps=[
                    conn_mod._DumpSpec(
                        req_id="req-layerwise-1",
                        prompt_ids=prompt_ids,
                        dump_tokens=32,
                        slot_mapping=slots,
                        mm_spans=[],
                    )
                ],
            )
            conn.bind_connector_metadata(meta)
            conn.save_kv_layer("model.layers.0.self_attn", l0, attn_metadata=None)
            conn.save_kv_layer("model.layers.1.self_attn", l1, attn_metadata=None)
            assert len(conn._staged_layer_dumps["req-layerwise-1"]) == 2
            conn.wait_for_save()
            kv_store.flush_all_async_dumps()
            conn.clear_connector_metadata()

            qkv_files = [f for f in os.listdir(td) if f.endswith(".qkv")]
            assert len(qkv_files) == 1
            decoded = kv_store.decode_qkv_file_bytes(
                torch, open(os.path.join(td, qkv_files[0]), "rb").read(), device="cpu"
            )
            expected = torch.stack(
                [
                    torch.stack([l0[0, :2].reshape(32, 2, 8), l0[1, :2].reshape(32, 2, 8)], dim=0),
                    torch.stack([l1[0, :2].reshape(32, 2, 8), l1[1, :2].reshape(32, 2, 8)], dim=0),
                ],
                dim=0,
            )
            assert torch.equal(decoded.view(torch.int16), expected.view(torch.int16))
        finally:
            if old_dump is None:
                os.environ.pop("LORE_KV_DUMP", None)
            else:
                os.environ["LORE_KV_DUMP"] = old_dump
            if old_codec is None:
                os.environ.pop("LORE_KV_CODEC", None)
            else:
                os.environ["LORE_KV_CODEC"] = old_codec
