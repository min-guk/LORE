"""Comprehensive verification tests for `lore-kv` v0.2 standalone architecture:
  1. Zero-Torch `lore.planner` subprocess isolation + beneficial vs net-loss detection + candidate-graph joins
  2. Scoped `LOREConfig` without `os.environ` mutation
  3. `lore.format` (`QKV3Store` & zero-intermediate `QCOL2Dataset` with system `libzstd` `bf16zc`)
  4. Standalone `lore.clore.CLOREEngine` exact equivalence, L0 RoPE hoisting, CacheLine joins,
     AND Wave-1 LOOCV Pilot + Wave-2 `pilot_crc` Statistical Early-Exit + `rewire_group_plans`
  5. `BatchAdmissionRouter` (vLLM / SGLang / LMCache cache-bypass routing) & `CLORESemanticBackend` DuckDB SQL
  6. `lore.audit` (`lore explain` & `lore verify` CLI + positive-pair F1 & row-diff auditing)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn

from lore import LOREConfig
from lore.audit import explain_batch_plan, explain_join_plan, verify_outputs
from lore.cli import main as lore_cli_main
from lore.clore import CLOREEngine, StandaloneCLOREPipeline
from lore.core.types import lore_env
from lore.format import QCOL2Dataset, QKV3Store
from lore.integrations import BatchAdmissionRouter, CLORESemanticBackend
from lore.planner import DocumentCostSpec, HardwareProfile, LOREPlanner, StorageTierProfile
from lore.runtime import LORESQLSession


class _RMS(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight).to(x.dtype)


class _QwenLikeLayer(nn.Module):
    def __init__(self, h: int, qh: int, kh: int, hd: int) -> None:
        super().__init__()
        self.input_layernorm = _RMS(h)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(h, qh * hd, bias=False)
        self.self_attn.k_proj = nn.Linear(h, kh * hd, bias=False)
        self.self_attn.v_proj = nn.Linear(h, kh * hd, bias=False)
        self.self_attn.q_norm = _RMS(hd)
        self.self_attn.k_norm = _RMS(hd)
        self.self_attn.o_proj = nn.Linear(qh * hd, h, bias=False)
        self.post_attention_layernorm = _RMS(h)
        self.mlp = nn.Sequential(
            nn.Linear(h, h * 2, bias=False),
            nn.SiLU(),
            nn.Linear(h * 2, h, bias=False),
        )


def _make_qwen_like_model(num_layers: int = 8, vocab: int = 256, hidden: int = 32) -> nn.Module:
    m = nn.Module()
    m.model = nn.Module()
    m.model.embed_tokens = nn.Embedding(vocab, hidden)
    m.model.layers = nn.ModuleList(
        [_QwenLikeLayer(hidden, qh=4, kh=2, hd=8) for _ in range(num_layers)]
    )
    m.model.norm = _RMS(hidden)
    m.lm_head = nn.Linear(hidden, vocab, bias=False)
    return m.to(torch.bfloat16).eval()


def test_planner_runs_with_zero_torch_and_zero_quail_in_fresh_process():
    """`lore.planner` must import and solve in <50ms without importing `torch`, `vllm`, or `quail`."""
    code = """
import sys
from lore.planner import DocumentCostSpec, HardwareProfile, LOREPlanner, StorageTierProfile

assert "torch" not in sys.modules
assert "vllm" not in sys.modules
assert "quail" not in sys.modules

hw = HardwareProfile.h100_qwen3_8b_fp8(available_kv_hbm_gb=2.0)
planner = LOREPlanner(hw, tiers={"s3": StorageTierProfile.aws_s3_standard(gbps=1.8)})

# 1. Tree-DP materialization
docs_tree = [
    DocumentCostSpec("root", prefix_tokens=512, parent_idx=None, shared_tokens=0),
    DocumentCostSpec("child_hi", prefix_tokens=4096, encoder_s=0.05, parent_idx=0, shared_tokens=512),
    DocumentCostSpec("tiny", prefix_tokens=16, parent_idx=None, shared_tokens=0),
]
mplan = planner.plan_materialization(docs_tree, target_tier="s3")
assert mplan.used_tree_dp is True
assert 0 in mplan.selected_indices and 1 in mplan.selected_indices

# 2. Honest net-loss detection on short docs over slow S3
short_docs = [
    DocumentCostSpec(f"s{i}", prefix_tokens=128, stored_bytes=128 * hw.stored_kv_bytes_per_token, tier="s3")
    for i in range(32)
]
b_loss = planner.plan_batch(short_docs, suffix_tokens=24, has_qcol2=False)
assert b_loss.reuse_is_beneficial is False
assert b_loss.recommended_engine == "recompute"

# 3. CLORE 2-layer selection under tight 2 GiB HBM on heavy multimodal docs
heavy = [
    DocumentCostSpec(f"h{i}", prefix_tokens=4096, encoder_s=0.04, stored_bytes=4096 * hw.stored_kv_bytes_per_token, tier="s3")
    for i in range(48)
]
b_win = planner.plan_batch(heavy, suffix_tokens=32, has_qcol2=True, layer_slab_gb=1.0, allow_early_exit=True)
assert b_win.recommended_engine == "clore_2layer"
assert b_win.reuse_is_beneficial is True
assert b_win.paged_waves_required > b_win.clore_waves_required

assert "torch" not in sys.modules
print("ZERO_TORCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_scoped_lore_config_does_not_mutate_os_environ():
    cfg_a = LOREConfig.create(store_dir="/scoped/store_a", codec="bf16zc", layer_slab_gb=1.5)
    cfg_b = LOREConfig.create(store_dir="/scoped/store_b", codec="fp8e4x2", layer_slab_gb=4.0)

    assert "LORE_KV_STORE" not in os.environ
    with cfg_a.activate():
        assert lore_env("LORE_KV_STORE") == "/scoped/store_a"
        assert lore_env("QUAIL_KV_CODEC") == "bf16zc"
        assert "LORE_KV_STORE" not in os.environ  # Zero global pollution!
        with cfg_b.activate():
            assert lore_env("LORE_KV_STORE") == "/scoped/store_b"
            assert lore_env("LORE_KV_CODEC") == "fp8e4x2"
        assert lore_env("LORE_KV_STORE") == "/scoped/store_a"


def test_qkv3_store_and_direct_qcol2_dataset_formats():
    torch.manual_seed(31)
    with tempfile.TemporaryDirectory() as td:
        qkv_dir = os.path.join(td, "qkv3")
        qcol_dir = os.path.join(td, "qcol2_direct")

        store = QKV3Store(qkv_dir, model="qwen3-toy", codec="bf16e8")
        toks_0 = list(range(10, 58))
        kv_0 = (torch.randn(4, 2, len(toks_0), 2, 16) * 0.2).to(torch.bfloat16)
        store.put(toks_0, kv_0)
        assert store.exists(toks_0)
        got_0 = store.get(toks_0)
        assert got_0 is not None and torch.equal(got_0.view(torch.int16), kv_0.view(torch.int16))

        # Direct zero-intermediate QCOL2Dataset.write with bf16zc (system libzstd)
        toks_1 = list(range(60, 92))
        kv_1 = (torch.randn(4, 2, len(toks_1), 2, 16) * 0.2).to(torch.bfloat16)
        ds = QCOL2Dataset.write(
            qcol_dir,
            [(toks_0, kv_0), (toks_1, kv_1)],
            model="qwen3-toy",
            codec="bf16zc",
            row_group_tokens=64,
        )
        summary = ds.summary()
        assert summary["format"] == "QCOL2" and summary["num_documents"] == 2
        assert summary["stored_bytes"] < summary["raw_bytes"]
        rec_1 = ds.read_document(toks_1)
        assert torch.equal(rec_1.view(torch.int16), kv_1.view(torch.int16))


def test_standalone_clore_engine_l0_hoist_cacheline_joins_and_pilot_crc_early_exit():
    torch.manual_seed(2026)
    model = _make_qwen_like_model(num_layers=8, vocab=256, hidden=32)
    pipe = StandaloneCLOREPipeline.from_model(model)

    # 18 documents so Wave-1 pilot (10 docs) calibrates LOOCV + CRC and Wave-2 (8 docs) runs stream compaction!
    docs = [[12 + ((i * 13 + j) % 180) for j in range(20 + (i % 4) * 4)] for i in range(18)]
    shared_sfx = [[[210, 211, 212, 213]] for _ in range(18)]

    with tempfile.TemporaryDirectory() as td:
        cfg = LOREConfig.create(
            store_dir=td,
            codec="bf16zc",
            columnar="force",
            layer_slab_gb=0.25,
            row_group_tokens=64,
        )
        engine = CLOREEngine(pipe, config=cfg)
        engine.materialize(docs, td, codec="bf16zc", row_group_tokens=64)

        # 1. Exact full-depth execution with shared suffix template -> verifies L0 RoPE hoisting!
        exact_out = engine.execute(
            docs[:6],
            shared_sfx[:6],
            candidate_token_ids=[5, 6, 7],
            early_exit_mode="off",
        )
        assert exact_out.stats.l0_hoisted_batches >= 1
        for i in range(6):
            ref_l = pipe.forward_full_sequence(docs[i] + shared_sfx[i][0], candidate_token_ids=[5, 6, 7])
            assert float((exact_out.logits[i] - ref_l).abs().max().item()) < 5e-2

        # 2. Multi-partner CacheLine Semantic Join equivalence (3 join partners per anchor)
        join_sfxs = [
            [[220, 221], [222, 223, 224], [225, 226]],
            [[230, 231, 232], [233, 234]],
        ]
        join_out = engine.execute(
            docs[:2],
            join_sfxs,
            candidate_token_ids=[10, 11],
            early_exit_mode="off",
        )
        q_cur = 0
        for a_i in range(2):
            for s_ids in join_sfxs[a_i]:
                ref_j = pipe.forward_full_sequence(docs[a_i] + s_ids, candidate_token_ids=[10, 11])
                assert float((join_out.logits[q_cur] - ref_j).abs().max().item()) < 5e-2
                q_cur += 1

        # 3. Wave-1 LOOCV Pilot + Wave-2 `pilot_crc` Statistical Early-Exit calibration & execution
        ee_out = engine.execute(
            docs,
            shared_sfx,
            candidate_token_ids=[5, 6],
            early_exit_mode="pilot_crc",
            early_exit_alpha=0.25,
            early_exit_checkpoints=[3, 5],
            pilot_docs=10,
        )
        assert ee_out.logits.shape == (18, 2)
        assert ee_out.stats.early_exit_mode == "pilot_crc"
        assert set(ee_out.early_exit_calibration.keys()) == {3, 5}

        # 4. Logit-lens zero-threshold early exit proves live stream compaction & storage byte skipping!
        forced_ee = engine.execute(
            docs[:8],
            shared_sfx[:8],
            candidate_token_ids=[5, 6],
            early_exit_mode="logit_lens",
            early_exit_checkpoints=[3],
            tau_default=0.0,
        )
        assert forced_ee.stats.early_exited_docs == 8
        assert forced_ee.stats.layers_skipped_completely == 4  # Layers 4, 5, 6, 7 skipped 100%!
        assert forced_ee.stats.storage_bytes_saved_early_exit > 0


def test_batch_admission_router_clore_duckdb_sql_and_audit_cli():
    hw = HardwareProfile.h100_qwen25_omni_7b(available_kv_hbm_gb=12.0)
    router = BatchAdmissionRouter(hw)

    # Mix heavy multimodal records (stored) and tiny unstored text records
    docs = [
        DocumentCostSpec("vlm_0", prefix_tokens=3072, encoder_s=0.05, stored_bytes=120_000, tier="nvme"),
        DocumentCostSpec("vlm_1", prefix_tokens=2800, encoder_s=0.05, stored_bytes=110_000, tier="nvme"),
        DocumentCostSpec("txt_short", prefix_tokens=32, encoder_s=0.0, stored_bytes=None, tier="nvme"),
    ]
    routed = router.route_batch(docs)
    assert len(routed.cache_load_wave) == 2
    assert len(routed.compute_bypass_wave) == 1
    assert routed.compute_bypass_wave[0].vllm_extra_headers["X-LMCache-Bypass"] == "1"
    assert routed.compute_bypass_wave[0].sglang_cache_hint == "bypass_l3_storage"

    # Candidate-graph join routing: anchor `r0` has degree 3 (reused), `(l2, r1)` has degree 1 (singleton bypass!)
    left_j = [DocumentCostSpec(f"l{i}", prefix_tokens=64) for i in range(3)]
    right_j = [
        DocumentCostSpec("r0_heavy", prefix_tokens=2048, encoder_s=0.04),
        DocumentCostSpec("r1_singleton", prefix_tokens=512, encoder_s=0.01),
    ]
    rjoin = router.route_join(left_j, right_j, [(0, 0), (1, 0), (2, 0), (2, 1)], min_reuse_degree=2)
    assert rjoin.plan.anchor_side == "right"
    assert rjoin.plan.reused_anchor_groups == [(0, [0, 1, 2])]
    assert rjoin.plan.bypass_recompute_pairs == [(2, 1)]
    assert "CacheLine" in explain_join_plan(rjoin.plan)
    assert "Counterfactual" in explain_batch_plan(routed.plan)

    # `lore verify` positive-pair F1 & CLI exit code verification
    with tempfile.TemporaryDirectory() as td:
        ref_p = os.path.join(td, "ref.json")
        good_p = os.path.join(td, "good.json")
        bad_p = os.path.join(td, "bad.json")
        ref_data = {f"r{i}": (i % 4 == 0) for i in range(40)}
        good_data = dict(ref_data)
        bad_data = {k: False for k in ref_data}  # 75% accuracy on sparse positives, but Positive F1 = 0.0!
        open(ref_p, "w").write(json.dumps(ref_data))
        open(good_p, "w").write(json.dumps(good_data))
        open(bad_p, "w").write(json.dumps(bad_data))

        rep_bad = verify_outputs(ref_data, bad_data, min_agreement=0.70, min_positive_f1=0.95)
        assert rep_bad.agreement_rate == 0.75
        assert rep_bad.positive_f1 == 0.0
        assert rep_bad.passed is False  # Caught sparse-positive collapse!

        assert lore_cli_main(["verify", ref_p, good_p]) == 0
        assert lore_cli_main(["verify", ref_p, bad_p]) == 1
        assert lore_cli_main(["explain", "--tier", "s3", "--hbm-gb", "2.0", "--qcol2"]) == 0

        # DuckDB SQL session running directly on standalone `CLOREEngine`
        torch.manual_seed(5)
        pipe = StandaloneCLOREPipeline.from_model(_make_qwen_like_model(num_layers=4))
        clore_eng = CLOREEngine(pipe)
        sem_backend = CLORESemanticBackend(
            clore_eng,
            encode_tokens=lambda s: [15 + (ord(c) % 180) for c in s[:24]] or [15],
            choice_token_map={"TRUE": 1, "FALSE": 2, "A": 3, "B": 4},
        )
        sess = LORESQLSession(sem_backend)
        sess.register_table("docs", [{"id": 1, "txt": "record alpha"}, {"id": 2, "txt": "record beta"}])
        tbl, _ = sess.sql("SELECT id, sem_classify(txt, 'Class?', 'A,B') AS cls FROM docs ORDER BY id")
        rows = tbl.to_pylist()
        assert len(rows) == 2 and all(r["cls"] in ("A", "B") for r in rows)
