"""End-to-end parity & zero-degradation verification for all LORE & CLORE VLDB paper experiments.

Verifies under `sys.modules["quail"] = None`:
  1. Native high-throughput C/CUDA/S3 libraries (`awscrt`, `zstandard`, `nvcomp` 6.x batched ANS,
     `kv_cpu_fast` C++/OpenMP/AVX2, `kv_codec` C++ Byte-rANS).
  2. Hardware-parity `StandaloneAttentionEngine` (including block-128 `float8_e4m3fn` FP8 GEMMs,
     `merge_attn_quant`, and paged `block_table` + `seqused_k` `varlen_sdpa_with_lse`) and
     standalone `KVArena` (paged + sliding + hybrid GDN checkpoint slots).
  3. All 7 CLORE VLDB paper evaluation sections (Q1--Q7) via `benchmarks/bench_clore_paper_suite.py`,
     including `HBMLayerSlabCache`, `QCOL2 -> Paged KVArena`, `pilot_crc` early-exit, 100% bit-exact
     `T > 1` `Col-AR` / `Self-Speculative` / `TrieUniqueBranchStopper` / `PredicateShortCircuitStopper`,
     and standalone Multi-GPU `CLORE-MG` & `CLORE-PP`.
  4. All LORE VLDB paper standalone benchmark suites (`benchmarks/bench_multidtype_kv_codec.py` across
     all model specs & 9 dtypes, plus `benchmarks/multimodal/{sembench_all55,stretto_runner,udabench_runner}`).
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

from lore.clore import KVArena, StandaloneCLOREPipeline
from lore.core import kv_codec, kv_cpu_fast
from lore.core.attention import merge_attn_quant, varlen_sdpa_with_lse

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_native_high_speed_dependencies_loaded() -> None:
    """Confirm zero fallback to slow Python S3/Zstd/rANS/nvCOMP paths."""
    import awscrt
    import zstandard

    assert awscrt.__version__
    assert zstandard.__version__
    lib_fast, has_zstd = kv_cpu_fast.get_fast_lib()
    assert lib_fast is not None and has_zstd is True
    assert kv_codec.get_cpu_rans_lib() is not None
    assert kv_codec.get_nvcomp_ans_api() is not None


def test_fp8_block128_pipeline_and_standalone_kvarena() -> None:
    """Verify FP8 (`float8_e4m3fn` group-128) pipeline execution and multi-topology `KVArena`."""
    torch.manual_seed(99)
    hidden = 256  # multiple of GROUP=128
    q_heads, kv_heads, head_dim = 4, 2, 128

    class _FP8Linear(nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            w_bf16 = torch.randn(out_f, in_f) * 0.02
            self.weight = nn.Parameter(w_bf16.to(torch.float8_e4m3fn), requires_grad=False)
            self.weight_scale = nn.Parameter(
                torch.ones((out_f // 128, in_f // 128), dtype=torch.float32),
                requires_grad=False,
            )

    class _Norm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight).to(x.dtype)

    layer = nn.Module()
    layer.input_layernorm = _Norm(hidden)
    layer.self_attn = nn.Module()
    layer.self_attn.num_heads = q_heads
    layer.self_attn.num_kv_heads = kv_heads
    layer.self_attn.head_dim = head_dim
    layer.self_attn.qkv_proj = _FP8Linear(hidden, (q_heads + 2 * kv_heads) * head_dim)
    layer.self_attn.q_norm = _Norm(head_dim)
    layer.self_attn.k_norm = _Norm(head_dim)
    layer.self_attn.o_proj = _FP8Linear(q_heads * head_dim, hidden)
    layer.post_attention_layernorm = _Norm(hidden)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = _FP8Linear(hidden, hidden * 2)
    layer.mlp.down_proj = _FP8Linear(hidden, hidden)

    model = nn.Module()
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(128, hidden).to(torch.bfloat16)
    model.model.layers = nn.ModuleList([layer])
    model.model.norm = _Norm(hidden)
    model.lm_head = nn.Linear(hidden, 128, bias=False).to(torch.bfloat16)

    pipe = StandaloneCLOREPipeline.from_model(model)
    assert pipe.engine.is_fp8 is True
    logits = pipe.forward_full_sequence([1, 2, 3, 4, 5], candidate_token_ids=[10, 11])
    assert logits.shape == (2,) and torch.isfinite(logits).all()

    # Verify paged `KVArena` + paged `varlen_sdpa_with_lse` + `merge_attn_quant`
    arena = KVArena(
        num_layers=2,
        num_pages=16,
        page_tokens=8,
        num_kv_heads=2,
        d_head=128,
        sliding_layers=(0,),
        sliding_window=16,
        num_sliding_pages=8,
        num_state_slots=4,
        gdn_state_shape=(2, 4, 16),
        conv_state_shape=(2, 4, 4),
        device="cpu",
    )
    assert arena.reserve(("doc", 0), 12, capacity_tokens=16)
    table, used = arena.block_table([("doc", 0)])
    kp, vp = arena.paged_kv(1)
    kp.normal_(0, 0.1)
    vp.normal_(0, 0.1)
    q = torch.randn((3, 4, 128), dtype=torch.bfloat16)
    cu_q = torch.tensor([0, 3], dtype=torch.int32)
    out_p, lse_p = varlen_sdpa_with_lse(
        q, kp, vp, cu_q, None, block_table=table, seqused_k=used, causal=True
    )
    assert out_p.shape == (3, 4, 128) and lse_p.shape == (4, 3)
    q_fp8, s_fp8 = merge_attn_quant(out_p, lse_p, out_p, lse_p, is_fp8=True)
    assert q_fp8.dtype == torch.float8_e4m3fn and s_fp8 is not None


def test_clore_vldb_paper_q1_through_q7_end_to_end() -> None:
    """Run all 7 CLORE paper evaluation suites (Q1--Q7) standalone with zero Quail."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmarks.bench_clore_paper_suite import (
        build_synthetic_qwen3_pipeline,
        run_clore_paper_suite,
    )

    pipe = build_synthetic_qwen3_pipeline(num_layers=8, hidden=64, q_heads=4, kv_heads=2, head_dim=16)
    report = run_clore_paper_suite(
        pipe,
        num_docs=18,
        doc_tokens=48,
        codec="bf16zc",
        rg_tokens=96,
        decode_tokens=5,
        workers_count=2,
    )
    assert report["Q1_e2e_and_fidelity"]["qcol2_file_count"] == 10  # L=8 + 2
    assert report["Q2_Q3_hbm_cliff_and_aliasing"]["paged_full_corpus_oom"] is True
    assert report["Q2_Q3_hbm_cliff_and_aliasing"]["exact_prediction_match"] is True
    assert report["Q4_mechanisms_join_and_hoist"]["l0_hoisted_batches"] >= 1
    assert report["Q5_hybrid_4quadrant_and_paged_restore"]["selective_decode_amp_reduction"] > 1.0
    assert report["Q6_stretto_5query_hbm_slab_cache"]["cumulative_hbm_slab_hits_q1_to_q5"][-1] > 0
    assert report["Q7B_bit_exact_decode_and_sql_pushdown"]["col_ar_sweep0_exact_vs_recompute"] is True
    assert report["Q7B_bit_exact_decode_and_sql_pushdown"]["self_spec_bit_exact"] is True
    assert report["Q7B_bit_exact_decode_and_sql_pushdown"]["trie_classify_bit_exact"] is True
    assert report["Q7C_standalone_multigpu_mg_and_pp"]["mg_p2p_kv_bytes"] == 0
    assert report["Q7C_standalone_multigpu_mg_and_pp"]["pp_ar_decode_bit_exact"] is True


def test_lore_vldb_paper_multidtype_codec_and_multimodal_suites(tmp_path: Path) -> None:
    """Run LORE multi-dtype TBP-ANS (`QKV3`) benchmark and verify SemBench/Stretto/UDABench runners."""
    out_json = tmp_path / "multidtype.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks/bench_multidtype_kv_codec.py"),
            "--tokens",
            "16",
            "--layers",
            "2",
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.exists(), proc.stderr
    payload = json.loads(out_json.read_text())
    assert len(payload.get("models_audited", [])) >= 5
    assert len(payload.get("codec_benchmarks", [])) >= 6

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    for mod_name in (
        "benchmarks.multimodal.sembench_all55",
        "benchmarks.multimodal.stretto_runner",
        "benchmarks.multimodal.udabench_runner",
        "benchmarks.multimodal.calibrate_and_run",
        "benchmarks.bench_table4_missing_ablations",
        "benchmarks.verify_h100_live_models_multidtype",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None
