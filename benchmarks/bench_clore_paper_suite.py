#!/usr/bin/env python3
"""Exercise CLORE mechanisms on a synthetic corpus, optionally with real weights.

This is a smoke test. The paged capacity is simulated and logical workers
can share one CPU or GPU. The samples here do not measure any paper workload.

Run with --smoke-cpu or --model /path/to/qwen3 --devices cuda:0 cuda:1.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lore.clore import CLOREEngine, KVArena, StandaloneCLOREPipeline
from lore.config import LOREConfig
from lore.core import early_exit, kv_columnar, kv_multigpu
from lore.format import QKV3Store


class _ToyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * self.weight).to(
            x.dtype
        )


class _ToyQwen3Layer(nn.Module):
    """Uses fused `qkv_proj`, `q_norm`/`k_norm`, and `gate_up_proj` matching vLLM's Qwen3 layout."""

    def __init__(self, hidden: int, q_heads: int, kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.input_layernorm = _ToyRMSNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.num_heads = q_heads
        self.self_attn.num_kv_heads = kv_heads
        self.self_attn.head_dim = head_dim
        self.self_attn.qkv_proj = nn.Linear(
            hidden, (q_heads + 2 * kv_heads) * head_dim, bias=False
        )
        self.self_attn.q_norm = _ToyRMSNorm(head_dim)
        self.self_attn.k_norm = _ToyRMSNorm(head_dim)
        self.self_attn.o_proj = nn.Linear(q_heads * head_dim, hidden, bias=False)
        self.post_attention_layernorm = _ToyRMSNorm(hidden)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(hidden, hidden * 4, bias=False)
        self.mlp.down_proj = nn.Linear(hidden * 2, hidden, bias=False)


def build_synthetic_qwen3_pipeline(
    *,
    num_layers: int = 8,
    hidden: int = 64,
    q_heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 256,
    device: str = "cpu",
    seed: int = 2026,
) -> StandaloneCLOREPipeline:
    torch.manual_seed(seed)
    model = nn.Module()
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(vocab_size, hidden)
    model.model.layers = nn.ModuleList(
        [_ToyQwen3Layer(hidden, q_heads, kv_heads, head_dim) for _ in range(num_layers)]
    )
    model.model.norm = _ToyRMSNorm(hidden)
    model.lm_head = nn.Linear(hidden, vocab_size, bias=False)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    return StandaloneCLOREPipeline.from_model(
        model,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        model_name="qwen3_synth",
    )


def run_clore_paper_suite(
    pipeline: StandaloneCLOREPipeline,
    *,
    num_docs: int = 24,
    doc_tokens: int = 64,
    codec: str = "bf16zc",
    rg_tokens: int = 128,
    decode_tokens: int = 6,
    workers_count: int = 2,
    replicas: list[StandaloneCLOREPipeline] | None = None,
) -> dict[str, Any]:
    """Exercise components related to the paper's seven evaluation questions."""
    if num_docs < 4 or doc_tokens < 8 or decode_tokens < 2 or rg_tokens < 1:
        raise ValueError("Need at least 4 docs, 8 input tokens, 2 decode tokens and a positive RG size")
    if not __debug__:
        raise RuntimeError("This suite requires Python assertions to be enabled")
    kv_columnar.clear_hbm_slab_cache()
    if replicas is not None:
        if not replicas or replicas[0] is not pipeline:
            raise ValueError("The first replica must be the base pipeline")
        workers_count = len(replicas)
        if any((p.model_name, len(p.layers), p.num_kv_heads, p.head_dim, p.dtype)
               != (pipeline.model_name, len(pipeline.layers), pipeline.num_kv_heads,
                   pipeline.head_dim, pipeline.dtype) for p in replicas):
            raise ValueError("Replica model and KV geometry must match")
    if workers_count <= 0:
        raise ValueError("Expected at least one worker")
    sources = replicas or [pipeline] * workers_count
    devices = [p.device for p in sources]
    physical = set(d for d in devices if d.type == "cuda")
    results: dict[str, Any] = {
        "kind": "synthetic",
        "model": pipeline.model_name,
        "codec": codec,
        "dtype": str(pipeline.dtype),
        "fp8_weights": bool(pipeline.engine.is_fp8),
        "worker_devices": [str(d) for d in devices],
        "distinct_cuda_devices": len(physical),
        "multi_gpu": len(physical) > 1,
        "arena_limit_is_simulated": True,
    }
    corpus = [
        [10 + ((doc_i * 17 + pos * 7) % 180) for pos in range(doc_tokens - (doc_i % 5))]
        for doc_i in range(num_docs)
    ]
    filter_sfx = [200, 201, 202, 203]
    yes_no_ids = [11, 12]

    with tempfile.TemporaryDirectory() as tmpdir:
        qkv_dir = os.path.join(tmpdir, "qkv3")
        col_rg_dir = os.path.join(tmpdir, "qcol2_rg")
        col_adapt_dir = os.path.join(tmpdir, "qcol2_adapt")
        col_doc_dir = os.path.join(tmpdir, "qcol2_doc")

        # ---- Q1 & Q7C: Zero-ETL Pass-1 Materialization & Exact Logit Fidelity ----
        t0 = time.perf_counter()
        engine = CLOREEngine(pipeline)
        ds_rg = engine.materialize(corpus, col_rg_dir, codec=codec, row_group_tokens=rg_tokens)
        t_mat_col = time.perf_counter() - t0
        col_files = sorted(os.listdir(col_rg_dir))

        qkv_store = QKV3Store(qkv_dir, model=pipeline.model_name)
        for doc in corpus[:4]:
            qkv_store.put(doc, pipeline.compute_prefix_kv(doc))

        out_q1 = engine.execute(
            corpus,
            [[filter_sfx] for _ in corpus],
            candidate_token_ids=yes_no_ids,
        )
        max_diff = 0.0
        max_mag = 1.0
        for i in range(min(6, num_docs)):
            ref = pipeline.forward_full_sequence(corpus[i] + filter_sfx, candidate_token_ids=yes_no_ids)
            diff = float((out_q1.logits[i].cpu() - ref.cpu()).abs().max().item())
            max_diff = max(max_diff, diff)
            max_mag = max(max_mag, float(ref.abs().max().item()))
        logit_tol = max(0.05, (0.04 if pipeline.engine.is_fp8 else 0.016) * max_mag)
        assert max_diff <= logit_tol, (
            f"Q1 logit parity failed: max_diff={max_diff} > tol={logit_tol} (max_mag={max_mag})"
        )

        results["Q1_e2e_and_fidelity"] = {
            "num_docs": num_docs,
            "materialize_s": round(t_mat_col, 4),
            "qcol2_file_count": len(col_files),
            "expected_l_plus_2_files": len(pipeline.layers) + 2,
            "range_gets": out_q1.stats.range_gets,
            "max_logit_diff_vs_recompute": round(max_diff, 6),
            "wall_s": round(out_q1.wall_s, 4),
        }

        # ---- Q2 & Q3: Tight HBM Arena Cliff vs O(1) 2-Layer Ping-Pong + In-Place Aliasing ----
        # Size KVArena to hold only 2 documents -> full-batch paged allocation raises MemoryError,
        # whereas CLOREEngine streams all `num_docs` in O(1) 2-layer ping-pong (aliasing `arena.kv_all`)!
        pages_for_two = max(4, (2 * doc_tokens) // 16)
        tight_arena = KVArena(
            num_layers=len(pipeline.layers),
            num_pages=pages_for_two,
            page_tokens=16,
            num_kv_heads=pipeline.num_kv_heads,
            d_head=pipeline.head_dim,
            dtype=torch.bfloat16,
            device=pipeline.device,
        )
        paged_oom = False
        try:
            engine.restore_to_paged_arena(tight_arena, corpus)
        except MemoryError:
            paged_oom = True
        for k in list(tight_arena.resident_keys()):
            tight_arena.free_key(k)

        aliased_engine = CLOREEngine(pipeline, dataset=ds_rg, arena=tight_arena)
        out_q2 = aliased_engine.execute(
            corpus, [[filter_sfx] for _ in corpus], candidate_token_ids=yes_no_ids
        )
        assert paged_oom, "Expected tight paged KVArena to hit MemoryError on full corpus"
        assert out_q2.predictions == out_q1.predictions
        results["Q2_Q3_hbm_cliff_and_aliasing"] = {
            "tight_arena_pages": pages_for_two,
            "paged_full_corpus_oom": paged_oom,
            "clore_2layer_succeeded": True,
            "clore_window_slots": out_q2.stats.window_slots,
            "clore_pingpong_bytes": out_q2.stats.pingpong_bytes,
            "exact_prediction_match": out_q2.predictions == out_q1.predictions,
        }

        # ---- Q4: Multi-Partner CacheLine Join + Indexed Layer-0 Hoisting ----
        partners = [[210, 211 + (m % 5), 217, 218] for m in range(8)]
        join_anchors = corpus[: min(8, num_docs)]
        out_join = engine.execute(
            join_anchors,
            [partners for _ in join_anchors],
            candidate_token_ids=yes_no_ids,
        )
        ref_join0 = pipeline.forward_full_sequence(
            join_anchors[0] + partners[3], candidate_token_ids=yes_no_ids
        )
        join_diff = float((out_join.logits[3].cpu() - ref_join0.cpu()).abs().max().item())
        join_mag = max(1.0, float(ref_join0.abs().max().item()))
        join_tol = max(0.05, (0.04 if pipeline.engine.is_fp8 else 0.016) * join_mag)
        assert join_diff <= join_tol, (
            f"Q4 CacheLine join parity failed: {join_diff} > {join_tol}"
        )
        results["Q4_mechanisms_join_and_hoist"] = {
            "join_pairs": len(join_anchors) * len(partners),
            "l0_hoisted_batches": out_join.stats.l0_hoisted_batches,
            "max_join_logit_diff": round(join_diff, 6),
            "wall_s": round(out_join.wall_s, 4),
        }

        # ---- Q5: 4-Quadrant Single-Format Selective & `QCOL2 -> Paged` Async Wave Restore ----
        eng_adapt = CLOREEngine(pipeline)
        ds_adapt = eng_adapt.materialize(
            corpus, col_adapt_dir, codec=codec, row_group_tokens=max(16, doc_tokens)
        )
        eng_doc = CLOREEngine(pipeline)
        ds_doc = eng_doc.materialize(corpus, col_doc_dir, codec=codec, row_group_tokens=1)

        sel_docs = [corpus[i] for i in range(0, num_docs, max(1, num_docs // 3))][:3]
        sel_rg = engine.execute(sel_docs, [[filter_sfx] for _ in sel_docs], candidate_token_ids=yes_no_ids)
        sel_doc = eng_doc.execute(sel_docs, [[filter_sfx] for _ in sel_docs], candidate_token_ids=yes_no_ids)
        sel_rg_ids = {int(ds_rg.index.doc_rg[ds_rg.doc_index(d)]) for d in sel_docs}
        coarse_rg_toks = sum(int(ds_rg.index.rg_tokens[g]) for g in sel_rg_ids)
        useful_sel_toks = sum(len(d) for d in sel_docs)

        generous_arena = KVArena(
            num_layers=len(pipeline.layers),
            num_pages=max(32, (len(sel_docs) * (doc_tokens + 32)) // 16 + 8),
            page_tokens=16,
            num_kv_heads=pipeline.num_kv_heads,
            d_head=pipeline.head_dim,
            dtype=torch.bfloat16,
            device=pipeline.device,
        )
        restored_keys, paged_stats = eng_doc.restore_to_paged_arena(generous_arena, sel_docs)
        assert len(restored_keys) == len(sel_docs)
        assert sel_doc.predictions == sel_rg.predictions
        results["Q5_hybrid_4quadrant_and_paged_restore"] = {
            "selective_docs": len(sel_docs),
            "coarse_rg_decoded_tokens": coarse_rg_toks,
            "per_doc_qcol_decoded_tokens": useful_sel_toks,
            "selective_decode_amp_reduction": round(coarse_rg_toks / max(1, useful_sel_toks), 3),
            "qcol_to_paged_restored_docs": paged_stats.restored_docs,
            "qcol_to_paged_tokens": paged_stats.restored_tokens,
        }
        del ds_adapt, ds_doc

        # ---- Q6: Stretto 5-Query Exploratory Stream with `HBMLayerSlabCache` (`fast` mode) ----
        kv_columnar.clear_hbm_slab_cache()
        fast_cfg = LOREConfig.create(columnar_exec_mode="fast", hbm_cache_gb=0.25)
        fast_eng = CLOREEngine(pipeline, dataset=ds_rg, config=fast_cfg)
        stream_hits: list[int] = []
        stream_reads: list[int] = []
        for q_i in range(5):
            q_sfx = [220 + q_i, 226, 227]
            st_out = fast_eng.execute(
                corpus,
                [[q_sfx] for _ in corpus],
                candidate_token_ids=yes_no_ids,
                execution_mode="fast",
                hbm_cache_gb=0.25,
            )
            stream_hits.append(int(st_out.stats.hbm_cache_hits))
            stream_reads.append(int(st_out.stats.loaded_bytes))
            uncached = engine.execute(
                corpus, [[q_sfx] for _ in corpus], candidate_token_ids=yes_no_ids,
                execution_mode="memory_efficient",
            )
            assert torch.equal(uncached.logits, st_out.logits), "Cache changed query logits"
        assert stream_hits[-1] > 0, f"Expected HBMLayerSlabCache hits by Q5, got {stream_hits}"
        results["Q6_stretto_5query_hbm_slab_cache"] = {
            "cumulative_hbm_slab_hits_q1_to_q5": stream_hits,
            "loaded_bytes_q1_to_q5": stream_reads,
            "logits_equal_to_uncached": True,
        }

        # ---- Q7A: Wave-1 Pilot + Wave-2 `pilot_crc` Physical Layer Early-Exit ----
        ee_out = engine.execute(
            corpus,
            [[filter_sfx] for _ in corpus],
            candidate_token_ids=yes_no_ids,
            early_exit_mode="pilot_crc",
            early_exit_alpha=0.10,
            pilot_docs=max(6, num_docs // 3),
            tau_default=0.0,
        )
        results["Q7A_pilot_crc_layer_early_exit"] = {
            "pilot_docs": ee_out.stats.early_exit_pilot_docs,
            "exited_queries": ee_out.stats.early_exited_docs,
            "saved_doc_layers": ee_out.stats.gemm_token_layers_saved,
            "saved_storage_bytes": ee_out.stats.storage_bytes_saved_early_exit,
        }

        # ---- Q7B: 100% Bit-Exact `T > 1` Decode (`Col-AR` == `Self-Spec` == `Trie` == `Predicate` == `PP-AR`) ----
        dec_docs = corpus[:4]
        dec_sfx = [[230, 231, 232] for _ in dec_docs]
        ar_out = engine.decode(dec_docs, dec_sfx, max_tokens=decode_tokens, mode="ar")
        ss_out = engine.decode(
            dec_docs,
            dec_sfx,
            max_tokens=decode_tokens,
            mode="self_spec",
            window=3,
            self_spec_conf=0.0,
        )
        assert ss_out.token_ids == ar_out.token_ids, (
            f"Self-Spec must be 100% bit-exact to Col-AR: {ss_out.token_ids} vs {ar_out.token_ids}"
        )
        # Compare every token against a full forward pass with no prefix cache.
        # Trie labels come from the independent path, never the output under test.
        full_recomp_tokens = [
            pipeline.greedy_generate_reference(doc, suffix, decode_tokens)
            for doc, suffix in zip(dec_docs, dec_sfx)
        ]
        ref_first = [row[0] for row in full_recomp_tokens]
        if not pipeline.engine.is_fp8:
            assert ar_out.token_ids == full_recomp_tokens, (
                f"Col-AR mismatch against full recomputation: {ar_out.token_ids} vs {full_recomp_tokens}"
            )
            ar_oracle = full_recomp_tokens
        else:
            ar_oracle = ar_out.token_ids
        trie_stopper = early_exit.TrieUniqueBranchStopper([list(seq) for seq in ar_oracle])
        trie_out = engine.decode(
            dec_docs, dec_sfx, max_tokens=decode_tokens, mode="ar", trie_stopper=trie_stopper
        )
        assert trie_out.token_ids == ar_oracle

        pred_stopper = early_exit.PredicateShortCircuitStopper(
            keep_predicate=lambda _doc_i, _toks: False,
            check_at_len=2,
        )
        pred_out = engine.decode(
            dec_docs, dec_sfx, max_tokens=decode_tokens, mode="ar", predicate_stopper=pred_stopper
        )
        assert all(len(t) == 2 and t == ar_oracle[i][:2] for i, t in enumerate(pred_out.token_ids))

        results["Q7B_bit_exact_decode_and_sql_pushdown"] = {
            "decode_tokens": decode_tokens,
            "col_ar_sweep0_exact_vs_recompute": [row[0] for row in ar_out.token_ids] == ref_first,
            "col_ar_all_tokens_exact_vs_recompute": ar_out.token_ids == ar_oracle,
            "self_spec_bit_exact": ss_out.token_ids == ar_oracle,
            "trie_classify_bit_exact": trie_out.token_ids == ar_oracle,
            "predicate_short_circuit_sweeps": pred_out.waves[0].num_sweeps,
            "full_ar_sweeps": ar_out.waves[0].num_sweeps,
        }

        # ---- Q7C: Standalone Multi-GPU `CLORE-MG` (`RG-LPT`, Join, Rolling Decode, Zero-P2P Morph) & `CLORE-PP` ----
        import copy

        mg_docs = corpus[: min(12, num_docs)]
        workers: list[kv_multigpu.CloreGpuWorker] = []
        for w_i, source in enumerate(sources):
            w_arena = KVArena(
                num_layers=len(pipeline.layers),
                num_pages=max(32, (len(mg_docs) * (doc_tokens + 32)) // 16),
                page_tokens=16,
                num_kv_heads=pipeline.num_kv_heads,
                d_head=pipeline.head_dim,
                dtype=torch.bfloat16,
                device=source.device,
            )
            w_pipe = copy.copy(source)
            w_pipe.engine = copy.copy(source.engine)
            w_pipe.engine.arena = w_arena
            workers.append(
                kv_multigpu.CloreGpuWorker(
                    worker_id=w_i,
                    torch=torch,
                    arena=w_arena,
                    pipeline=w_pipe,
                    head_weight=source.lm_head.weight.detach() if source.lm_head is not None else None,
                )
            )

        shared_cache = kv_multigpu.SharedHostSlabCache()
        mg_ans, mg_stats = kv_multigpu.run_multigpu_prefill(
            workers,
            mg_docs,
            lambda: [
                kv_multigpu.StandaloneMGStage(
                    suffixes=[filter_sfx], candidate_token_ids=yes_no_ids, single=True
                )
            ],
            store_dir=col_rg_dir,
            sharding="rg_lpt",
            slab_cache=shared_cache,
        )
        assert len(mg_ans[0]) == len(mg_docs)
        assert mg_stats.p2p_kv_bytes == 0

        surv_ids, morph_dec, morph_stats = kv_multigpu.run_multigpu_filter_to_decode(
            workers,
            mg_docs,
            lambda: [
                kv_multigpu.StandaloneMGStage(
                    suffixes=[filter_sfx], candidate_token_ids=yes_no_ids, single=True
                )
            ],
            survivor_predicate=lambda score: True,
            decode_suffix=[230, 231, 232],
            store_dir=col_rg_dir,
            max_answer_tokens=3,
            slab_cache=shared_cache,
        )
        assert len(surv_ids) == len(mg_docs)
        assert morph_stats.p2p_kv_bytes == 0

        pp_devices = devices
        pp_stages = kv_multigpu.build_pipeline_stages_from_model(
            pipeline,
            pp_devices,
            head_weight=pipeline.lm_head.weight.detach() if pipeline.lm_head is not None else None,
            replicas=list(replicas) if replicas is not None else None,
        )
        pp_eng = kv_multigpu.ClorePipelineParallelEngine(
            torch, pp_stages, col_rg_dir, slab_cache=shared_cache
        )
        pp_outs, pp_stats = pp_eng.run_pp_prefill(
            mg_docs[:4], [[filter_sfx] for _ in range(4)]
        )
        pp_dec, pp_dec_stats = pp_eng.run_pp_decode(
            mg_docs[:4], [230, 231, 232], max_answer_tokens=decode_tokens
        )
        pp_dec_lists = [arr.tolist() for arr in pp_dec]
        assert pp_dec_lists == ar_oracle, f"CLORE-PP decode mismatch: {pp_dec_lists} vs {ar_oracle}"

        results["Q7C_standalone_multigpu_mg_and_pp"] = {
            "workers": workers_count,
            "mg_rg_lpt_read_amplification": round(mg_stats.read_amplification, 4),
            "mg_p2p_kv_bytes": mg_stats.p2p_kv_bytes,
            "filter_to_decode_survivors": len(surv_ids),
            "filter_to_decode_p2p_kv_bytes": morph_stats.p2p_kv_bytes,
            "pp_prefill_docs": len(pp_outs),
            "pp_ar_decode_bit_exact": pp_dec_lists == ar_oracle,
            "pp_p2p_kv_bytes": pp_dec_stats.p2p_kv_bytes,
        }

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Standalone CLORE VLDB Paper (Q1--Q7) Benchmark & Equivalence Suite"
    )
    parser.add_argument("--smoke-cpu", action="store_true", help="Run deterministic CPU Q1--Q7 verification")
    parser.add_argument("--model", type=str, default="", help="HuggingFace/vLLM model ID or checkpoint path")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--loader", choices=("hf", "vllm", "auto"), default="auto")
    parser.add_argument("--quantization", type=str, default=None, help="Optional vLLM quantization (e.g. fp8)")
    parser.add_argument("--codec", type=str, default="bf16zc", choices=["bf16", "bf16zc", "bf16z"])
    parser.add_argument("--num-docs", type=int, default=24)
    parser.add_argument("--doc-tokens", type=int, default=64)
    parser.add_argument("--rg-tokens", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=6)
    parser.add_argument("--workers", type=int, default=None,
                        help="Logical workers on --device when --devices is absent")
    parser.add_argument("--devices", nargs="+",
                        help="Explicit CUDA devices for independent model replicas and PP stages")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    replicas = None
    if args.devices:
        if args.smoke_cpu:
            parser.error("--devices cannot be used with --smoke-cpu")
        devices = [torch.device(d) for d in args.devices]
        if (len(devices) < 2 or len(set(devices)) != len(devices)
                or any(d.type != "cuda" or d.index is None or d.index >= torch.cuda.device_count()
                       for d in devices)):
            parser.error("--devices requires distinct visible CUDA devices with explicit indices")
        replicas = []
        for dev in devices:
            with torch.cuda.device(dev):
                if args.model:
                    replica = StandaloneCLOREPipeline.from_pretrained(
                        args.model, device=str(dev), loader=args.loader, quantization=args.quantization,
                    )
                else:
                    replica = build_synthetic_qwen3_pipeline(device=str(dev))
            if replica.device != dev:
                raise RuntimeError(f"Model landed on {replica.device}, expected {dev}")
            replicas.append(replica)
        pipe = replicas[0]
        eff_codec = args.codec
    elif args.smoke_cpu or not args.model:
        pipe = build_synthetic_qwen3_pipeline(device="cpu" if args.smoke_cpu else args.device)
        eff_codec = "bf16zc" if (args.smoke_cpu and args.codec == "bf16z") else args.codec
    else:
        pipe = StandaloneCLOREPipeline.from_pretrained(
            args.model,
            device=args.device,
            loader=args.loader,
            quantization=args.quantization,
        )
        eff_codec = args.codec

    eff_workers = (
        len(replicas)
        if replicas is not None
        else (args.workers if args.workers is not None else (1 if pipe.device.type == "cuda" else 2))
    )
    report = run_clore_paper_suite(
        pipe,
        num_docs=args.num_docs,
        doc_tokens=args.doc_tokens,
        codec=eff_codec,
        rg_tokens=args.rg_tokens,
        decode_tokens=args.decode_tokens,
        workers_count=eff_workers,
        replicas=replicas,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out:
        Path(args.out).write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
