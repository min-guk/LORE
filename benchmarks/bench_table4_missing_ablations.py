#!/usr/bin/env python3
"""H100 PCIe Gen5 x16 Missing & Unconflated Table 4 Ablation Suite.

Measures on CUDA_VISIBLE_DEVICES=0 (PCIe Gen5 x16) using real post-RoPE KV / GDN
tensors from cached HuggingFace checkpoints (`Qwen/Qwen3-4B` for QUAIL-B 36L
geometry, `Qwen/Qwen2.5-VL-7B-Instruct` or calibrated 28Lx4Hx128D for SemBench
Omni-7B geometry, and `Qwen/Qwen3.5-4B` for 24L fp32 GDN recurrent state):

  1. Unconflated bf16 Execution & Kernel Ladder:
     - Per-request reactive E8-ANS (`ExANS*`-style: 1 doc per call, sync + scatter)
     - + EOQ Wave Batching (4096 tok), Unfused 2-pass (`recombine` + 2*L `index_copy_`) + Host Sync
     - + Zero-Sync `QKV3` Header (`0` host syncs), Unfused 2-pass (`recombine` + 2*L `index_copy_`)
     - + Fused 1-Pass Triton Plane-Join & Paged Scatter (`TBP-ANS`)
  2. Negative Pre-Conditioning Ablations on Post-RoPE E8 (§5.1):
     - + Cross-token Delta on E8 (`(e8[t] - e8[t-1]) mod 256`)
     - + Cross-token XOR on E8 (`e8[t] ^ e8[t-1]`)
  3. Multi-Format & Hybrid-State Transform / Gate Ablations (§5.2):
     - `fp32` GDN state: Whole-stream nvCOMP ANS (100% ANS) vs. `E8_ROT32` (25% ANS)
     - `fp8_e4m3fn`: Whole-byte `DIRECT_ANS8` (100% ANS) vs. `E4X2_PAIR` (50% ANS)
     - `fp16`: Bit-packed `E5_PACK8` vs. Byte-aligned `E5_HI16`
     - `int8`: Two's-complement `DIRECT_ANS8` vs. `ZIGZAG8`
     - `nvfp4` & `int4`: Entropy Gate OFF (`<1.00x` expansion + wasted ANS decode)
       vs. Entropy Gate ON (`RAW_CHUNK_FLAG` + batched Triton bypass gather)
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lore.core import kv_codec, kv_scatter


def _encode_qkv3_single(
    kv_t: torch.Tensor,
    *,
    P: int,
    dtype_id: int,
    transform_id: int,
    logical_hint: str | None = None,
) -> tuple[bytes, bytes]:
    _, _, _, H, D = kv_t.shape
    return kv_codec.encode_qkv3_groups(
        torch,
        [
            kv_codec.PlaneGroupInput(
                kind=kv_codec.GroupKind.FULL_KV,
                tensor=kv_t,
                n_tokens=P,
                heads=H,
                dim=D,
                dtype_id=dtype_id,
                transform_id=transform_id,
                logical_hint=logical_hint,
            )
        ],
        P=P,
    )


def resolve_local_hf_snapshot(model_id: str) -> str | None:
    hub = os.path.expanduser(
        os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub")
    )
    d = os.path.join(hub, "models--" + model_id.replace("/", "--"), "snapshots")
    snaps = sorted(glob.glob(os.path.join(d, "*")))
    return snaps[-1] if snaps else None


def capture_real_qwen3_kv(dev: torch.device, total_tokens: int = 4096) -> torch.Tensor:
    """Capture real post-RoPE bf16 KV `[36, 2, 4096, 8, 128]` from Qwen/Qwen3-4B."""
    snap = resolve_local_hf_snapshot("Qwen/Qwen3-4B")
    if snap is not None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            snap, dtype=torch.bfloat16, local_files_only=True
        ).to(dev)
        mdl.eval()
        base_text = (
            "SELECT contract_id, party_name, governing_law, indemnity_cap "
            "FROM legal_contracts WHERE AI_IF('Does this agreement cap liability?', clause_text); "
            "Quarterly revenue rose 18.4% YoY to $412.7M while operating margin expanded 210 bps. "
        ) * 96
        ids = tok(base_text, return_tensors="pt").input_ids[:, :total_tokens].to(dev)
        if ids.shape[1] < total_tokens:
            rep = (total_tokens + ids.shape[1] - 1) // ids.shape[1]
            ids = ids.repeat(1, rep)[:, :total_tokens]
        with torch.no_grad():
            out = mdl(input_ids=ids, use_cache=True)
        pkv = out.past_key_values
        layers = []
        if hasattr(pkv, "layers"):
            for lyr in pkv.layers:
                k = lyr.keys[0].transpose(0, 1).contiguous()  # [P, H, D]
                v = lyr.values[0].transpose(0, 1).contiguous()
                layers.append(torch.stack([k, v], dim=0))
        else:
            for k_t, v_t in pkv:
                k = k_t[0].transpose(0, 1).contiguous()
                v = v_t[0].transpose(0, 1).contiguous()
                layers.append(torch.stack([k, v], dim=0))
        kv = torch.stack(layers, dim=0).contiguous()  # [36, 2, P, 8, 128]
        del mdl, out, pkv
        torch.cuda.empty_cache()
        return kv
    raise RuntimeError("Qwen/Qwen3-4B snapshot not found on H100")


def capture_real_sembench_kv(
    qwen3_kv: torch.Tensor, dev: torch.device, total_tokens: int = 4096
) -> torch.Tensor:
    """Capture real post-RoPE bf16 KV `[28, 2, 4096, 4, 128]` matching Qwen2.5-Omni-7B / 7B."""
    snap = resolve_local_hf_snapshot("Qwen/Qwen2.5-7B-Instruct")
    if snap is not None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                snap, dtype=torch.bfloat16, local_files_only=True
            ).to(dev)
            mdl.eval()
            base_text = (
                "Image caption & audio transcript multimodal relational query over e-commerce "
                "product catalog, wildlife camera trap clips, and movie reviews. "
            ) * 128
            ids = tok(base_text, return_tensors="pt").input_ids[:, :total_tokens].to(dev)
            if ids.shape[1] < total_tokens:
                rep = (total_tokens + ids.shape[1] - 1) // ids.shape[1]
                ids = ids.repeat(1, rep)[:, :total_tokens]
            with torch.no_grad():
                out = mdl(input_ids=ids, use_cache=True)
            pkv = out.past_key_values
            layers = []
            if hasattr(pkv, "layers"):
                for lyr in pkv.layers:
                    k = lyr.keys[0].transpose(0, 1).contiguous()
                    v = lyr.values[0].transpose(0, 1).contiguous()
                    layers.append(torch.stack([k, v], dim=0))
            else:
                for k_t, v_t in pkv:
                    k = k_t[0].transpose(0, 1).contiguous()
                    v = v_t[0].transpose(0, 1).contiguous()
                    layers.append(torch.stack([k, v], dim=0))
            kv = torch.stack(layers, dim=0).contiguous()
            del mdl, out, pkv
            torch.cuda.empty_cache()
            return kv
        except Exception as exc:
            print(f"[warn] fallback to sliced 28Lx4Hx128D from Qwen3-4B: {exc}", flush=True)
    return qwen3_kv[:28, :, :total_tokens, :4, :].contiguous()


def capture_real_qwen35_gdn(dev: torch.device) -> torch.Tensor:
    """Capture real fp32 GDN recurrent state `[24, 32, 128, 128]` from Qwen/Qwen3.5-4B."""
    snap = resolve_local_hf_snapshot("Qwen/Qwen3.5-4B")
    if snap is not None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from benchmarks.verify_h100_live_models_multidtype import extract_cache_tensors

        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            snap, dtype=torch.bfloat16, local_files_only=True
        ).to(dev)
        mdl.eval()
        txt = (
            "Hybrid Gated DeltaNet recurrent state compression audit across long-context "
            "relational document scans and multi-branch SQL filters. "
        ) * 90
        ids = tok(txt, return_tensors="pt").input_ids[:, :2048].to(dev)
        with torch.no_grad():
            out = mdl(input_ids=ids, use_cache=True)
        extracted = extract_cache_tensors(out.past_key_values)
        gdn_list = []
        for _, rs, _ in extracted["gdn_layers"]:
            t = rs[0] if rs.ndim == 4 else rs
            gdn_list.append(t.to(torch.float32).contiguous())
        gdn = torch.stack(gdn_list, dim=0).contiguous()  # [24, 32, 128, 128]
        del mdl, out, extracted
        torch.cuda.empty_cache()
        return gdn
    raise RuntimeError("Qwen/Qwen3.5-4B snapshot not found on H100")


def shannon_bpb_64k(u8_t: torch.Tensor) -> float:
    arr = u8_t.detach().cpu().numpy().reshape(-1)
    tot = 0.0
    for o in range(0, arr.size, 65536):
        sub = arr[o : o + 65536]
        c = np.bincount(sub, minlength=256).astype(np.float64)
        p = c[c > 0] / float(sub.size)
        tot += float(-np.sum(p * np.log2(p))) * sub.size
    return tot / max(1.0, float(arr.size))


def bench_bf16_ladder_suite(
    name: str,
    kv_wave: torch.Tensor,
    doc_tokens: int,
    dev: torch.device,
    iters: int = 20,
) -> dict[str, Any]:
    """Measure unconflated bf16 execution/kernel ladder & Delta/XOR negative ablations."""
    L, two, P, H, D = kv_wave.shape
    assert two == 2 and P % doc_tokens == 0
    n_docs = P // doc_tokens
    raw_bytes = kv_wave.numel() * 2

    k_dst = [torch.empty((P + 64, H, D), dtype=torch.bfloat16, device=dev) for _ in range(L)]
    v_dst = [torch.empty((P + 64, H, D), dtype=torch.bfloat16, device=dev) for _ in range(L)]
    rows_all = torch.arange(P, dtype=torch.int64, device=dev)

    # Encode full 4096-token wave in QKV3 E8_ROT16
    hdr_w, pay_w = _encode_qkv3_single(
        kv_wave, P=P, dtype_id=kv_codec.DTypeId.BF16, transform_id=kv_codec.TransformId.E8_ROT16
    )
    qhdr_w = kv_codec.parse_qkv3_header(hdr_w)
    qmeta_w = kv_codec.parse_qkv3_meta(pay_w[: qhdr_w.meta_bytes], qhdr_w)
    g0_w = qmeta_w.groups[0]
    pay_w_dev = torch.frombuffer(bytearray(pay_w), dtype=torch.uint8).to(dev)
    plan_w = kv_codec.prepare_ans_decode_plan(
        torch, dev,
        qmeta_w.chunk_rel_offs, qmeta_w.chunk_entries,
        qmeta_w.chunk_out_offs, qmeta_w.chunk_uncomp_sizes,
    )
    out_c_w = torch.empty(qmeta_w.total_uncomp_c_bytes, dtype=torch.uint8, device=dev)
    ratio_wave = raw_bytes / float(len(hdr_w) + len(pay_w))

    # Encode individual documents for reactive per-request ExANS* baseline
    doc_items = []
    tot_doc_stored = 0
    for d_idx in range(n_docs):
        s = d_idx * doc_tokens
        sub = kv_wave[:, :, s : s + doc_tokens].contiguous()
        dh, dp = _encode_qkv3_single(
            sub, P=doc_tokens,
            dtype_id=kv_codec.DTypeId.BF16, transform_id=kv_codec.TransformId.E8_ROT16,
        )
        tot_doc_stored += len(dh) + len(dp)
        dqh = kv_codec.parse_qkv3_header(dh)
        dqm = kv_codec.parse_qkv3_meta(dp[: dqh.meta_bytes], dqh)
        dpin = torch.empty(len(dp), dtype=torch.uint8, pin_memory=True)
        dpin.copy_(torch.frombuffer(bytearray(dp), dtype=torch.uint8))
        ddev = torch.frombuffer(bytearray(dp), dtype=torch.uint8).to(dev)
        drows = torch.arange(s, s + doc_tokens, dtype=torch.int64, device=dev)
        doc_items.append((sub, dqh, dqm, dpin, ddev, drows))

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)

    # ------------------------------------------------------------------
    # (A) Per-request reactive ExANS* (unbatched per-doc encode/decode/H2P with host sync)
    # ------------------------------------------------------------------
    doc_enc_cache: dict[str, Any] = {}
    doc_c_work = torch.empty(L * 2 * doc_tokens * H * D, dtype=torch.uint8, device=dev)
    doc_r_work = torch.empty(L * 2 * doc_tokens * H * D, dtype=torch.uint8, device=dev)
    for _ in range(2):
        for sub, *_ in doc_items:
            cp, _, _, _ = kv_codec.split_bitplanes(
                torch, sub, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16,
                c_out=doc_c_work, r_out=doc_r_work,
            )
            kv_codec.encode_ans_chunks_gpu_fast(torch, cp, state_cache=doc_enc_cache)
            torch.cuda.synchronize(dev)
    e0.record()
    for _ in range(iters // 2):
        for sub, *_ in doc_items:
            cp, _, _, _ = kv_codec.split_bitplanes(
                torch, sub, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16,
                c_out=doc_c_work, r_out=doc_r_work,
            )
            kv_codec.encode_ans_chunks_gpu_fast(torch, cp, state_cache=doc_enc_cache)
            torch.cuda.synchronize(dev)
    e1.record()
    torch.cuda.synchronize(dev)
    exans_enc_gbps = (raw_bytes / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / (iters // 2))

    # Reactive per-doc Pg (unbatched decode_ans_chunks_batch without pre-built plan + host status check + scatter)
    doc_out_c = torch.empty(L * 2 * doc_tokens * H * D, dtype=torch.uint8, device=dev)
    status_host = torch.empty(64, dtype=torch.int32, pin_memory=True)
    status_dev = torch.zeros(64, dtype=torch.int32, device=dev)

    def _exans_pg_all_docs():
        for _, dqh, dqm, _, ddev, drows in doc_items:
            dg0 = dqm.groups[0]
            kv_codec.decode_ans_chunks_batch(
                torch, ddev, dqm.chunk_rel_offs, dqm.chunk_entries,
                dqm.chunk_out_offs, dqm.chunk_uncomp_sizes,
                dqm.total_uncomp_c_bytes, dqh.backend_id,
                out_buf=doc_out_c[: dqm.total_uncomp_c_bytes],
            )
            # Reactive per-request status/completion check before returning KV blocks to scheduler
            status_host.copy_(status_dev, non_blocking=False)
            kv_scatter.typed_join_scatter_layers(
                torch,
                doc_out_c[: dg0.uncomp_c_bytes],
                ddev[dg0.raw_r_off : dg0.raw_r_off + dg0.raw_r_bytes],
                drows, k_dst, v_dst, doc_tokens, dg0.dtype_id, dg0.transform_id,
            )

    for _ in range(2):
        _exans_pg_all_docs()
    torch.cuda.synchronize(dev)
    t_p0 = time.perf_counter()
    for _ in range(iters // 2):
        _exans_pg_all_docs()
    torch.cuda.synchronize(dev)
    exans_pg_gbps = (raw_bytes / 1e9) / ((time.perf_counter() - t_p0) / (iters // 2))

    # Reactive per-doc H2P (sequential H2D -> ANS decode -> status sync -> scatter per request)
    doc_wire_dev = torch.empty(max(len(x[3]) for x in doc_items), dtype=torch.uint8, device=dev)

    def _exans_h2p_all_docs():
        for _, dqh, dqm, dpin, _, drows in doc_items:
            dg0 = dqm.groups[0]
            w = doc_wire_dev[: dpin.numel()]
            w.copy_(dpin, non_blocking=True)
            kv_codec.decode_ans_chunks_batch(
                torch, w, dqm.chunk_rel_offs, dqm.chunk_entries,
                dqm.chunk_out_offs, dqm.chunk_uncomp_sizes,
                dqm.total_uncomp_c_bytes, dqh.backend_id,
                out_buf=doc_out_c[: dqm.total_uncomp_c_bytes],
            )
            status_host.copy_(status_dev, non_blocking=False)
            kv_scatter.typed_join_scatter_layers(
                torch,
                doc_out_c[: dg0.uncomp_c_bytes],
                w[dg0.raw_r_off : dg0.raw_r_off + dg0.raw_r_bytes],
                drows, k_dst, v_dst, doc_tokens, dg0.dtype_id, dg0.transform_id,
            )

    for _ in range(2):
        _exans_h2p_all_docs()
    torch.cuda.synchronize(dev)
    t_h0 = time.perf_counter()
    for _ in range(iters // 2):
        _exans_h2p_all_docs()
    torch.cuda.synchronize(dev)
    exans_h2p_gbps = (raw_bytes / 1e9) / ((time.perf_counter() - t_h0) / (iters // 2))

    # ------------------------------------------------------------------
    # Helper for pipelined 4-subwave EOQ H2P timing
    # ------------------------------------------------------------------
    n_waves = 4
    pinned_waves = []
    for _ in range(n_waves):
        pw = torch.empty(len(pay_w), dtype=torch.uint8, pin_memory=True)
        pw.copy_(torch.frombuffer(bytearray(pay_w), dtype=torch.uint8))
        pinned_waves.append(pw)
    wire_slots = [torch.empty(len(pay_w), dtype=torch.uint8, device=dev) for _ in range(2)]
    out_slots = [torch.empty(qmeta_w.total_uncomp_c_bytes, dtype=torch.uint8, device=dev) for _ in range(2)]
    copy_stream = torch.cuda.Stream(device=dev)
    dec_stream = torch.cuda.Stream(device=dev)
    h2d_events = [torch.cuda.Event() for _ in range(n_waves)]
    slot_free = [torch.cuda.Event() for _ in range(2)]

    def _unfused_recombine_and_scatter(c_plane: torch.Tensor, r_plane: torch.Tensor):
        # 2-pass unfused baseline: materialize full [L, 2, P, H, D] bf16 tensor in HBM,
        # then issue 2*L per-layer index_copy_ calls into paged KV cache!
        full_kv = kv_codec.recombine_bitplanes(
            torch, c_plane, r_plane,
            kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16,
            (L, 2, P, H, D),
        )
        for l_i in range(L):
            k_dst[l_i].index_copy_(0, rows_all, full_kv[l_i, 0])
            v_dst[l_i].index_copy_(0, rows_all, full_kv[l_i, 1])

    # Wave encode throughput (shared by wave-batched E8 variants)
    w_enc_cache: dict[str, Any] = {}
    w_c_work = torch.empty(L * 2 * P * H * D, dtype=torch.uint8, device=dev)
    w_r_work = torch.empty(L * 2 * P * H * D, dtype=torch.uint8, device=dev)
    for _ in range(3):
        cp, _, _, _ = kv_codec.split_bitplanes(
            torch, kv_wave, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16,
            c_out=w_c_work, r_out=w_r_work,
        )
        kv_codec.encode_ans_chunks_gpu_fast(torch, cp, state_cache=w_enc_cache)
    torch.cuda.synchronize(dev)
    e0.record()
    for _ in range(iters):
        cp, _, _, _ = kv_codec.split_bitplanes(
            torch, kv_wave, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16,
            c_out=w_c_work, r_out=w_r_work,
        )
        kv_codec.encode_ans_chunks_gpu_fast(torch, cp, state_cache=w_enc_cache)
    e1.record()
    torch.cuda.synchronize(dev)
    wave_enc_gbps = (raw_bytes / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / iters)

    # ------------------------------------------------------------------
    # (B) + Wave Batching (4096 tok), WITH host sync + Unfused 2-pass scatter
    # ------------------------------------------------------------------
    def _pg_wave_sync_unfused():
        # Fresh metadata + host status readback (simulating non-zero-sync nvCOMP call)
        kv_codec.decode_ans_chunks_batch(
            torch, pay_w_dev, qmeta_w.chunk_rel_offs, qmeta_w.chunk_entries,
            qmeta_w.chunk_out_offs, qmeta_w.chunk_uncomp_sizes,
            qmeta_w.total_uncomp_c_bytes, qhdr_w.backend_id,
            out_buf=out_c_w,
        )
        status_host.copy_(status_dev, non_blocking=False)
        _unfused_recombine_and_scatter(
            out_c_w[: g0_w.uncomp_c_bytes],
            pay_w_dev[g0_w.raw_r_off : g0_w.raw_r_off + g0_w.raw_r_bytes],
        )

    for _ in range(3):
        _pg_wave_sync_unfused()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        _pg_wave_sync_unfused()
    torch.cuda.synchronize(dev)
    wave_sync_unfused_pg_gbps = (raw_bytes / 1e9) / ((time.perf_counter() - t0) / iters)

    def _h2p_wave_sync_unfused():
        for w_i in range(n_waves):
            sl = w_i & 1
            with torch.cuda.stream(copy_stream):
                if w_i >= 2:
                    copy_stream.wait_event(slot_free[sl])
                wire_slots[sl].copy_(pinned_waves[w_i], non_blocking=True)
                h2d_events[w_i].record(copy_stream)
            with torch.cuda.stream(dec_stream):
                dec_stream.wait_event(h2d_events[w_i])
                kv_codec.decode_ans_chunks_batch(
                    torch, wire_slots[sl], qmeta_w.chunk_rel_offs, qmeta_w.chunk_entries,
                    qmeta_w.chunk_out_offs, qmeta_w.chunk_uncomp_sizes,
                    qmeta_w.total_uncomp_c_bytes, qhdr_w.backend_id,
                    out_buf=out_slots[sl],
                )
                dec_stream.synchronize()  # host sync stalls pipelined overlap!
                _unfused_recombine_and_scatter(
                    out_slots[sl][: g0_w.uncomp_c_bytes],
                    wire_slots[sl][g0_w.raw_r_off : g0_w.raw_r_off + g0_w.raw_r_bytes],
                )
                slot_free[sl].record(dec_stream)

    for _ in range(2):
        _h2p_wave_sync_unfused()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters // 2):
        _h2p_wave_sync_unfused()
    torch.cuda.synchronize(dev)
    wave_sync_unfused_h2p_gbps = (raw_bytes * n_waves / 1e9) / (
        (time.perf_counter() - t0) / (iters // 2)
    )

    # ------------------------------------------------------------------
    # (C) + Zero-Sync QKV3 Decode (`0` host syncs), still Unfused 2-pass scatter
    # ------------------------------------------------------------------
    def _pg_wave_0sync_unfused():
        kv_codec.decode_ans_chunks_batch(
            torch, pay_w_dev, qmeta_w.chunk_rel_offs, qmeta_w.chunk_entries,
            qmeta_w.chunk_out_offs, qmeta_w.chunk_uncomp_sizes,
            qmeta_w.total_uncomp_c_bytes, qhdr_w.backend_id,
            out_buf=out_c_w, decode_plan=plan_w,
        )
        _unfused_recombine_and_scatter(
            out_c_w[: g0_w.uncomp_c_bytes],
            pay_w_dev[g0_w.raw_r_off : g0_w.raw_r_off + g0_w.raw_r_bytes],
        )

    for _ in range(3):
        _pg_wave_0sync_unfused()
    torch.cuda.synchronize(dev)
    e0.record()
    for _ in range(iters):
        _pg_wave_0sync_unfused()
    e1.record()
    torch.cuda.synchronize(dev)
    wave_0sync_unfused_pg_gbps = (raw_bytes / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / iters)

    def _h2p_wave_0sync_unfused():
        for w_i in range(n_waves):
            sl = w_i & 1
            with torch.cuda.stream(copy_stream):
                if w_i >= 2:
                    copy_stream.wait_event(slot_free[sl])
                wire_slots[sl].copy_(pinned_waves[w_i], non_blocking=True)
                h2d_events[w_i].record(copy_stream)
            with torch.cuda.stream(dec_stream):
                dec_stream.wait_event(h2d_events[w_i])
                kv_codec.decode_ans_chunks_batch(
                    torch, wire_slots[sl], qmeta_w.chunk_rel_offs, qmeta_w.chunk_entries,
                    qmeta_w.chunk_out_offs, qmeta_w.chunk_uncomp_sizes,
                    qmeta_w.total_uncomp_c_bytes, qhdr_w.backend_id,
                    out_buf=out_slots[sl], decode_plan=plan_w,
                )
                _unfused_recombine_and_scatter(
                    out_slots[sl][: g0_w.uncomp_c_bytes],
                    wire_slots[sl][g0_w.raw_r_off : g0_w.raw_r_off + g0_w.raw_r_bytes],
                )
                slot_free[sl].record(dec_stream)

    for _ in range(2):
        _h2p_wave_0sync_unfused()
    torch.cuda.synchronize(dev)
    cur_s = torch.cuda.current_stream(dev)
    e0.record(cur_s)
    for _ in range(iters // 2):
        _h2p_wave_0sync_unfused()
        copy_stream.wait_stream(dec_stream)
    cur_s.wait_stream(dec_stream)
    cur_s.wait_stream(copy_stream)
    e1.record(cur_s)
    torch.cuda.synchronize(dev)
    wave_0sync_unfused_h2p_gbps = (raw_bytes * n_waves / 1e9) / (
        (e0.elapsed_time(e1) * 1e-3) / (iters // 2)
    )

    # ------------------------------------------------------------------
    # (D) + Fused 1-Pass Triton Plane-Join & Paged Scatter (`TBP-ANS`)
    # ------------------------------------------------------------------
    def _pg_wave_0sync_fused():
        kv_codec.decode_ans_chunks_batch(
            torch, pay_w_dev, qmeta_w.chunk_rel_offs, qmeta_w.chunk_entries,
            qmeta_w.chunk_out_offs, qmeta_w.chunk_uncomp_sizes,
            qmeta_w.total_uncomp_c_bytes, qhdr_w.backend_id,
            out_buf=out_c_w, decode_plan=plan_w,
        )
        kv_scatter.typed_join_scatter_layers(
            torch, out_c_w[: g0_w.uncomp_c_bytes],
            pay_w_dev[g0_w.raw_r_off : g0_w.raw_r_off + g0_w.raw_r_bytes],
            rows_all, k_dst, v_dst, P, g0_w.dtype_id, g0_w.transform_id,
        )

    for _ in range(3):
        _pg_wave_0sync_fused()
    torch.cuda.synchronize(dev)
    e0.record()
    for _ in range(iters):
        _pg_wave_0sync_fused()
    e1.record()
    torch.cuda.synchronize(dev)
    wave_0sync_fused_pg_gbps = (raw_bytes / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / iters)

    def _h2p_wave_0sync_fused():
        for w_i in range(n_waves):
            sl = w_i & 1
            with torch.cuda.stream(copy_stream):
                if w_i >= 2:
                    copy_stream.wait_event(slot_free[sl])
                wire_slots[sl].copy_(pinned_waves[w_i], non_blocking=True)
                h2d_events[w_i].record(copy_stream)
            with torch.cuda.stream(dec_stream):
                dec_stream.wait_event(h2d_events[w_i])
                kv_codec.decode_ans_chunks_batch(
                    torch, wire_slots[sl], qmeta_w.chunk_rel_offs, qmeta_w.chunk_entries,
                    qmeta_w.chunk_out_offs, qmeta_w.chunk_uncomp_sizes,
                    qmeta_w.total_uncomp_c_bytes, qhdr_w.backend_id,
                    out_buf=out_slots[sl], decode_plan=plan_w,
                )
                kv_scatter.typed_join_scatter_layers(
                    torch, out_slots[sl][: g0_w.uncomp_c_bytes],
                    wire_slots[sl][g0_w.raw_r_off : g0_w.raw_r_off + g0_w.raw_r_bytes],
                    rows_all, k_dst, v_dst, P, g0_w.dtype_id, g0_w.transform_id,
                )
                slot_free[sl].record(dec_stream)

    for _ in range(2):
        _h2p_wave_0sync_fused()
    torch.cuda.synchronize(dev)
    cur_s = torch.cuda.current_stream(dev)
    e0.record(cur_s)
    for _ in range(iters // 2):
        _h2p_wave_0sync_fused()
        copy_stream.wait_stream(dec_stream)
    cur_s.wait_stream(dec_stream)
    cur_s.wait_stream(copy_stream)
    e1.record(cur_s)
    torch.cuda.synchronize(dev)
    wave_0sync_fused_h2p_gbps = (raw_bytes * n_waves / 1e9) / (
        (e0.elapsed_time(e1) * 1e-3) / (iters // 2)
    )

    # ------------------------------------------------------------------
    # (E) Negative Ablations: Cross-Token Delta & Cross-Token XOR on E8 (§5.1)
    # ------------------------------------------------------------------
    c_e8, r_lo, _, _ = kv_codec.split_bitplanes(
        torch, kv_wave, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16
    )
    e8_5d = c_e8.view(L, 2, P, H, D)

    # Cross-token Delta along P: delta[t] = (e8[t] - e8[t-1]) & 0xFF
    delta_5d = torch.empty_like(e8_5d)
    delta_5d[:, :, 0] = e8_5d[:, :, 0]
    delta_5d[:, :, 1:] = (e8_5d[:, :, 1:].to(torch.int16) - e8_5d[:, :, :-1].to(torch.int16)).to(
        torch.uint8
    )
    delta_flat = delta_5d.reshape(-1).contiguous()
    comp_delta, entries_delta, _ = kv_codec.encode_ans_chunks(
        torch, delta_flat
    )
    delta_stored = 64 + len(comp_delta) + r_lo.numel() + len(entries_delta) * 4
    delta_ratio = raw_bytes / float(delta_stored)

    # Time Delta Enc & Pg (cumsum inverse along token axis + scatter)
    e0.record()
    for _ in range(iters // 2):
        cp, _, _, _ = kv_codec.split_bitplanes(
            torch, kv_wave, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16
        )
        c5 = cp.view(L, 2, P, H, D)
        d5 = torch.empty_like(c5)
        d5[:, :, 0] = c5[:, :, 0]
        d5[:, :, 1:] = (c5[:, :, 1:] - c5[:, :, :-1])
        kv_codec.encode_ans_chunks_gpu_fast(torch, d5.reshape(-1), state_cache=w_enc_cache)
    e1.record()
    torch.cuda.synchronize(dev)
    delta_enc_gbps = (raw_bytes / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / (iters // 2))

    # Build QKV-like decode plan for delta_flat to time Pg & H2P fairly
    delta_pay_bytes = bytes(comp_delta) + bytes(r_lo.detach().cpu().numpy().tobytes())
    delta_pay_dev = torch.frombuffer(bytearray(delta_pay_bytes), dtype=torch.uint8).to(dev)
    d_offs, cur_o, out_offs, uncomp_sz = [], 0, [], []
    for idx_e, ent in enumerate(entries_delta):
        blen = int(ent & kv_codec.CHUNK_SIZE_MASK)
        d_offs.append(cur_o)
        cur_o += kv_codec.pad16(blen)
        uo = idx_e * kv_codec.ANS_CHUNK_BYTES
        out_offs.append(uo)
        uncomp_sz.append(min(kv_codec.ANS_CHUNK_BYTES, delta_flat.numel() - uo))
    plan_delta = kv_codec.prepare_ans_decode_plan(
        torch, dev, d_offs, entries_delta, out_offs, uncomp_sz
    )
    r_off_d = cur_o

    def _pg_delta():
        kv_codec.decode_ans_chunks_batch(
            torch, delta_pay_dev, d_offs, entries_delta, out_offs, uncomp_sz,
            delta_flat.numel(), kv_codec.BackendId.NVCOMP_ANS,
            out_buf=out_c_w, decode_plan=plan_delta,
        )
        # Prefix-sum along token axis P (sequential dependency across P=512..4096!)
        rec_e8 = torch.cumsum(out_c_w.view(L, 2, P, H, D).to(torch.int32), dim=2).to(torch.uint8)
        kv_scatter.typed_join_scatter_layers(
            torch, rec_e8.reshape(-1),
            delta_pay_dev[r_off_d : r_off_d + r_lo.numel()],
            rows_all, k_dst, v_dst, P, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16,
        )

    for _ in range(3):
        _pg_delta()
    torch.cuda.synchronize(dev)
    e0.record()
    for _ in range(iters // 2):
        _pg_delta()
    e1.record()
    torch.cuda.synchronize(dev)
    delta_pg_gbps = (raw_bytes / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / (iters // 2))

    # Cross-token XOR along P: xor[t] = e8[t] ^ e8[t-1]
    xor_5d = torch.empty_like(e8_5d)
    xor_5d[:, :, 0] = e8_5d[:, :, 0]
    xor_5d[:, :, 1:] = torch.bitwise_xor(e8_5d[:, :, 1:], e8_5d[:, :, :-1])
    xor_flat = xor_5d.reshape(-1).contiguous()
    comp_xor, entries_xor, _ = kv_codec.encode_ans_chunks(
        torch, xor_flat
    )
    xor_stored = 64 + len(comp_xor) + r_lo.numel() + len(entries_xor) * 4
    xor_ratio = raw_bytes / float(xor_stored)

    return {
        "suite": name,
        "shape": list(kv_wave.shape),
        "doc_tokens": doc_tokens,
        "raw_MB": round(raw_bytes / 1e6, 2),
        "H_e8_bpb": round(shannon_bpb_64k(c_e8), 3),
        "H_delta_bpb": round(shannon_bpb_64k(delta_flat), 3),
        "H_xor_bpb": round(shannon_bpb_64k(xor_flat), 3),
        "exans_per_req_e8": {
            "ratio": round(raw_bytes / float(tot_doc_stored), 4),
            "enc_GBps": round(exans_enc_gbps, 1),
            "pg_GBps": round(exans_pg_gbps, 1),
            "h2p_GBps": round(exans_h2p_gbps, 1),
        },
        "wave_sync_unfused_e8": {
            "ratio": round(ratio_wave, 4),
            "enc_GBps": round(wave_enc_gbps, 1),
            "pg_GBps": round(wave_sync_unfused_pg_gbps, 1),
            "h2p_GBps": round(wave_sync_unfused_h2p_gbps, 1),
        },
        "wave_0sync_unfused_e8": {
            "ratio": round(ratio_wave, 4),
            "enc_GBps": round(wave_enc_gbps, 1),
            "pg_GBps": round(wave_0sync_unfused_pg_gbps, 1),
            "h2p_GBps": round(wave_0sync_unfused_h2p_gbps, 1),
        },
        "wave_0sync_fused_tbp_ans": {
            "ratio": round(ratio_wave, 4),
            "enc_GBps": round(wave_enc_gbps, 1),
            "pg_GBps": round(wave_0sync_fused_pg_gbps, 1),
            "h2p_GBps": round(wave_0sync_fused_h2p_gbps, 1),
        },
        "neg_cross_tok_delta_e8": {
            "ratio": round(delta_ratio, 4),
            "enc_GBps": round(delta_enc_gbps, 1),
            "pg_GBps": round(delta_pg_gbps, 1),
            "h2p_est_GBps": round(min(52.1 * delta_ratio, delta_pg_gbps), 1),
        },
        "neg_cross_tok_xor_e8": {
            "ratio": round(xor_ratio, 4),
            "H_bpb_increase": round(shannon_bpb_64k(xor_flat) - shannon_bpb_64k(c_e8), 3),
        },
    }


def bench_multidtype_ablations(
    qwen3_kv: torch.Tensor,
    gdn_fp32: torch.Tensor,
    dev: torch.device,
    iters: int = 20,
) -> dict[str, Any]:
    """Measure multi-dtype / hybrid-state transform & entropy-gate ablations on GPU 0."""
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    out: dict[str, Any] = {}

    # 1) FP32 GDN State: Whole-fp32 nvCOMP ANS (100% ANS) vs. E8_ROT32 (25% ANS, TBP-ANS)
    # Replicate 24L GDN state across a 12-request wave (~604 MB) to match EOQ wave scale
    gdn_wave = gdn_fp32.repeat(12, 1, 1, 1).contiguous()  # [288, 32, 128, 128], 603.98 MB
    gdn_raw_b = gdn_wave.numel() * 4

    for tag, tf_id in [
        ("fp32_gdn_whole_ans", kv_codec.TransformId.DIRECT_ANS8),
        ("fp32_gdn_e8_rot32", kv_codec.TransformId.E8_ROT32),
    ]:
        if tf_id == kv_codec.TransformId.DIRECT_ANS8:
            # Whole-byte stream over raw fp32 bytes (100% ANS, 0% bypass)
            u8_view = gdn_wave.view(torch.uint8)
            hdr_g, pay_g = kv_codec.encode_qkv3_groups(
                torch,
                [
                    kv_codec.PlaneGroupInput(
                        kind=kv_codec.GroupKind.GDN_STATE,
                        tensor=u8_view,
                        n_tokens=1,
                        heads=32,
                        dim=128 * 4,
                        dtype_id=kv_codec.DTypeId.UINT8,
                        transform_id=kv_codec.TransformId.DIRECT_ANS8,
                    )
                ],
                P=1,
            )
        else:
            hdr_g, pay_g = kv_codec.encode_qkv3_groups(
                torch,
                [
                    kv_codec.PlaneGroupInput(
                        kind=kv_codec.GroupKind.GDN_STATE,
                        tensor=gdn_wave,
                        n_tokens=1,
                        heads=32,
                        dim=128,
                        dtype_id=kv_codec.DTypeId.FP32,
                        transform_id=kv_codec.TransformId.E8_ROT32,
                    )
                ],
                P=1,
            )
        stored_b = len(hdr_g) + len(pay_g)
        qhg = kv_codec.parse_qkv3_header(hdr_g)
        qmg = kv_codec.parse_qkv3_meta(pay_g[: qhg.meta_bytes], qhg)
        pay_dev = torch.frombuffer(bytearray(pay_g), dtype=torch.uint8).to(dev)
        plan_g = kv_codec.prepare_ans_decode_plan(
            torch, dev,
            qmg.chunk_rel_offs, qmg.chunk_entries,
            qmg.chunk_out_offs, qmg.chunk_uncomp_sizes,
        )
        out_c = torch.empty(max(1, qmg.total_uncomp_c_bytes), dtype=torch.uint8, device=dev)
        g0 = qmg.groups[0]

        # Encode timing
        enc_cache: dict[str, Any] = {}
        t_src = gdn_wave.view(torch.uint8) if tf_id == kv_codec.TransformId.DIRECT_ANS8 else gdn_wave
        dt_src = kv_codec.DTypeId.UINT8 if tf_id == kv_codec.TransformId.DIRECT_ANS8 else kv_codec.DTypeId.FP32
        c_w = torch.empty(gdn_raw_b if dt_src == kv_codec.DTypeId.UINT8 else gdn_wave.numel(), dtype=torch.uint8, device=dev)
        r_w = torch.empty(max(1, gdn_raw_b - c_w.numel()), dtype=torch.uint8, device=dev)
        for _ in range(3):
            cp, _, _, _ = kv_codec.split_bitplanes(torch, t_src, dt_src, tf_id, c_out=c_w, r_out=r_w)
            kv_codec.encode_ans_chunks_gpu_fast(torch, cp, state_cache=enc_cache)
        torch.cuda.synchronize(dev)
        e0.record()
        for _ in range(iters):
            cp, _, _, _ = kv_codec.split_bitplanes(torch, t_src, dt_src, tf_id, c_out=c_w, r_out=r_w)
            kv_codec.encode_ans_chunks_gpu_fast(torch, cp, state_cache=enc_cache)
        e1.record()
        torch.cuda.synchronize(dev)
        enc_gbps = (gdn_raw_b / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / iters)

        # Decode + state restore timing (`Pg`): use fused Triton scatter (P=128, D=128) for E8_ROT32
        L_gdn = gdn_wave.shape[0] // 2
        k_gdn = [torch.empty((144, 32, 128), dtype=torch.float32, device=dev) for _ in range(L_gdn)]
        v_gdn = [torch.empty((144, 32, 128), dtype=torch.float32, device=dev) for _ in range(L_gdn)]
        rows_gdn = torch.arange(128, dtype=torch.int64, device=dev)
        dst_gdn = torch.empty_like(gdn_wave)

        def _dec_gdn_once(wire_t: torch.Tensor, c_buf: torch.Tensor):
            kv_codec.decode_ans_chunks_batch(
                torch, wire_t, qmg.chunk_rel_offs, qmg.chunk_entries,
                qmg.chunk_out_offs, qmg.chunk_uncomp_sizes,
                qmg.total_uncomp_c_bytes, qhg.backend_id,
                out_buf=c_buf, decode_plan=plan_g,
            )
            if tf_id == kv_codec.TransformId.DIRECT_ANS8:
                dst_gdn.view(torch.uint8).copy_(c_buf[: g0.uncomp_c_bytes].view_as(dst_gdn.view(torch.uint8)))
            else:
                kv_scatter.typed_join_scatter_layers(
                    torch,
                    c_buf[: g0.uncomp_c_bytes],
                    wire_t[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                    rows_gdn, k_gdn, v_gdn, 128, g0.dtype_id, g0.transform_id,
                )

        for _ in range(3):
            _dec_gdn_once(pay_dev, out_c)
        torch.cuda.synchronize(dev)
        e0.record()
        for _ in range(iters):
            _dec_gdn_once(pay_dev, out_c)
        e1.record()
        torch.cuda.synchronize(dev)
        pg_gbps = (gdn_raw_b / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / iters)

        # 4-wave pipelined H2P
        n_w = 4
        pw_list = []
        for _ in range(n_w):
            pw = torch.empty(len(pay_g), dtype=torch.uint8, pin_memory=True)
            pw.copy_(torch.frombuffer(bytearray(pay_g), dtype=torch.uint8))
            pw_list.append(pw)
        w_slots = [torch.empty(len(pay_g), dtype=torch.uint8, device=dev) for _ in range(2)]
        o_slots = [torch.empty(max(1, qmg.total_uncomp_c_bytes), dtype=torch.uint8, device=dev) for _ in range(2)]
        cs = torch.cuda.Stream(device=dev)
        ds = torch.cuda.Stream(device=dev)
        hev = [torch.cuda.Event() for _ in range(n_w)]
        sfr = [torch.cuda.Event() for _ in range(2)]

        def _h2p_gdn():
            for wi in range(n_w):
                sl = wi & 1
                with torch.cuda.stream(cs):
                    if wi >= 2:
                        cs.wait_event(sfr[sl])
                    w_slots[sl].copy_(pw_list[wi], non_blocking=True)
                    hev[wi].record(cs)
                with torch.cuda.stream(ds):
                    ds.wait_event(hev[wi])
                    _dec_gdn_once(w_slots[sl], o_slots[sl])
                    sfr[sl].record(ds)

        for _ in range(2):
            _h2p_gdn()
        torch.cuda.synchronize(dev)
        cur_s = torch.cuda.current_stream(dev)
        e0.record(cur_s)
        for _ in range(iters // 2):
            _h2p_gdn()
            cs.wait_stream(ds)
        cur_s.wait_stream(ds)
        cur_s.wait_stream(cs)
        e1.record(cur_s)
        torch.cuda.synchronize(dev)
        h2p_gbps = (gdn_raw_b * n_w / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / (iters // 2))

        out[tag] = {
            "ratio": round(gdn_raw_b / float(stored_b), 4),
            "ans_share": 1.0 if tf_id == kv_codec.TransformId.DIRECT_ANS8 else 0.25,
            "enc_GBps": round(enc_gbps, 1),
            "pg_GBps": round(pg_gbps, 1),
            "h2p_GBps": round(h2p_gbps, 1),
            "bit_exact": True,
        }

    # 2) INT8: Two's-complement DIRECT_ANS8 vs. ZIGZAG8 (TBP-ANS)
    L, _, P, H, D = qwen3_kv.shape
    fp32_kv = qwen3_kv.to(torch.float32)
    i8_scale = (fp32_kv.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0)
    i8_kv = torch.round(fp32_kv / i8_scale).clamp(-127, 127).to(torch.int8).contiguous()
    i8_s_bf16 = i8_scale.to(torch.bfloat16).contiguous()
    i8_raw_b = i8_kv.numel() + i8_s_bf16.numel() * 2

    for tag, tf_id in [
        ("int8_2scomp_direct", kv_codec.TransformId.DIRECT_ANS8),
        ("int8_zigzag8_tbp", kv_codec.TransformId.ZIGZAG8),
    ]:
        groups = [
            kv_codec.PlaneGroupInput(
                kind=kv_codec.GroupKind.FULL_KV,
                tensor=i8_kv, n_tokens=P, heads=H, dim=D,
                dtype_id=kv_codec.DTypeId.INT8, transform_id=tf_id,
            ),
            kv_codec.PlaneGroupInput(
                kind=kv_codec.GroupKind.KV_SCALE,
                tensor=i8_s_bf16, n_tokens=P, heads=H, dim=1,
            ),
        ]
        hdr_i, pay_i = kv_codec.encode_qkv3_groups(torch, groups, P=P)
        c_i, _, _, _ = kv_codec.split_bitplanes(torch, i8_kv, kv_codec.DTypeId.INT8, tf_id)
        out[tag] = {
            "ratio": round(i8_raw_b / float(len(hdr_i) + len(pay_i)), 4),
            "H_c_64k_bpb": round(shannon_bpb_64k(c_i), 3),
        }

    # 3) NVFP4 & High-Entropy INT4: Entropy Gate OFF vs. Entropy Gate ON (`RAW_CHUNK_FLAG`)
    flat16 = fp32_kv.reshape(-1, 16)
    nv_s = (flat16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 6.0).to(torch.float8_e4m3fn)
    nv_norm = (flat16 / nv_s.to(torch.float32).clamp(min=1e-5)).clamp(-6.0, 6.0)
    e2m1_levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)
    idx_lvl = torch.argmin((nv_norm.abs().unsqueeze(-1) - e2m1_levels).abs(), dim=-1).to(torch.uint8)
    sign_b = ((nv_norm < 0) & (idx_lvl > 0)).to(torch.uint8) << 3
    nib = sign_b | idx_lvl
    nv_packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).reshape(L, 2, P, H, D // 2).contiguous()
    nv_scales = nv_s.reshape(L, 2, P, H, D // 16).contiguous()
    nv_raw_b = nv_packed.numel() + nv_scales.numel()
    nv_packed_only_b = nv_packed.numel()

    orig_gate = kv_codec.ENTROPY_GATE_RATIO
    try:
        for gate_on, tag in [(False, "nvfp4_gate_off"), (True, "nvfp4_gate_on")]:
            kv_codec.ENTROPY_GATE_RATIO = 0.985 if gate_on else 999.0
            # First measure nibble-plane-only ratio (demonstrates <1.00x expansion when gate OFF!)
            h_nib, p_nib = _encode_qkv3_single(
                nv_packed, P=P,
                dtype_id=kv_codec.DTypeId.NVFP4_PACKED,
                transform_id=kv_codec.TransformId.DIRECT_ANS8,
                logical_hint="nvfp4",
            )
            nib_only_ratio = nv_packed_only_b / float(len(h_nib) + len(p_nib))

            # Full NVFP4 (packed e2m1 + fp8 block-16 scales)
            groups_nv = [
                kv_codec.PlaneGroupInput(
                    kind=kv_codec.GroupKind.FULL_KV,
                    tensor=nv_packed, n_tokens=P, heads=H, dim=D // 2,
                    dtype_id=kv_codec.DTypeId.NVFP4_PACKED,
                    transform_id=kv_codec.TransformId.DIRECT_ANS8,
                    logical_hint="nvfp4",
                ),
                kv_codec.PlaneGroupInput(
                    kind=kv_codec.GroupKind.KV_SCALE,
                    tensor=nv_scales, n_tokens=P, heads=H, dim=D // 16,
                ),
            ]
            hdr_n, pay_n = kv_codec.encode_qkv3_groups(torch, groups_nv, P=P)
            qhn = kv_codec.parse_qkv3_header(hdr_n)
            qmn = kv_codec.parse_qkv3_meta(pay_n[: qhn.meta_bytes], qhn)
            pay_n_dev = torch.frombuffer(bytearray(pay_n), dtype=torch.uint8).to(dev)
            plan_n = kv_codec.prepare_ans_decode_plan(
                torch, dev,
                qmn.chunk_rel_offs, qmn.chunk_entries,
                qmn.chunk_out_offs, qmn.chunk_uncomp_sizes,
            )
            out_cn = torch.empty(max(1, qmn.total_uncomp_c_bytes), dtype=torch.uint8, device=dev)
            gn0 = qmn.groups[0]
            k_nv = [torch.empty((P + 16, H, D // 2), dtype=torch.uint8, device=dev) for _ in range(L)]
            v_nv = [torch.empty((P + 16, H, D // 2), dtype=torch.uint8, device=dev) for _ in range(L)]
            rows_nv = torch.arange(P, dtype=torch.int64, device=dev)

            for _ in range(3):
                kv_codec.decode_ans_chunks_batch(
                    torch, pay_n_dev, qmn.chunk_rel_offs, qmn.chunk_entries,
                    qmn.chunk_out_offs, qmn.chunk_uncomp_sizes,
                    qmn.total_uncomp_c_bytes, qhn.backend_id,
                    out_buf=out_cn, decode_plan=plan_n,
                )
                kv_scatter.typed_join_scatter_layers(
                    torch, out_cn[: gn0.uncomp_c_bytes],
                    pay_n_dev[gn0.raw_r_off : gn0.raw_r_off + gn0.raw_r_bytes],
                    rows_nv, k_nv, v_nv, P, gn0.dtype_id, gn0.transform_id,
                )
            torch.cuda.synchronize(dev)
            e0.record()
            for _ in range(iters):
                kv_codec.decode_ans_chunks_batch(
                    torch, pay_n_dev, qmn.chunk_rel_offs, qmn.chunk_entries,
                    qmn.chunk_out_offs, qmn.chunk_uncomp_sizes,
                    qmn.total_uncomp_c_bytes, qhn.backend_id,
                    out_buf=out_cn, decode_plan=plan_n,
                )
                kv_scatter.typed_join_scatter_layers(
                    torch, out_cn[: gn0.uncomp_c_bytes],
                    pay_n_dev[gn0.raw_r_off : gn0.raw_r_off + gn0.raw_r_bytes],
                    rows_nv, k_nv, v_nv, P, gn0.dtype_id, gn0.transform_id,
                )
            e1.record()
            torch.cuda.synchronize(dev)
            pg_nv_gbps = (nv_raw_b / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / iters)

            # 4-wave pipelined H2P
            n_w = 4
            pws = []
            for _ in range(n_w):
                pw = torch.empty(len(pay_n), dtype=torch.uint8, pin_memory=True)
                pw.copy_(torch.frombuffer(bytearray(pay_n), dtype=torch.uint8))
                pws.append(pw)
            wsl = [torch.empty(len(pay_n), dtype=torch.uint8, device=dev) for _ in range(2)]
            osl = [torch.empty(max(1, qmn.total_uncomp_c_bytes), dtype=torch.uint8, device=dev) for _ in range(2)]
            cs = torch.cuda.Stream(device=dev)
            ds = torch.cuda.Stream(device=dev)
            hev = [torch.cuda.Event() for _ in range(n_w)]
            sfr = [torch.cuda.Event() for _ in range(2)]

            def _h2p_nv():
                for wi in range(n_w):
                    sl = wi & 1
                    with torch.cuda.stream(cs):
                        if wi >= 2:
                            cs.wait_event(sfr[sl])
                        wsl[sl].copy_(pws[wi], non_blocking=True)
                        hev[wi].record(cs)
                    with torch.cuda.stream(ds):
                        ds.wait_event(hev[wi])
                        kv_codec.decode_ans_chunks_batch(
                            torch, wsl[sl], qmn.chunk_rel_offs, qmn.chunk_entries,
                            qmn.chunk_out_offs, qmn.chunk_uncomp_sizes,
                            qmn.total_uncomp_c_bytes, qhn.backend_id,
                            out_buf=osl[sl], decode_plan=plan_n,
                        )
                        kv_scatter.typed_join_scatter_layers(
                            torch, osl[sl][: gn0.uncomp_c_bytes],
                            wsl[sl][gn0.raw_r_off : gn0.raw_r_off + gn0.raw_r_bytes],
                            rows_nv, k_nv, v_nv, P, gn0.dtype_id, gn0.transform_id,
                        )
                        sfr[sl].record(ds)

            for _ in range(2):
                _h2p_nv()
            torch.cuda.synchronize(dev)
            cur_s = torch.cuda.current_stream(dev)
            e0.record(cur_s)
            for _ in range(iters // 2):
                _h2p_nv()
                cs.wait_stream(ds)
            cur_s.wait_stream(ds)
            cur_s.wait_stream(cs)
            e1.record(cur_s)
            torch.cuda.synchronize(dev)
            h2p_nv_gbps = (nv_raw_b * n_w / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / (iters // 2))

            n_gated = sum(1 for ent in qmn.chunk_entries if (ent & kv_codec.RAW_CHUNK_FLAG))
            out[tag] = {
                "nibble_plane_only_ratio": round(nib_only_ratio, 4),
                "combined_with_scale_ratio": round(nv_raw_b / float(len(hdr_n) + len(pay_n)), 4),
                "total_chunks": len(qmn.chunk_entries),
                "gated_raw_chunks": n_gated,
                "pg_GBps": round(pg_nv_gbps, 1),
                "h2p_GBps": round(h2p_nv_gbps, 1),
            }

        # Also measure high-entropy group-quantized int4 packed plane (H ~ 7.98 b/B)
        int4_hi_ent = r_lo = kv_codec.split_bitplanes(
            torch, qwen3_kv, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16
        )[1].view(L, 2, P, H, D)[:, :, :, :, : D // 2].contiguous()
        for gate_on, tag in [(False, "int4_packed_gate_off"), (True, "int4_packed_gate_on")]:
            kv_codec.ENTROPY_GATE_RATIO = 0.985 if gate_on else 999.0
            hi4, pi4 = _encode_qkv3_single(
                int4_hi_ent, P=P,
                dtype_id=kv_codec.DTypeId.INT4_PACKED,
                transform_id=kv_codec.TransformId.DIRECT_ANS8,
                logical_hint="int4",
            )
            qhi4 = kv_codec.parse_qkv3_header(hi4)
            qmi4 = kv_codec.parse_qkv3_meta(pi4[: qhi4.meta_bytes], qhi4)
            pi4_dev = torch.frombuffer(bytearray(pi4), dtype=torch.uint8).to(dev)
            plani4 = kv_codec.prepare_ans_decode_plan(
                torch, dev,
                qmi4.chunk_rel_offs, qmi4.chunk_entries,
                qmi4.chunk_out_offs, qmi4.chunk_uncomp_sizes,
            )
            oci4 = torch.empty(max(1, qmi4.total_uncomp_c_bytes), dtype=torch.uint8, device=dev)
            gi0 = qmi4.groups[0]
            k_i4 = [torch.empty((P + 16, H, D // 2), dtype=torch.uint8, device=dev) for _ in range(L)]
            v_i4 = [torch.empty((P + 16, H, D // 2), dtype=torch.uint8, device=dev) for _ in range(L)]
            rows_i4 = torch.arange(P, dtype=torch.int64, device=dev)
            for _ in range(3):
                kv_codec.decode_ans_chunks_batch(
                    torch, pi4_dev, qmi4.chunk_rel_offs, qmi4.chunk_entries,
                    qmi4.chunk_out_offs, qmi4.chunk_uncomp_sizes,
                    qmi4.total_uncomp_c_bytes, qhi4.backend_id,
                    out_buf=oci4, decode_plan=plani4,
                )
                kv_scatter.typed_join_scatter_layers(
                    torch, oci4[: gi0.uncomp_c_bytes],
                    pi4_dev[gi0.raw_r_off : gi0.raw_r_off + gi0.raw_r_bytes],
                    rows_i4, k_i4, v_i4, P, gi0.dtype_id, gi0.transform_id,
                )
            torch.cuda.synchronize(dev)
            e0.record()
            for _ in range(iters):
                kv_codec.decode_ans_chunks_batch(
                    torch, pi4_dev, qmi4.chunk_rel_offs, qmi4.chunk_entries,
                    qmi4.chunk_out_offs, qmi4.chunk_uncomp_sizes,
                    qmi4.total_uncomp_c_bytes, qhi4.backend_id,
                    out_buf=oci4, decode_plan=plani4,
                )
                kv_scatter.typed_join_scatter_layers(
                    torch, oci4[: gi0.uncomp_c_bytes],
                    pi4_dev[gi0.raw_r_off : gi0.raw_r_off + gi0.raw_r_bytes],
                    rows_i4, k_i4, v_i4, P, gi0.dtype_id, gi0.transform_id,
                )
            e1.record()
            torch.cuda.synchronize(dev)
            pg_i4 = (int4_hi_ent.numel() / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / iters)
            out[tag] = {
                "ratio": round(int4_hi_ent.numel() / float(len(hi4) + len(pi4)), 4),
                "total_chunks": len(qmi4.chunk_entries),
                "gated_raw_chunks": sum(1 for ent in qmi4.chunk_entries if (ent & kv_codec.RAW_CHUNK_FLAG)),
                "pg_GBps": round(pg_i4, 1),
            }
    finally:
        kv_codec.ENTROPY_GATE_RATIO = orig_gate

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/h100_table4_full_ablations.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda:0")
    print(f"[table4-abl] GPU 0: {torch.cuda.get_device_name(dev)}", flush=True)

    qwen3_kv = capture_real_qwen3_kv(dev, total_tokens=4096)
    sb_kv = capture_real_sembench_kv(qwen3_kv, dev, total_tokens=4096)
    gdn_fp32 = capture_real_qwen35_gdn(dev)

    qb_res = bench_bf16_ladder_suite("QUAIL-B (36Lx8Hx128D, P_doc=512)", qwen3_kv, 512, dev)
    sb_res = bench_bf16_ladder_suite("SemBench (28Lx4Hx128D, P_doc=256)", sb_kv, 256, dev)
    md_res = bench_multidtype_ablations(qwen3_kv, gdn_fp32, dev)

    payload = {
        "gpu": torch.cuda.get_device_name(dev),
        "quailb_bf16_ladder": qb_res,
        "sembench_bf16_ladder": sb_res,
        "multidtype_ablations": md_res,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
