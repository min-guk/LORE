"""Turnkey CPU + GPU benchmark and empirical entropy/ratio profiler for LORE's
generalized Type-Aware Bit-Plane ANS (`TBP-ANS` / `QKV3`) codec across all
QUAIL-B / Quail model families and KV/state data types.

Features:
  1. Model Topology Audit: Enumerates every `ModelSpec` in `quail/specs/data/models`
     (`Qwen3`, `Qwen3.5/3.6/3.8` hybrid GDN, `DiffusionGemma` sliding+full,
     `LFM2` short-conv+attn, `Decision-2.0`, `Qwen3-Reranker`, `d1-2B` set-attn).
  2. Empirical Entropy & 64 KiB Framed ANS Ratio Evaluation across all dtypes:
     `bf16` (E8_ROT16), `fp16` (E5_HI16 & E5_PACK8), `fp8_e4m3fn` (E4X2_PAIR),
     `fp8_e5m2` (DIRECT_ANS8), `fp32` GDN state (E8_ROT32), `int8` (ZIGZAG8),
     `ue8m0` block scales, `nvfp4` (`e2m1` + group-16 `fp8` scale), `int4` (entropy-gated).
  3. CUDA GPU Throughput Benchmark (automatically runs when CUDA + libnvcomp.so.6
     are present): measures GPU Encode GB/s (`Enc`), Batched Wave ANS + Fused Triton
     Paged Scatter GB/s (`Pg`), and Pinned Host-to-Paged (`H2P`) GB/s.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from lore.core import kv_codec, kv_scatter


def shannon_entropy_bytes(u8_arr: np.ndarray, chunk_bytes: int = 65536) -> tuple[float, float]:
    """Return `(pooled_bits_per_byte, mean_chunk_bits_per_byte)`."""
    flat = np.asarray(u8_arr, dtype=np.uint8).reshape(-1)
    if flat.size == 0:
        return 0.0, 0.0
    counts = np.bincount(flat, minlength=256).astype(np.float64)
    p = counts[counts > 0] / float(flat.size)
    h_pool = float(-np.sum(p * np.log2(p)))

    total_b = 0.0
    for o in range(0, flat.size, chunk_bytes):
        sub = flat[o : o + chunk_bytes]
        c = np.bincount(sub, minlength=256).astype(np.float64)
        ps = c[c > 0] / float(sub.size)
        total_b += float(-np.sum(ps * np.log2(ps))) * sub.size
    return h_pool, total_b / float(flat.size)


def sample_calibrated_activation_fp32(
    num_elems: int,
    stats_json: str | None = None,
    seed: int = 2026,
) -> torch.Tensor:
    """Sample float32 post-RoPE KV scalars matching the empirical 26.95B QUAIL-B
    Qwen3-4B exponent PMF when `bf16_exact_29b_stats.json` is available (else
    heavy-tailed multi-head Gaussian mixture).
    """
    rng = np.random.RandomState(seed)
    if stats_json and os.path.isfile(stats_json):
        with open(stats_json) as f:
            data = json.load(f)
        e8_pmf = np.asarray(
            data["quail_b_qwen3_4b"]["pmf_256"]["e8_E8"], dtype=np.float64
        )
        e8_pmf = e8_pmf / e8_pmf.sum()
        # Sample correlated pairs (adjacent head channels share local scale ~65% of time)
        half = (num_elems + 1) // 2
        e0 = rng.choice(256, size=half, p=e8_pmf).astype(np.uint32)
        same_mask = rng.rand(half) < 0.45
        e1_indep = rng.choice(256, size=half, p=e8_pmf).astype(np.uint32)
        jitter = rng.choice([-1, 0, 1], size=half, p=[0.2, 0.6, 0.2])
        e1_corr = np.clip(e0.astype(np.int32) + jitter, 1, 254).astype(np.uint32)
        e1 = np.where(same_mask, e1_corr, e1_indep)
        exps = np.empty(2 * half, dtype=np.uint32)
        exps[0::2] = e0
        exps[1::2] = e1
        exps = exps[:num_elems]
        signs = rng.randint(0, 2, size=num_elems, dtype=np.uint32)
        mants = rng.randint(0, 1 << 23, size=num_elems, dtype=np.uint32)
        u32 = (signs << 31) | (exps << 23) | mants
        t = torch.from_numpy(u32.view(np.int32)).view(torch.float32)
        return torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0)

    # Fallback multi-scale channel distribution
    t = torch.randn(num_elems, dtype=torch.float32)
    ch_scales = torch.exp(torch.randn(128) * 0.55).repeat(num_elems // 128 + 1)[:num_elems]
    return t * ch_scales


def audit_model_tomls(models_dir: str) -> list[dict[str, Any]]:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore

    raw_specs: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob(os.path.join(models_dir, "*.toml"))):
        with open(p, "rb") as f:
            d = tomllib.load(f)
        raw_specs[d["name"]] = d

    resolved: list[dict[str, Any]] = []
    for name, d in sorted(raw_specs.items()):
        cur = dict(d)
        chain = [cur]
        while "base" in cur and cur["base"] in raw_specs:
            cur = raw_specs[cur["base"]]
            chain.append(cur)
        merged: dict[str, Any] = {}
        for item in reversed(chain):
            merged.update(item)
        kinds = merged.get("layer_kinds") or ["full_attention"] * int(merged["layers"])
        n_full = sum(1 for k in kinds if k == "full_attention")
        n_slide = sum(1 for k in kinds if k == "sliding_attention")
        n_gdn = sum(1 for k in kinds if k == "gated_delta_net")
        n_sconv = sum(1 for k in kinds if k == "short_conv")
        reuses = merged.get("attention_mask", "causal") != "set"
        resolved.append(
            dict(
                name=name,
                arch=merged.get("arch", "qwen3"),
                weight_precision=merged.get("weight_precision", "fp8"),
                mlp_weight_precision=merged.get("mlp_weight_precision"),
                kv_bytes=float(merged.get("kv_bytes", 2.0)),
                layers=int(merged["layers"]),
                full_attn_layers=n_full,
                sliding_attn_layers=n_slide,
                gdn_layers=n_gdn,
                short_conv_layers=n_sconv,
                sliding_window=int(merged.get("sliding_window", 0)),
                heterogeneous_heads=bool(merged.get("full_num_kv_heads", 0)),
                reuses_kv=reuses,
            )
        )
    return resolved


def benchmark_all_dtypes(
    stats_json: str | None,
    *,
    L: int = 16,
    P: int = 1024,
    H: int = 8,
    D: int = 128,
) -> list[dict[str, Any]]:
    use_cuda = torch.cuda.is_available() and kv_codec.get_nvcomp_ans_api() is not None
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    total_elems = L * 2 * P * H * D
    fp32_src = sample_calibrated_activation_fp32(total_elems, stats_json=stats_json).view(
        L, 2, P, H, D
    )

    # Build realistic tensors for every KV / state dtype
    cases: list[tuple[str, torch.Tensor, int | None, int | None, str | None, torch.Tensor | None]] = [
        ("bf16 (E8_ROT16)", fp32_src.to(torch.bfloat16), kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16, None, None),
        ("fp16 (E5_HI16)", fp32_src.clamp(-65500, 65500).to(torch.float16), kv_codec.DTypeId.FP16, kv_codec.TransformId.E5_HI16, None, None),
        ("fp16 (E5_PACK8)", fp32_src.clamp(-65500, 65500).to(torch.float16), kv_codec.DTypeId.FP16, kv_codec.TransformId.E5_PACK8, None, None),
    ]

    # Native FP8 E4M3 KV (per-head static/dynamic scale mapping activation std to FP8 sweet spot)
    fp8_s_e4 = (fp32_src.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-5) / 240.0)
    fp8_e4 = (fp32_src / fp8_s_e4).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    cases.append(
        ("fp8_e4m3fn (E4X2_PAIR)", fp8_e4, kv_codec.DTypeId.FP8_E4M3, kv_codec.TransformId.E4X2_PAIR, None, fp8_s_e4)
    )
    cases.append(
        ("fp8_e4m3fn (DIRECT_ANS8)", fp8_e4, kv_codec.DTypeId.FP8_E4M3, kv_codec.TransformId.DIRECT_ANS8, None, fp8_s_e4)
    )

    # Native FP8 E5M2 KV
    fp8_e5 = fp32_src.clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
    cases.append(
        ("fp8_e5m2 (DIRECT_ANS8)", fp8_e5, kv_codec.DTypeId.FP8_E5M2, kv_codec.TransformId.DIRECT_ANS8, None, None)
    )

    # FP32 GDN recurrent state [48, 32, 128, 128] (or matched size)
    gdn_fp32 = (fp32_src.view(L * 2, H, P, D) * 0.12).contiguous()
    cases.append(
        ("fp32 GDN state (E8_ROT32)", gdn_fp32, kv_codec.DTypeId.FP32, kv_codec.TransformId.E8_ROT32, None, None)
    )

    # INT8 per-token-head quantized KV + bf16 scale
    i8_scale = (fp32_src.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0)
    i8_kv = torch.round(fp32_src / i8_scale).clamp(-127, 127).to(torch.int8)
    cases.append(
        ("int8 KV (ZIGZAG8 + scale)", i8_kv, kv_codec.DTypeId.INT8, kv_codec.TransformId.ZIGZAG8, None, i8_scale.to(torch.bfloat16))
    )

    # NVFP4 (group-16 E2M1 + fp8_e4m3 block scales)
    flat16 = fp32_src.reshape(-1, 16)
    nv_s = (flat16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 6.0).to(torch.float8_e4m3fn)
    nv_norm = (flat16 / nv_s.to(torch.float32).clamp(min=1e-5)).clamp(-6.0, 6.0)
    # Map to nearest IEEE-like E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    e2m1_levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    idx_lvl = torch.argmin((nv_norm.abs().unsqueeze(-1) - e2m1_levels).abs(), dim=-1).to(torch.uint8)
    sign_b = ((nv_norm < 0) & (idx_lvl > 0)).to(torch.uint8) << 3
    nib = sign_b | idx_lvl
    nv_packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).reshape(L, 2, P, H, D // 2).contiguous()
    nv_scales = nv_s.reshape(L, 2, P, H, D // 16).contiguous()
    cases.append(
        ("nvfp4 KV (e2m1 + fp8 scale)", nv_packed, kv_codec.DTypeId.NVFP4_PACKED, kv_codec.TransformId.DIRECT_ANS8, "nvfp4", nv_scales)
    )

    results: list[dict[str, Any]] = []
    for label, tensor_cpu, dt_id, tf_id, hint, scale_cpu in cases:
        t_in = tensor_cpu.to(dev)
        s_in = scale_cpu.to(dev) if scale_cpu is not None else None

        c_u8, r_u8, used_dt, used_tf = kv_codec.split_bitplanes(
            torch, t_in, dt_id, tf_id, logical_hint=hint
        )
        _, h_c_64k = shannon_entropy_bytes(c_u8.detach().cpu().numpy(), 65536)
        _, h_r_64k = shannon_entropy_bytes(r_u8.detach().cpu().numpy(), 65536)

        groups = [
            kv_codec.PlaneGroupInput(
                kind=(
                    kv_codec.GroupKind.GDN_STATE
                    if "GDN" in label
                    else kv_codec.GroupKind.FULL_KV
                ),
                tensor=t_in,
                n_tokens=1 if "GDN" in label else P,
                heads=H,
                dim=int(t_in.shape[-1]),
                dtype_id=used_dt,
                transform_id=used_tf,
                logical_hint=hint,
            )
        ]
        if s_in is not None:
            groups.append(
                kv_codec.PlaneGroupInput(
                    kind=kv_codec.GroupKind.KV_SCALE,
                    tensor=s_in,
                    n_tokens=int(s_in.shape[2]) if s_in.ndim == 5 else 1,
                    heads=int(s_in.shape[3]) if s_in.ndim == 5 else 0,
                    dim=int(s_in.shape[4]) if s_in.ndim == 5 else 0,
                )
            )

        raw_bytes = t_in.numel() * t_in.element_size() + (
            s_in.numel() * s_in.element_size() if s_in is not None else 0
        )
        logical_vals = (
            t_in.numel() * 2 if used_dt == kv_codec.DTypeId.NVFP4_PACKED else t_in.numel()
        )

        if use_cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        hdr64, payload = kv_codec.encode_qkv3_groups(torch, groups, P=P)
        if use_cuda:
            torch.cuda.synchronize(dev)
        enc_s = max(time.perf_counter() - t0, 1e-9)

        stored_bytes = len(hdr64) + len(payload)
        ratio = raw_bytes / float(stored_bytes)
        bits_per_val = (stored_bytes * 8.0) / float(logical_vals)
        raw_bits_per_val = (raw_bytes * 8.0) / float(logical_vals)

        qhdr = kv_codec.parse_qkv3_header(hdr64)
        qmeta = kv_codec.parse_qkv3_meta(payload[: qhdr.meta_bytes], qhdr)
        pay_dev = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(dev)

        if use_cuda:
            # 1) Measure pure GPU Encode throughput (`Enc GB/s`: GPU split_bitplanes + nvCOMP ANS)
            enc_cache: dict[str, Any] = {}
            c_work = torch.empty(max(1, int(c_u8.numel())), dtype=torch.uint8, device=dev)
            r_work = torch.empty(max(1, int(r_u8.numel())), dtype=torch.uint8, device=dev)
            iters = 20
            e_start = torch.cuda.Event(enable_timing=True)
            e_end = torch.cuda.Event(enable_timing=True)

            def _gpu_encode_once():
                c_p, _, _, _ = kv_codec.split_bitplanes(
                    torch, t_in, used_dt, used_tf, logical_hint=hint, c_out=c_work, r_out=r_work
                )
                if c_p.numel() > 0:
                    kv_codec.encode_ans_chunks_gpu_fast(torch, c_p, state_cache=enc_cache)
                if s_in is not None:
                    cs_p, _, _, _ = kv_codec.split_bitplanes(torch, s_in)
                    if cs_p.numel() > 0:
                        kv_codec.encode_ans_chunks_gpu_fast(torch, cs_p, state_cache=enc_cache)

            for _ in range(3):
                _gpu_encode_once()
            torch.cuda.synchronize(dev)
            e_start.record()
            for _ in range(iters):
                _gpu_encode_once()
            e_end.record()
            torch.cuda.synchronize(dev)
            gpu_enc_s = (e_start.elapsed_time(e_end) * 1e-3) / iters

            # 2) Warmup & time GPU wave decode + fused Triton paged scatter (`Pg` & `H2P`)
            decoded = kv_codec.decode_qkv3_groups(torch, pay_dev, qhdr, qmeta)
            dec_plan = kv_codec.prepare_ans_decode_plan(
                torch, dev,
                qmeta.chunk_rel_offs, qmeta.chunk_entries,
                qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
            )
            out_c = torch.empty(max(1, qmeta.total_uncomp_c_bytes), dtype=torch.uint8, device=dev)
            torch.cuda.synchronize(dev)

            if "GDN" not in label and used_tf != kv_codec.TransformId.E5_PACK8:
                k_dst = [
                    torch.empty((P + 16, H, t_in.shape[-1]), dtype=t_in.dtype, device=dev)
                    for _ in range(L)
                ]
                v_dst = [
                    torch.empty((P + 16, H, t_in.shape[-1]), dtype=t_in.dtype, device=dev)
                    for _ in range(L)
                ]
                rows_gpu = torch.arange(P, dtype=torch.int64, device=dev)
                g0 = qmeta.groups[0]
                for _ in range(3):
                    kv_codec.decode_ans_chunks_batch(
                        torch, pay_dev, qmeta.chunk_rel_offs, qmeta.chunk_entries,
                        qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                        qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                        out_buf=out_c, decode_plan=dec_plan,
                    )
                    kv_scatter.typed_join_scatter_layers(
                        torch, out_c[: g0.uncomp_c_bytes],
                        pay_dev[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                        rows_gpu, k_dst, v_dst, P, g0.dtype_id, g0.transform_id,
                    )
                torch.cuda.synchronize(dev)

                e_start.record()
                for _ in range(iters):
                    kv_codec.decode_ans_chunks_batch(
                        torch, pay_dev, qmeta.chunk_rel_offs, qmeta.chunk_entries,
                        qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                        qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                        out_buf=out_c, decode_plan=dec_plan,
                    )
                    kv_scatter.typed_join_scatter_layers(
                        torch, out_c[: g0.uncomp_c_bytes],
                        pay_dev[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                        rows_gpu, k_dst, v_dst, P, g0.dtype_id, g0.transform_id,
                    )
                e_end.record()
                torch.cuda.synchronize(dev)
                pg_s = (e_start.elapsed_time(e_end) * 1e-3) / iters

                # Pinned Host -> PCIe H2D -> Batched GPU ANS -> Fused Triton Scatter (`H2P`)
                # Measure pipelined 4-subwave EOQ execution (J2 copy stream + J3 decode/scatter stream)
                n_waves = 4
                pinned_waves = []
                for _ in range(n_waves):
                    pw = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
                    pw.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
                    pinned_waves.append(pw)
                wire_slots = [
                    torch.empty(len(payload), dtype=torch.uint8, device=dev)
                    for _ in range(2)
                ]
                out_slots = [
                    torch.empty(max(1, qmeta.total_uncomp_c_bytes), dtype=torch.uint8, device=dev)
                    for _ in range(2)
                ]
                copy_stream = torch.cuda.Stream(device=dev)
                dec_stream = torch.cuda.Stream(device=dev)
                h2d_events = [torch.cuda.Event() for _ in range(n_waves)]
                slot_free = [torch.cuda.Event() for _ in range(2)]

                def _run_eoq_waves():
                    for w_idx in range(n_waves):
                        sl = w_idx & 1
                        with torch.cuda.stream(copy_stream):
                            if w_idx >= 2:
                                copy_stream.wait_event(slot_free[sl])
                            wire_slots[sl].copy_(pinned_waves[w_idx], non_blocking=True)
                            h2d_events[w_idx].record(copy_stream)
                        with torch.cuda.stream(dec_stream):
                            dec_stream.wait_event(h2d_events[w_idx])
                            kv_codec.decode_ans_chunks_batch(
                                torch, wire_slots[sl],
                                qmeta.chunk_rel_offs, qmeta.chunk_entries,
                                qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                                qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                                out_buf=out_slots[sl], decode_plan=dec_plan,
                            )
                            kv_scatter.typed_join_scatter_layers(
                                torch, out_slots[sl][: g0.uncomp_c_bytes],
                                wire_slots[sl][g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                                rows_gpu, k_dst, v_dst, P, g0.dtype_id, g0.transform_id,
                            )
                            slot_free[sl].record(dec_stream)

                _run_eoq_waves()
                torch.cuda.synchronize(dev)
                t_w0 = time.perf_counter()
                wave_reps = 5
                for _ in range(wave_reps):
                    _run_eoq_waves()
                torch.cuda.synchronize(dev)
                h2p_s = ((time.perf_counter() - t_w0) / wave_reps) / n_waves
            else:
                # GDN fp32 state or E5_PACK8 state restore
                g0 = qmeta.groups[0]
                for _ in range(3):
                    kv_codec.decode_ans_chunks_batch(
                        torch, pay_dev, qmeta.chunk_rel_offs, qmeta.chunk_entries,
                        qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                        qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                        out_buf=out_c, decode_plan=dec_plan,
                    )
                    kv_codec.recombine_bitplanes(
                        torch,
                        out_c[: g0.uncomp_c_bytes],
                        pay_dev[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                        g0.dtype_id, g0.transform_id, t_in.shape,
                    )
                torch.cuda.synchronize(dev)
                e_start.record()
                for _ in range(iters):
                    kv_codec.decode_ans_chunks_batch(
                        torch, pay_dev, qmeta.chunk_rel_offs, qmeta.chunk_entries,
                        qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                        qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                        out_buf=out_c, decode_plan=dec_plan,
                    )
                    kv_codec.recombine_bitplanes(
                        torch,
                        out_c[: g0.uncomp_c_bytes],
                        pay_dev[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                        g0.dtype_id, g0.transform_id, t_in.shape,
                    )
                e_end.record()
                torch.cuda.synchronize(dev)
                pg_s = (e_start.elapsed_time(e_end) * 1e-3) / iters

                pinned = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
                pinned.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
                wire_gpu = torch.empty(len(payload), dtype=torch.uint8, device=dev)
                torch.cuda.synchronize(dev)
                e_start.record()
                for _ in range(iters):
                    wire_gpu.copy_(pinned, non_blocking=True)
                    kv_codec.decode_ans_chunks_batch(
                        torch, wire_gpu, qmeta.chunk_rel_offs, qmeta.chunk_entries,
                        qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                        qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                        out_buf=out_c, decode_plan=dec_plan,
                    )
                    kv_codec.recombine_bitplanes(
                        torch,
                        out_c[: g0.uncomp_c_bytes],
                        wire_gpu[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                        g0.dtype_id, g0.transform_id, t_in.shape,
                    )
                e_end.record()
                torch.cuda.synchronize(dev)
                h2p_s = (e_start.elapsed_time(e_end) * 1e-3) / iters

            pg_gbps = (raw_bytes / 1e9) / max(pg_s, 1e-12)
            h2p_gbps = (raw_bytes / 1e9) / max(h2p_s, 1e-12)
            enc_gbps = (raw_bytes / 1e9) / max(gpu_enc_s, 1e-12)
        else:
            t_d0 = time.perf_counter()
            decoded = kv_codec.decode_qkv3_groups(torch, pay_dev, qhdr, qmeta)
            dec_s = max(time.perf_counter() - t_d0, 1e-9)
            enc_gbps = (raw_bytes / 1e9) / enc_s
            pg_gbps = (raw_bytes / 1e9) / dec_s
            h2p_gbps = 0.0

        exact_ok = torch.equal(
            kv_codec.view_as_uint8(torch, t_in),
            kv_codec.view_as_uint8(torch, decoded[0][1]),
        )
        if s_in is not None:
            exact_ok = exact_ok and torch.equal(
                kv_codec.view_as_uint8(torch, s_in),
                kv_codec.view_as_uint8(torch, decoded[1][1]),
            )
        if not exact_ok:
            raise RuntimeError(f"Bit-exact mismatch on {label}!")

        ans_share = float(c_u8.numel()) / max(1.0, float(raw_bytes))
        raw_chunk_cnt = sum(1 for e in qmeta.chunk_entries if (e & kv_codec.RAW_CHUNK_FLAG))
        results.append(
            dict(
                label=label,
                device=str(dev),
                backend=("nvcomp_gpu_ans" if qhdr.backend_id == 0 else "cpu_c++_rans"),
                raw_bytes=raw_bytes,
                stored_bytes=stored_bytes,
                raw_bits_per_val=round(raw_bits_per_val, 3),
                stored_bits_per_val=round(bits_per_val, 3),
                compression_ratio=round(ratio, 4),
                ans_byte_share=round(ans_share, 4),
                H_c_64k_bpb=round(h_c_64k, 3),
                H_r_64k_bpb=round(h_r_64k, 3),
                total_chunks=len(qmeta.chunk_entries),
                entropy_gated_raw_chunks=raw_chunk_cnt,
                enc_GBps=round(enc_gbps, 2),
                cpu_decode_GBps=None if use_cuda else round(pg_gbps, 2),
                pg_GBps=round(pg_gbps, 2) if use_cuda else None,
                h2p_GBps=round(h2p_gbps, 2) if use_cuda else None,
                bit_exact=True,
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stats-json",
        required=True,
    )
    parser.add_argument(
        "--models-dir",
        default=None,
    )
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if not Path(args.stats_json).is_file():
        parser.error("Provide paper data/bf16_exact_29b_stats.json")
    models = audit_model_tomls(args.models_dir) if args.models_dir else []
    bench = benchmark_all_dtypes(
        args.stats_json, L=args.layers, P=args.tokens
    )

    print(f"=== Quail / QUAIL-B Model Specs Audited: {len(models)} models ===")
    by_arch: dict[str, list[str]] = {}
    for m in models:
        tag = (
            f"{m['name']} [w={m['weight_precision']}"
            + (f"/{m['mlp_weight_precision']}" if m["mlp_weight_precision"] else "")
            + f", full={m['full_attn_layers']}, slide={m['sliding_attn_layers']}, "
            f"gdn={m['gdn_layers']}, sconv={m['short_conv_layers']}, reuse={m['reuses_kv']}]"
        )
        by_arch.setdefault(m["arch"], []).append(tag)
    for arch, items in sorted(by_arch.items()):
        print(f"  * {arch} ({len(items)}): {', '.join(items[:3])}" + (" ..." if len(items) > 3 else ""))

    print("\n=== Multi-Dtype TBP-ANS (`QKV3`) Empirical Compression & Bit-Exact Verification ===")
    decode_label = "Pg GB/s" if bench[0]["pg_GBps"] is not None else "CPU GB/s"
    print(f"{'Format / Transform':30s} | {'ANS%':>5s} | {'H_64K(C)':>8s} | {'Bits/Val':>11s} | {'Ratio':>7s} | {'Exact':>5s} | {'Enc GB/s':>8s} | {decode_label:>8s} | {'H2P GB/s':>8s}")
    print("-" * 113)
    for r in bench:
        decode_rate = r["pg_GBps"] if r["pg_GBps"] is not None else r["cpu_decode_GBps"]
        h2p = f"{r['h2p_GBps']:.2f}" if r["h2p_GBps"] is not None else "n/a"
        bpv_str = f"{r['stored_bits_per_val']:.2f}/{r['raw_bits_per_val']:.1f}"
        print(
            f"{r['label']:30s} | {100*r['ans_byte_share']:4.0f}% | {r['H_c_64k_bpb']:7.2f}b | "
            f"{bpv_str:>11s} | {r['compression_ratio']:6.3f}x | {'PASS':>5s} | "
            f"{r['enc_GBps']:8.2f} | {decode_rate:8.2f} | {h2p:>8s}"
        )

    payload = dict(source="sampled_exponent_distribution", layers=args.layers,
                   tokens=args.tokens, models_audited=models, codec_benchmarks=bench)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.out}")


if __name__ == "__main__":
    main()
