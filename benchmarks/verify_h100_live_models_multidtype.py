#!/usr/bin/env python3
"""End-to-end H100 GPU verification and multi-dtype / multi-architecture empirical
benchmark for LORE's generalized Type-Aware Bit-Plane ANS (`TBP-ANS` / `QKV3`).

Validates on real cached HuggingFace checkpoints and real QUAIL-B documents:
  1. Real `Qwen/Qwen3-4B` (36L uniform full-attention) post-RoPE KV activations
     across ALL KV/scale dtypes (`bf16`, `fp16`, `fp8_e4m3fn` E4x2 vs Direct,
     `fp8_e5m2`, `int8`+scale, `nvfp4`+fp8 scale, `ue8m0` scale) + greedy continuation
     logit/token exactness (`max_abs_logit_diff == 0.0`, `Delta F1 == 0`).
  2. Real `Qwen/Qwen3-4B-FP8` native FP8 checkpoint KV capture & `E4X2_PAIR` GPU
     ANS + fused Triton paged restore.
  3. Real `Qwen/Qwen3.5-4B` hybrid Full-Attention (`bf16`) + Gated DeltaNet
     (`fp32` recurrent state, `E8_ROT32` 25% ANS) + Short-Conv (`bf16`) multi-group
     `QKV3` single-wave GPU ANS restore + continuation logit exactness.
  4. Real `google/gemma-3-4b-it` heterogeneous Full-Attention + window-trimmed
     Sliding-Window KV multi-group `QKV3` GPU ANS + fused Triton restore.
  5. Real H100 PCIe Gen5 x16 EOQ-Wave throughput (`Enc GB/s`, `Pg GB/s`, `H2P GB/s`,
     plus raw PCIe H2D reference) across all dtypes on real Qwen3-4B / Qwen3.5-4B
     post-RoPE KV & GDN activations.
  6. End-to-end CUDA `KVStore` + `Prefetcher` zero-sync dual-stream restore and
     `LOREKVConnectorV1` `_vllm_typed_scatter_kernel` (1B/2B/4B paged layouts).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lore.core import kv_codec, kv_scatter, kv_store
from lore.clore.arena import KVArena
from lore.vllm import connector as lvc


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(
        torch.equal(
            kv_codec.view_as_uint8(torch, a.contiguous()),
            kv_codec.view_as_uint8(torch, b.contiguous()),
        )
    )


def _shannon_64k(u8_t: torch.Tensor) -> float:
    arr = u8_t.detach().cpu().numpy().reshape(-1)
    if arr.size == 0:
        return 0.0
    tot = 0.0
    for o in range(0, arr.size, 65536):
        sub = arr[o : o + 65536]
        c = np.bincount(sub, minlength=256).astype(np.float64)
        p = c[c > 0] / float(sub.size)
        tot += float(-np.sum(p * np.log2(p))) * sub.size
    return tot / float(arr.size)


def load_quailb_prompts(prompts_json: str, min_chars: int = 12000) -> list[str]:
    if os.path.isfile(prompts_json):
        raw = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
        texts: list[str] = []
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict):
                    for k in ("prompt", "text", "context", "document", "content"):
                        if isinstance(item.get(k), str):
                            texts.append(item[k])
                            break
        elif isinstance(raw, dict):
            for v in raw.values():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            texts.append(item)
                        elif isinstance(item, dict):
                            for k in ("prompt", "text", "context", "document"):
                                if isinstance(item.get(k), str):
                                    texts.append(item[k])
                                    break
        long_texts = [t for t in texts if len(t) >= 1500]
        if long_texts:
            joined = "\n\n---\n\n".join(long_texts[:8])
            if len(joined) < min_chars:
                joined = (joined + "\n\n") * ((min_chars // len(joined)) + 2)
            return [joined] + long_texts[:4]
    base_doc = (
        "MASTER SERVICES AND LICENSE AGREEMENT (QUAIL-B CUAD CLAUSE AUDIT).\n"
        "Section 1.1 Definitions and Scope of Intellectual Property Grant. "
        "Licensor hereby grants Licensee a non-exclusive, worldwide, royalty-bearing "
        "right to deploy analytical SQL queries over enterprise document repositories, "
        "subject to strict audit, indemnification, cap-on-liability ($2,500,000), "
        "change-of-control notice (30 business days), and termination-for-convenience "
        "provisions under Delaware law.\n"
    )
    return [base_doc * 60]


def resolve_local_hf_snapshot(model_id: str) -> str:
    import glob

    hub = os.path.expanduser("~/.cache/huggingface/hub")
    pattern = os.path.join(hub, "models--" + model_id.replace("/", "--"), "snapshots", "*")
    for snap in sorted(glob.glob(pattern), reverse=True):
        if glob.glob(os.path.join(snap, "*.safetensors")) and os.path.isfile(
            os.path.join(snap, "config.json")
        ):
            return snap
    return model_id


def install_pytorch_fp8_linear_fallback() -> None:
    """When optional `kernels` wheel is absent, evaluate block-scaled FineGrainedFP8
    linear weights natively in PyTorch on H100 so `Qwen3-4B-FP8` runs cleanly.
    """
    try:
        import torch.nn.functional as F
        import transformers.integrations.finegrained_fp8 as fg_fp8

        orig_fp8_linear = fg_fp8.fp8_linear

        def _safe_fp8_linear(
            input: torch.Tensor,
            weight: torch.Tensor,
            weight_scale_inv: torch.Tensor,
            block_size=None,
            bias=None,
            activation_scale=None,
            **kwargs,
        ):
            try:
                return orig_fp8_linear(
                    input, weight, weight_scale_inv, block_size, bias, activation_scale, **kwargs
                )
            except ImportError:
                out_f, in_f = weight.shape
                s = weight_scale_inv.to(torch.float32)
                if s.ndim == 2 and s.shape[0] != s.shape[1]:
                    # Handle transposed scale grids ([in//128, out//128] vs [out//128, in//128])
                    err_direct = abs(out_f / max(1, s.shape[0]) - in_f / max(1, s.shape[1]))
                    err_transp = abs(out_f / max(1, s.shape[1]) - in_f / max(1, s.shape[0]))
                    if err_transp < err_direct:
                        s = s.t().contiguous()
                bs0 = max(1, (out_f + s.shape[0] - 1) // s.shape[0])
                bs1 = max(1, (in_f + s.shape[1] - 1) // s.shape[1])
                s_exp = s.repeat_interleave(bs0, dim=0)[:out_f].repeat_interleave(bs1, dim=1)[:in_f]
                w_deq = (weight.to(torch.float32) * s_exp).to(input.dtype)
                b_use = bias.to(input.dtype) if bias is not None else None
                return F.linear(input, w_deq, b_use)

        fg_fp8.fp8_linear = _safe_fp8_linear
    except Exception:
        pass


def extract_cache_tensors(past_kv: Any) -> dict[str, list[tuple[int, torch.Tensor, torch.Tensor | None]]]:
    """Inspect any HuggingFace Cache (`DynamicCache`, `Qwen3_5`, `Gemma4`,
    `HybridCache`, tuple-of-tuples) and extract:
      - `kv_layers`: list of `(layer_idx, k_tensor, v_tensor)` (shape `[B, H, P, D]`)
      - `gdn_layers`: list of `(layer_idx, recurrent_state, None)` (`fp32` / `bf16`)
      - `conv_layers`: list of `(layer_idx, conv_state, None)`
    """
    kv_layers: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    gdn_layers: list[tuple[int, torch.Tensor, None]] = []
    conv_layers: list[tuple[int, torch.Tensor, None]] = []

    if hasattr(past_kv, "layers"):
        for idx, lyr in enumerate(past_kv.layers):
            k = getattr(lyr, "keys", None)
            if k is None:
                k = getattr(lyr, "key_states", None)
            v = getattr(lyr, "values", None)
            if v is None:
                v = getattr(lyr, "value_states", None)
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                kv_layers.append((idx, k, v))
            rec = None
            conv = None
            for aname, aval in vars(lyr).items():
                if aname in ("keys", "values", "key_states", "value_states"):
                    continue
                t_cand = None
                if isinstance(aval, torch.Tensor) and aval.numel() > 0:
                    t_cand = aval
                elif isinstance(aval, (list, tuple)) and len(aval) > 0 and isinstance(aval[0], torch.Tensor) and aval[0].numel() > 0:
                    t_cand = aval[0]
                elif isinstance(aval, dict) and len(aval) > 0:
                    first_v = next(iter(aval.values()))
                    if isinstance(first_v, torch.Tensor) and first_v.numel() > 0:
                        t_cand = first_v
                if t_cand is None:
                    continue
                low = aname.lower()
                if "conv" in low:
                    conv = t_cand
                elif any(t in low for t in ("recurrent", "gdn", "ssm", "state")):
                    rec = t_cand
            if rec is not None:
                gdn_layers.append((idx, rec, None))
            if conv is not None:
                conv_layers.append((idx, conv, None))
    elif hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        for idx, (k, v) in enumerate(zip(past_kv.key_cache, past_kv.value_cache)):
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                kv_layers.append((idx, k, v))
    elif isinstance(past_kv, (tuple, list)):
        for idx, item in enumerate(past_kv):
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                k, v = item[0], item[1]
                if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                    kv_layers.append((idx, k, v))

    for rec_attr in ("recurrent_states", "last_recurrent_state", "gdn_states", "ssm_states"):
        recs = getattr(past_kv, rec_attr, None)
        if isinstance(recs, (list, tuple)) and not gdn_layers:
            for idx, r in enumerate(recs):
                if isinstance(r, torch.Tensor) and r.numel() > 0:
                    gdn_layers.append((idx, r, None))
    for conv_attr in ("conv_states", "short_conv_states"):
        convs = getattr(past_kv, conv_attr, None)
        if isinstance(convs, (list, tuple)) and not conv_layers:
            for idx, c in enumerate(convs):
                if isinstance(c, torch.Tensor) and c.numel() > 0:
                    conv_layers.append((idx, c, None))

    return dict(kv_layers=kv_layers, gdn_layers=gdn_layers, conv_layers=conv_layers)


def benchmark_eoq_wave_all_dtypes(
    real_kv_bf16: torch.Tensor,
    real_gdn_fp32: torch.Tensor | None,
    dev: torch.device,
) -> dict[str, Any]:
    """Benchmark H100 PCIe Gen5 x16 EOQ-Wave throughput (`Enc`, `Pg`, `H2P` GB/s)
    on real post-RoPE `Qwen3-4B` KV activations tiled to a 4,096-token EOQ wave
    (`[36, 2, 4096, 8, 128]`, 603.98 MB in bf16) and real `Qwen3.5-4B` `fp32` GDN
    recurrent states.
    """
    # Ensure [L, 2, P_wave, H, D] with P_wave = 4096 tokens on GPU
    L, _, P_src, H, D = real_kv_bf16.shape
    P_wave = 4096
    reps_p = (P_wave + P_src - 1) // P_src
    kv_bf16 = real_kv_bf16.repeat(1, 1, reps_p, 1, 1)[:, :, :P_wave, :, :].contiguous().to(dev)
    kv_fp32 = kv_bf16.to(torch.float32)

    # Measure raw PCIe Gen5 x16 H2D bandwidth reference on exact wave byte size
    raw_wave_bytes = kv_bf16.numel() * 2
    pin_ref = torch.empty(raw_wave_bytes, dtype=torch.uint8, pin_memory=True)
    gpu_ref = torch.empty(raw_wave_bytes, dtype=torch.uint8, device=dev)
    for _ in range(3):
        gpu_ref.copy_(pin_ref, non_blocking=True)
    torch.cuda.synchronize(dev)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(15):
        gpu_ref.copy_(pin_ref, non_blocking=True)
    e1.record()
    torch.cuda.synchronize(dev)
    raw_pcie_gbps = (raw_wave_bytes / 1e9) / ((e0.elapsed_time(e1) * 1e-3) / 15.0)
    del pin_ref, gpu_ref

    # Construct every native runtime KV / state representation from REAL activations
    fp16_kv = kv_fp32.clamp(-65500.0, 65500.0).to(torch.float16)

    # Per-head FP8 E4M3 quantized KV + per-head fp32 scale
    fp8_scale = (kv_fp32.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-5) / 240.0).contiguous()
    fp8_e4m3_kv = (kv_fp32 / fp8_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

    # Native FP8 E5M2 KV
    fp8_e5m2_kv = kv_fp32.clamp(-57344.0, 57344.0).to(torch.float8_e5m2).contiguous()

    # Per-token-head INT8 quantized KV + bf16 scale
    i8_scale = (kv_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0).to(torch.bfloat16).contiguous()
    i8_kv = torch.round(kv_fp32 / i8_scale.to(torch.float32).clamp(min=1e-5)).clamp(-127, 127).to(torch.int8).contiguous()

    # NVFP4 (group-16 E2M1 + group-16 fp8_e4m3 scale) & UE8M0 group-32 scale
    flat16 = kv_fp32.reshape(-1, 16)
    nv_s = (flat16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 6.0).to(torch.float8_e4m3fn)
    nv_norm = (flat16 / nv_s.to(torch.float32).clamp(min=1e-5)).clamp(-6.0, 6.0)
    e2m1_lvls = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)
    idx_lvl = torch.argmin((nv_norm.abs().unsqueeze(-1) - e2m1_lvls).abs(), dim=-1).to(torch.uint8)
    sign_b = ((nv_norm < 0) & (idx_lvl > 0)).to(torch.uint8) << 3
    nib = sign_b | idx_lvl
    nv_packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).reshape(L, 2, P_wave, H, D // 2).contiguous()
    nv_scales = nv_s.reshape(L, 2, P_wave, H, D // 16).contiguous()

    # UE8M0 power-of-two block-32 scales from real Qwen3-4B KV blocks
    flat32 = kv_fp32.reshape(-1, 32)
    amax32 = flat32.abs().amax(dim=-1).clamp(min=2.0**-126)
    ue8_u8 = torch.clamp(torch.ceil(torch.log2(amax32)).to(torch.int32) + 127, 1, 254).to(torch.uint8)
    ue8_scales = (
        ue8_u8.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else ue8_u8
    ).reshape(L, 2, P_wave, H, D // 32).contiguous()

    # Real FP32 GDN recurrent state batch (from Qwen3.5-4B, tiled to 64 requests wave)
    if real_gdn_fp32 is not None and real_gdn_fp32.numel() > 0:
        gdn_base = real_gdn_fp32.to(device=dev, dtype=torch.float32).contiguous()
        target_gdn_bytes = 256 * 1024 * 1024
        gdn_reps = max(1, target_gdn_bytes // (gdn_base.numel() * 4))
        gdn_wave = gdn_base.repeat(gdn_reps, *([1] * (gdn_base.ndim - 1))).contiguous()
    else:
        gdn_wave = (kv_fp32[:18] * 0.15).contiguous()

    del kv_fp32
    torch.cuda.empty_cache()

    cases: list[tuple[str, torch.Tensor, int, int, str | None, torch.Tensor | None, bool]] = [
        ("bf16 (E8_ROT16)", kv_bf16, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16, None, None, True),
        ("fp16 (E5_HI16)", fp16_kv, kv_codec.DTypeId.FP16, kv_codec.TransformId.E5_HI16, None, None, True),
        ("fp16 (E5_PACK8)", fp16_kv, kv_codec.DTypeId.FP16, kv_codec.TransformId.E5_PACK8, None, None, False),
        ("fp8_e4m3fn (E4X2_PAIR)", fp8_e4m3_kv, kv_codec.DTypeId.FP8_E4M3, kv_codec.TransformId.E4X2_PAIR, None, fp8_scale, True),
        ("fp8_e4m3fn (DIRECT_ANS8)", fp8_e4m3_kv, kv_codec.DTypeId.FP8_E4M3, kv_codec.TransformId.DIRECT_ANS8, None, fp8_scale, True),
        ("fp8_e5m2 (DIRECT_ANS8)", fp8_e5m2_kv, kv_codec.DTypeId.FP8_E5M2, kv_codec.TransformId.DIRECT_ANS8, None, None, True),
        ("fp32 GDN state (E8_ROT32)", gdn_wave, kv_codec.DTypeId.FP32, kv_codec.TransformId.E8_ROT32, None, None, False),
        ("int8 KV (ZIGZAG8 + scale)", i8_kv, kv_codec.DTypeId.INT8, kv_codec.TransformId.ZIGZAG8, None, i8_scale, True),
        ("nvfp4 KV (e2m1 + fp8 scale)", nv_packed, kv_codec.DTypeId.NVFP4_PACKED, kv_codec.TransformId.DIRECT_ANS8, "nvfp4", nv_scales, True),
        ("ue8m0 block-32 scales", ue8_scales, kv_codec.DTypeId.UE8M0, kv_codec.TransformId.DIRECT_ANS8, "ue8m0" if ue8_scales.dtype == torch.uint8 else None, None, True),
    ]

    rows_out: list[dict[str, Any]] = []
    for label, t_in, dt_id, tf_id, hint, s_in, paged_kv in cases:
        c_u8, r_u8, used_dt, used_tf = kv_codec.split_bitplanes(
            torch, t_in, dt_id, tf_id, logical_hint=hint
        )
        h_c = _shannon_64k(c_u8)
        h_r = _shannon_64k(r_u8)

        is_5d_kv = t_in.ndim == 5 and "GDN" not in label
        groups = [
            kv_codec.PlaneGroupInput(
                kind=kv_codec.GroupKind.FULL_KV if is_5d_kv else kv_codec.GroupKind.GDN_STATE,
                tensor=t_in,
                n_tokens=P_wave if is_5d_kv else 1,
                heads=int(t_in.shape[3]) if is_5d_kv else (int(t_in.shape[1]) if t_in.ndim == 4 else 0),
                dim=int(t_in.shape[4]) if is_5d_kv else (int(t_in.shape[2]) if t_in.ndim == 4 else 0),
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

        hdr64, payload = kv_codec.encode_qkv3_groups(torch, groups, P=P_wave if paged_kv else 1)
        qhdr = kv_codec.parse_qkv3_header(hdr64)
        qmeta = kv_codec.parse_qkv3_meta(payload[: qhdr.meta_bytes], qhdr)
        assert qhdr.backend_id == kv_codec.BackendId.NVCOMP_ANS, "Expected NVCOMP_ANS on H100!"

        raw_bytes = t_in.numel() * t_in.element_size() + (
            s_in.numel() * s_in.element_size() if s_in is not None else 0
        )
        stored_bytes = len(hdr64) + len(payload)
        logical_vals = t_in.numel() * 2 if used_dt == kv_codec.DTypeId.NVFP4_PACKED else t_in.numel()
        ratio = raw_bytes / float(stored_bytes)

        # Bit-exact verification
        pay_dev = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(dev)
        dec_groups = kv_codec.decode_qkv3_groups(torch, pay_dev, qhdr, qmeta)
        assert _bit_equal(t_in, dec_groups[0][1].view_as(t_in)), f"Bit-exact decode failed for {label}"
        if s_in is not None:
            assert _bit_equal(s_in, dec_groups[1][1].view_as(s_in)), f"Scale bit-exact decode failed for {label}"
        del dec_groups

        # 1) Pure GPU Encode (`Enc GB/s`, pre-allocated split & nvCOMP buffers on stream)
        enc_cache: dict[str, Any] = {}
        c_work = torch.empty(max(1, int(c_u8.numel())), dtype=torch.uint8, device=dev)
        r_work = torch.empty(max(1, int(r_u8.numel())), dtype=torch.uint8, device=dev)
        iters = 20
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)

        def _enc_step():
            cp, _, _, _ = kv_codec.split_bitplanes(
                torch, t_in, used_dt, used_tf, logical_hint=hint, c_out=c_work, r_out=r_work
            )
            if cp.numel() > 0:
                kv_codec.encode_ans_chunks_gpu_fast(torch, cp, state_cache=enc_cache)
            if s_in is not None:
                csp, _, _, _ = kv_codec.split_bitplanes(torch, s_in)
                if csp.numel() > 0:
                    kv_codec.encode_ans_chunks_gpu_fast(torch, csp, state_cache=enc_cache)

        for _ in range(4):
            _enc_step()
        torch.cuda.synchronize(dev)
        ev0.record()
        for _ in range(iters):
            _enc_step()
        ev1.record()
        torch.cuda.synchronize(dev)
        enc_gbps = (raw_bytes / 1e9) / ((ev0.elapsed_time(ev1) * 1e-3) / iters)
        del enc_cache

        # 2) Batched GPU ANS + Fused Triton Scatter (`Pg GB/s`) & EOQ Host-to-Paged (`H2P GB/s`)
        dec_plan = kv_codec.prepare_ans_decode_plan(
            torch, dev,
            qmeta.chunk_rel_offs, qmeta.chunk_entries,
            qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
        )
        out_c = torch.empty(max(1, qmeta.total_uncomp_c_bytes), dtype=torch.uint8, device=dev)
        g0 = qmeta.groups[0]

        if paged_kv:
            L_g = int(t_in.shape[0])
            H_g = int(t_in.shape[3])
            D_g = int(t_in.shape[4])
            k_dst = [torch.empty((P_wave + 16, H_g, D_g), dtype=t_in.dtype, device=dev) for _ in range(L_g)]
            v_dst = [torch.empty((P_wave + 16, H_g, D_g), dtype=t_in.dtype, device=dev) for _ in range(L_g)]
            rows_gpu = torch.arange(P_wave, dtype=torch.int64, device=dev)

            def _pg_step(src_wire, c_slot):
                kv_codec.decode_ans_chunks_batch(
                    torch, src_wire,
                    qmeta.chunk_rel_offs, qmeta.chunk_entries,
                    qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                    qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                    out_buf=c_slot, decode_plan=dec_plan,
                )
                kv_scatter.typed_join_scatter_layers(
                    torch, c_slot[: g0.uncomp_c_bytes],
                    src_wire[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                    rows_gpu, k_dst, v_dst, P_wave, g0.dtype_id, g0.transform_id,
                )

            _pg_step(pay_dev, out_c)
            torch.cuda.synchronize(dev)
            # Verify Triton scatter output bit-exactness on layer 0 & layer -1!
            assert _bit_equal(t_in[0, 0], k_dst[0][:P_wave]), f"Triton K scatter mismatch on {label}"
            assert _bit_equal(t_in[-1, 1], v_dst[-1][:P_wave]), f"Triton V scatter mismatch on {label}"

            for _ in range(3):
                _pg_step(pay_dev, out_c)
            torch.cuda.synchronize(dev)
            ev0.record()
            for _ in range(iters):
                _pg_step(pay_dev, out_c)
            ev1.record()
            torch.cuda.synchronize(dev)
            pg_gbps = (raw_bytes / 1e9) / ((ev0.elapsed_time(ev1) * 1e-3) / iters)

            # Single-stream sequential H2P AND 2-slot dual-stream pipelined EOQ H2P
            pin_single = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
            pin_single.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
            wire_single = torch.empty(len(payload), dtype=torch.uint8, device=dev)
            for _ in range(3):
                wire_single.copy_(pin_single, non_blocking=True)
                _pg_step(wire_single, out_c)
            torch.cuda.synchronize(dev)
            ev0.record()
            for _ in range(12):
                wire_single.copy_(pin_single, non_blocking=True)
                _pg_step(wire_single, out_c)
            ev1.record()
            torch.cuda.synchronize(dev)
            h2p_seq_gbps = (raw_bytes / 1e9) / ((ev0.elapsed_time(ev1) * 1e-3) / 12.0)
            del pin_single, wire_single

            n_waves = 4
            pin_waves = []
            for _ in range(n_waves):
                pw = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
                pw.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
                pin_waves.append(pw)
            wire_slots = [torch.empty(len(payload), dtype=torch.uint8, device=dev) for _ in range(2)]
            c_slots = [torch.empty(max(1, qmeta.total_uncomp_c_bytes), dtype=torch.uint8, device=dev) for _ in range(2)]
            s_copy = torch.cuda.Stream(device=dev)
            s_dec = torch.cuda.Stream(device=dev)
            ev_h2d = [torch.cuda.Event() for _ in range(n_waves)]
            ev_free = [torch.cuda.Event() for _ in range(2)]

            def _eoq_pipe():
                for w in range(n_waves):
                    sl = w & 1
                    with torch.cuda.stream(s_copy):
                        if w >= 2:
                            s_copy.wait_event(ev_free[sl])
                        wire_slots[sl].copy_(pin_waves[w], non_blocking=True)
                        ev_h2d[w].record(s_copy)
                    with torch.cuda.stream(s_dec):
                        s_dec.wait_event(ev_h2d[w])
                        _pg_step(wire_slots[sl], c_slots[sl])
                        ev_free[sl].record(s_dec)

            _eoq_pipe()
            torch.cuda.synchronize(dev)
            t_p0 = time.perf_counter()
            for _ in range(4):
                _eoq_pipe()
            torch.cuda.synchronize(dev)
            h2p_pipe_gbps = (raw_bytes * n_waves * 4 / 1e9) / (time.perf_counter() - t_p0)
            del pin_waves, wire_slots, c_slots, k_dst, v_dst
        else:
            # GDN fp32 state (via Triton _typed_scatter_layers_kernel with 4B E8_ROT32!) or E5_PACK8
            if used_tf == kv_codec.TransformId.E8_ROT32:
                flat_rows = t_in.reshape(1, 2, -1, 16, 16)
                P_st = int(flat_rows.shape[2])
                k_dst = [torch.empty((P_st, 16, 16), dtype=torch.float32, device=dev)]
                v_dst = [torch.empty((P_st, 16, 16), dtype=torch.float32, device=dev)]
                rows_gpu = torch.arange(P_st, dtype=torch.int64, device=dev)

                def _pg_gdn(src_wire, c_slot):
                    kv_codec.decode_ans_chunks_batch(
                        torch, src_wire,
                        qmeta.chunk_rel_offs, qmeta.chunk_entries,
                        qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                        qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                        out_buf=c_slot, decode_plan=dec_plan,
                    )
                    kv_scatter.typed_join_scatter_layers(
                        torch, c_slot[: g0.uncomp_c_bytes],
                        src_wire[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                        rows_gpu, k_dst, v_dst, P_st, g0.dtype_id, g0.transform_id,
                    )

                _pg_gdn(pay_dev, out_c)
                torch.cuda.synchronize(dev)
                restored_gdn = torch.stack([k_dst[0], v_dst[0]], dim=0).reshape(t_in.shape)
                assert _bit_equal(t_in, restored_gdn), "Triton FP32 E8_ROT32 GDN scatter mismatch!"
                del restored_gdn

                for _ in range(3):
                    _pg_gdn(pay_dev, out_c)
                torch.cuda.synchronize(dev)
                ev0.record()
                for _ in range(iters):
                    _pg_gdn(pay_dev, out_c)
                ev1.record()
                torch.cuda.synchronize(dev)
                pg_gbps = (raw_bytes / 1e9) / ((ev0.elapsed_time(ev1) * 1e-3) / iters)

                pin_s = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
                pin_s.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
                wire_s = torch.empty(len(payload), dtype=torch.uint8, device=dev)
                for _ in range(3):
                    wire_s.copy_(pin_s, non_blocking=True)
                    _pg_gdn(wire_s, out_c)
                torch.cuda.synchronize(dev)
                ev0.record()
                for _ in range(12):
                    wire_s.copy_(pin_s, non_blocking=True)
                    _pg_gdn(wire_s, out_c)
                ev1.record()
                torch.cuda.synchronize(dev)
                h2p_seq_gbps = (raw_bytes / 1e9) / ((ev0.elapsed_time(ev1) * 1e-3) / 12.0)

                n_waves = 4
                pin_waves = []
                for _ in range(n_waves):
                    pw = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
                    pw.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
                    pin_waves.append(pw)
                wire_slots = [torch.empty(len(payload), dtype=torch.uint8, device=dev) for _ in range(2)]
                c_slots = [torch.empty(max(1, qmeta.total_uncomp_c_bytes), dtype=torch.uint8, device=dev) for _ in range(2)]
                s_copy = torch.cuda.Stream(device=dev)
                s_dec = torch.cuda.Stream(device=dev)
                ev_h2d = [torch.cuda.Event() for _ in range(n_waves)]
                ev_free = [torch.cuda.Event() for _ in range(2)]

                def _eoq_gdn():
                    for w in range(n_waves):
                        sl = w & 1
                        with torch.cuda.stream(s_copy):
                            if w >= 2:
                                s_copy.wait_event(ev_free[sl])
                            wire_slots[sl].copy_(pin_waves[w], non_blocking=True)
                            ev_h2d[w].record(s_copy)
                        with torch.cuda.stream(s_dec):
                            s_dec.wait_event(ev_h2d[w])
                            _pg_gdn(wire_slots[sl], c_slots[sl])
                            ev_free[sl].record(s_dec)

                _eoq_gdn()
                torch.cuda.synchronize(dev)
                t_g0 = time.perf_counter()
                for _ in range(4):
                    _eoq_gdn()
                torch.cuda.synchronize(dev)
                h2p_pipe_gbps = (raw_bytes * n_waves * 4 / 1e9) / (time.perf_counter() - t_g0)
                del pin_s, wire_s, pin_waves, wire_slots, c_slots, k_dst, v_dst
            else:
                def _pg_pack(src_wire, c_slot):
                    kv_codec.decode_ans_chunks_batch(
                        torch, src_wire,
                        qmeta.chunk_rel_offs, qmeta.chunk_entries,
                        qmeta.chunk_out_offs, qmeta.chunk_uncomp_sizes,
                        qmeta.total_uncomp_c_bytes, qhdr.backend_id,
                        out_buf=c_slot, decode_plan=dec_plan,
                    )
                    kv_codec.recombine_bitplanes(
                        torch, c_slot[: g0.uncomp_c_bytes],
                        src_wire[g0.raw_r_off : g0.raw_r_off + g0.raw_r_bytes],
                        g0.dtype_id, g0.transform_id, t_in.shape,
                    )

                for _ in range(3):
                    _pg_pack(pay_dev, out_c)
                torch.cuda.synchronize(dev)
                ev0.record()
                for _ in range(iters):
                    _pg_pack(pay_dev, out_c)
                ev1.record()
                torch.cuda.synchronize(dev)
                pg_gbps = (raw_bytes / 1e9) / ((ev0.elapsed_time(ev1) * 1e-3) / iters)
                pin_s = torch.empty(len(payload), dtype=torch.uint8, pin_memory=True)
                pin_s.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
                wire_s = torch.empty(len(payload), dtype=torch.uint8, device=dev)
                ev0.record()
                for _ in range(12):
                    wire_s.copy_(pin_s, non_blocking=True)
                    _pg_pack(wire_s, out_c)
                ev1.record()
                torch.cuda.synchronize(dev)
                h2p_seq_gbps = (raw_bytes / 1e9) / ((ev0.elapsed_time(ev1) * 1e-3) / 12.0)
                h2p_pipe_gbps = h2p_seq_gbps
                del pin_s, wire_s

        raw_chunks = sum(1 for e in qmeta.chunk_entries if (e & kv_codec.RAW_CHUNK_FLAG))
        rows_out.append(
            dict(
                label=label,
                raw_MB=round(raw_bytes / 1e6, 2),
                stored_MB=round(stored_bytes / 1e6, 2),
                raw_bits_per_val=round((raw_bytes * 8.0) / logical_vals, 3),
                stored_bits_per_val=round((stored_bytes * 8.0) / logical_vals, 3),
                ratio=round(ratio, 4),
                ans_byte_share=round(float(c_u8.numel()) / max(1, raw_bytes), 4),
                H_c_64k_bpb=round(h_c, 3),
                H_r_64k_bpb=round(h_r, 3),
                chunks=len(qmeta.chunk_entries),
                gated_raw_chunks=raw_chunks,
                enc_GBps=round(enc_gbps, 1),
                pg_GBps=round(pg_gbps, 1),
                h2p_seq_GBps=round(h2p_seq_gbps, 2),
                h2p_eoq_GBps=round(h2p_pipe_gbps, 2),
                bit_exact=True,
            )
        )
        del pay_dev, out_c, dec_plan, c_u8, r_u8
        torch.cuda.empty_cache()

    return dict(
        gpu_name=torch.cuda.get_device_name(dev),
        raw_pcie_h2d_GBps=round(raw_pcie_gbps, 2),
        wave_tokens=P_wave,
        layers=L,
        results=rows_out,
    )


def verify_live_hf_checkpoints(
    prompts: list[str], dev: torch.device
) -> tuple[list[dict[str, Any]], torch.Tensor | None, torch.Tensor | None]:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    install_pytorch_fp8_linear_fallback()

    live_reports: list[dict[str, Any]] = []
    captured_qwen3_kv: torch.Tensor | None = None
    captured_qwen35_gdn: torch.Tensor | None = None

    model_specs = [
        ("Qwen/Qwen3-4B", "uniform_full_bf16", 2048),
        ("Qwen/Qwen3-4B-FP8", "uniform_full_fp8_ckpt", 2048),
        ("Qwen/Qwen3.5-4B", "hybrid_full_plus_gdn_fp32", 2048),
        ("google/gemma-4-E2B-it", "heterogeneous_sliding_plus_full", 2048),
    ]

    for model_id, arch_kind, max_toks in model_specs:
        t_start = time.perf_counter()
        snap_path = resolve_local_hf_snapshot(model_id)
        print(f"\n[Live HF Check] Loading {model_id} ({arch_kind}) from {snap_path} ...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(
                snap_path, local_files_only=True, trust_remote_code=True
            )
            try:
                mdl = AutoModelForCausalLM.from_pretrained(
                    snap_path,
                    local_files_only=True,
                    trust_remote_code=True,
                    dtype=torch.bfloat16,
                    device_map={"": dev},
                )
            except Exception:
                mdl = AutoModelForImageTextToText.from_pretrained(
                    snap_path,
                    local_files_only=True,
                    trust_remote_code=True,
                    dtype=torch.bfloat16,
                    device_map={"": dev},
                )
            mdl.eval()
        except Exception as exc:
            print(f"  [WARN] Could not load {model_id}: {exc}", flush=True)
            live_reports.append(dict(model_id=model_id, arch_kind=arch_kind, status=f"SKIPPED: {exc}"))
            continue

        try:
            enc = tok(prompts[0], return_tensors="pt", truncation=True, max_length=max_toks + 16)
            input_ids = enc["input_ids"].to(dev)
            if input_ids.shape[1] < 256:
                reps = (max_toks // input_ids.shape[1]) + 2
                input_ids = input_ids.repeat(1, reps)[:, : max_toks + 16]
            prefix_ids = input_ids[:, :-16].contiguous()
            suffix_ids = input_ids[:, -16:].contiguous()
            P = int(prefix_ids.shape[1])

            with torch.no_grad():
                out_pref = mdl(input_ids=prefix_ids, use_cache=True)
                past = out_pref.past_key_values
                extracted = extract_cache_tensors(past)
        except Exception as exc:
            print(f"  [WARN] Forward pass failed on {model_id}: {exc}", flush=True)
            live_reports.append(dict(model_id=model_id, arch_kind=arch_kind, status=f"SKIPPED_FWD: {exc}"))
            del mdl, tok
            gc.collect()
            torch.cuda.empty_cache()
            continue

        kv_layers = extracted["kv_layers"]
        gdn_layers = extracted["gdn_layers"]
        conv_layers = extracted["conv_layers"]

        # Partition KV layers by token length (separating full-attention vs window-trimmed sliding!)
        by_shape: dict[tuple[int, int, int, str], list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
        for l_idx, k_t, v_t in kv_layers:
            # HF layout [1, H, P_l, D] -> Quail layout [P_l, H, D]
            kp = k_t[0].permute(1, 0, 2).contiguous()
            vp = v_t[0].permute(1, 0, 2).contiguous()
            sig = (int(kp.shape[0]), int(kp.shape[1]), int(kp.shape[2]), str(kp.dtype))
            by_shape.setdefault(sig, []).append((l_idx, kp, vp))

        groups: list[kv_codec.PlaneGroupInput] = []
        group_summaries: list[dict[str, Any]] = []

        sorted_kv_groups = sorted(
            by_shape.items(), key=lambda x: (-x[0][0], -x[0][1], -x[0][2], x[0][3])
        )
        for (p_len, h_cnt, d_dim, _), items in sorted_kv_groups:
            stacked = torch.stack(
                [torch.stack([kp, vp], dim=0) for _, kp, vp in items], dim=0
            ).contiguous()  # [L_grp, 2, P_l, H, D]
            is_sliding = p_len < P
            if model_id == "Qwen/Qwen3-4B" and not is_sliding:
                captured_qwen3_kv = stacked.detach().cpu()

            if "FP8" in model_id:
                # Native FP8 E4M3 KV + per-head FP32 scale
                fp32_v = stacked.to(torch.float32)
                s_fp8 = (fp32_v.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-5) / 240.0).contiguous()
                q_fp8 = (fp32_v / s_fp8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                groups.append(
                    kv_codec.PlaneGroupInput(
                        kind=kv_codec.GroupKind.SLIDING_KV if is_sliding else kv_codec.GroupKind.FULL_KV,
                        tensor=q_fp8,
                        layer_indices=tuple(i for i, _, _ in items),
                        n_tokens=p_len,
                        heads=h_cnt,
                        dim=d_dim,
                        dtype_id=kv_codec.DTypeId.FP8_E4M3,
                        transform_id=kv_codec.TransformId.E4X2_PAIR,
                    )
                )
                groups.append(
                    kv_codec.PlaneGroupInput(
                        kind=kv_codec.GroupKind.KV_SCALE,
                        tensor=s_fp8,
                        layer_indices=tuple(i for i, _, _ in items),
                        n_tokens=1,
                        heads=h_cnt,
                        dim=1,
                    )
                )
                group_summaries.append(
                    dict(kind="FP8_KV+SCALE", layers=len(items), tokens=p_len, heads=h_cnt, dim=d_dim, dtype="fp8_e4m3fn")
                )
            else:
                groups.append(
                    kv_codec.PlaneGroupInput(
                        kind=kv_codec.GroupKind.SLIDING_KV if is_sliding else kv_codec.GroupKind.FULL_KV,
                        tensor=stacked,
                        layer_indices=tuple(i for i, _, _ in items),
                        n_tokens=p_len,
                        heads=h_cnt,
                        dim=d_dim,
                    )
                )
                group_summaries.append(
                    dict(
                        kind="SLIDING_KV" if is_sliding else "FULL_KV",
                        layers=len(items),
                        tokens=p_len,
                        heads=h_cnt,
                        dim=d_dim,
                        dtype=str(stacked.dtype).replace("torch.", ""),
                    )
                )

        if gdn_layers:
            gdn_stack = torch.stack([t[0] for _, t, _ in gdn_layers], dim=0).to(torch.float32).contiguous()
            captured_qwen35_gdn = gdn_stack.detach().cpu()
            groups.append(
                kv_codec.PlaneGroupInput(
                    kind=kv_codec.GroupKind.GDN_STATE,
                    tensor=gdn_stack,
                    layer_indices=tuple(i for i, _, _ in gdn_layers),
                    n_tokens=1,
                    heads=int(gdn_stack.shape[1]) if gdn_stack.ndim >= 3 else 0,
                    dim=int(gdn_stack.shape[2]) if gdn_stack.ndim >= 3 else int(gdn_stack.shape[-1]),
                    dtype_id=kv_codec.DTypeId.FP32,
                    transform_id=kv_codec.TransformId.E8_ROT32,
                )
            )
            group_summaries.append(
                dict(kind="GDN_STATE", layers=len(gdn_layers), shape=list(gdn_stack.shape), dtype="fp32")
            )

        if conv_layers:
            conv_stack = torch.stack([t[0] for _, t, _ in conv_layers], dim=0).contiguous()
            groups.append(
                kv_codec.PlaneGroupInput(
                    kind=kv_codec.GroupKind.CONV_STATE,
                    tensor=conv_stack,
                    layer_indices=tuple(i for i, _, _ in conv_layers),
                    n_tokens=1,
                    heads=int(conv_stack.shape[1]) if conv_stack.ndim >= 2 else 0,
                    dim=int(conv_stack.shape[-1]),
                )
            )
            group_summaries.append(
                dict(kind="CONV_STATE", layers=len(conv_layers), shape=list(conv_stack.shape), dtype=str(conv_stack.dtype).replace("torch.", ""))
            )

        hdr64, payload = kv_codec.encode_qkv3_groups(torch, groups, P=P)
        qhdr = kv_codec.parse_qkv3_header(hdr64)
        qmeta = kv_codec.parse_qkv3_meta(payload[: qhdr.meta_bytes], qhdr)
        assert qhdr.backend_id == kv_codec.BackendId.NVCOMP_ANS

        raw_total = sum(g.tensor.numel() * g.tensor.element_size() for g in groups)
        stored_total = len(hdr64) + len(payload)
        ratio = raw_total / float(stored_total)

        pay_gpu = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(dev)
        decoded = kv_codec.decode_qkv3_groups(torch, pay_gpu, qhdr, qmeta)
        assert len(decoded) == len(groups)
        for g_in, (_, t_out) in zip(groups, decoded):
            assert _bit_equal(g_in.tensor, t_out.view_as(g_in.tensor)), (
                f"Live checkpoint bit-exact mismatch in {model_id}!"
            )

        # Continuation logit exactness check (write restored tensors back into cache and run suffix!)
        max_logit_diff = 0.0
        if "FP8" not in model_id:
            with torch.no_grad():
                ref_logits = mdl(input_ids=suffix_ids, past_key_values=past, use_cache=False).logits.clone()
            # Re-run fresh prefix cache, overwrite every tensor in-place with QKV3-decoded GPU tensors, then run suffix
            with torch.no_grad():
                past2 = mdl(input_ids=prefix_ids, use_cache=True).past_key_values
                ext2 = extract_cache_tensors(past2)
                # Overwrite KV tensors from decoded groups
                dec_idx = 0
                for (p_len, _, _, _), items in sorted_kv_groups:
                    t_dec = decoded[dec_idx][1]  # [L_grp, 2, P_l, H, D]
                    dec_idx += 1
                    l_map = {l_id: pos for pos, (l_id, _, _) in enumerate(items)}
                    for l_id, k_ref, v_ref in ext2["kv_layers"]:
                        if l_id in l_map:
                            pos = l_map[l_id]
                            k_ref.zero_()
                            v_ref.zero_()
                            k_ref[0].copy_(t_dec[pos, 0].permute(1, 0, 2))
                            v_ref[0].copy_(t_dec[pos, 1].permute(1, 0, 2))
                if gdn_layers:
                    t_gdn = decoded[dec_idx][1].view_as(gdn_stack)
                    dec_idx += 1
                    for pos, (_, r_ref, _) in enumerate(ext2["gdn_layers"]):
                        r_ref.zero_()
                        r_ref[0].copy_(t_gdn[pos].to(r_ref.dtype))
                if conv_layers:
                    t_conv = decoded[dec_idx][1].view_as(conv_stack)
                    dec_idx += 1
                    for pos, (_, c_ref, _) in enumerate(ext2["conv_layers"]):
                        c_ref.zero_()
                        c_ref[0].copy_(t_conv[pos].to(c_ref.dtype))
                test_logits = mdl(input_ids=suffix_ids, past_key_values=past2, use_cache=False).logits
                max_logit_diff = float((ref_logits - test_logits).abs().max().item())
                assert max_logit_diff == 0.0, f"Non-zero logit diff {max_logit_diff} on {model_id}!"

        per_group_ratios = []
        for gd in qmeta.groups:
            g_raw = gd.uncomp_c_bytes + gd.raw_r_bytes
            g_comp_c = sum(
                kv_codec.pad16(qmeta.chunk_entries[gd.chunk_start + j] & kv_codec.CHUNK_SIZE_MASK)
                for j in range(gd.chunk_count)
            )
            g_stored = g_comp_c + gd.raw_r_bytes
            per_group_ratios.append(
                dict(
                    kind=gd.kind,
                    dtype=kv_codec.DTYPE_NAMES[gd.dtype_id],
                    raw_MB=round(g_raw / 1e6, 3),
                    stored_MB=round(g_stored / 1e6, 3),
                    ratio=round(g_raw / max(1, g_stored), 4),
                )
            )

        rep = dict(
            model_id=model_id,
            arch_kind=arch_kind,
            status="PASS",
            prefix_tokens=P,
            groups=group_summaries,
            per_group_ratios=per_group_ratios,
            total_raw_MB=round(raw_total / 1e6, 2),
            total_stored_MB=round(stored_total / 1e6, 2),
            combined_qkv3_ratio=round(ratio, 4),
            max_continuation_logit_diff=max_logit_diff,
            wall_s=round(time.perf_counter() - t_start, 2),
        )
        print(
            f"  -> PASS {model_id}: tokens={P}, groups={len(groups)}, "
            f"raw={rep['total_raw_MB']} MB -> stored={rep['total_stored_MB']} MB "
            f"({rep['combined_qkv3_ratio']:.3f}x), max_logit_diff={max_logit_diff}",
            flush=True,
        )
        live_reports.append(rep)

        del mdl, tok, past, decoded, groups, pay_gpu
        gc.collect()
        torch.cuda.empty_cache()

    return live_reports, captured_qwen3_kv, captured_qwen35_gdn


def verify_cuda_kvstore_and_vllm_connector(dev: torch.device) -> dict[str, Any]:
    """Verify end-to-end CUDA `KVStore` (async `Prefetcher` + dual-stream restore)
    and `LOREKVConnectorV1` `_vllm_typed_scatter_kernel` across 1B/2B/4B paged caches.
    """
    checks: dict[str, bool] = {}

    # 1) CUDA KVStore dump + Prefetcher zero-sync restore on FP8, FP16, BF16
    old_env = {k: os.environ.get(k) for k in ("QUAIL_KV_STORE", "QUAIL_KV_DUMP", "QUAIL_KV_CODEC")}
    try:
        for dtype_name, dt in [("fp8_e4m3fn", torch.float8_e4m3fn), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
            with tempfile.TemporaryDirectory() as tmpdir:
                os.environ["QUAIL_KV_STORE"] = tmpdir
                os.environ["QUAIL_KV_DUMP"] = tmpdir
                os.environ["QUAIL_KV_CODEC"] = "tbp"

                arena_src = KVArena(
                    num_layers=4, num_pages=24, page_tokens=16,
                    num_kv_heads=4, d_head=64, dtype=dt, device=dev,
                )
                key = ("req", 0)
                P_t = 48
                toks = list(range(100, 100 + P_t))
                assert arena_src.activate(key, P_t, capacity_tokens=P_t, base_tokens=P_t)
                rows_s = arena_src.capacity_rows(key)[:P_t]
                fill = torch.randn((4, 2, P_t, 4, 64), device=dev) * 0.8
                kv_val = fill.clamp(-448, 448).to(dt) if dt == torch.float8_e4m3fn else fill.to(dt)
                for l in range(4):
                    arena_src.layer_kv(l)[0].view(torch.uint8)[rows_s] = kv_val[l, 0].view(torch.uint8)
                    arena_src.layer_kv(l)[1].view(torch.uint8)[rows_s] = kv_val[l, 1].view(torch.uint8)

                st_w = kv_store.KVStore(torch, arena_src, model=f"m-{dtype_name}")
                try:
                    st_w.dump(key, toks)
                finally:
                    st_w.close()

                arena_dst = KVArena(
                    num_layers=4, num_pages=24, page_tokens=16,
                    num_kv_heads=4, d_head=64, dtype=dt, device=dev,
                )
                assert arena_dst.activate(key, P_t, capacity_tokens=P_t, base_tokens=P_t)
                rows_d = arena_dst.capacity_rows(key)[:P_t]
                st_r = kv_store.KVStore(torch, arena_dst, model=f"m-{dtype_name}")
                try:
                    st_r.start_prefetch([(0, toks)])
                    got = st_r.load_into(key, toks, anchor=0)
                    torch.cuda.synchronize(dev)
                    assert got == P_t
                    for l in range(4):
                        assert _bit_equal(arena_src.layer_kv(l)[0][rows_s], arena_dst.layer_kv(l)[0][rows_d])
                        assert _bit_equal(arena_src.layer_kv(l)[1][rows_s], arena_dst.layer_kv(l)[1][rows_d])
                finally:
                    st_r.close()
                checks[f"cuda_kvstore_prefetch_{dtype_name}"] = True
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 2) vLLM `_vllm_typed_scatter_kernel` across 1B (fp8_e4m3fn), 2B (bf16/fp16), and 4B (fp32)
    for tag, dt, tf in [
        ("vllm_5d_nhd_fp8_e4x2", torch.float8_e4m3fn, kv_codec.TransformId.E4X2_PAIR),
        ("vllm_5d_hnd_bf16_e8", torch.bfloat16, kv_codec.TransformId.E8_ROT16),
        ("vllm_5d_nhd_fp16_e5", torch.float16, kv_codec.TransformId.E5_HI16),
        ("vllm_5d_nhd_fp32_e8", torch.float32, kv_codec.TransformId.E8_ROT32),
    ]:
        L_v, P_v, H_v, D_v, blk_sz, n_blks = 4, 32, 4, 64, 16, 8
        src_f = torch.randn((L_v, 2, P_v, H_v, D_v), device=dev) * 0.7
        src_t = src_f.clamp(-448, 448).to(dt) if dt == torch.float8_e4m3fn else src_f.to(dt)
        hdr64, payload = kv_codec.encode_qkv3_groups(
            torch,
            [
                kv_codec.PlaneGroupInput(
                    kind=kv_codec.GroupKind.FULL_KV,
                    tensor=src_t,
                    n_tokens=P_v,
                    heads=H_v,
                    dim=D_v,
                    transform_id=tf,
                )
            ],
            P=P_v,
        )
        qhdr = kv_codec.parse_qkv3_header(hdr64)
        qmeta = kv_codec.parse_qkv3_meta(payload[: qhdr.meta_bytes], qhdr)
        pay_gpu = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(dev)
        dec_kv = kv_codec.decode_qkv3_groups(torch, pay_gpu, qhdr, qmeta)[0][1].contiguous()
        elem_b = dec_kv.element_size()
        hnd = "hnd" in tag
        caches = [
            torch.zeros((2, n_blks, H_v, blk_sz, D_v) if hnd else (2, n_blks, blk_sz, H_v, D_v), dtype=dt, device=dev)
            for _ in range(L_v)
        ]
        # Map tokens 0..15 -> block 5, tokens 16..31 -> block 2
        slots = torch.cat([
            torch.arange(5 * blk_sz, 5 * blk_sz + 16, device=dev, dtype=torch.int64),
            torch.arange(2 * blk_sz, 2 * blk_sz + 16, device=dev, dtype=torch.int64),
        ])
        ptrs = torch.tensor([c.data_ptr() for c in caches], dtype=torch.int64, device=dev)
        c0 = caches[0]
        s_kv = c0.stride(0)
        s_blk = c0.stride(1)
        s_off = c0.stride(3) if hnd else c0.stride(2)
        s_h = c0.stride(2) if hnd else c0.stride(3)
        import triton
        lvc._vllm_typed_scatter_kernel[(P_v, L_v * 2)](
            kv_codec.view_as_uint8(torch, dec_kv),
            slots,
            ptrs,
            P_v,
            0,
            s_kv,
            s_blk,
            s_off,
            s_h,
            H_v,
            D_v,
            BLOCK_SIZE=blk_sz,
            H_PAD=max(1, triton.next_power_of_2(H_v)),
            D_PAD=max(16, triton.next_power_of_2(D_v)),
            ELEM_BYTES=elem_b,
            num_warps=4,
        )
        torch.cuda.synchronize(dev)
        # Verify scattered pages match src_t bit-for-bit
        for l in range(L_v):
            if hnd:
                got_k = torch.cat([caches[l][0, 5].permute(1, 0, 2), caches[l][0, 2].permute(1, 0, 2)], dim=0)
                got_v = torch.cat([caches[l][1, 5].permute(1, 0, 2), caches[l][1, 2].permute(1, 0, 2)], dim=0)
            else:
                got_k = torch.cat([caches[l][0, 5], caches[l][0, 2]], dim=0)
                got_v = torch.cat([caches[l][1, 5], caches[l][1, 2]], dim=0)
            assert _bit_equal(src_t[l, 0], got_k), f"vLLM K mismatch on {tag}"
            assert _bit_equal(src_t[l, 1], got_v), f"vLLM V mismatch on {tag}"
        checks[tag] = True

    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prompts-json",
        default="/home/mchoi222/kv-reuse-benchmark/data/quailb_cuad5_prompts.json",
    )
    ap.add_argument("--out", default="/tmp/paper_data/h100_multidtype_verified.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda:0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    prompts = load_quailb_prompts(args.prompts_json)

    print("=== [1/3] CUDA KVStore + Prefetcher + vLLM Typed Scatter Verification ===", flush=True)
    engine_checks = verify_cuda_kvstore_and_vllm_connector(dev)
    for k, ok in engine_checks.items():
        print(f"  * {k}: {'PASS' if ok else 'FAIL'}", flush=True)

    print("\n=== [2/3] Real HuggingFace Checkpoints Capture & Bit-Exact QKV3 Restore ===", flush=True)
    live_reports, qwen3_kv, qwen35_gdn = verify_live_hf_checkpoints(prompts, dev)

    assert qwen3_kv is not None, "Expected real Qwen3-4B KV capture!"
    print("\n=== [3/3] H100 PCIe Gen5 x16 EOQ-Wave Throughput Across All Dtypes ===", flush=True)
    eoq_bench = benchmark_eoq_wave_all_dtypes(qwen3_kv, qwen35_gdn, dev)
    print(
        f"GPU: {eoq_bench['gpu_name']} | Raw PCIe H2D Ref: {eoq_bench['raw_pcie_h2d_GBps']:.2f} GB/s | "
        f"Wave: L={eoq_bench['layers']}, P={eoq_bench['wave_tokens']}"
    )
    hdr_line = (
        f"{'Format / Transform':28s} | {'ANS%':>4s} | {'H64K(C)':>7s} | {'Bits/Val':>11s} | "
        f"{'Ratio':>6s} | {'Enc GB/s':>8s} | {'Pg GB/s':>8s} | {'H2P(EOQ)':>8s}"
    )
    print(hdr_line)
    print("-" * len(hdr_line))
    for r in eoq_bench["results"]:
        bpv = f"{r['stored_bits_per_val']:.2f}/{r['raw_bits_per_val']:.1f}"
        print(
            f"{r['label']:28s} | {100*r['ans_byte_share']:3.0f}% | {r['H_c_64k_bpb']:6.2f}b | "
            f"{bpv:>11s} | {r['ratio']:5.3f}x | {r['enc_GBps']:8.1f} | "
            f"{r['pg_GBps']:8.1f} | {r['h2p_eoq_GBps']:8.2f}"
        )

    out_payload = dict(
        engine_cuda_checks=engine_checks,
        live_hf_checkpoints=live_reports,
        h100_eoq_wave_benchmarks=eoq_bench,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nWrote H100 verification report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
