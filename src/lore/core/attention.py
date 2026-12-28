"""Standalone CLORE Split-Attention, LSE Combination, Fused Triton Merge-Quant, and CacheLine Join Kernels.

Provides exact Log-Sum-Exp (LSE) split-attention primitives at 100% hardware parity with
the VLDB LORE & CLORE H100 / A100 / L40S / Blackwell evaluation kernels:
  1. Capability-aware FlashAttention-2 / 3 / 4 dispatch (`vllm.vllm_flash_attn` with
     `return_softmax_lse=True`, `fa_version`, batch-invariant `num_splits=1`, `block_table` +
     `seqused_k` paged/tail KV support, and the A100/L40S FA2 unpaged `varlen_fwd` LSE fix).
  2. Fused Triton `merge_attn_quant` kernel combining online-softmax LSE states in registers
     and optionally emitting group-128 FP8 (`UE8M0`-aware) `o_proj` inputs in one launch.
  3. Transient O(1) 2-layer flat columnar prefill (`clore_split_attention`) and CacheLine
     multi-partner joins (`build_cacheline_join_meta`).
  4. Split-Geometry `T > 1` Columnar AR & Self-Speculative decode (`clore_split_decode_attention`
     and `clore_split_decode_attention_blocks` over `SplitGeometryTailKV` paged blocks).
  5. Exact float32-LSE PyTorch GQA fallback (supporting both flat varlen and `block_table` +
     `seqused_k` paged/tail KV) so all tests and CPU verification run deterministically without CUDA.
"""

from __future__ import annotations

import math
from typing import Any

import torch

GROUP = 128
FA_MAX_HEAD_DIM = 256

_FA_BACKEND: str | None = None  # "vllm" | "flash_attn" | None
_FA_VARLEN_FN: Any | None = None
_FA_PROBED = False
_TRITON_MERGE_KERNEL: Any | None = None
_CAP_CACHE: dict[int, tuple[int, int]] = {}


def flash_attention_version(capability: tuple[int, int]) -> int:
    """Select the FlashAttention kernel generation for a CUDA SM capability.

    - Hopper `(9, 0)` (H100): FlashAttention-3
    - Blackwell `10.x` (B200): FlashAttention-4
    - Ampere / Ada `8.x` (A100, L40S) & `12.0` (RTX PRO 6000): FlashAttention-2
    """
    major, _minor = capability
    if capability == (9, 0):
        return 3
    if major == 10:
        return 4
    if major in (8, 12) or major >= 8:
        return 2
    return 2


def deep_gemm_supported(capability: tuple[int, int]) -> bool:
    """Whether DeepGEMM FP8 block-scaled GEMMs are supported on this SM capability."""
    major, _minor = capability
    return capability == (9, 0) or major in (10, 12)


def batch_invariant_attention() -> bool:
    """FlashAttention `num_splits=1` toggle preserving exact reduction order across
    offline prefill and online suffix/decode passes (`Delta F1 = 0.0000`).
    """
    from lore.core.types import lore_env

    value = lore_env("QUAIL_ATTN_BATCH_INVARIANT")
    if value is not None:
        return value != "0"
    try:
        from lore.core import kv_store

        return bool(kv_store.enabled())
    except Exception:
        return True


def _flash_output(result: Any, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # A bare Tensor also supports [0] and [1]. It cannot be merged without LSE.
    if not isinstance(result, (list, tuple)) or len(result) < 2 or result[1] is None:
        raise RuntimeError("FlashAttention did not return the required softmax LSE")
    out, lse = result[:2]
    n, heads = q.shape[:2]
    if lse.shape != (heads, n) and lse.shape == (n, heads):
        lse = lse.transpose(0, 1)
    if out.shape != q.shape or lse.shape != (heads, n):
        raise RuntimeError(f"Unexpected FlashAttention shapes {out.shape}, {lse.shape}")
    return out, (lse if lse.dtype == torch.float32 else lse.float())


def _resolve_flash_attn_varlen() -> tuple[Any | None, str | None]:
    """Lazily resolve `(flash_attn_varlen_func, backend_kind)` on CUDA."""
    global _FA_VARLEN_FN, _FA_BACKEND, _FA_PROBED
    if _FA_PROBED:
        return _FA_VARLEN_FN, _FA_BACKEND
    _FA_PROBED = True
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func as fn  # type: ignore

        _FA_VARLEN_FN = fn
        _FA_BACKEND = "vllm"
        return _FA_VARLEN_FN, _FA_BACKEND
    except Exception:
        pass
    try:
        from flash_attn import flash_attn_varlen_func as fn  # type: ignore

        _FA_VARLEN_FN = fn
        _FA_BACKEND = "flash_attn"
        return _FA_VARLEN_FN, _FA_BACKEND
    except Exception:
        _FA_VARLEN_FN = None
        _FA_BACKEND = None
        return None, None


def _get_triton_merge_attn_quant_kernel() -> Any | None:
    """Compile and cache the register-fused LSE merge + optional group-128 FP8 quant Triton kernel."""
    global _TRITON_MERGE_KERNEL
    if _TRITON_MERGE_KERNEL is not None:
        return _TRITON_MERGE_KERNEL
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _merge_attn_quant_kernel(
            a_ptr,
            b_ptr,
            la_ptr,
            lb_ptr,
            source_ptr,
            q_ptr,
            s_ptr,
            stride_a_t,
            stride_a_h,
            stride_b_t,
            stride_b_h,
            stride_la_t,
            stride_la_h,
            stride_lb_t,
            stride_lb_h,
            stride_q_t,
            s_stride_g,
            s_stride_t,
            D: tl.constexpr,
            GPB: tl.constexpr,
            UE8M0: tl.constexpr,
            QUANT: tl.constexpr,
            IDENTITY_SOURCE: tl.constexpr = False,
        ):
            t = tl.program_id(0)
            block = tl.program_id(1)
            offs = tl.arange(0, D * GPB)
            h0 = block * GPB
            a = tl.load(a_ptr + t * stride_a_t + h0 * stride_a_h + offs)
            if IDENTITY_SOURCE:
                has_b = True
                source_safe = t
            else:
                source = tl.load(source_ptr + t)
                has_b = source >= 0
                source_safe = tl.maximum(source, 0)
            b = tl.load(
                b_ptr + source_safe * stride_b_t + h0 * stride_b_h + offs,
                mask=has_b,
                other=0.0,
            )
            heads = h0 + tl.arange(0, GPB)
            la = tl.load(
                la_ptr + t * stride_la_t + heads * stride_la_h,
                mask=has_b,
                other=0.0,
            )
            lb = tl.load(
                lb_ptr + source_safe * stride_lb_t + heads * stride_lb_h,
                mask=has_b,
                other=0.0,
            )
            w = tl.sigmoid(lb - la).to(tl.bfloat16).to(tl.float32)
            a2 = tl.reshape(a, (GPB, D)).to(tl.float32)
            b2 = tl.reshape(b, (GPB, D)).to(tl.float32)
            merged = a2 + (b2 - a2) * w[:, None]
            merged = merged.to(tl.bfloat16).to(tl.float32)
            y = tl.where(has_b, merged, a2)
            if QUANT:
                amax = tl.max(tl.abs(y), axis=1)
                scale = tl.maximum(amax, 1e-10) / 448.0
                if UE8M0:
                    scale = tl.math.exp2(tl.ceil(tl.math.log2(scale)))
                q = y / scale[:, None]
                q = tl.minimum(tl.maximum(q, -448.0), 448.0)
                tl.store(
                    q_ptr + t * stride_q_t + h0 * D + offs,
                    tl.reshape(q, (D * GPB,)).to(q_ptr.dtype.element_ty),
                )
                tl.store(s_ptr + heads * s_stride_g + t * s_stride_t, scale)
            else:
                tl.store(
                    q_ptr + t * stride_q_t + h0 * D + offs,
                    tl.reshape(y, (D * GPB,)).to(q_ptr.dtype.element_ty),
                )

        _TRITON_MERGE_KERNEL = _merge_attn_quant_kernel
        return _TRITON_MERGE_KERNEL
    except Exception:
        return None


def _gather_paged_kv_for_seq(
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    page_ids: torch.Tensor,
    used_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather `[used_tokens, H_kv, D]` from `[num_blocks, block_size, H_kv, D]` paged blocks."""
    if used_tokens <= 0:
        return (
            k_blocks.new_empty((0, k_blocks.shape[-2], k_blocks.shape[-1])),
            v_blocks.new_empty((0, v_blocks.shape[-2], v_blocks.shape[-1])),
        )
    blk_sz = int(k_blocks.shape[1])
    num_blks = (used_tokens + blk_sz - 1) // blk_sz
    pids = page_ids[:num_blks].to(device=k_blocks.device, dtype=torch.int64)
    ks = k_blocks.index_select(0, pids).reshape(-1, k_blocks.shape[-2], k_blocks.shape[-1])[:used_tokens]
    vs = v_blocks.index_select(0, pids).reshape(-1, v_blocks.shape[-2], v_blocks.shape[-1])[:used_tokens]
    return ks, vs


def _pytorch_varlen_sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
    window: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch GQA varlen (and paged `block_table` + `seqused_k`) attention
    returning `(out [N, H, D], lse [H, N])`.
    """
    n_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[-2]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    rep = num_q_heads // num_kv_heads
    scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)

    out = torch.zeros((n_q, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    lse = torch.full((num_q_heads, n_q), float("-inf"), dtype=torch.float32, device=q.device)

    cu_q = cu_seqlens_q.tolist()
    num_seqs = len(cu_q) - 1
    if block_table is None:
        if cu_seqlens_k is None:
            raise ValueError("cu_seqlens_k is required when block_table is None")
        cu_k = cu_seqlens_k.tolist()
        if len(cu_q) != len(cu_k):
            raise ValueError(
                f"cu_seqlens_q ({len(cu_q)}) and cu_seqlens_k ({len(cu_k)}) must have equal length"
            )
    else:
        cu_k = None
        if seqused_k is None:
            raise ValueError("seqused_k is required when block_table is provided")
        used_list = seqused_k.tolist()

    for b in range(num_seqs):
        qs, qe = int(cu_q[b]), int(cu_q[b + 1])
        if qs >= qe:
            continue
        if block_table is not None:
            lk = int(used_list[b])
            if lk <= 0:
                continue
            kb_raw, vb_raw = _gather_paged_kv_for_seq(k, v, block_table[b], lk)
        else:
            assert cu_k is not None
            ks, ke = int(cu_k[b]), int(cu_k[b + 1])
            if ks >= ke:
                continue
            kb_raw, vb_raw = k[ks:ke], v[ks:ke]

        qb = q[qs:qe].float().transpose(0, 1)  # [H, Lq, D]
        kb = kb_raw.float().transpose(0, 1)  # [KH, Lk, D]
        vb = vb_raw.float().transpose(0, 1)  # [KH, Lk, D]
        if rep > 1:
            kb = kb.repeat_interleave(rep, dim=0)
            vb = vb.repeat_interleave(rep, dim=0)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale  # [H, Lq, Lk]
        lq = qe - qs
        lk = kb.shape[1]
        if causal or window is not None:
            q_idx = torch.arange(lq, device=q.device)[:, None] + (lk - lq)
            k_idx = torch.arange(lk, device=q.device)[None, :]
            if causal:
                scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
            if window is not None:
                w_left, w_right = int(window[0]), int(window[1])
                if w_left >= 0:
                    scores = scores.masked_fill(k_idx < (q_idx - w_left), float("-inf"))
                if w_right >= 0:
                    scores = scores.masked_fill(k_idx > (q_idx + w_right), float("-inf"))

        m = torch.logsumexp(scores, dim=-1)  # [H, Lq]
        valid = torch.isfinite(m)
        safe_m = torch.where(valid, m, torch.zeros_like(m))
        probs = torch.where(
            valid.unsqueeze(-1),
            torch.exp(scores - safe_m.unsqueeze(-1)),
            torch.zeros_like(scores),
        )
        ob = torch.matmul(probs, vb)  # [H, Lq, D]
        out[qs:qe] = ob.transpose(0, 1).to(q.dtype)
        lse[:, qs:qe] = m

    return out, lse


def varlen_sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    *,
    block_table: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
    window: tuple[int, int] | None = None,
    fa_version: int | None = None,
    output: torch.Tensor | None = None,
    force_pytorch: bool = False,
    queries_nonempty: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run varlen or paged GQA FlashAttention (FA2/FA3/FA4) returning `(out [N_q, H, D], lse [H, N_q])`."""
    if q.ndim != 3:
        raise ValueError(f"Expected 3D [tokens, heads, dim] query tensor, got q={q.shape}")
    if block_table is None and (k.ndim != 3 or v.ndim != 3):
        raise ValueError(f"Expected 3D [tokens, heads, dim] K/V tensors, got k={k.shape}, v={v.shape}")

    if not force_pytorch and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        fa_fn, backend = _resolve_flash_attn_varlen()
        if fa_fn is not None:
            if max_seqlen_q is None:
                diffs_q = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                max_seqlen_q = int(diffs_q.max().item()) if diffs_q.numel() > 0 else 0
            if max_seqlen_k is None:
                if seqused_k is not None:
                    max_seqlen_k = int(seqused_k.max().item()) if seqused_k.numel() > 0 else 0
                elif cu_seqlens_k is not None:
                    diffs_k = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
                    max_seqlen_k = int(diffs_k.max().item()) if diffs_k.numel() > 0 else 0
                else:
                    max_seqlen_k = 0

            cu_q_i32 = (
                cu_seqlens_q
                if (cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.device == q.device)
                else cu_seqlens_q.to(device=q.device, dtype=torch.int32)
            )
            cu_k_i32 = (
                None
                if cu_seqlens_k is None
                else (
                    cu_seqlens_k
                    if (cu_seqlens_k.dtype == torch.int32 and cu_seqlens_k.device == q.device)
                    else cu_seqlens_k.to(device=q.device, dtype=torch.int32)
                )
            )

            if backend == "vllm":
                if fa_version is not None:
                    version = fa_version
                else:
                    dev_idx = 0 if q.device.index is None else int(q.device.index)
                    cap = _CAP_CACHE.get(dev_idx)
                    if cap is None:
                        cap = torch.cuda.get_device_capability(q.device)
                        _CAP_CACHE[dev_idx] = cap
                    version = flash_attention_version(cap)
                if q.shape[-1] > FA_MAX_HEAD_DIM:
                    version = 4
                extra: dict[str, Any] = {}
                if output is not None:
                    extra["out"] = output
                if softmax_scale is not None:
                    extra["softmax_scale"] = softmax_scale
                if window is not None:
                    extra["window_size"] = list(window)
                if batch_invariant_attention():
                    extra["num_splits"] = 1
                if version == 4 and k.shape[-1] == 256:
                    extra["num_splits"] = 1
                    if block_table is not None:
                        max_seqlen_k = int(block_table.shape[1] * k.shape[1])

                max_q_eff = int(max_seqlen_q)
                max_k_eff = int(max_seqlen_k)

                # FA2 unpaged varlen_fwd LSE exactness fix (A100 / L40S):
                # 1) max_seqlen_q == 1 takes an internal decode shortcut leaving softmax_lse empty.
                # 2) zero-length sequences in cu_seqlens_q mis-stride softmax_lse.
                if version == 2 and block_table is None:
                    max_q_eff = max(2, max_q_eff)
                    if q.shape[0] > 0 and not queries_nonempty:
                        qlens = cu_q_i32[1:] - cu_q_i32[:-1]
                        zero_mask = qlens == 0
                        if bool(zero_mask.any().item()):
                            qlens_pad = qlens + zero_mask.to(torch.int32)
                            cu_q_pad = torch.zeros_like(cu_q_i32)
                            torch.cumsum(qlens_pad, dim=0, out=cu_q_pad[1:])
                            q_pad = torch.zeros(
                                (int(cu_q_pad[-1].item()), q.shape[1], q.shape[2]),
                                dtype=q.dtype,
                                device=q.device,
                            )
                            seq_ids = torch.repeat_interleave(
                                torch.arange(qlens.shape[0], device=q.device), qlens.long()
                            )
                            real_pos = cu_q_pad[seq_ids].long() + (
                                torch.arange(q.shape[0], device=q.device) - cu_q_i32[seq_ids].long()
                            )
                            q_pad.index_copy_(0, real_pos, q)
                            pad_extra = {ke: ve for ke, ve in extra.items() if ke != "out"}
                            out_pad, lse_pad = fa_fn(
                                q_pad,
                                k,
                                v,
                                max_seqlen_q=max(2, int(qlens_pad.max().item())),
                                cu_seqlens_q=cu_q_pad,
                                max_seqlen_k=max_k_eff,
                                cu_seqlens_k=cu_k_i32,
                                block_table=None,
                                seqused_k=seqused_k,
                                causal=causal,
                                fa_version=version,
                                return_softmax_lse=True,
                                **pad_extra,
                            )
                            out_sel = out_pad.index_select(0, real_pos)
                            if output is not None:
                                output.copy_(out_sel)
                                out_sel = output
                            return out_sel, lse_pad.index_select(1, real_pos).float()

                result = fa_fn(
                    q,
                    k,
                    v,
                    max_seqlen_q=max_q_eff,
                    cu_seqlens_q=cu_q_i32,
                    max_seqlen_k=max_k_eff,
                    cu_seqlens_k=cu_k_i32,
                    block_table=block_table,
                    seqused_k=seqused_k,
                    causal=causal,
                    fa_version=version,
                    return_softmax_lse=True,
                    **extra,
                )
                return _flash_output(result, q)

            # Upstream `flash_attn` package fallback (unpaged only)
            if block_table is None and cu_k_i32 is not None:
                res = fa_fn(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_q_i32,
                    cu_seqlens_k=cu_k_i32,
                    max_seqlen_q=int(max_seqlen_q),
                    max_seqlen_k=int(max_seqlen_k),
                    softmax_scale=softmax_scale,
                    causal=causal,
                    return_attn_probs=True,
                )
                out_fa, lse_fa = _flash_output(res, q)
                if output is not None:
                    output.copy_(out_fa)
                    out_fa = output
                return out_fa, lse_fa.float()

    out_pt, lse_pt = _pytorch_varlen_sdpa_with_lse(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        block_table=block_table,
        seqused_k=seqused_k,
        causal=causal,
        softmax_scale=softmax_scale,
        window=window,
    )
    if output is not None:
        output.copy_(out_pt)
        out_pt = output
    return out_pt, lse_pt


def merge_lse(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    source: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact associative LSE combination of two partial attention states `(out_a, lse_a)` and `(out_b, lse_b)`."""
    n, num_heads, _ = out_a.shape
    la = lse_a if lse_a.shape == (num_heads, n) else lse_a.transpose(0, 1)  # [H, N]
    m_rows = out_b.shape[0]
    lb = lse_b if lse_b.shape == (num_heads, m_rows) else lse_b.transpose(0, 1)  # [H, M]

    if source is None:
        if m_rows != n:
            raise ValueError(f"out_b rows ({m_rows}) != out_a rows ({n}) without source mapping")
        b_sel = out_b.float()
        lb_sel = lb.float()
        has_b = torch.isfinite(lb_sel)
    else:
        src = source.to(device=out_a.device, dtype=torch.int64)
        valid_row = src >= 0
        safe_src = src.clamp(min=0)
        b_sel = out_b.index_select(0, safe_src).float()
        lb_sel = lb.index_select(1, safe_src).float()
        has_b = valid_row.unsqueeze(0) & torch.isfinite(lb_sel)

    la_f = la.float()
    has_a = torch.isfinite(la_f)

    diff = torch.where(has_a & has_b, lb_sel - la_f, torch.zeros_like(la_f))
    w = torch.sigmoid(diff)
    w = torch.where(has_b & ~has_a, torch.ones_like(w), w)
    w = torch.where(~has_b, torch.zeros_like(w), w)

    w_nh1 = w.transpose(0, 1).unsqueeze(-1)
    a_f = out_a.float()
    merged = a_f + (b_sel - a_f) * w_nh1
    merged_lse = torch.logaddexp(la_f, torch.where(has_b, lb_sel, torch.full_like(la_f, float("-inf"))))
    return merged.to(out_a.dtype), merged_lse


def merge_attn_quant(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    source: torch.Tensor | None = None,
    *,
    is_fp8: bool = False,
    use_ue8m0: bool = False,
    output: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused online-softmax LSE merge + optional group-128 FP8 quantize for `o_proj`.

    Dispatches to the single-launch register-fused Triton `_merge_attn_quant_kernel` on CUDA
    when `heads % 4 == 0`, with exact PyTorch `merge_lse` fallback on CPU or arbitrary head counts.
    """
    n, heads, dim = out_a.shape
    gpb = 4
    if (
        out_a.is_cuda
        and out_a.dtype == torch.bfloat16
        and heads % gpb == 0
        and (not is_fp8 or dim == GROUP)
    ):
        kern = _get_triton_merge_attn_quant_kernel()
        if kern is not None:
            la_th = lse_a.transpose(0, 1) if lse_a.shape == (heads, n) else lse_a  # [N, H]
            m_b = out_b.shape[0]
            lb_th = lse_b.transpose(0, 1) if lse_b.shape == (heads, m_b) else lse_b  # [M, H]
            if output is not None:
                q_out, scales = output
            elif is_fp8:
                q_out = torch.empty((n, heads * dim), dtype=torch.float8_e4m3fn, device=out_a.device)
                aligned_n = (n + 3) & ~3
                scales = torch.empty(
                    ((heads * dim) // GROUP, aligned_n), dtype=torch.float32, device=out_a.device
                ).permute(-1, -2)[:n]
            else:
                q_out = torch.empty((n, heads * dim), dtype=torch.bfloat16, device=out_a.device)
                scales = None
            scale_strides = (0, 0) if scales is None else (scales.stride(1), scales.stride(0))
            id_src = source is None
            kern[(n, heads // gpb)](
                out_a,
                out_b,
                la_th,
                lb_th,
                out_a if id_src else source,
                q_out,
                q_out if scales is None else scales,
                out_a.stride(0),
                out_a.stride(1),
                out_b.stride(0),
                out_b.stride(1),
                la_th.stride(0),
                la_th.stride(1),
                lb_th.stride(0),
                lb_th.stride(1),
                q_out.stride(0),
                *scale_strides,
                D=dim,
                GPB=gpb,
                UE8M0=use_ue8m0,
                QUANT=is_fp8,
                IDENTITY_SOURCE=id_src,
            )
            return q_out, scales

    merged_3d, _ = merge_lse(out_a, lse_a, out_b, lse_b, source=source)
    flat = merged_3d.reshape(n, heads * dim)
    if not is_fp8:
        if output is not None:
            output[0].copy_(flat)
            return output[0], None
        return flat, None

    # Pure-PyTorch group-128 FP8 quant fallback
    y2 = flat.float().view(n, (heads * dim) // GROUP, GROUP)
    amax = y2.abs().amax(dim=-1).clamp(min=1e-10)
    scale = amax / 448.0
    if use_ue8m0:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    q_fp8 = (y2 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, heads * dim)
    if output is not None:
        output[0].copy_(q_fp8)
        if output[1] is not None:
            output[1].copy_(scale)
        return output
    return q_fp8, scale


def merge_partial_lse(
    out_dst: torch.Tensor,
    lse_dst: torch.Tensor,
    dst_rows: torch.Tensor,
    out_part: torch.Tensor,
    lse_part: torch.Tensor,
) -> None:
    """In-place LSE merge of `out_part` (`[K, H, D]`) into selected `dst_rows` of `(out_dst, lse_dst)`."""
    if dst_rows.numel() == 0:
        return
    rows = dst_rows.to(device=out_dst.device, dtype=torch.int64)
    sub_out = out_dst.index_select(0, rows)
    num_heads, n_total = (
        (lse_dst.shape[0], lse_dst.shape[1])
        if lse_dst.shape[0] == out_dst.shape[1]
        else (lse_dst.shape[1], lse_dst.shape[0])
    )
    dst_is_hn = lse_dst.shape == (num_heads, n_total)
    sub_lse = lse_dst.index_select(1, rows) if dst_is_hn else lse_dst.index_select(0, rows).transpose(0, 1)
    m_out, m_lse = merge_lse(sub_out, sub_lse, out_part, lse_part)
    out_dst.index_copy_(0, rows, m_out)
    if dst_is_hn:
        lse_dst.index_copy_(1, rows, m_lse)
    else:
        lse_dst.index_copy_(0, rows, m_lse.transpose(0, 1))


def build_cacheline_join_meta(
    anchor_prefix_lens: list[int],
    partner_suffix_lens_per_anchor: list[list[int]],
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Construct `col_meta` for CLORE flat 2-layer execution & multi-partner CacheLine Joins."""
    dev = torch.device(device)
    if len(anchor_prefix_lens) != len(partner_suffix_lens_per_anchor):
        raise ValueError("anchor_prefix_lens and partner_suffix_lens_per_anchor must have same length")

    cu_sfx = [0]
    cu_q_doc = [0]
    cu_k_pre = [0]
    max_sfx = 0
    max_q_doc = 0
    max_k_pre = 0
    source_rows: list[int] = []
    b_cursor = 0

    for p_len, sfx_list in zip(anchor_prefix_lens, partner_suffix_lens_per_anchor):
        p_i = max(0, int(p_len))
        doc_q_total = 0
        for s_len in sfx_list:
            s_i = max(0, int(s_len))
            cu_sfx.append(cu_sfx[-1] + s_i)
            max_sfx = max(max_sfx, s_i)
            doc_q_total += s_i
        if p_i > 0 and doc_q_total > 0:
            cu_q_doc.append(cu_q_doc[-1] + doc_q_total)
            cu_k_pre.append(cu_k_pre[-1] + p_i)
            max_q_doc = max(max_q_doc, doc_q_total)
            max_k_pre = max(max_k_pre, p_i)
            source_rows.extend(range(b_cursor, b_cursor + doc_q_total))
            b_cursor += doc_q_total
        else:
            source_rows.extend([-1] * doc_q_total)

    all_identity = b_cursor == cu_sfx[-1] and all(idx == t for t, idx in enumerate(source_rows))
    return {
        "cu_sfx": torch.tensor(cu_sfx, dtype=torch.int32, device=dev),
        "max_sfx": max_sfx,
        "cu_q_doc": torch.tensor(cu_q_doc, dtype=torch.int32, device=dev),
        "cu_k_pre": torch.tensor(cu_k_pre, dtype=torch.int32, device=dev),
        "max_q_doc": max_q_doc,
        "max_k_pre": max_k_pre,
        "source": None if all_identity else torch.tensor(source_rows, dtype=torch.int64, device=dev),
        "has_partial_prefix": not all_identity,
    }


def clore_split_attention(
    q: torch.Tensor,
    k_sfx: torch.Tensor,
    v_sfx: torch.Tensor,
    k_pre: torch.Tensor | None,
    v_pre: torch.Tensor | None,
    col_meta: dict[str, Any],
    *,
    softmax_scale: float | None = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Flat O(1) 2-layer CLORE split-attention returning `[N_sfx, H_q, D]`."""
    out_a, lse_a = varlen_sdpa_with_lse(
        q,
        k_sfx,
        v_sfx,
        col_meta["cu_sfx"],
        col_meta["cu_sfx"],
        col_meta.get("max_sfx"),
        col_meta.get("max_sfx"),
        causal=True,
        softmax_scale=softmax_scale,
        force_pytorch=force_pytorch,
    )

    fa_frame = col_meta.get("frame_attn")
    has_prefix = (
        k_pre is not None
        and v_pre is not None
        and k_pre.shape[0] > 0
        and int(col_meta.get("max_k_pre", 0)) > 0
    )

    if not has_prefix:
        if fa_frame is not None:
            out_c, lse_c = varlen_sdpa_with_lse(
                q.index_select(0, fa_frame["q_rows"]),
                k_sfx.index_select(0, fa_frame["k_rows"]),
                v_sfx.index_select(0, fa_frame["k_rows"]),
                fa_frame["cu_q"],
                fa_frame["cu_k"],
                fa_frame.get("max_q"),
                fa_frame.get("max_k"),
                causal=False,
                softmax_scale=softmax_scale,
                force_pytorch=force_pytorch,
            )
            merge_partial_lse(out_a, lse_a, fa_frame["q_rows"], out_c, lse_c)
        return out_a

    assert k_pre is not None and v_pre is not None
    src = col_meta.get("source")
    if src is not None and bool(col_meta.get("has_partial_prefix", False)):
        valid_q_rows = torch.nonzero(src >= 0, as_tuple=False).squeeze(-1)
        q_doc = q.index_select(0, valid_q_rows)
    else:
        q_doc = q

    out_b, lse_b = varlen_sdpa_with_lse(
        q_doc,
        k_pre,
        v_pre,
        col_meta["cu_q_doc"],
        col_meta["cu_k_pre"],
        col_meta.get("max_q_doc"),
        col_meta.get("max_k_pre"),
        causal=False,
        softmax_scale=softmax_scale,
        force_pytorch=force_pytorch,
    )

    if fa_frame is not None:
        out_c, lse_c = varlen_sdpa_with_lse(
            q.index_select(0, fa_frame["q_rows"]),
            k_sfx.index_select(0, fa_frame["k_rows"]),
            v_sfx.index_select(0, fa_frame["k_rows"]),
            fa_frame["cu_q"],
            fa_frame["cu_k"],
            fa_frame.get("max_q"),
            fa_frame.get("max_k"),
            causal=False,
            softmax_scale=softmax_scale,
            force_pytorch=force_pytorch,
        )
        merge_partial_lse(out_a, lse_a, fa_frame["q_rows"], out_c, lse_c)

    if not force_pytorch and q.is_cuda:
        flat_out, _ = merge_attn_quant(out_a, lse_a, out_b, lse_b, source=src, is_fp8=False)
        return flat_out.view(q.shape)

    merged_out, _ = merge_lse(out_a, lse_a, out_b, lse_b, source=src)
    return merged_out


def clore_split_decode_attention(
    q: torch.Tensor,
    k_tail: torch.Tensor,
    v_tail: torch.Tensor,
    k_pre: torch.Tensor | None,
    v_pre: torch.Tensor | None,
    cu_q: torch.Tensor,
    cu_tail_k: torch.Tensor,
    cu_pre_k: torch.Tensor | None = None,
    *,
    softmax_scale: float | None = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Split-Geometry `T > 1` decode attention over flat generated tail KV + 2-layer prefix slab."""
    out_a, lse_a = varlen_sdpa_with_lse(
        q,
        k_tail,
        v_tail,
        cu_q,
        cu_tail_k,
        causal=True,
        softmax_scale=softmax_scale,
        force_pytorch=force_pytorch,
    )
    if k_pre is None or v_pre is None or k_pre.shape[0] == 0 or cu_pre_k is None:
        return out_a
    out_b, lse_b = varlen_sdpa_with_lse(
        q,
        k_pre,
        v_pre,
        cu_q,
        cu_pre_k,
        causal=False,
        softmax_scale=softmax_scale,
        force_pytorch=force_pytorch,
    )
    if not force_pytorch and q.is_cuda:
        flat_out, _ = merge_attn_quant(out_a, lse_a, out_b, lse_b, source=None, is_fp8=False)
        return flat_out.view(q.shape)
    merged, _ = merge_lse(out_a, lse_a, out_b, lse_b)
    return merged


def clore_split_decode_attention_blocks(
    q3: torch.Tensor,
    k_tail_blocks: torch.Tensor,
    v_tail_blocks: torch.Tensor,
    k_pre: torch.Tensor | None,
    v_pre: torch.Tensor | None,
    decode_meta: dict[str, Any],
    *,
    is_fp8: bool = False,
    use_ue8m0: bool = False,
    output: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split-Geometry `T > 1` decode attention over `SplitGeometryTailKV` paged blocks
    (`tail_block_table` + `tail_seqused_k`) and flat 2-layer prefix slab `(k_pre, v_pre)`.

    Used directly by `lore.core.kv_columnar_decode.execute_columnar_decode_batch` for
    both `Col-AR` and `Self-Speculative Double Early-Exit`.
    """
    n, heads, dim = q3.shape
    ver = 4 if dim > FA_MAX_HEAD_DIM else None

    if int(decode_meta.get("max_k_pre", 0)) <= 0 or k_pre is None or v_pre is None or k_pre.shape[0] == 0:
        target = output[0].view(n, heads, dim) if (output is not None and not is_fp8) else None
        out_a, _ = varlen_sdpa_with_lse(
            q3,
            k_tail_blocks,
            v_tail_blocks,
            decode_meta["cu_q"],
            None,
            decode_meta["max_q"],
            decode_meta["max_tail_k"],
            block_table=decode_meta["tail_block_table"],
            seqused_k=decode_meta["tail_seqused_k"],
            causal=True,
            fa_version=ver,
            output=target,
            force_pytorch=force_pytorch,
        )
        if not is_fp8:
            return out_a.reshape(n, heads * dim), None
        # Quantize single-source output to FP8
        dummy_lse_a = torch.zeros((heads, n), dtype=torch.float32, device=q3.device)
        dummy_lse_b = torch.full((heads, n), float("-inf"), dtype=torch.float32, device=q3.device)
        return merge_attn_quant(
            out_a, dummy_lse_a, out_a, dummy_lse_b, None, is_fp8=True, use_ue8m0=use_ue8m0, output=output
        )

    out_a, lse_a = varlen_sdpa_with_lse(
        q3,
        k_tail_blocks,
        v_tail_blocks,
        decode_meta["cu_q"],
        None,
        decode_meta["max_q"],
        decode_meta["max_tail_k"],
        block_table=decode_meta["tail_block_table"],
        seqused_k=decode_meta["tail_seqused_k"],
        causal=True,
        fa_version=ver,
        force_pytorch=force_pytorch,
    )
    out_b, lse_b = varlen_sdpa_with_lse(
        q3,
        k_pre,
        v_pre,
        decode_meta["cu_q_doc"],
        decode_meta["cu_k_pre"],
        decode_meta["max_q_doc"],
        decode_meta["max_k_pre"],
        causal=False,
        fa_version=ver,
        force_pytorch=force_pytorch,
    )
    return merge_attn_quant(
        out_a,
        lse_a,
        out_b,
        lse_b,
        None,
        is_fp8=is_fp8,
        use_ue8m0=use_ue8m0,
        output=output,
    )
