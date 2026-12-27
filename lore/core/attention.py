"""Standalone CLORE Split-Attention, LSE Combination, and CacheLine Join Kernels.

Provides exact Log-Sum-Exp (LSE) split-attention primitives for:
  1. Transient O(1) 2-layer flat columnar prefill (`clore_split_attention`):
     - Call A: Causal self-attention within suffix segments (`cu_sfx`).
     - Call B: Flat varlen cross-attention of suffix queries (`cu_q_doc`) against
       the 2-layer streamed document prefix slab (`k_pre`, `v_pre`, `cu_k_pre`),
       allowing multi-partner Semantic Joins (`CacheLine`) to share one SRAM read
       of the anchor document's KV without paged duplication.
     - Optional Call C: Shared frame cross-attention (`frame_attn`) merged via
       `merge_partial_lse`.
  2. Split-Geometry `T > 1` Columnar Decode (`clore_split_decode_attention`):
     - Combines causal attention over generated tail KV with flat varlen
       cross-attention over the streamed 2-layer document prefix slab.

Automatically dispatches to FlashAttention (`vllm.vllm_flash_attn` or `flash_attn`)
and Triton LSE-merge kernels on CUDA GPUs when available, with an exact float32-LSE
PyTorch GQA reference fallback that runs on CPU and any PyTorch device.
"""

from __future__ import annotations

import math
from typing import Any

import torch

_FA_VARLEN_FN: Any | None = None
_FA_PROBED = False


def _resolve_flash_attn_varlen() -> Any | None:
    """Lazily resolve `flash_attn_varlen_func` from vLLM or `flash_attn` when on CUDA."""
    global _FA_VARLEN_FN, _FA_PROBED
    if _FA_PROBED:
        return _FA_VARLEN_FN
    _FA_PROBED = True
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func as fn  # type: ignore

        _FA_VARLEN_FN = fn
        return _FA_VARLEN_FN
    except Exception:
        pass
    try:
        from flash_attn import flash_attn_varlen_func as fn  # type: ignore

        _FA_VARLEN_FN = fn
        return _FA_VARLEN_FN
    except Exception:
        _FA_VARLEN_FN = None
        return None


def _pytorch_varlen_sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch GQA varlen attention returning `(out [N, H, D], lse [H, N])`."""
    n_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    rep = num_q_heads // num_kv_heads
    scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)

    out = torch.zeros((n_q, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    lse = torch.full((num_q_heads, n_q), float("-inf"), dtype=torch.float32, device=q.device)

    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    if len(cu_q) != len(cu_k):
        raise ValueError(
            f"cu_seqlens_q ({len(cu_q)}) and cu_seqlens_k ({len(cu_k)}) must have equal length"
        )

    for b in range(len(cu_q) - 1):
        qs, qe = int(cu_q[b]), int(cu_q[b + 1])
        ks, ke = int(cu_k[b]), int(cu_k[b + 1])
        if qs >= qe or ks >= ke:
            continue
        qb = q[qs:qe].float().transpose(0, 1)  # [H, Lq, D]
        kb = k[ks:ke].float().transpose(0, 1)  # [KH, Lk, D]
        vb = v[ks:ke].float().transpose(0, 1)  # [KH, Lk, D]
        if rep > 1:
            kb = kb.repeat_interleave(rep, dim=0)
            vb = vb.repeat_interleave(rep, dim=0)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale  # [H, Lq, Lk]
        if causal:
            lq = qe - qs
            lk = ke - ks
            # Bottom-right aligned causal mask (matches FlashAttention causal=True).
            q_idx = torch.arange(lq, device=q.device)[:, None] + (lk - lq)
            k_idx = torch.arange(lk, device=q.device)[None, :]
            scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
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
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run varlen GQA attention and return `(out [N_q, H, D], lse [H, N_q])` in natural log base."""
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"Expected 3D [tokens, heads, dim] tensors, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    if not force_pytorch and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        fa_fn = _resolve_flash_attn_varlen()
        if fa_fn is not None:
            if max_seqlen_q is None:
                diffs_q = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                max_seqlen_q = int(diffs_q.max().item()) if diffs_q.numel() > 0 else 0
            if max_seqlen_k is None:
                diffs_k = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
                max_seqlen_k = int(diffs_k.max().item()) if diffs_k.numel() > 0 else 0
            cu_q_i32 = cu_seqlens_q.to(device=q.device, dtype=torch.int32)
            cu_k_i32 = cu_seqlens_k.to(device=q.device, dtype=torch.int32)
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
            out_fa, lse_fa = res[0], res[1]
            # Normalize lse shape to [H, N_q]
            if lse_fa.ndim == 2 and lse_fa.shape[0] == q.shape[0] and lse_fa.shape[1] == q.shape[1]:
                lse_fa = lse_fa.transpose(0, 1)
            return out_fa, lse_fa.float()

    return _pytorch_varlen_sdpa_with_lse(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        causal=causal,
        softmax_scale=softmax_scale,
    )


def merge_lse(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    source: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact associative LSE combination of two partial attention states `(out_a, lse_a)` and `(out_b, lse_b)`.

    Args:
        out_a: `[N, H, D]` primary (e.g. causal suffix) attention output.
        lse_a: `[H, N]` or `[N, H]` primary log-sum-exp in natural log units.
        out_b: `[M, H, D]` secondary (e.g. flat prefix KV) attention output (`M == N` when `source is None`).
        lse_b: `[H, M]` or `[M, H]` secondary log-sum-exp in natural log units.
        source: Optional `[N]` int64 index mapping row `t` of `out_a` to row `source[t]` of `out_b`
            (`-1` means row `t` has no secondary prefix contribution and keeps `out_a[t]`).

    Returns:
        `(merged_out [N, H, D], merged_lse [H, N])`
    """
    n, num_heads, _ = out_a.shape
    la = lse_a if lse_a.shape == (num_heads, n) else lse_a.transpose(0, 1)  # [H, N]
    m_rows = out_b.shape[0]
    lb = lse_b if lse_b.shape == (num_heads, m_rows) else lse_b.transpose(0, 1)  # [H, M]

    if source is None:
        if m_rows != n:
            raise ValueError(f"out_b rows ({m_rows}) != out_a rows ({n}) without source mapping")
        b_sel = out_b.float()  # [N, H, D]
        lb_sel = lb.float()  # [H, N]
        has_b = torch.isfinite(lb_sel)  # [H, N]
    else:
        src = source.to(device=out_a.device, dtype=torch.int64)
        valid_row = src >= 0  # [N]
        safe_src = src.clamp(min=0)
        b_sel = out_b.index_select(0, safe_src).float()  # [N, H, D]
        lb_sel = lb.index_select(1, safe_src).float()  # [H, N]
        has_b = valid_row.unsqueeze(0) & torch.isfinite(lb_sel)  # [H, N]

    la_f = la.float()
    has_a = torch.isfinite(la_f)

    # Numerically stable weight w = sigmoid(lb - la) with exact -inf handling:
    diff = torch.where(has_a & has_b, lb_sel - la_f, torch.zeros_like(la_f))
    w = torch.sigmoid(diff)  # [H, N]
    w = torch.where(has_b & ~has_a, torch.ones_like(w), w)
    w = torch.where(~has_b, torch.zeros_like(w), w)

    w_nh1 = w.transpose(0, 1).unsqueeze(-1)  # [N, H, 1]
    a_f = out_a.float()
    merged = a_f + (b_sel - a_f) * w_nh1
    merged_lse = torch.logaddexp(la_f, torch.where(has_b, lb_sel, torch.full_like(la_f, float("-inf"))))
    return merged.to(out_a.dtype), merged_lse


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
    """Construct `col_meta` for CLORE flat 2-layer execution & multi-partner CacheLine Joins.

    For each anchor document `i` with prefix length `P_i` in the flat `(k_pre, v_pre)` slab
    and `M_i >= 1` suffix queries (e.g., 1 filter/map suffix or `M_i` join partner suffixes
    of lengths `[S_{i,0}, ..., S_{i,M_i-1}]`):
      - `cu_sfx` runs causal self-attention independently per suffix `[0, S_{0,0}, S_{0,0}+S_{0,1}, ...]`.
      - `cu_q_doc` groups ALL `sum_m S_{i,m}` suffix tokens of anchor `i` into ONE contiguous
        non-causal cross-attention span against anchor `i`'s prefix `[cu_k_pre[i] : cu_k_pre[i+1]]`,
        so all `M_i` join partners share a single SRAM load of anchor `i`'s prefix KV!
    """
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
    """Flat O(1) 2-layer CLORE split-attention (zero paged scatter, exact LSE merge).

    Args:
        q: `[N_sfx, H_q, D]` suffix queries.
        k_sfx: `[N_sfx, H_kv, D]` suffix keys.
        v_sfx: `[N_sfx, H_kv, D]` suffix values.
        k_pre: `[N_pre, H_kv, D]` flat layer prefix keys from 2-layer ping-pong slab (or None).
        v_pre: `[N_pre, H_kv, D]` flat layer prefix values from 2-layer ping-pong slab (or None).
        col_meta: Metadata dict from `build_cacheline_join_meta` or `ColumnarMacroBatch`.

    Returns:
        `out`: `[N_sfx, H_q, D]` exact attention output identical to full `[prefix || suffix]` causal attention.
    """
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
        merge_partial_lse(out_b, lse_b, fa_frame["q_rows"], out_c, lse_c)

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
    """Split-Geometry `T > 1` decode attention over generated tail KV + 2-layer prefix slab."""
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
    merged_out, _ = merge_lse(out_a, lse_a, out_b, lse_b)
    return merged_out
