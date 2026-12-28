"""Standalone dense transformer pipeline with optional CUDA and FP8 kernels.

The optional vLLM loader depends on its single-rank group and loader APIs.
Use a matched hardware run to assess speed and output agreement.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lore.core.attention import (
    FA_MAX_HEAD_DIM,
    GROUP,
    clore_split_decode_attention_blocks,
    deep_gemm_supported,
    flash_attention_version,
    merge_attn_quant,
    merge_partial_lse,
    varlen_sdpa_with_lse,
)

_FUSED_TRITON_KERNELS: dict[str, Any] | None = None


def _get_fused_triton_kernels() -> dict[str, Any] | None:
    """Lazily compile and cache the fused Triton forward-pass kernels on CUDA."""
    global _FUSED_TRITON_KERNELS
    if _FUSED_TRITON_KERNELS is not None:
        return _FUSED_TRITON_KERNELS
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def silu_mul_quant(
            gu_ptr,
            q_ptr,
            s_ptr,
            stride_gu,
            stride_q,
            s_stride_g,
            s_stride_t,
            HALF: tl.constexpr,
            GROUP_C: tl.constexpr,
            GPB: tl.constexpr,
            UE8M0: tl.constexpr,
        ):
            t = tl.program_id(0)
            block = tl.program_id(1)
            offs = block * GROUP_C * GPB + tl.arange(0, GROUP_C * GPB)
            gate = tl.load(gu_ptr + t * stride_gu + offs).to(tl.float32)
            up = tl.load(gu_ptr + t * stride_gu + HALF + offs).to(tl.float32)
            y = gate * tl.sigmoid(gate) * up
            y2 = tl.reshape(y, (GPB, GROUP_C))
            amax = tl.max(tl.abs(y2), axis=1)
            scale = tl.maximum(amax, 1e-10) / 448.0
            if UE8M0:
                scale = tl.math.exp2(tl.ceil(tl.math.log2(scale)))
            q = y2 / scale[:, None]
            q = tl.minimum(tl.maximum(q, -448.0), 448.0)
            tl.store(
                q_ptr + t * stride_q + offs,
                tl.reshape(q, (GROUP_C * GPB,)).to(q_ptr.dtype.element_ty),
            )
            group_index = block * GPB + tl.arange(0, GPB)
            tl.store(s_ptr + group_index * s_stride_g + t * s_stride_t, scale)

        @triton.jit
        def add_rms_norm_quant(
            x_ptr,
            res_ptr,
            w_ptr,
            q_ptr,
            s_ptr,
            stride_x,
            stride_res,
            stride_q,
            s_stride_g,
            s_stride_t,
            eps,
            H: tl.constexpr,
            BLOCK: tl.constexpr,
            GROUP_C: tl.constexpr,
            NG: tl.constexpr,
            UE8M0: tl.constexpr,
        ):
            t = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            mask = offs < H
            x = tl.load(x_ptr + t * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(res_ptr + t * stride_res + offs, mask=mask, other=0.0).to(tl.float32)
            x = x + r
            tl.store(res_ptr + t * stride_res + offs, x.to(res_ptr.dtype.element_ty), mask=mask)
            ms = tl.sum(x * x, axis=0) / H
            rstd = 1.0 / tl.sqrt(ms + eps)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = x * rstd * w
            y2 = tl.reshape(y, (BLOCK // GROUP_C, GROUP_C))
            amax = tl.max(tl.abs(y2), axis=1)
            scale = tl.maximum(amax, 1e-10) / 448.0
            if UE8M0:
                scale = tl.math.exp2(tl.ceil(tl.math.log2(scale)))
            q = y2 / scale[:, None]
            q = tl.minimum(tl.maximum(q, -448.0), 448.0)
            tl.store(
                q_ptr + t * stride_q + offs,
                tl.reshape(q, (BLOCK,)).to(q_ptr.dtype.element_ty),
                mask=mask,
            )
            group_index = tl.arange(0, BLOCK // GROUP_C)
            tl.store(
                s_ptr + group_index * s_stride_g + t * s_stride_t,
                scale,
                mask=group_index < NG,
            )

        @triton.jit
        def qk_norm_rope(
            qkv_ptr,
            q_out_ptr,
            k_out_ptr,
            cs_ptr,
            position_ptr,
            qw_ptr,
            kw_ptr,
            stride_qkv,
            stride_qo,
            stride_ko,
            eps,
            QH: tl.constexpr,
            KH: tl.constexpr,
            QH_POW2: tl.constexpr,
            KH_POW2: tl.constexpr,
            HD: tl.constexpr,
            HALF: tl.constexpr,
            HAS_NORM: tl.constexpr = True,
        ):
            t = tl.program_id(0)
            position = tl.load(position_ptr + t)
            half_offs = tl.arange(0, HALF)
            cos = tl.load(cs_ptr + position * HD + half_offs).to(tl.float32)
            sin = tl.load(cs_ptr + position * HD + HALF + half_offs).to(tl.float32)

            q_heads = tl.arange(0, QH_POW2)
            q_mask = (q_heads < QH)[:, None]
            qa_offs = q_heads[:, None] * HD + half_offs[None, :]
            qb_offs = qa_offs + HALF
            qa = tl.load(qkv_ptr + t * stride_qkv + qa_offs, mask=q_mask, other=0.0).to(tl.float32)
            qb = tl.load(qkv_ptr + t * stride_qkv + qb_offs, mask=q_mask, other=0.0).to(tl.float32)
            if HAS_NORM:
                qw_a = tl.load(qw_ptr + half_offs).to(tl.float32)
                qw_b = tl.load(qw_ptr + HALF + half_offs).to(tl.float32)
                ms = (tl.sum(qa * qa, axis=1) + tl.sum(qb * qb, axis=1)) / HD
                rstd = 1.0 / tl.sqrt(ms + eps)
                qa = qa * rstd[:, None] * qw_a[None, :]
                qb = qb * rstd[:, None] * qw_b[None, :]
            out_a = qa * cos[None, :] - qb * sin[None, :]
            out_b = qb * cos[None, :] + qa * sin[None, :]
            tl.store(q_out_ptr + t * stride_qo + qa_offs, out_a.to(q_out_ptr.dtype.element_ty), mask=q_mask)
            tl.store(q_out_ptr + t * stride_qo + qb_offs, out_b.to(q_out_ptr.dtype.element_ty), mask=q_mask)

            k_heads = tl.arange(0, KH_POW2)
            k_mask = (k_heads < KH)[:, None]
            ka_offs = k_heads[:, None] * HD + half_offs[None, :]
            kb_offs = ka_offs + HALF
            base = qkv_ptr + t * stride_qkv + QH * HD
            ka = tl.load(base + ka_offs, mask=k_mask, other=0.0).to(tl.float32)
            kb = tl.load(base + kb_offs, mask=k_mask, other=0.0).to(tl.float32)
            if HAS_NORM:
                kw_a = tl.load(kw_ptr + half_offs).to(tl.float32)
                kw_b = tl.load(kw_ptr + HALF + half_offs).to(tl.float32)
                ms = (tl.sum(ka * ka, axis=1) + tl.sum(kb * kb, axis=1)) / HD
                rstd = 1.0 / tl.sqrt(ms + eps)
                ka = ka * rstd[:, None] * kw_a[None, :]
                kb = kb * rstd[:, None] * kw_b[None, :]
            out_a = ka * cos[None, :] - kb * sin[None, :]
            out_b = kb * cos[None, :] + ka * sin[None, :]
            tl.store(k_out_ptr + t * stride_ko + ka_offs, out_a.to(k_out_ptr.dtype.element_ty), mask=k_mask)
            tl.store(k_out_ptr + t * stride_ko + kb_offs, out_b.to(k_out_ptr.dtype.element_ty), mask=k_mask)

        @triton.jit
        def kv_row_scatter(
            k_src_ptr,
            v_src_ptr,
            k_dst_ptr,
            v_dst_ptr,
            src_rows_ptr,
            dst_rows_ptr,
            ROW: tl.constexpr,
            ROW_POW2: tl.constexpr,
        ):
            i = tl.program_id(0)
            s = tl.load(src_rows_ptr + i)
            d = tl.load(dst_rows_ptr + i)
            offs = tl.arange(0, ROW_POW2)
            mask = (offs < ROW) & (d >= 0)
            k = tl.load(k_src_ptr + s * ROW + offs, mask=mask)
            tl.store(k_dst_ptr + d * ROW + offs, k, mask=mask)
            v = tl.load(v_src_ptr + s * ROW + offs, mask=mask)
            tl.store(v_dst_ptr + d * ROW + offs, v, mask=mask)

        _FUSED_TRITON_KERNELS = {
            "silu": silu_mul_quant,
            "norm": add_rms_norm_quant,
            "qk": qk_norm_rope,
            "kv_scatter": kv_row_scatter,
        }
        return _FUSED_TRITON_KERNELS
    except Exception:
        return None


class _SingleRankGroup:
    """Identity distributed group stub allowing vLLM's `get_model` to load TP=1 weights standalone."""

    world_size = 1
    rank = 0
    rank_in_group = 0
    local_rank = 0
    ranks = [0]
    first_rank = 0
    last_rank = 0
    device_index = 0
    cpu_group = None
    device_group = None
    device_communicator = None
    unique_name = "lore_single"
    torch_distributed_backend = None

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.device_group = self

    def size(self) -> int:
        return 1

    @property
    def is_first_rank(self) -> bool:
        return True

    @property
    def is_last_rank(self) -> bool:
        return True

    def all_reduce(self, x: Any) -> Any:
        return x

    def all_gather(self, x: Any, dim: int = -1) -> Any:
        del dim
        return x

    def reduce_scatter(self, x: Any, dim: int = -1) -> Any:
        del dim
        return x

    def broadcast(self, x: Any, src: int = 0) -> Any:
        del src
        return x

    def broadcast_object(self, obj: Any = None, src: int = 0) -> Any:
        del src
        return obj

    def prepare_communication_buffer_for_model(self, model: nn.Module) -> None:
        del model


def install_vllm_single_rank_groups(device: str | torch.device = "cuda:0") -> None:
    """Install TP=1 identity group stubs into `vllm.distributed.parallel_state`."""
    from vllm.distributed import parallel_state as ps

    grp = _SingleRankGroup(torch.device(device))
    for attr in ("_WORLD", "_INNER_DP_WORLD", "_TP", "_PP", "_DP", "_EP", "_PCP", "_DCP"):
        if hasattr(ps, attr):
            setattr(ps, attr, grp)
    if hasattr(ps, "_NODE_COUNT"):
        ps._NODE_COUNT = 1


def load_vllm_backbone(
    model_name_or_path: str,
    *,
    device: str = "cuda:0",
    dtype: str = "auto",
    quantization: str | None = None,
    trust_remote_code: bool = False,
) -> nn.Module:
    """Load processed model weights via vLLM's public loader library (0 EngineCore / 0 Scheduler)."""
    _ensure_cuda_home_for_deep_gemm()
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model

    target_dev = torch.device(device)
    install_vllm_single_rank_groups(target_dev)
    dev_ctx = torch.cuda.device(target_dev) if target_dev.type == "cuda" else torch.no_grad()
    with dev_ctx:
        eargs = EngineArgs(
            model=model_name_or_path,
            dtype=dtype,
            quantization=quantization,
            trust_remote_code=trust_remote_code,
        )
        vllm_cfg: VllmConfig = eargs.create_engine_config()
        with set_current_vllm_config(vllm_cfg):
            model = get_model(vllm_config=vllm_cfg)
        model = model.to(target_dev)
    return model.eval()


def build_neox_cos_sin_cache(
    max_positions: int,
    head_dim: int,
    *,
    rope_theta: float = 10000.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build `[max_positions, head_dim]` `[cos || sin]` rotary cache matching Neox/Qwen/Llama RoPE."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, half, dtype=torch.float32, device=device) / float(half))
    )
    pos = torch.arange(max_positions, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def apply_neox_rope_flat(
    x_2d: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Apply Neox rotary embedding to `[N, num_heads * head_dim]` tensor."""
    n = x_2d.shape[0]
    if n == 0:
        return x_2d
    half = head_dim // 2
    cs = cos_sin_cache.index_select(0, positions)
    cos = cs[:, None, :half].float()
    sin = cs[:, None, half:].float()
    x3 = x_2d.view(n, num_heads, head_dim).float()
    a, b = x3[..., :half], x3[..., half:]
    out = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
    return out.to(x_2d.dtype).reshape(n, num_heads * head_dim)


def _norm_eps(norm_mod: nn.Module) -> float:
    return float(
        getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6))
    )


def _ensure_cuda_home_for_deep_gemm() -> bool:
    """Auto-discover an executable `nvcc` and set `CUDA_HOME` if needed for DeepGEMM JIT."""
    import os
    import shutil
    import sys
    from pathlib import Path

    def _valid_home(p: Path | str | None) -> bool:
        if not p:
            return False
        nvcc = Path(p) / "bin" / "nvcc"
        return nvcc.is_file() and os.access(nvcc, os.X_OK)

    for key in ("CUDA_HOME", "CUDA_PATH"):
        cur = os.environ.get(key)
        if _valid_home(cur):
            return True

    which_nvcc = shutil.which("nvcc")
    if which_nvcc and os.access(which_nvcc, os.X_OK):
        home = str(Path(which_nvcc).resolve().parent.parent)
        os.environ["CUDA_HOME"] = home
        return True

    candidates = [
        Path("/usr/local/cuda"),
        Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu13",
        Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu12",
        Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cuda_nvcc",
        Path(sys.base_prefix) / "lib/python3.12/site-packages/nvidia/cu13",
        Path(sys.base_prefix) / "lib/python3.12/site-packages/nvidia/cuda_nvcc",
        Path.home() / "ws1129/cuda130/nvidia/cu13",
        Path.home() / "ws1129/cuda130",
        Path.home() / "kvb-venv/lib/python3.12/site-packages/nvidia/cu13",
        Path.home() / "kvb-venv/lib/python3.12/site-packages/nvidia/cuda_nvcc",
    ]
    for cand in candidates:
        if _valid_home(cand):
            os.environ["CUDA_HOME"] = str(cand)
            cur_path = os.environ.get("PATH", "")
            bin_dir = str(cand / "bin")
            if bin_dir not in cur_path.split(":"):
                os.environ["PATH"] = f"{bin_dir}:{cur_path}" if cur_path else bin_dir
            return True
    return False


class StandaloneAttentionEngine:
    """Hardware-parity kernel & attention engine driving `kv_columnar`, `kv_columnar_decode`,
    `kv_qcol_paged`, and `kv_multigpu` (`CLORE-MG` & `CLORE-PP`).

    On CUDA GPUs:
      - Runs vLLM C++ `rms_norm` / in-place `fused_add_rms_norm` / `silu_and_mul`
      - Runs fused Triton `qk_norm_rope`, `add_rms_norm_quant`, `silu_mul_quant`,
        `merge_attn_quant`, `kv_row_scatter`, and `broadcast_rope_qkv`
      - Runs Hopper/Blackwell `DeepGEMM` (`fp8_gemm_nt`) or Triton `w8a8_triton_block_scaled_mm`
        for `float8_e4m3fn` block-128 quantized models (`Qwen3-4B-FP8`)
      - Runs FlashAttention-2 / 3 / 4 varlen and paged attention
    On CPU:
      - Seamlessly falls back to exact PyTorch operations with zero CUDA requirement.
    """

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        cos_sin_cache: torch.Tensor | None = None,
        rotary_module: nn.Module | None = None,
        fp8: bool = False,
        arena: Any = None,
        kernels: str = "lore",
    ) -> None:
        self.torch = torch
        self.arena = arena
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.cos_sin_cache = cos_sin_cache
        self.rotary_module = rotary_module
        self.rotary = (
            rotary_module
            if rotary_module is not None
            else (SimpleNamespace(cos_sin_cache=cos_sin_cache) if cos_sin_cache is not None else None)
        )
        self.is_fp8 = bool(fp8)
        self.fp8 = torch.float8_e4m3fn
        self.kernels = kernels  # "lore" (fused Triton) or "vllm"

        self.fa_version = 2
        self.use_deep_gemm = False
        self.use_ue8m0 = False
        self._has_vllm_ops = False
        self._vllm_ops: Any = None
        self._has_silu_op = hasattr(getattr(torch.ops, "_C", None), "silu_and_mul")

        if torch.cuda.is_available():
            has_nvcc = _ensure_cuda_home_for_deep_gemm()
            try:
                cap = torch.cuda.get_device_capability()
                self.fa_version = flash_attention_version(cap)
                self.use_deep_gemm = bool(has_nvcc and deep_gemm_supported(cap))
            except Exception:
                pass
            try:
                from vllm import _custom_ops as _ops

                self._vllm_ops = _ops
                self._has_vllm_ops = True
                self._has_silu_op = hasattr(getattr(torch.ops, "_C", None), "silu_and_mul")
            except Exception:
                pass
            if self.use_deep_gemm:
                try:
                    from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

                    self.use_ue8m0 = bool(is_deep_gemm_e8m0_used())
                except Exception:
                    self.use_ue8m0 = False

    # ---- RMSNorm & Quantization ---------------------------------------------

    def rms_norm(self, x: torch.Tensor, norm_mod: nn.Module) -> torch.Tensor:
        ops = self._vllm_ops
        if x.is_cuda and ops is not None and hasattr(norm_mod, "weight"):
            width = x.shape[-1]
            rows = x.reshape(-1, width)
            if rows.shape[0] == 0:
                return torch.empty_like(x)
            if not rows.is_contiguous():
                rows = rows.contiguous()
            out = torch.empty_like(rows)
            ops.rms_norm(out, rows, norm_mod.weight, _norm_eps(norm_mod))
            return out.view(x.shape)
        out = norm_mod(x)
        return out[0] if isinstance(out, tuple) else out

    def fused_add_rms_norm(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        norm_mod: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add `hidden` into `residual` IN-PLACE (when `residual is not None`) and return `(normed, residual)`."""
        if residual is None:
            return self.rms_norm(hidden, norm_mod), hidden
        if hidden.shape[0] == 0:
            return hidden, residual
        ops = self._vllm_ops
        if hidden.is_cuda and ops is not None and hasattr(norm_mod, "weight"):
            if not hidden.is_contiguous():
                hidden = hidden.contiguous()
            if not residual.is_contiguous():
                residual = residual.contiguous()
            ops.fused_add_rms_norm(hidden, residual, norm_mod.weight, _norm_eps(norm_mod))
            return hidden, residual
        residual.add_(hidden)
        normed = self.rms_norm(residual, norm_mod)
        return normed, residual

    def _col_major_scales(self, num_tokens: int, width: int, device: torch.device) -> torch.Tensor:
        aligned_m = (num_tokens + 3) & ~3
        return torch.empty(
            (width // GROUP, aligned_m), dtype=torch.float32, device=device
        ).permute(-1, -2)[:num_tokens]

    def quant(
        self,
        x: torch.Tensor,
        *,
        output: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.is_fp8:
            if output is not None:
                output[0].copy_(x)
                return output[0], None
            return x, None
        if x.is_cuda:
            try:
                from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                    get_fp8_min_max,
                    per_token_group_quant_fp8,
                )

                if output is not None and output[1] is not None:
                    assert x.is_contiguous()
                    torch.ops._C.per_token_group_fp8_quant(
                        x, *output, GROUP, 1e-10, *get_fp8_min_max(), self.use_ue8m0, True, False
                    )
                    return output
                return per_token_group_quant_fp8(
                    x, group_size=GROUP, column_major_scales=True, use_ue8m0=self.use_ue8m0
                )
            except Exception:
                pass
        n, width = x.shape
        y2 = x.float().view(n, width // GROUP, GROUP)
        amax = y2.abs().amax(dim=-1).clamp(min=1e-10)
        scale = amax / 448.0
        if self.use_ue8m0:
            scale = torch.exp2(torch.ceil(torch.log2(scale)))
        q = (y2 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(self.fp8).reshape(n, width)
        return q, scale

    def norm_quant(
        self,
        hidden: torch.Tensor,
        norm_mod: nn.Module,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """RMSNorm (+ in-place residual add when given) + optional fused group-128 FP8 quant."""
        if residual is None:
            return self.quant(self.rms_norm(hidden, norm_mod))
        if (
            self.is_fp8
            and self.kernels == "lore"
            and hidden.is_cuda
            and hasattr(norm_mod, "weight")
            and hidden.shape[-1] % GROUP == 0
        ):
            tk = _get_fused_triton_kernels()
            if tk is not None:
                n, h = hidden.shape
                block = 1 << (h - 1).bit_length()
                q = torch.empty((n, h), dtype=self.fp8, device=hidden.device)
                scales = self._col_major_scales(n, h, hidden.device)
                tk["norm"][(n,)](
                    hidden,
                    residual,
                    norm_mod.weight,
                    q,
                    scales,
                    hidden.stride(0),
                    residual.stride(0),
                    q.stride(0),
                    scales.stride(1),
                    scales.stride(0),
                    _norm_eps(norm_mod),
                    H=h,
                    BLOCK=block,
                    GROUP_C=GROUP,
                    NG=h // GROUP,
                    UE8M0=self.use_ue8m0,
                )
                return q, scales
        normed, _ = self.fused_add_rms_norm(hidden, residual, norm_mod)
        return self.quant(normed)

    def activation_quant(
        self,
        gate_up: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fused `SiLU(gate) * up` (+ group-128 FP8 quant when `is_fp8`)."""
        n, doubled = gate_up.shape
        half = doubled // 2
        if self.is_fp8 and self.kernels == "lore" and gate_up.is_cuda and half % (GROUP * 4) == 0:
            tk = _get_fused_triton_kernels()
            if tk is not None:
                gpb = 4
                q = torch.empty((n, half), dtype=self.fp8, device=gate_up.device)
                scales = self._col_major_scales(n, half, gate_up.device)
                tk["silu"][(n, half // (GROUP * gpb))](
                    gate_up,
                    q,
                    scales,
                    gate_up.stride(0),
                    q.stride(0),
                    scales.stride(1),
                    scales.stride(0),
                    HALF=half,
                    GROUP_C=GROUP,
                    GPB=gpb,
                    UE8M0=self.use_ue8m0,
                )
                return q, scales
        if gate_up.is_cuda and self._has_silu_op:
            out = torch.empty((n, half), dtype=gate_up.dtype, device=gate_up.device)
            torch.ops._C.silu_and_mul(out, gate_up)
            return self.quant(out)
        g, u = gate_up.chunk(2, dim=-1)
        return self.quant(F.silu(g) * u)

    @staticmethod
    def _weight_scale(linear: nn.Module) -> torch.Tensor:
        for name in ("weight_scale", "weight_scale_inv"):
            sc = getattr(linear, name, None)
            if sc is not None:
                return sc
        raise AttributeError(f"No FP8 weight scale on {type(linear).__name__}")

    def gemm(
        self,
        q_input: torch.Tensor,
        input_scale: torch.Tensor | None,
        linear: nn.Module,
    ) -> torch.Tensor:
        """Execute BF16/FP16 linear, Hopper/Blackwell DeepGEMM FP8, or vLLM quantized linear."""
        if not self.is_fp8:
            if hasattr(linear, "weight") and linear.weight.dtype == q_input.dtype:
                bias = getattr(linear, "bias", None)
                return F.linear(q_input, linear.weight, bias)
            out = linear(q_input)
            return out[0] if isinstance(out, tuple) else out

        assert input_scale is not None
        weight_scale = self._weight_scale(linear)
        if q_input.is_cuda:
            if self.use_deep_gemm:
                try:
                    from vllm.utils.deep_gemm import fp8_gemm_nt

                    out = torch.empty(
                        (q_input.shape[0], linear.weight.shape[0]),
                        dtype=torch.bfloat16,
                        device=q_input.device,
                    )
                    fp8_gemm_nt(
                        (q_input, input_scale),
                        (linear.weight, weight_scale),
                        out,
                        is_deep_gemm_e8m0_used=self.use_ue8m0,
                    )
                    return out
                except RuntimeError:
                    pass
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                w8a8_triton_block_scaled_mm,
            )

            groups = q_input.shape[-1] // GROUP
            tokens = q_input.shape[0]
            act_s = (
                input_scale
                if input_scale.shape == (tokens, groups)
                else input_scale.transpose(0, 1)
            )
            return w8a8_triton_block_scaled_mm(
                q_input,
                linear.weight,
                act_s,
                weight_scale,
                [GROUP, GROUP],
                output_dtype=torch.bfloat16,
            )

        # CPU block-128 FP8 dequant fallback for CPU unit testing of FP8 modules
        n, k_dim = q_input.shape
        out_dim = linear.weight.shape[0]
        act_f = (
            q_input.float().view(n, k_dim // GROUP, GROUP)
            * input_scale.float().view(n, k_dim // GROUP, 1)
        ).reshape(n, k_dim)
        w_f = linear.weight.float()
        if weight_scale.ndim == 2:
            w_f = (
                w_f.view(out_dim // GROUP, GROUP, k_dim // GROUP, GROUP)
                * weight_scale.float().view(out_dim // GROUP, 1, k_dim // GROUP, 1)
            ).reshape(out_dim, k_dim)
        else:
            w_f = w_f * weight_scale.float()
        return F.linear(act_f, w_f).to(torch.bfloat16)

    # ---- RoPE, Fused QK-Norm-RoPE & Layer-0 Broadcast -----------------------

    def _ensure_cos_sin_on(self, device: torch.device) -> torch.Tensor | None:
        cs = self.cos_sin_cache
        if cs is None and self.rotary_module is not None and hasattr(self.rotary_module, "cos_sin_cache"):
            cs = self.rotary_module.cos_sin_cache
        if cs is not None and cs.device != device:
            cs = cs.to(device)
            self.cos_sin_cache = cs
            if self.rotary is not None:
                self.rotary = SimpleNamespace(cos_sin_cache=cs)
        return cs

    def qk_norm_rope(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        attn: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-launch fused per-head Q/K RMSNorm + Neox RoPE on CUDA, exact fallback on CPU."""
        n = qkv.shape[0]
        qw = self.num_q_heads * self.head_dim
        kw = self.num_kv_heads * self.head_dim
        has_q_norm = hasattr(attn, "q_norm") and attn.q_norm is not None
        has_k_norm = hasattr(attn, "k_norm") and attn.k_norm is not None
        cs = self._ensure_cos_sin_on(qkv.device)

        if (
            self.kernels == "lore"
            and qkv.is_cuda
            and qkv.dtype == torch.bfloat16
            and cs is not None
            and (has_q_norm == has_k_norm)
        ):
            tk = _get_fused_triton_kernels()
            if tk is not None:
                q = torch.empty((n, qw), dtype=torch.bfloat16, device=qkv.device)
                k = torch.empty((n, kw), dtype=torch.bfloat16, device=qkv.device)
                eps = _norm_eps(attn.q_norm) if has_q_norm else 1e-6
                qw_ptr = attn.q_norm.weight if has_q_norm else q
                kw_ptr = attn.k_norm.weight if has_k_norm else k
                tk["qk"][(n,)](
                    qkv,
                    q,
                    k,
                    cs,
                    positions,
                    qw_ptr,
                    kw_ptr,
                    qkv.stride(0),
                    q.stride(0),
                    k.stride(0),
                    eps,
                    QH=self.num_q_heads,
                    KH=self.num_kv_heads,
                    QH_POW2=1 << (self.num_q_heads - 1).bit_length(),
                    KH_POW2=1 << (self.num_kv_heads - 1).bit_length(),
                    HD=self.head_dim,
                    HALF=self.head_dim // 2,
                    HAS_NORM=has_q_norm,
                )
                return q, k

        q, k, _ = qkv.split([qw, kw, kw], dim=-1)
        if has_q_norm:
            q = self.rms_norm(q.reshape(-1, self.head_dim).contiguous(), attn.q_norm).reshape(n, qw)
        if has_k_norm:
            k = self.rms_norm(k.reshape(-1, self.head_dim).contiguous(), attn.k_norm).reshape(n, kw)
        return self.apply_rope(q, k, positions, attn_mod=attn)

    def apply_rope(
        self,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        positions: torch.Tensor,
        attn_mod: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rot = getattr(attn_mod, "rotary_emb", None) if attn_mod is not None else self.rotary_module
        if rot is not None and self.cos_sin_cache is None and q_flat.is_cuda:
            try:
                rq, rk = rot(positions, q_flat, k_flat)
                return rq, rk
            except Exception:
                pass
        cs = self._ensure_cos_sin_on(q_flat.device)
        if cs is not None:
            return (
                apply_neox_rope_flat(q_flat, positions, cs, self.num_q_heads, self.head_dim),
                apply_neox_rope_flat(k_flat, positions, cs, self.num_kv_heads, self.head_dim),
            )
        if rot is not None:
            try:
                rq, rk = rot(positions, q_flat, k_flat)
                return rq, rk
            except Exception:
                pass
        return q_flat, k_flat

    def broadcast_rope_qkv(
        self,
        base_q: torch.Tensor,
        base_k: torch.Tensor,
        base_v: torch.Tensor,
        positions: torch.Tensor,
        row_to_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Broadcast pre-RoPE Layer-0 Q/K/V across `N` rows and apply offset RoPE via fused Triton."""
        n = int(positions.shape[0])
        s = int(base_q.shape[0])
        cs = self._ensure_cos_sin_on(base_q.device)
        if base_q.is_cuda and base_q.dtype == torch.bfloat16 and cs is not None:
            try:
                from lore.core.kv_scatter import broadcast_rope_qkv as triton_bcast

                return triton_bcast(
                    torch,
                    base_q,
                    base_k,
                    base_v,
                    cs,
                    positions,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    row_to_base=row_to_base,
                )
            except Exception:
                pass

        if row_to_base is not None:
            idx = row_to_base.to(device=base_q.device, dtype=torch.int64)
        else:
            idx = torch.arange(n, device=base_q.device, dtype=torch.int64) % max(1, s)
        q_exp = base_q.index_select(0, idx)
        k_exp = base_k.index_select(0, idx)
        v_exp = base_v.index_select(0, idx).contiguous()
        q_rot, k_rot = self.apply_rope(q_exp, k_exp, positions)
        return q_rot, k_rot, v_exp

    def kv_row_scatter(
        self,
        k3: torch.Tensor,
        v3: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        layer: int,
    ) -> None:
        """Scatter fresh KV rows `[N, H_kv, D]` into `arena.layer_kv(layer)`."""
        if self.arena is None or src.numel() == 0:
            return
        k_pool, v_pool = self.arena.layer_kv(layer)
        if k3.is_cuda:
            tk = _get_fused_triton_kernels()
            if tk is not None:
                k3c = k3.contiguous()
                v3c = v3.contiguous()
                n = src.shape[0]
                row = k3c.shape[1] * k3c.shape[2]
                tk["kv_scatter"][(n,)](
                    k3c,
                    v3c,
                    k_pool,
                    v_pool,
                    src,
                    dst,
                    ROW=row,
                    ROW_POW2=1 << (row - 1).bit_length(),
                )
                return
        valid = dst >= 0
        s_idx = src[valid].to(device=k3.device, dtype=torch.int64)
        d_idx = dst[valid].to(device=k_pool.device, dtype=torch.int64)
        k_pool.index_copy_(0, d_idx, k3.index_select(0, s_idx))
        v_pool.index_copy_(0, d_idx, v3.index_select(0, s_idx))

    # ---- Attention Paths (Columnar T=1, Columnar Decode T>1, Paged Arena) ---

    def attention_columnar(
        self,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        k_pre: torch.Tensor | None,
        v_pre: torch.Tensor | None,
        col_meta: dict[str, Any],
        *,
        output: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Flat split attention for transient 2-layer columnar execution (zero paged scatter)
        with fused `merge_attn_quant` (register-fused LSE merge + optional FP8 `o_proj` quant).
        """
        n = q_flat.shape[0]
        H, KH, D = self.num_q_heads, self.num_kv_heads, self.head_dim
        q3 = q_flat.view(n, H, D)
        k3 = k_flat.view(n, KH, D)
        v3 = v_flat.contiguous().view(n, KH, D)
        ver = 4 if D > FA_MAX_HEAD_DIM else self.fa_version

        has_pre = (
            k_pre is not None
            and v_pre is not None
            and k_pre.shape[0] > 0
            and int(col_meta.get("max_k_pre", 0)) > 0
        )
        if not has_pre:
            target = output[0].view(n, H, D) if (output is not None and not self.is_fp8) else None
            out_a, lse_a = varlen_sdpa_with_lse(
                q3,
                k3,
                v3,
                col_meta["cu_sfx"],
                col_meta["cu_sfx"],
                col_meta["max_sfx"],
                col_meta["max_sfx"],
                causal=True,
                fa_version=ver,
                output=target,
                queries_nonempty=col_meta.get("sfx_nonempty", False),
            )
            fa_frame = col_meta.get("frame_attn")
            if fa_frame is not None:
                out_c, lse_c = varlen_sdpa_with_lse(
                    q3.index_select(0, fa_frame["q_rows"]),
                    k3.index_select(0, fa_frame["k_rows"]),
                    v3.index_select(0, fa_frame["k_rows"]),
                    fa_frame["cu_q"],
                    fa_frame["cu_k"],
                    fa_frame["max_q"],
                    fa_frame["max_k"],
                    causal=False,
                    fa_version=ver,
                )
                merge_partial_lse(out_a, lse_a, fa_frame["q_rows"], out_c, lse_c)
            return self.quant(out_a.view(n, H * D), output=output)

        assert k_pre is not None and v_pre is not None
        out_a, lse_a = varlen_sdpa_with_lse(
            q3,
            k3,
            v3,
            col_meta["cu_sfx"],
            col_meta["cu_sfx"],
            col_meta["max_sfx"],
            col_meta["max_sfx"],
            causal=True,
            fa_version=ver,
            queries_nonempty=col_meta.get("sfx_nonempty", False),
        )

        src = col_meta.get("source")
        if src is not None and bool(col_meta.get("has_partial_prefix", False)):
            valid_q_rows = torch.nonzero(src >= 0, as_tuple=False).squeeze(-1)
            q_doc = q3.index_select(0, valid_q_rows)
        else:
            q_doc = q3

        out_b, lse_b = varlen_sdpa_with_lse(
            q_doc,
            k_pre,
            v_pre,
            col_meta["cu_q_doc"],
            col_meta["cu_k_pre"],
            col_meta["max_q_doc"],
            col_meta["max_k_pre"],
            causal=False,
            fa_version=ver,
            queries_nonempty=col_meta.get("doc_queries_nonempty", False),
        )

        fa_frame = col_meta.get("frame_attn")
        if fa_frame is not None:
            out_c, lse_c = varlen_sdpa_with_lse(
                q3.index_select(0, fa_frame["q_rows"]),
                k3.index_select(0, fa_frame["k_rows"]),
                v3.index_select(0, fa_frame["k_rows"]),
                fa_frame["cu_q"],
                fa_frame["cu_k"],
                fa_frame["max_q"],
                fa_frame["max_k"],
                causal=False,
                fa_version=ver,
            )
            if src is None:
                merge_partial_lse(out_b, lse_b, fa_frame["q_rows"], out_c, lse_c)
            else:
                merge_partial_lse(out_a, lse_a, fa_frame["q_rows"], out_c, lse_c)

        return merge_attn_quant(
            out_a,
            lse_a,
            out_b,
            lse_b,
            source=src,
            is_fp8=self.is_fp8,
            use_ue8m0=self.use_ue8m0,
            output=output,
        )

    def attention_columnar_decode(
        self,
        q_flat: torch.Tensor,
        k_tail_blocks: torch.Tensor,
        v_tail_blocks: torch.Tensor,
        k_pre: torch.Tensor | None,
        v_pre: torch.Tensor | None,
        decode_meta: dict[str, Any],
        *,
        output: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Split-Geometry `T > 1` decode attention over `SplitGeometryTailKV` paged blocks
        and 2-layer flat prefix slab `(k_pre, v_pre)` for `Col-AR` and `Self-Speculative`.
        """
        n = q_flat.shape[0]
        q3 = q_flat.view(n, self.num_q_heads, self.head_dim)
        return clore_split_decode_attention_blocks(
            q3,
            k_tail_blocks,
            v_tail_blocks,
            k_pre,
            v_pre,
            decode_meta,
            is_fp8=self.is_fp8,
            use_ue8m0=self.use_ue8m0,
            output=output,
        )

    def attention_paged(
        self,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor | None,
        v_flat: torch.Tensor | None,
        *,
        layer: int,
        cu_q: torch.Tensor,
        max_q: int,
        block_table: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqused_k: int,
        write_src: torch.Tensor | None = None,
        write_dst: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Write fresh KV rows into `self.arena` (if provided) and run causal paged attention."""
        if self.arena is None:
            raise RuntimeError("attention_paged requires an attached `KVArena`")
        n = q_flat.shape[0]
        H, KH, D = self.num_q_heads, self.num_kv_heads, self.head_dim
        if k_flat is not None and v_flat is not None and write_src is not None and write_dst is not None:
            self.kv_row_scatter(
                k_flat.view(n, KH, D),
                v_flat.contiguous().view(n, KH, D),
                write_src,
                write_dst,
                layer,
            )
        kp, vp = self.arena.paged_kv(layer)
        q3 = q_flat.view(n, H, D)
        ver = 4 if D > FA_MAX_HEAD_DIM else self.fa_version
        out, _ = varlen_sdpa_with_lse(
            q3,
            kp,
            vp,
            cu_q,
            None,
            max_q,
            max_seqused_k,
            block_table=block_table,
            seqused_k=seqused_k,
            causal=True,
            fa_version=ver,
        )
        return self.quant(out.view(n, H * D))


class StandaloneCLOREPipeline:
    """Engine-decoupled, hardware-parity Transformer pipeline driving `kv_columnar`,
    `kv_columnar_decode`, `kv_qcol_paged`, and `kv_multigpu`.
    """

    supports_columnar = True

    def __init__(
        self,
        *,
        embed: nn.Module,
        layers: Sequence[nn.Module],
        final_norm: nn.Module,
        lm_head: nn.Module | None,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        max_positions: int = 32768,
        cos_sin_cache: torch.Tensor | None = None,
        arena: Any = None,
        kernels: str = "lore",
        model_name: str = "standalone_clore",
    ) -> None:
        self.embed = embed
        self.layers = list(layers)
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.max_positions = int(max_positions)
        self.model_name = model_name
        self.compute_logits = None
        self._sliced_head_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
        if self.num_q_heads % self.num_kv_heads or self.head_dim % 2:
            raise ValueError("Expected integral GQA groups and an even rotary head dimension")

        ref_param = next(self.embed.parameters(), next(self.layers[0].parameters()))
        self.device = ref_param.device
        self.dtype = ref_param.dtype if ref_param.dtype.is_floating_point else torch.bfloat16

        attn0 = self.layers[0].self_attn
        proj0 = getattr(attn0, "qkv_proj", getattr(attn0, "q_proj", None))
        is_fp8 = bool(
            proj0 is not None
            and hasattr(proj0, "weight")
            and proj0.weight.dtype == torch.float8_e4m3fn
            and (hasattr(proj0, "weight_scale") or hasattr(proj0, "weight_scale_inv"))
        )

        rot_mod = getattr(attn0, "rotary_emb", None)
        if cos_sin_cache is None and rot_mod is not None and hasattr(rot_mod, "cos_sin_cache"):
            cos_sin_cache = rot_mod.cos_sin_cache
        elif cos_sin_cache is None and use_rope and rot_mod is None:
            cos_sin_cache = build_neox_cos_sin_cache(
                max_positions, self.head_dim, rope_theta=rope_theta, device=self.device
            )

        if cos_sin_cache is not None:
            if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != self.head_dim:
                raise ValueError("CLORE requires full-head NeoX rotary embeddings")
            self.max_positions = min(self.max_positions, len(cos_sin_cache))
        self.engine = StandaloneAttentionEngine(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            cos_sin_cache=cos_sin_cache,
            rotary_module=rot_mod,
            fp8=is_fp8,
            arena=arena,
            kernels=kernels,
        )

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        num_q_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        max_positions: int | None = None,
        arena: Any = None,
        kernels: str = "lore",
        model_name: str | None = None,
    ) -> "StandaloneCLOREPipeline":
        """Wrap any vLLM-loaded (BF16 or FP8), HuggingFace `transformers`, or PyTorch model."""
        root = getattr(model, "language_model", model)
        backbone = getattr(root, "model", root)
        layers = getattr(backbone, "layers", None)
        embed = getattr(backbone, "embed_tokens", None)
        final_norm = getattr(backbone, "norm", None)
        lm_head = getattr(root, "lm_head", getattr(model, "lm_head", None))
        if layers is None or embed is None or final_norm is None:
            raise ValueError(
                f"Model {type(model).__name__} must expose (embed_tokens, layers, norm)"
            )

        cfg = getattr(model, "config", None)
        attn0 = layers[0].self_attn
        h_dim = (
            head_dim
            or getattr(attn0, "head_dim", None)
            or getattr(model, "head_dim", None)
            or (
                int(attn0.q_norm.weight.shape[0])
                if hasattr(attn0, "q_norm") and attn0.q_norm is not None and hasattr(attn0.q_norm, "weight")
                else None
            )
        )
        q_h = (
            num_q_heads
            or getattr(attn0, "num_heads", None)
            or getattr(model, "q_heads", None)
            or getattr(cfg, "num_attention_heads", None)
            or (
                int(attn0.q_proj.weight.shape[0]) // int(h_dim)
                if h_dim and hasattr(attn0, "q_proj") and hasattr(attn0.q_proj, "weight")
                else None
            )
        )
        kv_h = (
            num_kv_heads
            or getattr(attn0, "num_kv_heads", None)
            or getattr(attn0, "num_key_value_heads", None)
            or getattr(model, "kv_heads", None)
            or getattr(cfg, "num_key_value_heads", None)
            or (
                int(attn0.k_proj.weight.shape[0]) // int(h_dim)
                if h_dim and hasattr(attn0, "k_proj") and hasattr(attn0.k_proj, "weight")
                else q_h
            )
        )
        if h_dim is None and cfg is not None and hasattr(cfg, "hidden_size") and q_h:
            h_dim = int(getattr(cfg, "hidden_size")) // int(q_h)
        if not (q_h and kv_h and h_dim):
            raise ValueError("Could not infer (num_q_heads, num_kv_heads, head_dim); pass explicitly.")
        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        if use_rope and rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("Scaled and multimodal rotary embeddings need a model-specific pipeline")
        if getattr(cfg, "sliding_window", None) or getattr(cfg, "model_type", "") in {"gemma", "gemma2", "gemma3"}:
            raise ValueError("Unsupported attention or embedding semantics for the dense Qwen pipeline")
        theta = float(rope.get("rope_theta", getattr(cfg, "rope_theta", None) or rope_theta))
        limit = int(max_positions or getattr(cfg, "max_position_embeddings", None) or 32768)
        cache = None
        if use_rope and hasattr(backbone, "rotary_emb") and not hasattr(attn0, "rotary_emb"):
            weight = embed.weight
            cache = build_neox_cos_sin_cache(
                limit, int(h_dim), rope_theta=theta, device=weight.device
            ).to(weight.dtype)
        pipeline = cls(
            embed=embed,
            layers=list(layers),
            final_norm=final_norm,
            lm_head=lm_head,
            num_q_heads=int(q_h),
            num_kv_heads=int(kv_h),
            head_dim=int(h_dim),
            use_rope=use_rope,
            rope_theta=theta,
            max_positions=limit,
            cos_sin_cache=cache,
            arena=arena,
            kernels=kernels,
            model_name=model_name or getattr(cfg, "_name_or_path", None) or "standalone_clore",
        )
        pipeline.compute_logits = getattr(root, "compute_logits", None)
        return pipeline

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        loader: str = "auto",
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.bfloat16,
        quantization: str | None = None,
        trust_remote_code: bool = False,
        arena: Any = None,
        kernels: str = "lore",
    ) -> "StandaloneCLOREPipeline":
        """Select vLLM for explicit GPU quantization, or request a loader directly."""
        if loader not in {"hf", "auto", "vllm"}:
            raise ValueError(f"Unknown loader {loader!r}")
        if quantization and (loader == "hf" or torch.device(device).type != "cuda"):
            raise ValueError("Explicit quantization requires the CUDA vLLM loader")
        use_vllm = loader == "vllm" or (loader == "auto" and quantization is not None)
        if use_vllm:
            model = load_vllm_backbone(
                model_name_or_path,
                device=device,
                quantization=quantization,
                trust_remote_code=trust_remote_code,
            )
            return cls.from_model(model, arena=arena, kernels=kernels, model_name=model_name_or_path)

        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        ).to(device)
        hf_model.eval()
        return cls.from_model(hf_model, arena=arena, kernels=kernels, model_name=model_name_or_path)

    def max_position_limit(self) -> int:
        limit = (
            int(self.engine.cos_sin_cache.shape[0])
            if self.engine.cos_sin_cache is not None
            else self.max_positions
        )
        return min(self.max_positions, limit)

    def check_length(self, total_tokens: int) -> None:
        """Validate that `total_tokens` fits within the rotary embedding table capacity."""
        limit = self.max_position_limit()
        if not 0 < int(total_tokens) <= limit:
            raise ValueError(
                f"Sequence length {total_tokens} exceeds max_positions {limit}"
            )

    def _project_qkv_packed_or_split(
        self,
        attn: nn.Module,
        q_in: torch.Tensor,
        q_scale: torch.Tensor | None,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project Q, K, V using fused `qkv_proj` + single-launch `qk_norm_rope` when available,
        or separate `q_proj`/`k_proj`/`v_proj` on HuggingFace modules.
        """
        engine = self.engine
        n = q_in.shape[0]
        qw = self.num_q_heads * self.head_dim
        kw = self.num_kv_heads * self.head_dim

        if hasattr(attn, "qkv_proj"):
            qkv = engine.gemm(q_in, q_scale, attn.qkv_proj)
            if positions is not None:
                q, k = engine.qk_norm_rope(qkv, positions, attn)
                v = qkv[:, qw + kw :]
                return q, k, v
            q, k, v = qkv.split([qw, kw, kw], dim=-1)
        else:
            q = engine.gemm(q_in, q_scale, attn.q_proj)
            k = engine.gemm(q_in, q_scale, attn.k_proj)
            v = engine.gemm(q_in, q_scale, attn.v_proj)

        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = engine.rms_norm(q.reshape(-1, self.head_dim).contiguous(), attn.q_norm).reshape(n, qw)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = engine.rms_norm(k.reshape(-1, self.head_dim).contiguous(), attn.k_norm).reshape(n, kw)
        if positions is not None:
            q, k = engine.apply_rope(q, k, positions, attn_mod=attn)
        return q, k, v.contiguous()

    def before_attention(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        layer: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """In-place residual add + RMSNorm (+ FP8 quant) + QKV GEMM + fused QK-Norm-RoPE."""
        engine = self.engine
        if residual is None:
            # Clone only on CPU non-vLLM path when input `hidden` may alias `residual`;
            # in-place `fused_add_rms_norm` on layer 0 post-attn mutates `residual`, not `hidden`.
            residual = hidden.clone() if not (hidden.is_cuda and engine._has_vllm_ops) else hidden
            q_in, q_scale = engine.norm_quant(hidden, layer.input_layernorm)
        else:
            q_in, q_scale = engine.norm_quant(hidden, layer.input_layernorm, residual)
        q, k, v = self._project_qkv_packed_or_split(layer.self_attn, q_in, q_scale, positions)
        return q, k, v, residual

    def before_attention_l0_hoisted(
        self,
        template_ids: torch.Tensor,
        positions: torch.Tensor,
        num_docs: int,
        row_to_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Universal Layer-0 pre-RoPE factorization across shared templates & join vocab dedup."""
        engine = self.engine
        layer0 = self.layers[0]
        attn0 = layer0.self_attn
        s = int(template_ids.shape[0])
        base_hidden = self.embed(template_ids)
        q_in, q_scale = engine.norm_quant(base_hidden, layer0.input_layernorm)
        base_q, base_k, base_v = self._project_qkv_packed_or_split(attn0, q_in, q_scale, None)
        q, k, v = engine.broadcast_rope_qkv(
            base_q, base_k, base_v, positions, row_to_base=row_to_base
        )
        if row_to_base is not None:
            residual = base_hidden.index_select(
                0, row_to_base.to(device=base_hidden.device, dtype=torch.int64)
            )
        else:
            residual = (
                base_hidden.unsqueeze(0)
                .expand(num_docs, s, -1)
                .reshape(num_docs * s, -1)
                .contiguous()
            )
        return q, k, v, residual

    def after_attention(
        self,
        o_in: torch.Tensor,
        o_scale: torch.Tensor | None,
        residual: torch.Tensor,
        layer: nn.Module,
    ) -> torch.Tensor:
        """`o_proj` GEMM + in-place post-attention `norm_quant` + `gate_up` + `activation_quant` + `down`."""
        engine = self.engine
        hidden = engine.gemm(o_in, o_scale, layer.self_attn.o_proj)
        g_in, g_scale = engine.norm_quant(hidden, layer.post_attention_layernorm, residual)
        mlp = layer.mlp
        if hasattr(mlp, "gate_up_proj") and hasattr(mlp, "down_proj"):
            gate_up = engine.gemm(g_in, g_scale, mlp.gate_up_proj)
            del hidden, g_in, g_scale
            d_in, d_scale = engine.activation_quant(gate_up)
            del gate_up
            return engine.gemm(d_in, d_scale, mlp.down_proj)
        if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
            gate = engine.gemm(g_in, g_scale, mlp.gate_proj)
            up = engine.gemm(g_in, g_scale, mlp.up_proj)
            d_in, d_scale = engine.quant(F.silu(gate) * up)
            return engine.gemm(d_in, d_scale, mlp.down_proj)
        out = mlp(g_in)
        return out[0] if isinstance(out, tuple) else out

    def _can_slice_head(self, ids: Sequence[int]) -> bool:
        """Only bypass the full vocabulary for a plain, unsharded projection."""
        head = self.lm_head
        if self.compute_logits is None:
            return type(head) is nn.Linear
        # vLLM Qwen3 normally invokes a LogitsProcessor. Slicing its weight is
        # equivalent only without TP, quantization, adapters or post-processing.
        owner = getattr(self.compute_logits, "__self__", None)
        if (type(owner).__module__ != "vllm.model_executor.models.qwen3"
                or type(owner).__name__ != "Qwen3ForCausalLM"
                or getattr(self.compute_logits, "__func__", None) is not type(owner).compute_logits
                or getattr(owner, "lm_head", None) is not head):
            return False
        proc = getattr(owner, "logits_processor", None)
        method = getattr(head, "quant_method", None)
        return (
            type(proc).__module__ == "vllm.model_executor.layers.logits_processor"
            and type(proc).__name__ == "LogitsProcessor"
            and type(head).__module__ == "vllm.model_executor.layers.vocab_parallel_embedding"
            and type(head).__name__ == "ParallelLMHead"
            and type(method).__module__ == type(head).__module__
            and type(method).__name__ == "UnquantizedEmbeddingMethod"
            and getattr(head, "tp_size", 0) == 1 and getattr(head, "bias", None) is None
            and getattr(proc, "logits_as_input", True) is False
            and getattr(proc, "soft_cap", True) is None and getattr(proc, "scale", None) == 1.0
            and getattr(proc, "head_dtype", None) in (None, head.weight.dtype)
            and not proc._forward_hooks and not proc._forward_pre_hooks
            and isinstance(ids, (list, tuple))
            and all(0 <= i < getattr(proc, "org_vocab_size", 0) for i in ids)
        )

    def readout_logits(
        self,
        normed_hidden: torch.Tensor,
        candidate_token_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Project final RMS-normed hidden rows `[M, D_model]` to vocabulary or candidate logits."""
        if self.lm_head is None:
            raise RuntimeError("Pipeline has no `lm_head` attached for readout_logits")
        weight = getattr(self.lm_head, "weight", None)
        if (
            candidate_token_ids is not None
            and weight is not None
            and weight.ndim == 2
            and weight.dtype == normed_hidden.dtype
            and isinstance(candidate_token_ids, (list, tuple))
        ):
            bias = getattr(self.lm_head, "bias", None)
            ckey = (
                self.compute_logits,
                id(self.lm_head),
                id(weight),
                weight.data_ptr(),
                weight.shape,
                id(bias),
                -1 if bias is None else bias.data_ptr(),
                weight.device,
                tuple(candidate_token_ids),
            )
            cached = self._sliced_head_cache.get(ckey)
            if cached is not None:
                return F.linear(normed_hidden, cached[0], cached[1]).float()
            if self._can_slice_head(candidate_token_ids):
                cand = torch.as_tensor(candidate_token_ids, dtype=torch.long, device=weight.device)
                w_sub = weight.index_select(0, cand)
                b_sub = None if bias is None else bias.index_select(0, cand)
                if len(self._sliced_head_cache) >= 8:
                    self._sliced_head_cache.clear()
                self._sliced_head_cache[ckey] = (w_sub, b_sub)
                return F.linear(normed_hidden, w_sub, b_sub).float()
        project = self.compute_logits or self.lm_head
        logits = project(normed_hidden)
        if isinstance(logits, tuple):
            logits = logits[0]
        if candidate_token_ids is not None:
            cand = torch.tensor(list(candidate_token_ids), dtype=torch.int64, device=logits.device)
            logits = logits.index_select(-1, cand)
        return logits.float()

    def answer_weight_matrix_np(self, candidate_token_ids: Sequence[int] | None = None) -> Any:
        """Extract `[C, D_model]` float32 numpy readout weights for `ColumnarEarlyExitController`."""
        if self.lm_head is None or not hasattr(self.lm_head, "weight"):
            return None
        w = self.lm_head.weight.detach()
        if candidate_token_ids is not None:
            cand = torch.tensor(list(candidate_token_ids), dtype=torch.int64, device=w.device)
            w = w.index_select(0, cand)
        return w.float().cpu().numpy()

    @torch.no_grad()
    def compute_prefix_kv_batch(
        self,
        documents: Sequence[Sequence[int]],
        *,
        on_layer_kv: Any = None,
    ) -> list[torch.Tensor]:
        """Packed varlen FlashAttention batched prefill across `B` documents (`O(N)` memory,
        zero `O(P^2)` score matrices, supports 28K+ long contracts on H100).

        If `on_layer_kv(layer_idx, k3_flat, v3_flat, cu_seqlens)` is provided (e.g. for Pass-1
        `ColumnarWriteThroughSpooler`), streams each layer immediately without retaining `O(L)` KV!
        """
        if not documents:
            return []
        lens = [len(doc) for doc in documents]
        for length in lens:
            self.check_length(length)
        cu = [0]
        flat_ids: list[int] = []
        flat_pos: list[int] = []
        for doc in documents:
            p = len(doc)
            cu.append(cu[-1] + p)
            flat_ids.extend(int(t) for t in doc)
            flat_pos.extend(range(p))

        tot = cu[-1]
        max_p = max(lens)
        ids_t = torch.tensor(flat_ids, dtype=torch.int64, device=self.device)
        pos_t = torch.tensor(flat_pos, dtype=torch.int64, device=self.device)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=self.device)

        hidden = self.embed(ids_t)
        residual: torch.Tensor | None = None
        ver = 4 if self.head_dim > FA_MAX_HEAD_DIM else None
        per_doc_layers: list[list[torch.Tensor]] = [[] for _ in documents]

        for l_idx, layer in enumerate(self.layers):
            q, k, v, residual = self.before_attention(hidden, residual, pos_t, layer)
            q3 = q.view(tot, self.num_q_heads, self.head_dim)
            k3 = k.view(tot, self.num_kv_heads, self.head_dim)
            v3 = v.contiguous().view(tot, self.num_kv_heads, self.head_dim)

            if on_layer_kv is not None:
                on_layer_kv(l_idx, k3, v3, cu)
            else:
                for d_i in range(len(documents)):
                    s0, s1 = cu[d_i], cu[d_i + 1]
                    per_doc_layers[d_i].append(
                        torch.stack([k3[s0:s1].to(torch.bfloat16), v3[s0:s1].to(torch.bfloat16)], dim=0)
                    )

            if l_idx == len(self.layers) - 1:
                break
            attn_out, _ = varlen_sdpa_with_lse(
                q3,
                k3,
                v3,
                cu_t,
                cu_t,
                max_p,
                max_p,
                causal=True,
                fa_version=ver,
            )
            o_in, o_scale = self.engine.quant(attn_out.reshape(tot, self.num_q_heads * self.head_dim))
            hidden = self.after_attention(o_in, o_scale, residual, layer)

        if on_layer_kv is not None:
            return []
        return [torch.stack(doc_l, dim=0) for doc_l in per_doc_layers]

    def _prefill(self, token_ids, *, collect_kv):
        n = len(token_ids)
        self.check_length(n)
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.device)
        pos = torch.arange(n, device=self.device)
        hidden = self.embed(ids)
        residual = None
        kv = hidden.new_empty((len(self.layers), 2, n, self.num_kv_heads, self.head_dim)) if collect_kv else None
        rep = self.num_q_heads // self.num_kv_heads
        for i, layer in enumerate(self.layers):
            q, k, v, residual = self.before_attention(hidden, residual, pos, layer)
            q = q.view(n, self.num_q_heads, self.head_dim)
            k = k.view(n, self.num_kv_heads, self.head_dim)
            v = v.view_as(k)
            if kv is not None:
                kv[i, 0].copy_(k)
                kv[i, 1].copy_(v)
                if i == len(self.layers) - 1:
                    return kv
            q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
            if rep != 1 and not q.is_cuda:
                k, v = (x.repeat_interleave(rep, dim=1) for x in (k, v))
            kwargs = {"enable_gqa": True} if rep != 1 and q.is_cuda else {}
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, **kwargs)
            hidden = self.after_attention(out[0].transpose(0, 1).reshape(n, -1), None, residual, layer)
        return self.engine.fused_add_rms_norm(hidden[-1:], residual[-1:], self.final_norm)[0]

    @torch.no_grad()
    def compute_prefix_kv(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Compute `[L, 2, P, H_kv, D]` prefix KV for one document via varlen FlashAttention."""
        self.check_length(len(token_ids))
        if self.device.type == "cpu" and not self.engine.is_fp8:
            return self._prefill(token_ids, collect_kv=True)
        return self.compute_prefix_kv_batch([token_ids])[0]

    @torch.no_grad()
    def forward_full_sequence(
        self,
        full_token_ids: Sequence[int],
        *,
        candidate_token_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Exact causal full-sequence reference forward pass via varlen FlashAttention."""
        tot = len(full_token_ids)
        self.check_length(tot)
        if self.device.type == "cpu" and not self.engine.is_fp8:
            normed = self._prefill(full_token_ids, collect_kv=False)
            return self.readout_logits(normed, candidate_token_ids).squeeze(0)
        ids_t = torch.tensor(list(full_token_ids), dtype=torch.int64, device=self.device)
        pos_t = torch.arange(tot, dtype=torch.int64, device=self.device)
        cu_t = torch.tensor([0, tot], dtype=torch.int32, device=self.device)
        hidden = self.embed(ids_t)
        residual: torch.Tensor | None = None
        ver = 4 if self.head_dim > FA_MAX_HEAD_DIM else None

        for layer in self.layers:
            q, k, v, residual = self.before_attention(hidden, residual, pos_t, layer)
            q3 = q.view(tot, self.num_q_heads, self.head_dim)
            k3 = k.view(tot, self.num_kv_heads, self.head_dim)
            v3 = v.contiguous().view(tot, self.num_kv_heads, self.head_dim)
            attn_out, _ = varlen_sdpa_with_lse(
                q3,
                k3,
                v3,
                cu_t,
                cu_t,
                tot,
                tot,
                causal=True,
                fa_version=ver,
            )
            o_in, o_scale = self.engine.quant(attn_out.reshape(tot, self.num_q_heads * self.head_dim))
            hidden = self.after_attention(o_in, o_scale, residual, layer)

        assert residual is not None
        normed, _ = self.engine.fused_add_rms_norm(hidden[-1:].clone(), residual[-1:].clone(), self.final_norm)
        return self.readout_logits(normed, candidate_token_ids=candidate_token_ids).squeeze(0)

    @torch.no_grad()
    def greedy_generate_reference(
        self,
        prefix_ids: Sequence[int],
        suffix_ids: Sequence[int],
        max_new_tokens: int,
        *,
        stop_ids: set[int] | Sequence[int] = (),
    ) -> list[int]:
        """Exact causal full-sequence autoregressive greedy decode reference (`T > 1`)."""
        stop_set = set(int(s) for s in stop_ids)
        seq = [int(t) for t in prefix_ids] + [int(t) for t in suffix_ids]
        generated: list[int] = []
        for _ in range(int(max_new_tokens)):
            logits = self.forward_full_sequence(seq)
            nxt = int(logits.argmax(dim=-1).item())
            generated.append(nxt)
            if nxt in stop_set:
                break
            seq.append(nxt)
        return generated
