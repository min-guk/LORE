"""`lore.clore.pipeline`: Quail-free, vLLM-ModelRunner-free Transformer Pipeline for `CLOREEngine`.

Supports two zero-fork model loading paths:
  1. `load_vllm_backbone(...)` (GPU): Uses vLLM's public weight loader and quantized FP8/Marlin
     linear ops as a pure library (installing single-rank TP=1 identity group stubs — NO vLLM
     EngineCore, NO Scheduler, NO paged KV pool, immune to `GPUModelRunner` version churn).
  2. `StandaloneCLOREPipeline.from_model(...)` / `from_pretrained(...)` (GPU or CPU): Wraps any
     HuggingFace `transformers` CausalLM (`Qwen3`, `Qwen2.5`, `Llama`, `Gemma`) or PyTorch
     `nn.Module` (`embed_tokens`, `layers`, `norm`, `lm_head`).

Implements the exact 5-method pipeline & engine interface consumed by
`lore.core.kv_columnar.execute_columnar_prefix_group`, including universal Layer-0
shared-template & vocabulary-deduplicated RoPE hoisting (`before_attention_l0_hoisted`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lore.core.attention import clore_split_attention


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

    if getattr(ps, "_TP", None) is not None:
        return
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
    trust_remote_code: bool = True,
) -> nn.Module:
    """Load processed model weights via vLLM's public loader library (0 EngineCore / 0 Scheduler)."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model

    install_vllm_single_rank_groups(device)
    eargs = EngineArgs(
        model=model_name_or_path,
        dtype=dtype,
        quantization=quantization,
        trust_remote_code=trust_remote_code,
    )
    vllm_cfg: VllmConfig = eargs.create_engine_config()
    with set_current_vllm_config(vllm_cfg):
        model = get_model(vllm_config=vllm_cfg)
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
    cs = cos_sin_cache.index_select(0, positions.clamp(min=0, max=cos_sin_cache.shape[0] - 1))
    cos = cs[:, None, :half].float()
    sin = cs[:, None, half:].float()
    x3 = x_2d.view(n, num_heads, head_dim).float()
    a, b = x3[..., :half], x3[..., half:]
    out = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
    return out.to(x_2d.dtype).reshape(n, num_heads * head_dim)


class StandaloneAttentionEngine:
    """Adapter providing `attention_columnar`, `fused_add_rms_norm`, and `broadcast_rope_qkv`
    to `lore.core.kv_columnar.execute_columnar_prefix_group`.
    """

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        cos_sin_cache: torch.Tensor | None = None,
        rotary_module: nn.Module | None = None,
    ) -> None:
        self.torch = torch
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.cos_sin_cache = cos_sin_cache
        self.rotary_module = rotary_module
        self.is_fp8 = False

    def rms_norm(self, x: torch.Tensor, norm_mod: nn.Module) -> torch.Tensor:
        out = norm_mod(x)
        return out[0] if isinstance(out, tuple) else out

    def fused_add_rms_norm(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        norm_mod: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = hidden if residual is None else (residual + hidden)
        normed = self.rms_norm(combined, norm_mod)
        return normed, combined

    def apply_rope(
        self,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        positions: torch.Tensor,
        attn_mod: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rot = getattr(attn_mod, "rotary_emb", None) if attn_mod is not None else self.rotary_module
        if rot is not None and self.cos_sin_cache is None:
            try:
                rq, rk = rot(positions, q_flat, k_flat)
                return rq, rk
            except TypeError:
                pass
        if self.cos_sin_cache is not None:
            cs = self.cos_sin_cache
            if cs.device != q_flat.device:
                cs = cs.to(q_flat.device)
                self.cos_sin_cache = cs
            return (
                apply_neox_rope_flat(q_flat, positions, cs, self.num_q_heads, self.head_dim),
                apply_neox_rope_flat(k_flat, positions, cs, self.num_kv_heads, self.head_dim),
            )
        return q_flat, k_flat

    def broadcast_rope_qkv(
        self,
        base_q: torch.Tensor,
        base_k: torch.Tensor,
        base_v: torch.Tensor,
        positions: torch.Tensor,
        *,
        row_to_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Broadcast pre-RoPE Layer-0 Q/K/V across `N` rows (shared template or indexed vocab dedup)
        and apply per-document offset RoPE. Uses fused Triton `broadcast_rope_qkv` on CUDA when
        available, with exact vector PyTorch execution on CPU / fallback.
        """
        n = int(positions.shape[0])
        s = int(base_q.shape[0])
        if (
            base_q.is_cuda
            and base_q.dtype == torch.bfloat16
            and self.cos_sin_cache is not None
        ):
            try:
                from lore.core.kv_scatter import broadcast_rope_qkv as triton_bcast

                cs = self.cos_sin_cache.to(base_q.device)
                self.cos_sin_cache = cs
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

    def attention_columnar(
        self,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        col_meta: dict[str, Any],
    ) -> tuple[torch.Tensor, None]:
        """Exact LSE split-attention combining suffix causal self-attn + 2-layer flat prefix KV."""
        n = q_flat.shape[0]
        q3 = q_flat.view(n, self.num_q_heads, self.head_dim)
        k3 = k_flat.view(n, self.num_kv_heads, self.head_dim)
        v3 = v_flat.contiguous().view(n, self.num_kv_heads, self.head_dim)
        out3 = clore_split_attention(q3, k3, v3, k_pre, v_pre, col_meta)
        return out3.reshape(n, self.num_q_heads * self.head_dim), None


class StandaloneCLOREPipeline:
    """Engine-decoupled Transformer pipeline driving `kv_columnar.execute_columnar_prefix_group`."""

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
    ) -> None:
        self.embed = embed
        self.layers = list(layers)
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)

        ref_param = next(self.layers[0].parameters())
        self.device = ref_param.device
        self.dtype = ref_param.dtype

        attn0 = self.layers[0].self_attn
        rot_mod = getattr(attn0, "rotary_emb", None)
        if cos_sin_cache is None and rot_mod is not None and hasattr(rot_mod, "cos_sin_cache"):
            cos_sin_cache = rot_mod.cos_sin_cache
        elif cos_sin_cache is None and use_rope and rot_mod is None:
            cos_sin_cache = build_neox_cos_sin_cache(
                max_positions, self.head_dim, rope_theta=rope_theta, device=self.device
            )

        self.engine = StandaloneAttentionEngine(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            cos_sin_cache=cos_sin_cache,
            rotary_module=rot_mod,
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
        max_positions: int = 32768,
    ) -> "StandaloneCLOREPipeline":
        """Wrap any vLLM-loaded, HuggingFace `transformers`, or PyTorch Transformer model."""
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
        theta = float(getattr(cfg, "rope_theta", rope_theta)) if cfg is not None else rope_theta
        return cls(
            embed=embed,
            layers=list(layers),
            final_norm=final_norm,
            lm_head=lm_head,
            num_q_heads=int(q_h),
            num_kv_heads=int(kv_h),
            head_dim=int(h_dim),
            use_rope=use_rope,
            rope_theta=theta,
            max_positions=max_positions,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        loader: str = "auto",
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.bfloat16,
        quantization: str | None = None,
        trust_remote_code: bool = True,
    ) -> "StandaloneCLOREPipeline":
        """Load a checkpoint from disk or HuggingFace Hub using either vLLM's library loader
        (for GPU FP8/Marlin checkpoints) or HuggingFace `AutoModelForCausalLM`.
        """
        use_vllm = loader == "vllm" or (
            loader == "auto" and device.startswith("cuda") and quantization is not None
        )
        if use_vllm:
            model = load_vllm_backbone(
                model_name_or_path,
                device=device,
                quantization=quantization,
                trust_remote_code=trust_remote_code,
            )
            return cls.from_model(model)

        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        ).to(device)
        hf_model.eval()
        return cls.from_model(hf_model)

    def _project_raw_qkv(
        self, attn: nn.Module, normed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = normed.shape[0]
        qw = self.num_q_heads * self.head_dim
        kw = self.num_kv_heads * self.head_dim
        if hasattr(attn, "qkv_proj"):
            qkv = attn.qkv_proj(normed)
            if isinstance(qkv, tuple):
                qkv = qkv[0]
            q, k, v = qkv.split([qw, kw, kw], dim=-1)
        else:
            q = attn.q_proj(normed)
            k = attn.k_proj(normed)
            v = attn.v_proj(normed)
            if isinstance(q, tuple):
                q, k, v = q[0], k[0], v[0]

        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = self.engine.rms_norm(q.reshape(-1, self.head_dim).contiguous(), attn.q_norm).reshape(n, qw)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = self.engine.rms_norm(k.reshape(-1, self.head_dim).contiguous(), attn.k_norm).reshape(n, kw)
        return q, k, v.contiguous()

    def before_attention(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        layer: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Residual add + input RMSNorm + QKV projection + QK-Norm + RoPE."""
        normed, new_residual = self.engine.fused_add_rms_norm(
            hidden, residual, layer.input_layernorm
        )
        attn = layer.self_attn
        q, k, v = self._project_raw_qkv(attn, normed)
        q, k = self.engine.apply_rope(q, k, positions, attn_mod=attn)
        return q, k, v, new_residual

    def before_attention_l0_hoisted(
        self,
        template_ids: torch.Tensor,
        positions: torch.Tensor,
        num_docs: int,
        row_to_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Universal Layer-0 pre-RoPE factorization across identical suffix templates
        AND vocabulary-deduplicated join partner suffixes (`row_to_base`).
        """
        layer0 = self.layers[0]
        attn0 = layer0.self_attn
        s = int(template_ids.shape[0])
        base_hidden = self.embed(template_ids)
        normed = self.engine.rms_norm(base_hidden, layer0.input_layernorm)
        base_q, base_k, base_v = self._project_raw_qkv(attn0, normed)
        q, k, v = self.engine.broadcast_rope_qkv(
            base_q, base_k, base_v, positions, row_to_base=row_to_base
        )
        if row_to_base is not None:
            residual = base_hidden.index_select(0, row_to_base.to(device=base_hidden.device, dtype=torch.int64))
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
        o_scale: Any,
        residual: torch.Tensor,
        layer: nn.Module,
    ) -> torch.Tensor:
        """Output projection + post-attention RMSNorm + MLP."""
        del o_scale
        o_out = layer.self_attn.o_proj(o_in)
        if isinstance(o_out, tuple):
            o_out = o_out[0]
        post_normed, new_residual = self.engine.fused_add_rms_norm(
            o_out, residual, layer.post_attention_layernorm
        )
        # Note: following Qwen3Pipeline convention (`residual` updated in-place or carried):
        # `fused_add_rms_norm` returned `new_residual = residual + o_out`; mutate `residual` in-place
        # so the caller's `residuals[k_idx]` reference holds `residual + o_out` for the next layer!
        residual.copy_(new_residual)
        mlp = layer.mlp
        if hasattr(mlp, "gate_up_proj") and hasattr(mlp, "down_proj") and not type(mlp).__call__ != nn.Module.__call__:
            gu = mlp.gate_up_proj(post_normed)
            if isinstance(gu, tuple):
                gu = gu[0]
            g, u = gu.chunk(2, dim=-1)
            out = mlp.down_proj(F.silu(g) * u)
            return out[0] if isinstance(out, tuple) else out
        try:
            out = mlp(post_normed)
            return out[0] if isinstance(out, tuple) else out
        except Exception:
            gu = mlp.gate_up_proj(post_normed)
            if isinstance(gu, tuple):
                gu = gu[0]
            g, u = gu.chunk(2, dim=-1)
            out = mlp.down_proj(F.silu(g) * u)
            return out[0] if isinstance(out, tuple) else out

    def readout_logits(
        self,
        normed_hidden: torch.Tensor,
        candidate_token_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Project final RMS-normed hidden rows `[M, D_model]` to vocabulary or candidate logits."""
        if self.lm_head is None:
            raise RuntimeError("Pipeline has no `lm_head` attached for readout_logits")
        logits = self.lm_head(normed_hidden)
        if isinstance(logits, tuple):
            logits = logits[0]
        if candidate_token_ids is not None:
            cand = torch.tensor(list(candidate_token_ids), dtype=torch.int64, device=logits.device)
            logits = logits.index_select(-1, cand)
        return logits.float()

    def answer_weight_matrix_np(self, candidate_token_ids: Sequence[int] | None = None):
        """Extract `[C, D_model]` float32 numpy readout weights for `ColumnarEarlyExitController`."""
        if self.lm_head is None or not hasattr(self.lm_head, "weight"):
            return None
        w = self.lm_head.weight.detach()
        if candidate_token_ids is not None:
            cand = torch.tensor(list(candidate_token_ids), dtype=torch.int64, device=w.device)
            w = w.index_select(0, cand)
        return w.float().cpu().numpy()

    @torch.no_grad()
    def compute_prefix_kv(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Compute `[L, 2, P, H_kv, D]` prefix KV for a single document (matching exact RoPE/QK-Norm)."""
        p = len(token_ids)
        ids_t = torch.tensor(list(token_ids), dtype=torch.int64, device=self.device)
        pos_t = torch.arange(p, dtype=torch.int64, device=self.device)
        hidden = self.embed(ids_t)
        residual: torch.Tensor | None = None
        rep = self.num_q_heads // self.num_kv_heads
        scale = 1.0 / math.sqrt(self.head_dim)
        kv_layers: list[torch.Tensor] = []

        for layer in self.layers:
            q, k, v, residual = self.before_attention(hidden, residual, pos_t, layer)
            q3 = q.view(p, self.num_q_heads, self.head_dim)
            k3 = k.view(p, self.num_kv_heads, self.head_dim)
            v3 = v.view(p, self.num_kv_heads, self.head_dim)
            kv_layers.append(torch.stack([k3.to(torch.bfloat16), v3.to(torch.bfloat16)], dim=0))

            qf = q3.float().transpose(0, 1)
            kf = k3.float().transpose(0, 1).repeat_interleave(rep, dim=0)
            vf = v3.float().transpose(0, 1).repeat_interleave(rep, dim=0)
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones((p, p), dtype=torch.bool, device=self.device), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
            attn_out = torch.matmul(torch.softmax(scores, dim=-1), vf).transpose(0, 1).to(q.dtype)
            hidden = self.after_attention(attn_out.reshape(p, -1), None, residual, layer)

        return torch.stack(kv_layers, dim=0)

    @torch.no_grad()
    def forward_full_sequence(
        self,
        full_token_ids: Sequence[int],
        *,
        candidate_token_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Exact causal full-sequence reference forward pass returning final-token logits."""
        tot = len(full_token_ids)
        ids_t = torch.tensor(list(full_token_ids), dtype=torch.int64, device=self.device)
        pos_t = torch.arange(tot, dtype=torch.int64, device=self.device)
        hidden = self.embed(ids_t)
        residual: torch.Tensor | None = None
        rep = self.num_q_heads // self.num_kv_heads
        scale = 1.0 / math.sqrt(self.head_dim)

        for layer in self.layers:
            q, k, v, residual = self.before_attention(hidden, residual, pos_t, layer)
            q3 = q.view(tot, self.num_q_heads, self.head_dim)
            k3 = k.view(tot, self.num_kv_heads, self.head_dim)
            v3 = v.view(tot, self.num_kv_heads, self.head_dim)

            qf = q3.float().transpose(0, 1)
            kf = k3.float().transpose(0, 1).repeat_interleave(rep, dim=0)
            vf = v3.float().transpose(0, 1).repeat_interleave(rep, dim=0)
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones((tot, tot), dtype=torch.bool, device=self.device), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
            attn_out = torch.matmul(torch.softmax(scores, dim=-1), vf).transpose(0, 1).to(q.dtype)
            hidden = self.after_attention(attn_out.reshape(tot, -1), None, residual, layer)

        assert residual is not None
        normed, _ = self.engine.fused_add_rms_norm(hidden[-1:], residual[-1:], self.final_norm)
        return self.readout_logits(normed, candidate_token_ids=candidate_token_ids).squeeze(0)
