"""`lore.vllm.worker`: Fork-free `CLOREWorker` & O(1) 2-Layer `CLORELayerRunner` for stock vLLM.

Loaded dynamically by unmodified `pip install vllm` via:
    `LLM(model=..., worker_cls="lore.vllm.CLOREWorker")`

Architecture (LMCache / CacheBlend style plugin override, 0-line vLLM fork):
  1. Model weights, quantization (FP8 / Marlin / AWQ / GPTQ), tokenizer, and multimodal
     ViT/Audio encoders are loaded and executed by stock `vllm.v1.worker.gpu_worker.Worker`.
  2. `CLORELayerSlabPool` allocates an O(1) **2-layer ping-pong flat KV slab** (`slot 0` and
     `slot 1`), cutting prefix KV HBM footprint by `L / 2` (`18x-32x` on 36L-64L models).
  3. `CLORELayerRunner` drives the 2-layer ping-pong forward loop with:
     - **CLORE Split-Attention & CacheLine Multi-Partner Joins** (`lore.core.attention`),
       combining suffix causal self-attention with flat 2-layer prefix cross-attention via
       exact Log-Sum-Exp (LSE) weighting without paged KV duplication.
     - **Distribution-Free Statistical Early-Exit** (`lore.core.early_exit`: `LTT` & `CRC`
       risk-controlled `LogitLensProbe`, `PilotRidgeReadoutProbe`, `TunedLensAdapter`),
       dynamically pruning settled queries mid-network so layers `l+1..L-1` skip both
       Row-Group I/O and transformer FLOPs.
     - **Token-Axis Early Stopping (`T > 1`)** (`ReasoningEarlyStopper`,
       `TrieUniqueBranchStopper`, `PredicateShortCircuitStopper`).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from lore.core import early_exit
from lore.core.attention import build_cacheline_join_meta, clore_split_attention
from lore.core.types import lore_env

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput


LayerKVProvider = Callable[
    [int, list[int]],
    tuple[torch.Tensor, torch.Tensor, list[int]],
]


class CLORELayerSlabPool:
    """Strict O(1) 2-layer ping-pong flat KV buffer (`slots[0]` and `slots[1]`).

    Regardless of model depth `L` (e.g. 32, 48, 64, 80 layers), at most TWO layers of
    document prefix KV ever reside in memory simultaneously.
    """

    def __init__(
        self,
        max_prefix_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        self.max_prefix_tokens = max(1, int(max_prefix_tokens))
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)

        # Shape: [2 slots, 2 (K/V), max_prefix_tokens, num_kv_heads, head_dim]
        self._slab = torch.empty(
            (2, 2, self.max_prefix_tokens, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._slot_layer: list[int | None] = [None, None]
        self.layers_streamed: int = 0
        self.bytes_streamed: int = 0

    @property
    def num_slots(self) -> int:
        return 2

    @property
    def resident_layer_count(self) -> int:
        return sum(1 for x in self._slot_layer if x is not None)

    @property
    def slab_bytes(self) -> int:
        return int(self._slab.numel() * self._slab.element_size())

    def ensure_capacity(self, needed_tokens: int) -> None:
        if needed_tokens <= self.max_prefix_tokens:
            return
        self.max_prefix_tokens = int(needed_tokens)
        self._slab = torch.empty(
            (2, 2, self.max_prefix_tokens, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._slot_layer = [None, None]

    def stage_layer(
        self,
        layer_idx: int,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy layer `layer_idx` flat `(k_src, v_src)` into ping-pong slot `layer_idx & 1`."""
        n_tok = int(k_src.shape[0])
        self.ensure_capacity(max(1, n_tok))
        slot = int(layer_idx) & 1
        self._slot_layer[slot] = int(layer_idx)
        self.layers_streamed += 1
        if n_tok == 0:
            empty = self._slab[slot, 0, :0]
            return empty, empty
        k_dst = self._slab[slot, 0, :n_tok]
        v_dst = self._slab[slot, 1, :n_tok]
        k_dst.copy_(k_src, non_blocking=True)
        v_dst.copy_(v_src, non_blocking=True)
        self.bytes_streamed += 2 * n_tok * self.num_kv_heads * self.head_dim * self._slab.element_size()
        return k_dst, v_dst


@dataclass
class EarlyExitCheckpointSpec:
    """Calibrated intermediate-layer early-exit gate (`LTT` or `CRC`)."""

    layer_idx: int
    threshold: float
    probe: Any | None = None  # PilotRidgeReadoutProbe or callable(hidden_norm_np) -> logits_np
    adapter: early_exit.TunedLensAdapter | None = None
    candidate_token_ids: list[int] | None = None


@dataclass
class CLOREExecutionResult:
    """Output of an O(1) 2-layer CLORE batch execution."""

    logits: torch.Tensor  # [num_queries, vocab_or_classes]
    exit_layers: list[int]  # layer index (1..L) where each query settled
    layers_executed_per_query: float
    total_layer_loads: int
    peak_resident_kv_layers: int
    pruned_queries_by_layer: dict[int, int] = field(default_factory=dict)


@dataclass
class CLOREBatchContext:
    """Active per-step CLORE context when driving a model's forward pass."""

    layer_kv_provider: LayerKVProvider
    partner_suffix_lens: list[list[int]]
    checkpoints: dict[int, EarlyExitCheckpointSpec] = field(default_factory=dict)


_ACTIVE_CLORE_CTX: CLOREBatchContext | None = None


@contextlib.contextmanager
def clore_batch_context(ctx: CLOREBatchContext):
    """Activate a `CLOREBatchContext` around a model forward invocation."""
    global _ACTIVE_CLORE_CTX
    prev = _ACTIVE_CLORE_CTX
    _ACTIVE_CLORE_CTX = ctx
    try:
        yield ctx
    finally:
        _ACTIVE_CLORE_CTX = prev


def get_active_clore_context() -> CLOREBatchContext | None:
    return _ACTIVE_CLORE_CTX


def make_in_memory_columnar_provider(
    per_doc_kv: Sequence[torch.Tensor],
) -> LayerKVProvider:
    """Build a `LayerKVProvider` from a list of `[L, 2, P_i, H_kv, D]` document KV tensors.

    Useful for standalone `CLORELayerRunner` execution, local caching, and unit tests.
    """

    def _provider(
        layer_idx: int, active_docs: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        if not active_docs:
            ref = per_doc_kv[0]
            empty = torch.empty(
                (0, ref.shape[3], ref.shape[4]), dtype=ref.dtype, device=ref.device
            )
            return empty, empty, []
        ks = [per_doc_kv[d][layer_idx, 0] for d in active_docs]
        vs = [per_doc_kv[d][layer_idx, 1] for d in active_docs]
        lens = [int(k.shape[0]) for k in ks]
        return torch.cat(ks, dim=0), torch.cat(vs, dim=0), lens

    return _provider


class CLORELayerRunner:
    """Engine-decoupled O(1) 2-layer flat slab + Split-Attention + Early-Exit runner.

    Operates over standard Transformer decoder blocks exposing projections
    (`q_proj`/`k_proj`/`v_proj` or fused `qkv_proj`, `o_proj`, `input_layernorm`,
    `post_attention_layernorm`, `mlp`), final RMSNorm, and `lm_head`.
    """

    def __init__(
        self,
        *,
        embed_tokens: nn.Module | None,
        layers: Sequence[nn.Module],
        norm: nn.Module,
        lm_head: nn.Module,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        slab_pool: CLORELayerSlabPool | None = None,
        max_prefix_tokens: int = 32768,
        rope_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.embed_tokens = embed_tokens
        self.layers = list(layers)
        self.norm = norm
        self.lm_head = lm_head
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rope_fn = rope_fn

        first_param = next(lm_head.parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype
        self.slab_pool = slab_pool or CLORELayerSlabPool(
            max_prefix_tokens=max_prefix_tokens,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

    @classmethod
    def from_vllm_model(
        cls,
        model: nn.Module,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_prefix_tokens: int = 65536,
    ) -> "CLORELayerRunner":
        """Discover decoder stack (`layers`, `norm`, `lm_head`) from a loaded vLLM model."""
        root = getattr(model, "language_model", model)
        backbone = getattr(root, "model", root)
        layers = getattr(backbone, "layers", None)
        norm = getattr(backbone, "norm", None)
        embed = getattr(backbone, "embed_tokens", None)
        lm_head = getattr(root, "lm_head", getattr(model, "lm_head", None))
        if layers is None or norm is None or lm_head is None:
            raise ValueError(
                f"Model {type(model).__name__} does not expose standard (model.layers, model.norm, lm_head)"
            )
        return cls(
            embed_tokens=embed,
            layers=list(layers),
            norm=norm,
            lm_head=lm_head,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_prefix_tokens=max_prefix_tokens,
        )

    def _project_qkv(
        self, attn: nn.Module, x_norm: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = x_norm.shape[0]
        qw = self.num_q_heads * self.head_dim
        kw = self.num_kv_heads * self.head_dim
        if hasattr(attn, "qkv_proj"):
            qkv = attn.qkv_proj(x_norm)
            if isinstance(qkv, tuple):
                qkv = qkv[0]
            q, k, v = qkv.split([qw, kw, kw], dim=-1)
        else:
            q = attn.q_proj(x_norm)
            k = attn.k_proj(x_norm)
            v = attn.v_proj(x_norm)
            if isinstance(q, tuple):
                q, k, v = q[0], k[0], v[0]

        q3 = q.view(n, self.num_q_heads, self.head_dim)
        k3 = k.view(n, self.num_kv_heads, self.head_dim)
        v3 = v.view(n, self.num_kv_heads, self.head_dim)

        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q3 = attn.q_norm(q3)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k3 = attn.k_norm(k3)

        if self.rope_fn is not None:
            q3 = self.rope_fn(q3, positions)
            k3 = self.rope_fn(k3, positions)
        elif hasattr(attn, "rotary_emb") and attn.rotary_emb is not None:
            q_flat, k_flat = attn.rotary_emb(
                positions, q3.reshape(n, qw), k3.reshape(n, kw)
            )
            q3 = q_flat.view(n, self.num_q_heads, self.head_dim)
            k3 = k_flat.view(n, self.num_kv_heads, self.head_dim)
        return q3, k3, v3

    def _forward_layer_split(
        self,
        layer: nn.Module,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        col_meta: dict[str, Any],
    ) -> torch.Tensor:
        residual = hidden
        x_norm = layer.input_layernorm(hidden)
        if isinstance(x_norm, tuple):
            x_norm, residual = x_norm
        attn = layer.self_attn
        q3, k3, v3 = self._project_qkv(attn, x_norm, positions)
        attn_out = clore_split_attention(q3, k3, v3, k_pre, v_pre, col_meta)
        o_out = attn.o_proj(attn_out.reshape(hidden.shape[0], -1))
        if isinstance(o_out, tuple):
            o_out = o_out[0]
        hidden = residual + o_out

        residual = hidden
        post_norm = layer.post_attention_layernorm(hidden)
        if isinstance(post_norm, tuple):
            post_norm, residual = post_norm
        mlp_out = layer.mlp(post_norm)
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        return residual + mlp_out

    def _evaluate_checkpoint(
        self,
        spec: EarlyExitCheckpointSpec,
        last_tok_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Compute intermediate logits and top1-top2 confidence margins at `spec.layer_idx`."""
        normed = self.norm(last_tok_hidden)
        if isinstance(normed, tuple):
            normed = normed[0]
        if spec.adapter is not None:
            translated_np = spec.adapter.transform(normed.detach().float().cpu().numpy())
            normed_for_head = torch.from_numpy(translated_np).to(
                device=normed.device, dtype=normed.dtype
            )
        else:
            normed_for_head = normed

        if spec.probe is not None and hasattr(spec.probe, "predict"):
            logits_np = np.asarray(
                spec.probe.predict(normed_for_head.detach().float().cpu().numpy()),
                dtype=np.float32,
            )
            logits_t = torch.from_numpy(logits_np).to(
                device=normed.device, dtype=torch.float32
            )
        else:
            raw_logits = self.lm_head(normed_for_head)
            if isinstance(raw_logits, tuple):
                raw_logits = raw_logits[0]
            if spec.candidate_token_ids is not None:
                cand_t = torch.tensor(
                    spec.candidate_token_ids, dtype=torch.int64, device=raw_logits.device
                )
                raw_logits = raw_logits.index_select(-1, cand_t)
            logits_t = raw_logits.float()
            logits_np = logits_t.detach().cpu().numpy()

        margins, _ = early_exit.compute_decision_margin_and_pred(logits_np)
        return logits_t, margins

    @torch.no_grad()
    def run_columnar_batch(
        self,
        *,
        suffix_token_ids_per_anchor: Sequence[Sequence[Sequence[int]]] | None = None,
        suffix_embeds_per_anchor: Sequence[Sequence[torch.Tensor]] | None = None,
        anchor_prefix_lens: Sequence[int],
        layer_kv_provider: LayerKVProvider,
        checkpoints: Sequence[EarlyExitCheckpointSpec] = (),
        candidate_token_ids: list[int] | None = None,
    ) -> CLOREExecutionResult:
        """Execute a batch of single- or multi-partner (CacheLine Join) queries in O(1) 2-layer memory.

        Args:
            suffix_token_ids_per_anchor: Per anchor `i`, list of `M_i >= 1` suffix token-id lists.
            suffix_embeds_per_anchor: Optional pre-embedded suffix tensors (`[S_{i,m}, D_model]`).
            anchor_prefix_lens: Prefix token counts `[P_0, ..., P_{A-1}]` in the columnar store.
            layer_kv_provider: Streams `(k_pre, v_pre, prefix_lens)` for `(layer_idx, active_anchors)`.
            checkpoints: Optional calibrated LTT/CRC early-exit checkpoints.
            candidate_token_ids: Optional label vocabulary slice for classification/filter logits.
        """
        num_anchors = len(anchor_prefix_lens)
        if suffix_embeds_per_anchor is None:
            if suffix_token_ids_per_anchor is None or self.embed_tokens is None:
                raise ValueError("Provide suffix_token_ids_per_anchor (with embed_tokens) or suffix_embeds_per_anchor")
            embeds_by_anchor: list[list[torch.Tensor]] = []
            for sfx_group in suffix_token_ids_per_anchor:
                grp: list[torch.Tensor] = []
                for ids in sfx_group:
                    t_ids = torch.tensor(list(ids), dtype=torch.int64, device=self.device)
                    grp.append(self.embed_tokens(t_ids))
                embeds_by_anchor.append(grp)
        else:
            embeds_by_anchor = [
                [t.to(device=self.device, dtype=self.dtype) for t in grp]
                for grp in suffix_embeds_per_anchor
            ]

        if len(embeds_by_anchor) != num_anchors:
            raise ValueError("Mismatch between anchor_prefix_lens and suffix groups")

        # Flatten query table: each (anchor_idx, partner_idx) is one logical query `q_id`
        query_meta: list[tuple[int, int, int]] = []  # (q_id, anchor_idx, sfx_len)
        query_hidden_chunks: list[torch.Tensor] = []
        query_pos_chunks: list[torch.Tensor] = []
        q_id = 0
        for a_idx in range(num_anchors):
            p_len = int(anchor_prefix_lens[a_idx])
            for emb in embeds_by_anchor[a_idx]:
                s_len = int(emb.shape[0])
                if s_len <= 0:
                    raise ValueError("Each suffix query must have >= 1 token")
                query_meta.append((q_id, a_idx, s_len))
                query_hidden_chunks.append(emb)
                query_pos_chunks.append(
                    torch.arange(p_len, p_len + s_len, dtype=torch.int64, device=self.device)
                )
                q_id += 1

        total_queries = q_id
        num_layers = len(self.layers)
        ckpt_by_layer = {int(c.layer_idx): c for c in checkpoints}

        active_q_ids = list(range(total_queries))
        q_chunks = {qid: query_hidden_chunks[qid] for qid in active_q_ids}
        q_pos = {qid: query_pos_chunks[qid] for qid in active_q_ids}
        q_anchor = {qid: query_meta[qid][1] for qid in active_q_ids}
        q_slen = {qid: query_meta[qid][2] for qid in active_q_ids}

        final_logits: dict[int, torch.Tensor] = {}
        exit_layers = [num_layers] * total_queries
        pruned_by_layer: dict[int, int] = {}
        loads_before = self.slab_pool.layers_streamed
        peak_slots = 0

        for l_idx, layer in enumerate(self.layers):
            if not active_q_ids:
                break

            # Group active queries by anchor in deterministic anchor order so CacheLine
            # multi-partner suffixes for the same anchor remain contiguous!
            active_anchors: list[int] = []
            anchor_to_qids: dict[int, list[int]] = {}
            for qid in active_q_ids:
                a_i = q_anchor[qid]
                if a_i not in anchor_to_qids:
                    active_anchors.append(a_i)
                    anchor_to_qids[a_i] = []
                anchor_to_qids[a_i].append(qid)

            ordered_qids = [qid for a_i in active_anchors for qid in anchor_to_qids[a_i]]
            hidden = torch.cat([q_chunks[qid] for qid in ordered_qids], dim=0)
            positions = torch.cat([q_pos[qid] for qid in ordered_qids], dim=0)

            # Stream ONLY layer `l_idx` of ONLY `active_anchors` into ping-pong slot `l_idx & 1`
            k_raw, v_raw, act_prefix_lens = layer_kv_provider(l_idx, active_anchors)
            k_pre, v_pre = self.slab_pool.stage_layer(
                l_idx,
                k_raw.to(device=self.device, dtype=self.dtype),
                v_raw.to(device=self.device, dtype=self.dtype),
            )
            peak_slots = max(peak_slots, self.slab_pool.resident_layer_count)

            partner_lens = [
                [q_slen[qid] for qid in anchor_to_qids[a_i]] for a_i in active_anchors
            ]
            col_meta = build_cacheline_join_meta(
                act_prefix_lens, partner_lens, device=self.device
            )

            hidden = self._forward_layer_split(
                layer, hidden, positions, k_pre, v_pre, col_meta
            )

            # Unpack updated per-query hidden chunks
            cursor = 0
            last_rows: list[torch.Tensor] = []
            for qid in ordered_qids:
                sl = q_slen[qid]
                seg = hidden[cursor : cursor + sl]
                q_chunks[qid] = seg
                last_rows.append(seg[-1])
                cursor += sl

            # Statistical Early-Exit check (`LTT` / `CRC`) at intermediate checkpoint
            if l_idx in ckpt_by_layer and l_idx < num_layers - 1:
                spec = ckpt_by_layer[l_idx]
                if spec.candidate_token_ids is None and candidate_token_ids is not None:
                    spec = EarlyExitCheckpointSpec(
                        layer_idx=spec.layer_idx,
                        threshold=spec.threshold,
                        probe=spec.probe,
                        adapter=spec.adapter,
                        candidate_token_ids=candidate_token_ids,
                    )
                last_hidden = torch.stack(last_rows, dim=0)
                ckpt_logits, margins = self._evaluate_checkpoint(spec, last_hidden)
                exited_mask = margins >= float(spec.threshold)
                if np.any(exited_mask):
                    next_active: list[int] = []
                    pruned_here = 0
                    for idx_q, qid in enumerate(ordered_qids):
                        if bool(exited_mask[idx_q]):
                            final_logits[qid] = ckpt_logits[idx_q]
                            exit_layers[qid] = l_idx + 1
                            q_chunks.pop(qid, None)
                            pruned_here += 1
                        else:
                            next_active.append(qid)
                    pruned_by_layer[l_idx + 1] = pruned_here
                    active_q_ids = next_active
                else:
                    active_q_ids = ordered_qids
            else:
                active_q_ids = ordered_qids

        # Final readout for queries that ran all `num_layers` layers
        if active_q_ids:
            rem_last = torch.stack([q_chunks[qid][-1] for qid in active_q_ids], dim=0)
            normed = self.norm(rem_last)
            if isinstance(normed, tuple):
                normed = normed[0]
            rem_logits = self.lm_head(normed)
            if isinstance(rem_logits, tuple):
                rem_logits = rem_logits[0]
            if candidate_token_ids is not None:
                cand_t = torch.tensor(
                    candidate_token_ids, dtype=torch.int64, device=rem_logits.device
                )
                rem_logits = rem_logits.index_select(-1, cand_t)
            for idx_q, qid in enumerate(active_q_ids):
                final_logits[qid] = rem_logits[idx_q].float()
                exit_layers[qid] = num_layers

        stacked_logits = torch.stack([final_logits[i] for i in range(total_queries)], dim=0)
        mean_layers = float(sum(exit_layers)) / max(1, total_queries)
        return CLOREExecutionResult(
            logits=stacked_logits,
            exit_layers=exit_layers,
            layers_executed_per_query=mean_layers,
            total_layer_loads=self.slab_pool.layers_streamed - loads_before,
            peak_resident_kv_layers=min(2, peak_slots),
            pruned_queries_by_layer=pruned_by_layer,
        )


def _resolve_vllm_gpu_worker_base() -> type:
    """Resolve `vllm.v1.worker.gpu_worker.Worker` when vLLM is installed."""
    try:
        from vllm.v1.worker.gpu_worker import Worker as _VllmGPUWorker

        return _VllmGPUWorker
    except Exception:

        class _FallbackWorkerBase:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError(
                    "vllm is required to instantiate CLOREWorker inside a vLLM engine. "
                    "Install `pip install lore-kv[vllm]` or use `CLORELayerRunner` directly."
                )

        return _FallbackWorkerBase


_VllmWorkerBase = _resolve_vllm_gpu_worker_base()


class CLOREWorker(_VllmWorkerBase):  # type: ignore[misc]
    """Drop-in vLLM V1 Worker plugin (`LLM(..., worker_cls="lore.vllm.CLOREWorker")`).

    Reuses stock vLLM's model loader, FP8/Marlin quantization, tokenizer, and multimodal
    encoders with 0 lines of vLLM modification, while attaching `CLORELayerRunner`
    (O(1) 2-layer flat slab + CacheLine split-attention + LTT/CRC statistical early-exit)
    and token-axis early-stopping controllers (`early_exit.py`).
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        self.clore_runner: CLORELayerRunner | None = None
        self.clore_slab_gb: float = float(lore_env("LORE_KV_COL_LAYER_GB", "0.5") or "0.5")
        self.early_exit_mode: str = early_exit.early_exit_mode()
        self.token_stoppers: dict[str, Any] = {}

    def determine_available_memory(self) -> int:
        """Reserve O(2)-layer ping-pong slab headroom from vLLM's paged KV allocation."""
        avail = int(super().determine_available_memory())
        if lore_env("LORE_KV_COLUMNAR") in ("1", "true", "auto", "force"):
            reserve_bytes = int(self.clore_slab_gb * (1 << 30))
            # Keep at least 256 MiB for vLLM tail/decode paged blocks
            min_paged_bytes = 256 << 20
            if avail > reserve_bytes + min_paged_bytes:
                avail -= reserve_bytes
        return avail

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Load model via stock vLLM loader, then attach `CLORELayerRunner`."""
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.get_model()
        tp_size = max(1, int(self.parallel_config.tensor_parallel_size))
        num_q_heads = max(1, int(self.model_config.get_num_attention_heads(self.parallel_config)))
        num_kv_heads = max(1, int(self.model_config.get_num_kv_heads(self.parallel_config)))
        head_dim = int(self.model_config.get_head_size())
        del tp_size
        try:
            elem_b = 2
            max_tok = max(
                2048,
                int((self.clore_slab_gb * (1 << 30)) // max(1, 4 * num_kv_heads * head_dim * elem_b)),
            )
            self.clore_runner = CLORELayerRunner.from_vllm_model(
                model,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_prefix_tokens=max_tok,
            )
        except ValueError:
            # Hybrid / non-standard model architectures stay on stock vLLM runner + CLOREKVConnectorV1
            self.clore_runner = None

    def register_token_stopper(self, req_id: str, stopper: Any) -> None:
        """Attach a `T > 1` token-axis early stopper (`ReasoningEarlyStopper`, `TrieUniqueBranchStopper`, etc.)."""
        self.token_stoppers[str(req_id)] = stopper

    def execute_columnar_batch(self, **kwargs: Any) -> CLOREExecutionResult:
        """Direct RPC entry point (`llm.collective_rpc('execute_columnar_batch', ...)`) for O(1) 2-layer CLORE execution."""
        if self.clore_runner is None:
            raise RuntimeError("CLORELayerRunner is not attached to the current model")
        return self.clore_runner.run_columnar_batch(**kwargs)

    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> "ModelRunnerOutput | AsyncModelRunnerOutput | None":
        for finished_id in getattr(scheduler_output, "finished_req_ids", ()):
            self.token_stoppers.pop(finished_id, None)
        return super().execute_model(scheduler_output)
