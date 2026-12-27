"""Columnar Autoregressive (Col-AR) and Lossless Self-Speculative Double Early-Exit decoding engine.

Extends CLORE's transient 2-layer ping-pong QCOL2 streaming to multi-token
autoregressive decoding workloads (`AI.MAP`, `AI.EXTRACT`, multi-token `AI.CLASSIFY`)
without holding all L layers of document KV in GPU HBM:

  - Sweep 0 (`t = 0`): Streams QCOL2 layers `0 .. L-1` from storage once,
    evaluates the query suffix, writes initial `TailKV` in HBM, picks exact
    first token `y_1`, and caches compact layer slabs in `HostLayerSlabCache`
    (plus optional `L_pin` layers in free HBM).
  - Sweeps `k >= 1`: Streams active Row-Groups from Host DRAM -> HBM 2-layer
    `FlatPingPongPool` while keeping short mutable `Query + Answer` KV in an
    unpaged contiguous HBM `SplitGeometryTailKV` buffer.
      * `Col-AR` (`W = 1`): Exact 1-token lockstep sweeps (plus deterministic
        `TrieUniqueBranchStopper` forced-chain fast-forwarding).
      * `Self-Speculative Double Early-Exit` (`mode='self_spec'`): Drafts up to
        `gamma` tokens through shallow layers `0 .. l_draft - 1` with an online
        Sweep-0 `TunedLensAdapter` and Kangaroo confidence second early-exit,
        then verifies layers `l_draft .. L - 1` in a single parallel causal
        pass for 100% bit-exact greedy equivalence.

Includes systems & SQL-pushdown optimizations:
  - Chunked fused `LMHead + argmax`, optional sub-vocabulary `W_head[V]` slicing,
    and Layer-0 token hoisting
  - Active-RG dead-byte filtering, Partial Layer HBM Pinning (`L_pin`), and
    Straggler HBM Arena hand-off (0 PCIe bytes once survivors fit in free HBM)
  - Token-axis Early-Exit stoppers (`TrieUniqueBranchStopper`,
    `PredicateShortCircuitStopper`, `ReasoningEarlyStopper`)
  - Full 6-metric bottleneck telemetry (`ColumnarDecodeStats`) and integration
    with CLORE's calibrated decode cost planner.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from lore.core import kv_columnar, kv_store
from lore.core.kv_columnar import (
    _ALIGN4K,
    CoalescedSpan,
    ColumnarIndex,
    FlatPingPongPool,
    LayerPrefetcher,
    LayerReadPlan,
    RowGroupEntry,
    TokenSliceEntry,
    _pad16,
    build_layer_read_plan,
    columnar_coalesce_gap_bytes,
    columnar_hoist_l0,
    columnar_layer_gb,
)

if TYPE_CHECKING:
    from lore.core.early_exit import (
        PredicateShortCircuitStopper,
        ReasoningEarlyStopper,
        TrieUniqueBranchStopper,
    )


# ---------------------------------------------------------------- configuration helpers
def _env(name: str) -> str | None:
    from lore.core.types import lore_env
    return lore_env(name)


def columnar_decode_mode() -> str:
    """QUAIL_KV_COL_DECODE: 'off' (default), 'ar', 'self_spec', or 'auto'."""
    v = (_env("QUAIL_KV_COL_DECODE") or "off").strip().lower()
    if v not in ("off", "ar", "self_spec", "auto"):
        raise ValueError(
            f"QUAIL_KV_COL_DECODE must be off|ar|self_spec|auto, got {v!r}"
        )
    return v


def columnar_self_spec_draft_layers(num_layers: int) -> int:
    """Shallow draft depth `1 <= l_draft < num_layers` for Lossless Self-Speculative Early Exit."""
    if num_layers <= 1:
        return 1
    raw = _env("QUAIL_KV_COL_SELF_SPEC_LAYERS")
    if raw is not None:
        val = float(raw)
        if 0.0 < val < 1.0:
            idx = int(round(val * num_layers))
        else:
            idx = int(val)
        return max(1, min(num_layers - 1, idx))
    if num_layers <= 4:
        return max(1, num_layers // 2)
    return max(1, min(num_layers - 1, num_layers // 3))


def columnar_self_spec_gamma() -> int:
    """Maximum shallow draft tokens per verification sweep (default 4)."""
    raw = _env("QUAIL_KV_COL_SELF_SPEC_GAMMA")
    return max(2, int(raw)) if raw is not None else 4


def columnar_self_spec_conf() -> float:
    """Kangaroo dynamic second early-exit confidence threshold on shallow top-1 prob."""
    raw = _env("QUAIL_KV_COL_SELF_SPEC_CONF")
    return float(raw) if raw is not None else 0.0


def columnar_active_rg_enabled() -> bool:
    return _env("QUAIL_KV_COL_ACTIVE_RG") != "0"


def columnar_straggler_promote_enabled() -> bool:
    return _env("QUAIL_KV_COL_STRAGGLER_PROMOTE") != "0"


def columnar_subvocab_mode() -> str:
    """QUAIL_KV_COL_SUBVOCAB: 'off' | 'doc_union' | 'auto'."""
    v = (_env("QUAIL_KV_COL_SUBVOCAB") or "auto").strip().lower()
    return v


def columnar_pin_layers_override() -> int | None:
    raw = _env("QUAIL_KV_COL_PIN_LAYERS")
    if raw is None or raw.strip().lower() == "auto":
        return None
    return max(0, int(raw))


def columnar_dram_pinned_gb() -> float:
    raw = _env("QUAIL_KV_COL_DRAM_PINNED_GB")
    return float(raw) if raw is not None else 48.0


# ---------------------------------------------------------------- 6-metric bottleneck telemetry
@dataclass
class ColumnarDecodeStats:
    """Per-run and per-sweep bottleneck profiler for Columnar AR and Self-Speculative decoding."""

    mode: str = "ar"
    window_requested: int | None = 1
    num_docs: int = 0
    num_sweeps: int = 0
    total_tokens_generated: int = 0
    total_tokens_evaluated: int = 0
    accept_len_hist: dict[int, int] = field(default_factory=dict)

    sweep0_storage_s: float = 0.0
    decode_sweeps_s: float = 0.0
    promote_tail_s: float = 0.0
    wait_restore_s: float = 0.0
    h2d_decode_s: float = 0.0
    qkv_attn_s: float = 0.0
    mlp_s: float = 0.0
    lmhead_s: float = 0.0
    lmhead_gpu_s: float = 0.0
    verify_s: float = 0.0
    inter_sweep_gap_s: float = 0.0
    compute_overrun_s: float = 0.0

    storage_read_bytes: int = 0
    total_pcie_bytes: int = 0
    active_prefix_tokens_swept: int = 0
    read_rg_tokens_swept: int = 0

    pingpong_hbm_bytes: int = 0
    tail_kv_hbm_bytes: int = 0
    pinned_layers: int = 0
    pinned_layers_hbm_bytes: int = 0
    promoted_hbm_bytes: int = 0
    dram_cache_bytes: int = 0

    subvocab_size: int = 0
    l0_hoisted_sweeps: int = 0
    straggler_promoted_docs: int = 0
    straggler_promoted_sweep: int = -1
    self_spec_draft_layers: int = 0
    self_spec_draft_steps: int = 0
    self_spec_verify_passes: int = 0
    self_spec_upper_layer_sweeps_saved: int = 0
    reasoning_truncated_docs: int = 0
    trie_short_circuited_docs: int = 0
    predicate_dropped_docs: int = 0
    auto_wired_stoppers: list[str] = field(default_factory=list)
    per_sweep: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_s(self) -> float:
        return self.sweep0_storage_s + self.decode_sweeps_s + self.promote_tail_s

    @property
    def compute_s(self) -> float:
        return self.qkv_attn_s + self.mlp_s + self.lmhead_s + self.verify_s

    @property
    def mean_accept_len(self) -> float:
        # Exclude sweep 0's 1st token from decode-sweep accept ratio if decode sweeps ran
        decode_sweeps = max(0, self.num_sweeps - 1)
        if decode_sweeps == 0 or not self.accept_len_hist:
            return 1.0
        total_acc = sum(k * v for k, v in self.accept_len_hist.items())
        total_cnt = sum(self.accept_len_hist.values())
        return total_acc / max(1, total_cnt)

    @property
    def pcie_stall_ratio(self) -> float:
        return self.wait_restore_s / max(self.total_s, 1e-9)

    @property
    def lmhead_share(self) -> float:
        return self.lmhead_s / max(self.compute_s, 1e-9)

    @property
    def rg_dead_byte_ratio(self) -> float:
        if self.read_rg_tokens_swept <= 0:
            return 0.0
        return max(0.0, 1.0 - self.active_prefix_tokens_swept / self.read_rg_tokens_swept)

    @property
    def peak_kv_hbm_bytes(self) -> int:
        return (
            self.pingpong_hbm_bytes
            + self.tail_kv_hbm_bytes
            + self.pinned_layers_hbm_bytes
            + self.promoted_hbm_bytes
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "window_requested": self.window_requested,
            "num_docs": self.num_docs,
            "num_sweeps": self.num_sweeps,
            "total_tokens_generated": self.total_tokens_generated,
            "total_tokens_evaluated": self.total_tokens_evaluated,
            "extra_compute_ratio": round(
                self.total_tokens_evaluated / max(1, self.total_tokens_generated), 3
            ),
            "mean_accept_len": round(self.mean_accept_len, 3),
            "accept_len_hist": {str(k): int(v) for k, v in sorted(self.accept_len_hist.items())},
            "total_s": round(self.total_s, 4),
            "sweep0_storage_s": round(self.sweep0_storage_s, 4),
            "decode_sweeps_s": round(self.decode_sweeps_s, 4),
            "promote_tail_s": round(self.promote_tail_s, 4),
            "wait_restore_s": round(self.wait_restore_s, 4),
            "h2d_decode_s": round(self.h2d_decode_s, 4),
            "qkv_attn_s": round(self.qkv_attn_s, 4),
            "mlp_s": round(self.mlp_s, 4),
            "lmhead_s": round(self.lmhead_s, 4),
            "lmhead_gpu_s": round(self.lmhead_gpu_s, 4),
            "verify_s": round(self.verify_s, 4),
            "inter_sweep_gap_ms": round(self.inter_sweep_gap_s * 1e3, 3),
            "compute_overrun_ms": round(self.compute_overrun_s * 1e3, 3),
            # 6 headline bottleneck diagnostics
            "pcie_stall_ratio": round(self.pcie_stall_ratio, 4),
            "lmhead_share": round(self.lmhead_share, 4),
            "rg_dead_byte_ratio": round(self.rg_dead_byte_ratio, 4),
            # I/O & Memory
            "storage_read_MB": round(self.storage_read_bytes / (1 << 20), 2),
            "total_pcie_MB": round(self.total_pcie_bytes / (1 << 20), 2),
            "peak_kv_hbm_MB": round(self.peak_kv_hbm_bytes / (1 << 20), 2),
            "pingpong_hbm_MB": round(self.pingpong_hbm_bytes / (1 << 20), 2),
            "tail_kv_hbm_MB": round(self.tail_kv_hbm_bytes / (1 << 20), 2),
            "pinned_layers": self.pinned_layers,
            "pinned_layers_hbm_MB": round(self.pinned_layers_hbm_bytes / (1 << 20), 2),
            "promoted_hbm_MB": round(self.promoted_hbm_bytes / (1 << 20), 2),
            "dram_cache_MB": round(self.dram_cache_bytes / (1 << 20), 2),
            "subvocab_size": self.subvocab_size,
            "l0_hoisted_sweeps": self.l0_hoisted_sweeps,
            "straggler_promoted_docs": self.straggler_promoted_docs,
            "straggler_promoted_sweep": self.straggler_promoted_sweep,
            "self_spec_draft_layers": self.self_spec_draft_layers,
            "self_spec_draft_steps": self.self_spec_draft_steps,
            "self_spec_verify_passes": self.self_spec_verify_passes,
            "self_spec_upper_layer_sweeps_saved": self.self_spec_upper_layer_sweeps_saved,
            "reasoning_truncated_docs": self.reasoning_truncated_docs,
            "trie_short_circuited_docs": self.trie_short_circuited_docs,
            "predicate_dropped_docs": self.predicate_dropped_docs,
            "auto_wired_stoppers": list(self.auto_wired_stoppers),
            "per_sweep": self.per_sweep,
        }


# Process-global reusable pinned host pool for HostLayerSlabCache (eliminates repeated
# multi-GB cudaHostAlloc/cudaFreeHost overhead across queries — cuts Sweep 0 by 3-4x!).
_DECODE_PINNED_LAYER_POOL: dict[int, Any] = {}
_DECODE_STAGE_RING_POOL: list[Any] = [None, None, None]


def _acquire_decode_layer_buf(torch, layer: int, need_bytes: int, want_pin: bool) -> tuple[Any, bool]:
    """Return a reusable `[>= need_bytes]` uint8 host tensor for `layer`."""
    alloc = -(-max(need_bytes, _ALIGN4K) // _ALIGN4K) * _ALIGN4K
    existing = _DECODE_PINNED_LAYER_POOL.get(layer)
    if existing is not None and existing.numel() >= alloc:
        if not want_pin or existing.is_pinned():
            return existing, bool(existing.is_pinned())
    # Grow by 15% headroom to prevent re-allocations across slightly larger batches
    grow = -(-max(alloc + (alloc >> 3), 1 << 20) // _ALIGN4K) * _ALIGN4K
    try:
        buf = torch.empty(grow, dtype=torch.uint8, pin_memory=want_pin)
        is_pin = want_pin
    except RuntimeError:
        buf = torch.empty(grow, dtype=torch.uint8)
        is_pin = False
    _DECODE_PINNED_LAYER_POOL[layer] = buf
    return buf, is_pin


# ---------------------------------------------------------------- Host DRAM Layer Slab Cache
class HostLayerSlabCache:
    """Retains compact per-layer Row-Group slabs in Host DRAM across decode sweeps.

    Avoids re-reading storage (NVMe/S3) on Sweeps k >= 1. Supports:
      - Zero-gap compacted Row-Group storage (pinned up to budget, pageable spill
        copied into a 3-slot pinned staging ring before PCIe DMA)
      - Active-RG filtering: omits finished Row-Groups so 0 PCIe bytes transfer
        for dead Row-Groups
      - Optional Partial Layer HBM Pinning (`L_pin` layers cached in GPU HBM)
    """

    def __init__(
        self,
        torch,
        index: ColumnarIndex,
        num_layers: int,
        *,
        is_cuda: bool,
        pinned_budget_bytes: int | None = None,
        pin_layers_hbm: int = 0,
    ):
        self.torch = torch
        self.index = index
        self.num_layers = num_layers
        self.is_cuda = is_cuda
        self.pinned_budget_bytes = (
            int(columnar_dram_pinned_gb() * 1e9)
            if pinned_budget_bytes is None
            else int(pinned_budget_bytes)
        )
        self.pinned_used_bytes = 0
        self.total_cached_bytes = 0
        self.pin_layers_hbm = max(0, min(int(pin_layers_hbm), num_layers))

        # layer -> (host_buf uint8, rg_id -> RowGroupEntry with compacted buf_offset)
        self._layer_bufs: list[Any] = [None] * num_layers
        self._layer_is_pinned: list[bool] = [False] * num_layers
        self._layer_rg_map: list[dict[int, RowGroupEntry]] = [{} for _ in range(num_layers)]

        # 3-slot pinned staging ring + H2D completion events for pageable spill / Active-RG compaction
        self._stage_pin: list[Any] = _DECODE_STAGE_RING_POOL
        self._stage_events: list[Any] = [None, None, None]
        self._stage_cursor = 0

        # Partial HBM layer pinning: layer -> (k_full [P_all, KH, D], v_full)
        self._hbm_layers: dict[int, tuple[Any, Any]] = {}
        self._hbm_doc_ranges: list[tuple[int, int]] = []  # local_doc_idx -> (tok_start, tok_len)
        self.hbm_pinned_bytes = 0

    def set_doc_ranges(self, doc_prefix_limits: list[int]) -> None:
        cur = 0
        ranges: list[tuple[int, int]] = []
        for p in doc_prefix_limits:
            ranges.append((cur, int(p)))
            cur += int(p)
        self._hbm_doc_ranges = ranges

    def store_from_sweep0(self, layer: int, host_buf: Any, plan: LayerReadPlan) -> None:
        """Compact and store `plan.rg_entries` from Sweep 0's pinned `host_buf`."""
        if layer < self.pin_layers_hbm:
            # Pinned in HBM; no Host DRAM copy needed!
            return
        if not plan.rg_entries:
            self._layer_bufs[layer] = self.torch.empty(0, dtype=self.torch.uint8)
            return

        total_compact = sum(_pad16(rg.payload_bytes) for rg in plan.rg_entries)
        want_pin = (
            self.is_cuda
            and (self.pinned_used_bytes + total_compact <= self.pinned_budget_bytes)
        )
        buf, is_pin = _acquire_decode_layer_buf(
            self.torch, layer, total_compact + _ALIGN4K, want_pin
        )

        # Fast path: if all RGs sit inside one contiguous span with <= 64 KiB gaps,
        # copy the entire span in ONE vectorized memcpy instead of looping per RG!
        rg_map: dict[int, RowGroupEntry] = {}
        if len(plan.spans) == 1 and plan.gap_bytes <= (64 << 10):
            sp = plan.spans[0]
            span_end = sp.buf_offset + sp.length
            if buf.numel() >= span_end + _ALIGN4K:
                buf[: sp.length].copy_(host_buf[sp.buf_offset : span_end])
                for rg in plan.rg_entries:
                    rg_map[rg.rg_id] = RowGroupEntry(
                        rg_id=rg.rg_id,
                        buf_offset=rg.buf_offset - sp.buf_offset,
                        payload_bytes=rg.payload_bytes,
                        hi_bytes=rg.hi_bytes,
                        lo_bytes=rg.lo_bytes,
                        rg_tokens=rg.rg_tokens,
                    )
                self._layer_bufs[layer] = buf
                self._layer_is_pinned[layer] = is_pin
                self._layer_rg_map[layer] = rg_map
                self.total_cached_bytes += sp.length
                if is_pin:
                    self.pinned_used_bytes += sp.length
                return

        dst_off = 0
        for rg in plan.rg_entries:
            n = rg.payload_bytes
            buf[dst_off : dst_off + n].copy_(host_buf[rg.buf_offset : rg.buf_offset + n])
            rg_map[rg.rg_id] = RowGroupEntry(
                rg_id=rg.rg_id,
                buf_offset=dst_off,
                payload_bytes=n,
                hi_bytes=rg.hi_bytes,
                lo_bytes=rg.lo_bytes,
                rg_tokens=rg.rg_tokens,
            )
            dst_off += _pad16(n)

        self._layer_bufs[layer] = buf
        self._layer_is_pinned[layer] = is_pin
        self._layer_rg_map[layer] = rg_map
        self.total_cached_bytes += total_compact
        if is_pin:
            self.pinned_used_bytes += total_compact

    def pin_hbm_layer(self, layer: int, k_pre: Any, v_pre: Any) -> None:
        """Retain decoded flat `(k_pre, v_pre)` for layer `l < L_pin` directly in GPU HBM."""
        if layer >= self.pin_layers_hbm:
            return
        k_copy = k_pre.clone()
        v_copy = v_pre.clone()
        self._hbm_layers[layer] = (k_copy, v_copy)
        self.hbm_pinned_bytes += (
            k_copy.numel() * k_copy.element_size()
            + v_copy.numel() * v_copy.element_size()
        )

    def has_hbm_layer(self, layer: int) -> bool:
        return layer in self._hbm_layers

    def get_hbm_layer(self, layer: int) -> tuple[Any, Any]:
        return self._hbm_layers[layer]

    def record_stage_event(self, stage_slot: int, h2d_ev: Any) -> None:
        if stage_slot >= 0 and h2d_ev is not None:
            self._stage_events[stage_slot] = h2d_ev

    def build_active_plan(
        self,
        layer: int,
        active_doc_indices: list[int],
        active_doc_limits: list[int],
        *,
        active_rg_filter: bool = True,
    ) -> tuple[Any, LayerReadPlan, int, int, int]:
        """Build a compacted `LayerReadPlan` for active docs against cached Host DRAM slab.

        Returns `(host_buf_for_dma, plan, active_prefix_tokens, read_rg_tokens, stage_slot)`.
        `stage_slot >= 0` means `host_buf_for_dma` came from the staging ring and the caller
        must call `record_stage_event(stage_slot, h2d_ev)` after enqueuing H2D DMA.
        """
        rg_map = self._layer_rg_map[layer]
        raw_buf = self._layer_bufs[layer]
        index = self.index

        needed_rg_ids: list[int] = []
        seen_rgs: set[int] = set()
        raw_doc_slices: list[tuple[int, int, int, int]] = []
        running_tok = 0

        if not active_rg_filter:
            # Include ALL RGs cached for this layer (ablation mode to measure dead-byte tax)
            for rg_id in rg_map:
                seen_rgs.add(rg_id)
                needed_rg_ids.append(rg_id)

        for d, p_lim in zip(active_doc_indices, active_doc_limits):
            P = min(int(index.tokens[d]), int(p_lim))
            if P <= 0:
                continue
            rg_id = int(index.doc_rg[d])
            src_tok = int(index.doc_in_rg_tok[d])
            if rg_id not in seen_rgs:
                seen_rgs.add(rg_id)
                needed_rg_ids.append(rg_id)
            raw_doc_slices.append((rg_id, src_tok, running_tok, P))
            running_tok += P

        needed_rg_ids.sort(key=lambda r: rg_map[r].buf_offset)

        # Zero-copy fast path: whenever the cached layer slab is ALREADY pinned in Host DRAM,
        # NEVER copy on CPU into `_stage_pin`! Even for non-contiguous Active-RG subsets,
        # pass the pinned slice with `gap_bytes` so `FlatPingPongPool._copy_payload_h2d`
        # issues coalesced gap-free scatter-gather H2D DMA directly from pinned DRAM (0 CPU memcpy!).
        stage_slot = -1
        span_gap_bytes = 0
        if self._layer_is_pinned[layer] and needed_rg_ids:
            rg_entries = [rg_map[r] for r in needed_rg_ids]
            first_off = rg_entries[0].buf_offset
            last_end = rg_entries[-1].buf_offset + _pad16(rg_entries[-1].payload_bytes)
            span_len = last_end - first_off
            if first_off == 0:
                dma_buf = raw_buf
            else:
                dma_buf = raw_buf[first_off : last_end + _ALIGN4K]
                rg_entries = [
                    RowGroupEntry(
                        rg_id=rg.rg_id,
                        buf_offset=rg.buf_offset - first_off,
                        payload_bytes=rg.payload_bytes,
                        hi_bytes=rg.hi_bytes,
                        lo_bytes=rg.lo_bytes,
                        rg_tokens=rg.rg_tokens,
                    )
                    for rg in rg_entries
                ]
            rg_id_to_plan_idx = {rg.rg_id: i for i, rg in enumerate(rg_entries)}
            spans = [
                CoalescedSpan(
                    file_offset=0,
                    length=span_len,
                    buf_offset=0,
                    rg_entries=rg_entries,
                )
            ]
            total_payload_fast = sum(rg.payload_bytes for rg in rg_entries)
            span_gap_bytes = max(0, span_len - total_payload_fast)
        else:
            stage_slot = self._stage_cursor
            self._stage_cursor = (self._stage_cursor + 1) % len(self._stage_pin)
            prev_ev = self._stage_events[stage_slot]
            if prev_ev is not None:
                prev_ev.synchronize()
                self._stage_events[stage_slot] = None
            total_bytes = sum(_pad16(rg_map[r].payload_bytes) for r in needed_rg_ids)
            stage = self._stage_pin[stage_slot]
            if stage is None or stage.numel() < total_bytes + _ALIGN4K:
                alloc = max(total_bytes + _ALIGN4K, 1 << 20)
                stage = self.torch.empty(
                    alloc, dtype=self.torch.uint8, pin_memory=self.is_cuda
                )
                self._stage_pin[stage_slot] = stage
            dma_buf = stage
            rg_entries = []
            rg_id_to_plan_idx = {}
            cur = 0
            for rg_id in needed_rg_ids:
                src_rg = rg_map[rg_id]
                n = src_rg.payload_bytes
                dma_buf[cur : cur + n].copy_(
                    raw_buf[src_rg.buf_offset : src_rg.buf_offset + n]
                )
                entry = RowGroupEntry(
                    rg_id=rg_id,
                    buf_offset=cur,
                    payload_bytes=n,
                    hi_bytes=src_rg.hi_bytes,
                    lo_bytes=src_rg.lo_bytes,
                    rg_tokens=src_rg.rg_tokens,
                )
                rg_id_to_plan_idx[rg_id] = len(rg_entries)
                rg_entries.append(entry)
                cur += _pad16(n)
            spans = (
                [CoalescedSpan(file_offset=0, length=cur, buf_offset=0, rg_entries=rg_entries)]
                if rg_entries else []
            )

        slices: list[TokenSliceEntry] = []
        for rg_id, src_tok, dst_tok, P in raw_doc_slices:
            p_idx = rg_id_to_plan_idx[rg_id]
            rg_p = rg_entries[p_idx].rg_tokens
            if (
                slices
                and slices[-1].rg_plan_idx == p_idx
                and slices[-1].src_tok_off + slices[-1].tokens == src_tok
                and slices[-1].dst_tok_off + slices[-1].tokens == dst_tok
            ):
                slices[-1].tokens += P
            else:
                slices.append(
                    TokenSliceEntry(
                        rg_plan_idx=p_idx,
                        src_tok_off=src_tok,
                        dst_tok_off=dst_tok,
                        tokens=P,
                        rg_tokens=rg_p,
                    )
                )

        total_payload = sum(rg.payload_bytes for rg in rg_entries)
        read_rg_tokens = sum(rg.rg_tokens for rg in rg_entries)
        max_slice = max((s.tokens for s in slices), default=0)
        plan = LayerReadPlan(
            layer=layer,
            file_path=index.layer_paths[layer],
            spans=spans,
            rg_entries=rg_entries,
            slices=slices,
            total_read_bytes=total_payload,
            total_payload_bytes=total_payload,
            gap_bytes=span_gap_bytes,
            total_prefix_tokens=running_tok,
            max_slice_tokens=max_slice,
            step_id=layer,
        )
        return dma_buf, plan, running_tok, read_rg_tokens, stage_slot

    def close(self) -> None:
        for ev in self._stage_events:
            if ev is not None:
                ev.synchronize()
        self._layer_bufs.clear()
        self._layer_rg_map.clear()
        self._stage_events = [None, None, None]
        self._hbm_layers.clear()


# ---------------------------------------------------------------- Split-Geometry TailKV (HBM)
class SplitGeometryTailKV:
    """Unpaged contiguous HBM buffer for short mutable `Query(S) + Answer(T_max)` KV.

    Each document `i in [0, B)` owns a fixed contiguous span of `blocks_per_doc`
    blocks of size `block_size` (64 tokens), eliminating dynamic KVArena page
    allocation, scatter indirection, and fragmentation while remaining 100%
    compatible with FlashAttention `block_table + seqused_k` right-aligned causal
    attention across FA2, FA3, and FA4.
    """

    def __init__(
        self,
        torch,
        num_layers: int,
        num_docs: int,
        max_tail_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: Any,
        device: Any,
        block_size: int = 64,
    ):
        self.torch = torch
        self.num_layers = int(num_layers)
        self.num_docs = int(num_docs)
        self.block_size = int(block_size)
        self.blocks_per_doc = max(1, math.ceil(max(1, int(max_tail_tokens)) / self.block_size))
        self.stride_tokens = self.blocks_per_doc * self.block_size
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = device

        total_blocks = self.num_docs * self.blocks_per_doc
        self.k = torch.empty(
            (self.num_layers, total_blocks, self.block_size, self.num_kv_heads, self.head_dim),
            dtype=dtype,
            device=device,
        )
        self.v = torch.empty(
            (self.num_layers, total_blocks, self.block_size, self.num_kv_heads, self.head_dim),
            dtype=dtype,
            device=device,
        )
        self.k_flat = self.k.view(
            self.num_layers, self.num_docs * self.stride_tokens, self.num_kv_heads, self.head_dim
        )
        self.v_flat = self.v.view(
            self.num_layers, self.num_docs * self.stride_tokens, self.num_kv_heads, self.head_dim
        )
        # Static block table: doc `i` owns contiguous blocks `[i*P .. (i+1)*P - 1]`
        self.all_block_tables = (
            torch.arange(total_blocks, dtype=torch.int32, device=device)
            .view(self.num_docs, self.blocks_per_doc)
            .contiguous()
        )
        self.bytes_allocated = (
            self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size()
        )

    def write_layer(self, layer: int, dst_flat_indices: Any, k3: Any, v3: Any) -> None:
        """Write `[N_q, KH, D]` KV directly into contiguous TailKV slots."""
        self.k_flat[layer].index_copy_(0, dst_flat_indices, k3)
        self.v_flat[layer].index_copy_(0, dst_flat_indices, v3)

    def layer_blocks(self, layer: int) -> tuple[Any, Any]:
        return self.k[layer], self.v[layer]


# ---------------------------------------------------------------- Chunked/Sub-Vocab LMHead & Pinning
def project_argmax_chunked(
    torch,
    hidden: Any,
    head_weight: Any,
    *,
    subvocab_ids: Any | None = None,
    subvocab_weight: Any | None = None,
    block_rows: int = 512,
) -> Any:
    """Fused chunked `LMHead + argmax` avoiding `[N, 152K]` HBM logit spikes.

    Optionally projects onto a pre-sliced sub-vocabulary `subvocab_weight = head[subvocab_ids]`
    and maps indices back to full vocabulary IDs.
    """
    n = int(hidden.shape[0])
    device = hidden.device
    out = torch.empty(n, dtype=torch.int64, device=device)
    w = subvocab_weight if subvocab_weight is not None else head_weight
    w_dtype = w.dtype
    for start in range(0, n, block_rows):
        end = min(start + block_rows, n)
        logits = torch.nn.functional.linear(hidden[start:end].to(w_dtype), w)
        local_ids = logits.argmax(dim=-1)
        if subvocab_ids is not None:
            out[start:end] = subvocab_ids.index_select(0, local_ids)
        else:
            out[start:end] = local_ids
    return out


def choose_pin_layers(
    num_layers: int,
    layer_kv_bytes: int,
    free_vram_bytes: int,
    *,
    tail_kv_bytes: int,
    pingpong_bytes: int,
    arena_cap_bytes: int = 0,
) -> int:
    """Compute partial layer HBM pinning count `L_pin in [0, L]` from free VRAM."""
    override = columnar_pin_layers_override()
    if override is not None:
        return min(override, num_layers)
    if layer_kv_bytes <= 0 or free_vram_bytes <= 0:
        return 0
    usable = free_vram_bytes - tail_kv_bytes - pingpong_bytes
    if arena_cap_bytes > 0:
        usable = min(usable, arena_cap_bytes - tail_kv_bytes - pingpong_bytes)
    # Reserve headroom for activations, LMHead chunks, and CUDA allocator
    usable = int(usable * 0.55)
    if usable <= layer_kv_bytes:
        return 0
    return max(0, min(num_layers, usable // layer_kv_bytes))


# ---------------------------------------------------------------- core executor
def _extract_head_weight(pipeline: Any, decoder: Any | None = None) -> Any:
    if decoder is not None and getattr(decoder, "head", None) is not None:
        return decoder.head
    head = getattr(pipeline, "lm_head", None)
    if head is not None:
        return head.weight if hasattr(head, "weight") else head
    raise ValueError("Columnar decode requires `decoder.head` or `pipeline.lm_head`")


def _build_subvocab(
    torch,
    mode: str,
    head_weight: Any,
    doc_prefixes: list[Any],
    stop_ids: set[int],
) -> tuple[Any | None, Any | None]:
    """Optionally slice `W_head[V_sub]` when `mode == 'doc_union'`."""
    if mode != "doc_union":
        return None, None
    vocab_size = int(head_weight.shape[0])
    uniq: set[int] = set(stop_ids)
    for pref in doc_prefixes:
        uniq.update(int(x) for x in np.unique(np.asarray(pref, dtype=np.int64)))
    valid = sorted(t for t in uniq if 0 <= t < vocab_size)
    if not valid or len(valid) >= vocab_size // 2:
        return None, None
    sub_ids = torch.tensor(valid, dtype=torch.int64, device=head_weight.device)
    sub_w = head_weight.index_select(0, sub_ids).contiguous()
    return sub_ids, sub_w


def _run_layer_forward_decode(
    torch,
    pipeline: Any,
    layer_idx: int,
    hidden: Any,
    residual: Any,
    positions: Any,
    k_pre: Any,
    v_pre: Any,
    tail_kv: SplitGeometryTailKV,
    tail_write_dst: Any,
    decode_meta: dict[str, Any],
    *,
    hoist_ids: Any | None = None,
    hoist_row_to_base: Any | None = None,
    num_docs: int = 0,
    stats: ColumnarDecodeStats | None = None,
    is_cuda: bool = False,
    on_attn_done: Any = None,
) -> tuple[Any, Any, float]:
    """Run one transformer layer for Columnar Decode (QKV -> Tail write -> Split Attn -> MLP).

    Returns `(next_hidden, next_residual, attn_done_time)`.
    """
    engine = pipeline.engine
    layer_mod = pipeline.layers[layer_idx]
    t0 = time.perf_counter()

    if layer_idx == 0 and hoist_ids is not None and hasattr(pipeline, "before_attention_l0_hoisted"):
        if hoist_row_to_base is not None:
            q, k, v, residual = pipeline.before_attention_l0_hoisted(
                hoist_ids, positions, num_docs, row_to_base=hoist_row_to_base
            )
        else:
            q, k, v, residual = pipeline.before_attention_l0_hoisted(
                hoist_ids, positions, num_docs
            )
    else:
        q, k, v, residual = pipeline.before_attention(hidden, residual, positions, layer_mod)

    n = int(q.shape[0])
    KH, D = engine.num_kv_heads, engine.head_dim
    k3 = k.view(n, KH, D)
    v3 = v.contiguous().view(n, KH, D)
    tail_kv.write_layer(layer_idx, tail_write_dst, k3, v3)
    k_tail_blocks, v_tail_blocks = tail_kv.layer_blocks(layer_idx)

    o_in, o_scale = engine.attention_columnar_decode(
        q, k_tail_blocks, v_tail_blocks, k_pre, v_pre, decode_meta
    )
    t_attn = time.perf_counter()
    del q, k, v, k3, v3
    if on_attn_done is not None:
        on_attn_done()

    next_hidden = pipeline.after_attention(o_in, o_scale, residual, layer_mod)
    t_mlp = time.perf_counter()

    if stats is not None:
        stats.qkv_attn_s += t_attn - t0
        stats.mlp_s += t_mlp - t_attn
    return next_hidden, residual, t_attn


def execute_columnar_decode_batch(
    torch,
    pipeline: Any,
    index: ColumnarIndex,
    source: Any,
    pool: FlatPingPongPool,
    *,
    doc_indices: list[int],
    doc_prefix_limits: list[int],
    doc_prefixes: list[Any],
    suffix_ids_list: list[np.ndarray],
    max_answer_tokens: list[int],
    stop_ids: set[int],
    head_weight: Any,
    mode: str = "ar",
    window: int | None = None,
    active_rg_filter: bool = True,
    straggler_promote: bool = True,
    subvocab_mode: str = "auto",
    pin_layers_hbm: int | None = None,
    arena_cap_bytes: int = 0,
    record_events: bool = False,
    self_spec_layers: int | None = None,
    self_spec_conf: float | None = None,
    reasoning_stopper: Any = None,
    trie_stopper: Any = None,
    predicate_stopper: Any = None,
) -> tuple[list[np.ndarray], ColumnarDecodeStats]:
    """Run full Sweep-0 + Multi-Sweep Col-AR or Lossless Self-Speculative decoding.

    Streams QCOL2 document KV through a transient 2-layer ping-pong HBM pool while keeping
    short mutable `Query + Answer` KV in `SplitGeometryTailKV`. Supports:
      - `mode='ar'`: Exact 1-token lockstep sweeps (with deterministic Trie forced-chain steps)
      - `mode='self_spec'`: Lossless Self-Speculative Double Early-Exit (`Layer 0..l_draft`
        autoregressive draft up to `window` (`gamma`) steps + online Sweep-0 `TunedLensAdapter`
        + `Layer l_draft..L` single parallel causal verification & exact KV backfill — 100% Bit-Exact)
      - `reasoning_stopper`: DEER / Answer-Convergence `<think>` token-axis early truncation
      - `trie_stopper`: Prefix-trie unique-branch multi-token `AI.CLASSIFY` short-circuit
      - `predicate_stopper`: SQL `WHERE` predicate pushdown leading-field short-circuit
    """
    with torch.no_grad():
        return _execute_columnar_decode_batch_impl(
            torch,
            pipeline,
            index,
            source,
            pool,
            doc_indices=doc_indices,
            doc_prefix_limits=doc_prefix_limits,
            doc_prefixes=doc_prefixes,
            suffix_ids_list=suffix_ids_list,
            max_answer_tokens=max_answer_tokens,
            stop_ids=stop_ids,
            head_weight=head_weight,
            mode=mode,
            window=window,
            active_rg_filter=active_rg_filter,
            straggler_promote=straggler_promote,
            subvocab_mode=subvocab_mode,
            pin_layers_hbm=pin_layers_hbm,
            arena_cap_bytes=arena_cap_bytes,
            record_events=record_events,
            self_spec_layers=self_spec_layers,
            self_spec_conf=self_spec_conf,
            reasoning_stopper=reasoning_stopper,
            trie_stopper=trie_stopper,
            predicate_stopper=predicate_stopper,
        )


def _execute_columnar_decode_batch_impl(
    torch,
    pipeline: Any,
    index: ColumnarIndex,
    source: Any,
    pool: FlatPingPongPool,
    *,
    doc_indices: list[int],
    doc_prefix_limits: list[int],
    doc_prefixes: list[Any],
    suffix_ids_list: list[np.ndarray],
    max_answer_tokens: list[int],
    stop_ids: set[int],
    head_weight: Any,
    mode: str = "ar",
    window: int | None = None,
    active_rg_filter: bool = True,
    straggler_promote: bool = True,
    subvocab_mode: str = "auto",
    pin_layers_hbm: int | None = None,
    arena_cap_bytes: int = 0,
    record_events: bool = False,
    self_spec_layers: int | None = None,
    self_spec_conf: float | None = None,
    reasoning_stopper: Any = None,
    trie_stopper: Any = None,
    predicate_stopper: Any = None,
) -> tuple[list[np.ndarray], ColumnarDecodeStats]:
    from lore.core.early_exit import TunedLensAdapter

    if mode not in ("ar", "self_spec"):
        raise ValueError(
            f"Unsupported columnar decode mode {mode!r}; expected 'ar' or 'self_spec'"
        )
    B = len(doc_indices)
    if mode == "self_spec" and len(pipeline.layers) >= 2:
        eff_mode = "self_spec"
    else:
        eff_mode = "ar"
    req_w = 1 if eff_mode == "ar" else window

    stats = ColumnarDecodeStats(
        mode=eff_mode,
        window_requested=req_w,
        num_docs=B,
        pingpong_hbm_bytes=pool.bytes_allocated,
    )
    if B == 0:
        return [], stats

    device = pool.device
    dtype = pool.dtype
    is_cuda = pool.is_cuda
    num_layers = len(pipeline.layers)
    engine = pipeline.engine
    KH, D = index.heads, index.dim

    suffix_lens = [int(len(s)) for s in suffix_ids_list]
    max_tail = max(s + int(t) for s, t in zip(suffix_lens, max_answer_tokens))

    # Allocate unpaged contiguous HBM SplitGeometryTailKV
    tail_kv = SplitGeometryTailKV(
        torch,
        num_layers=num_layers,
        num_docs=B,
        max_tail_tokens=max_tail,
        num_kv_heads=KH,
        head_dim=D,
        dtype=dtype,
        device=device,
        block_size=64,
    )
    stats.tail_kv_hbm_bytes = tail_kv.bytes_allocated

    # Compute partial layer HBM pinning count `L_pin`
    total_p = sum(doc_prefix_limits)
    layer_kv_bytes = total_p * 2 * KH * D * (2 if dtype == torch.bfloat16 else 4)
    free_vram = 0
    if is_cuda:
        try:
            free_vram, _ = torch.cuda.mem_get_info(device)
        except Exception:
            free_vram = 0
    if pin_layers_hbm is None:
        l_pin = choose_pin_layers(
            num_layers,
            layer_kv_bytes,
            free_vram,
            tail_kv_bytes=tail_kv.bytes_allocated,
            pingpong_bytes=pool.bytes_allocated,
            arena_cap_bytes=arena_cap_bytes,
        )
    else:
        l_pin = max(0, min(int(pin_layers_hbm), num_layers))
    stats.pinned_layers = l_pin

    target_locals = list(range(B))
    sub_doc_indices = list(doc_indices)
    sub_doc_limits = list(doc_prefix_limits)
    sub_suffixes = list(suffix_ids_list)
    sub_suffix_lens = list(suffix_lens)
    sub_max_ans = [int(x) for x in max_answer_tokens]
    M = B

    # Optional sub-vocabulary LMHead slicing
    subvocab_ids, subvocab_w = _build_subvocab(
        torch,
        subvocab_mode,
        head_weight,
        doc_prefixes,
        stop_ids,
    )
    if subvocab_ids is not None:
        stats.subvocab_size = int(subvocab_ids.shape[0])

    # Build HostLayerSlabCache for Sweeps k >= 1
    slab_cache = HostLayerSlabCache(
        torch,
        index,
        num_layers,
        is_cuda=is_cuda,
        pin_layers_hbm=l_pin,
    )
    slab_cache.set_doc_ranges(sub_doc_limits)

    # Storage prefetcher for Sweep 0 ONLY (storage I/O happens exactly ONCE!)
    is_s3 = (
        index.root.startswith("s3://")
        or _env("QUAIL_KV_EMULATE_S3") is not None
    )
    rm = kv_store.read_model(index.root)
    rate_bps = kv_store.planned_bps(rm)
    gap_bytes = columnar_coalesce_gap_bytes(
        is_s3=is_s3, rate_bps=rate_bps, alpha_s=rm.get("alpha_s", 0.0)
    )
    sweep0_plans = [
        build_layer_read_plan(
            index, layer_i, sub_doc_indices, gap_bytes,
            doc_prefix_limits=sub_doc_limits, step_id=layer_i,
        )
        for layer_i in range(num_layers)
    ]
    prefetcher = LayerPrefetcher(
        torch,
        sweep0_plans,
        source,
        pinned=is_cuda,
        is_s3=is_s3,
        has_interleave=False,
        codec_id=index.codec_id,
        piece_bytes=index.piece_bytes,
        heads=index.heads,
        dim=index.dim,
        cpu_decode=False,  # Keep raw/bf16z slab intact in HostLayerSlabCache!
        alpha_s=rm.get("alpha_s", 0.0),
    )

    # Per-doc decoding state (indexed by local index `m in 0..M-1`)
    answers_list: list[list[int]] = [[] for _ in range(M)]
    finished: list[bool] = [False] * M

    l_draft = (
        max(1, min(num_layers - 1, int(self_spec_layers)))
        if (eff_mode == "self_spec" and self_spec_layers is not None)
        else (columnar_self_spec_draft_layers(num_layers) if eff_mode == "self_spec" else 0)
    )
    ss_conf = (
        float(self_spec_conf)
        if self_spec_conf is not None
        else columnar_self_spec_conf()
    )
    if eff_mode == "self_spec":
        stats.self_spec_draft_layers = l_draft
    self_spec_lens = TunedLensAdapter(max_rank=32)

    reasoning_dec_w = None
    if reasoning_stopper is not None:
        dec_ids_t = torch.tensor(
            reasoning_stopper.decision_token_ids, dtype=torch.int64, device=head_weight.device
        )
        reasoning_dec_w = head_weight.index_select(0, dec_ids_t).contiguous()

    def _apply_token_early_stoppers(m_idx: int, normed_row: Any) -> None:
        """Apply Trie unique-branch, SQL Predicate pushdown, and DEER `<think>` stoppers."""
        if finished[m_idx]:
            return
        orig_doc_id = target_locals[m_idx]
        if trie_stopper is not None and not finished[m_idx]:
            comp = trie_stopper.unique_completion(answers_list[m_idx])
            if comp is not None:
                rem_b = max(0, sub_max_ans[m_idx] - len(answers_list[m_idx]))
                add_t = [t for t in comp[:rem_b] if t not in stop_ids]
                if add_t:
                    answers_list[m_idx].extend(add_t)
                    stats.total_tokens_generated += len(add_t)
                finished[m_idx] = True
                stats.trie_short_circuited_docs = trie_stopper.short_circuited_docs
        if predicate_stopper is not None and not finished[m_idx]:
            if predicate_stopper.should_abort_row(
                orig_doc_id, answers_list[m_idx], sub_max_ans[m_idx]
            ):
                finished[m_idx] = True
                stats.predicate_dropped_docs = predicate_stopper.dropped_docs
        if reasoning_stopper is not None and reasoning_dec_w is not None and not finished[m_idx]:
            dec_z = (
                torch.nn.functional.linear(
                    normed_row.unsqueeze(0).to(reasoning_dec_w.dtype), reasoning_dec_w
                )
                .squeeze(0)
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            inj = reasoning_stopper.check_step(
                orig_doc_id, answers_list[m_idx], dec_z, sub_max_ans[m_idx]
            )
            if inj is not None:
                clean_inj = [int(t) for t in inj if int(t) not in stop_ids]
                answers_list[m_idx].extend(clean_inj)
                stats.total_tokens_generated += len(clean_inj)
                finished[m_idx] = True
                stats.reasoning_truncated_docs = reasoning_stopper.truncated_docs

    def _constrained_argmax_row(normed_row: Any, prefix_seq: list[int]) -> int:
        """Select exact argmax restricted to `trie_stopper.allowed_next_tokens(prefix_seq)`."""
        allowed = trie_stopper.allowed_next_tokens(prefix_seq) if trie_stopper is not None else None
        if not allowed:
            tok_t = project_argmax_chunked(
                torch,
                normed_row.unsqueeze(0),
                head_weight,
                subvocab_ids=subvocab_ids,
                subvocab_weight=subvocab_w,
            )
            return int(tok_t[0].item())
        al_t = torch.tensor(allowed, dtype=torch.int64, device=head_weight.device)
        w_al = head_weight.index_select(0, al_t)
        scores = torch.nn.functional.linear(normed_row.unsqueeze(0).to(w_al.dtype), w_al).squeeze(0)
        best_i = int(scores.argmax().item())
        return int(allowed[best_i])

    def _sync_if_profiling() -> None:
        if record_events and is_cuda:
            torch.cuda.synchronize(device)

    try:
        # =====================================================================
        # SWEEP 0 (t = 0): Storage -> QCOL2 2-Layer Streaming + Query Suffix
        # =====================================================================
        t_s0_start = time.perf_counter()

        s0_ids_parts = [np.asarray(s, dtype=np.int64) for s in sub_suffixes]
        s0_pos_parts = [
            np.arange(p, p + sl, dtype=np.int64)
            for p, sl in zip(sub_doc_limits, sub_suffix_lens)
        ]
        s0_write_parts = [
            np.arange(
                target_locals[m] * tail_kv.stride_tokens,
                target_locals[m] * tail_kv.stride_tokens + sub_suffix_lens[m],
                dtype=np.int64,
            )
            for m in range(M)
        ]
        cu_q0 = [0]
        cu_k0 = [0]
        final_idx0 = []
        for m in range(M):
            sl = sub_suffix_lens[m]
            cu_q0.append(cu_q0[-1] + sl)
            cu_k0.append(cu_k0[-1] + sub_doc_limits[m])
            final_idx0.append(cu_q0[-1] - 1)

        s0_ids_np = np.concatenate(s0_ids_parts)
        s0_ids_t = torch.from_numpy(s0_ids_np).to(device=device, non_blocking=is_cuda)
        s0_pos_t = torch.from_numpy(np.concatenate(s0_pos_parts)).to(
            device=device, non_blocking=is_cuda
        )
        s0_write_t = torch.from_numpy(np.concatenate(s0_write_parts)).to(
            device=device, non_blocking=is_cuda
        )
        s0_final_t = torch.tensor(final_idx0, dtype=torch.int64, device=device)

        # Layer-0 exact template hoist check for Sweep 0
        s0_hoist_ids = None
        s0_hoist_r2b = None
        if columnar_hoist_l0() and M >= 2 and hasattr(pipeline, "before_attention_l0_hoisted"):
            first_s = s0_ids_parts[0]
            if all(len(x) == len(first_s) and np.array_equal(x, first_s) for x in s0_ids_parts[1:]):
                s0_hoist_ids = torch.from_numpy(first_s).to(device=device, non_blocking=is_cuda)
                stats.l0_hoisted_sweeps += 1

        s0_doc_ids_t = torch.tensor(target_locals, dtype=torch.int64, device=device)
        s0_meta = {
            "cu_q": torch.tensor(cu_q0, dtype=torch.int32, device=device),
            "max_q": max(sub_suffix_lens),
            "tail_block_table": tail_kv.all_block_tables.index_select(0, s0_doc_ids_t),
            "tail_seqused_k": torch.tensor(sub_suffix_lens, dtype=torch.int32, device=device),
            "max_tail_k": max(sub_suffix_lens),
            "cu_q_doc": torch.tensor(cu_q0, dtype=torch.int32, device=device),
            "cu_k_pre": torch.tensor(cu_k0, dtype=torch.int32, device=device),
            "max_q_doc": max(sub_suffix_lens),
            "max_k_pre": max(sub_doc_limits, default=0),
        }

        decoded0: dict[int, tuple[Any, Any]] = {}

        need_sweeps_gt_1 = max(sub_max_ans) > 1 and not (
            trie_stopper is not None and trie_stopper.guarantees_single_sweep()
        )

        def _start_s0_layer(l_idx: int) -> None:
            tw0 = time.perf_counter()
            host_slot, host_buf, plan, _ = prefetcher.take_layer_ex(l_idx)
            tw1 = time.perf_counter()
            # Launch H2D DMA + nvCOMP FIRST so GPU Copy Engine runs concurrently with
            # `store_from_sweep0` host DRAM compaction (both only READ `host_buf`!).
            k_view, v_view, h2d_ev = pool.decode_layer_into(
                host_buf, plan, index.codec_id, l_idx & 1, host_slot=host_slot
            )
            if l_idx >= l_pin and need_sweeps_gt_1:
                slab_cache.store_from_sweep0(l_idx, host_buf, plan)
            tw2 = time.perf_counter()
            prefetcher.release_layer(host_slot, h2d_ev)
            decoded0[l_idx] = (k_view, v_view)
            stats.wait_restore_s += tw1 - tw0
            stats.h2d_decode_s += tw2 - tw1

        _start_s0_layer(0)
        hidden = None if s0_hoist_ids is not None else pipeline.embed(s0_ids_t)
        residual = None
        s0_lens_sample_idx: Any | None = None
        s0_shallow_np: np.ndarray | None = None
        if eff_mode == "self_spec":
            total_s0_rows = int(s0_ids_t.shape[0])
            n_samp = min(total_s0_rows, 256)
            if n_samp >= 4:
                samp_np = np.linspace(0, total_s0_rows - 1, n_samp, dtype=np.int64)
                s0_lens_sample_idx = torch.from_numpy(samp_np).to(device=device)

        for layer_i in range(num_layers):
            slot = layer_i & 1
            pool.wait_restore(slot)
            k_pre, v_pre = decoded0.pop(layer_i)
            if layer_i < l_pin and need_sweeps_gt_1:
                slab_cache.pin_hbm_layer(layer_i, k_pre, v_pre)

            hidden, residual, _ = _run_layer_forward_decode(
                torch,
                pipeline,
                layer_i,
                hidden,
                residual,
                s0_pos_t,
                k_pre,
                v_pre,
                tail_kv,
                s0_write_t,
                s0_meta,
                hoist_ids=s0_hoist_ids if layer_i == 0 else None,
                hoist_row_to_base=s0_hoist_r2b if layer_i == 0 else None,
                num_docs=M,
                stats=stats,
                is_cuda=is_cuda,
                on_attn_done=(lambda s=slot: pool.mark_compute_done(s)),
            )
            if (
                eff_mode == "self_spec"
                and s0_lens_sample_idx is not None
                and layer_i == l_draft - 1
            ):
                sh_h = hidden.index_select(0, s0_lens_sample_idx)
                sh_r = residual.index_select(0, s0_lens_sample_idx)
                sh_norm, _ = engine.fused_add_rms_norm(sh_h, sh_r, pipeline.final_norm)
                s0_shallow_np = sh_norm.detach().float().cpu().numpy()

            prefetcher.poll_reap()
            if layer_i + 1 < num_layers:
                _start_s0_layer(layer_i + 1)

        if eff_mode == "self_spec" and s0_shallow_np is not None and s0_lens_sample_idx is not None:
            fn_h = hidden.index_select(0, s0_lens_sample_idx)
            fn_r = residual.index_select(0, s0_lens_sample_idx)
            fn_norm, _ = engine.fused_add_rms_norm(fn_h, fn_r, pipeline.final_norm)
            self_spec_lens.fit(s0_shallow_np, fn_norm.detach().float().cpu().numpy())

        t_lm0 = time.perf_counter()
        last_h = hidden.index_select(0, s0_final_t)
        last_r = residual.index_select(0, s0_final_t)
        normed, _ = engine.fused_add_rms_norm(last_h, last_r, pipeline.final_norm)
        if trie_stopper is not None:
            first_toks = [_constrained_argmax_row(normed[m], []) for m in range(M)]
        else:
            first_toks_d = project_argmax_chunked(
                torch, normed, head_weight, subvocab_ids=subvocab_ids, subvocab_weight=subvocab_w
            )
            first_toks = first_toks_d.cpu().tolist()
        _sync_if_profiling()
        t_lm1 = time.perf_counter()
        stats.lmhead_s += t_lm1 - t_lm0

        for m, tok in enumerate(first_toks):
            if tok in stop_ids:
                finished[m] = True
            else:
                answers_list[m].append(int(tok))
                stats.total_tokens_generated += 1
                if len(answers_list[m]) >= sub_max_ans[m]:
                    finished[m] = True
                else:
                    _apply_token_early_stoppers(m, normed[m])
        stats.total_tokens_evaluated += M
        stats.num_sweeps += 1
        stats.storage_read_bytes += prefetcher.read_bytes
        stats.dram_cache_bytes = slab_cache.total_cached_bytes
        stats.pinned_layers_hbm_bytes = slab_cache.hbm_pinned_bytes
        t_s0_end = time.perf_counter()
        stats.sweep0_storage_s += t_s0_end - t_s0_start
        stats.per_sweep.append({
            "sweep": 0,
            "kind": "storage_prefill_suffix",
            "active_docs": M,
            "window": 1,
            "tokens_evaluated": int(len(s0_ids_np)),
            "tokens_accepted": sum(1 for m in range(M) if len(answers_list[m]) > 0),
            "sweep_ms": round((t_s0_end - t_s0_start) * 1e3, 3),
        })
    finally:
        prefetcher.close()

    # =========================================================================
    # SWEEPS k >= 1: Host DRAM -> 2-Layer Ping-Pong Col-AR / Self-Spec Loop
    # =========================================================================
    promoted_hbm: dict[int, tuple[Any, Any]] | None = None
    promoted_doc_order: list[int] | None = None
    promoted_doc_limits: list[int] | None = None
    t_prev_sweep_end = time.perf_counter()
    sweep_idx = 0

    try:
        while True:
            active_ms = [m for m in range(M) if not finished[m]]
            if not active_ms:
                break
            sweep_idx += 1
            t_sw_start = time.perf_counter()
            stats.inter_sweep_gap_s += max(0.0, t_sw_start - t_prev_sweep_end)

            n_act = len(active_ms)
            rem_list = [sub_max_ans[m] - len(answers_list[m]) for m in active_ms]
            max_rem = max(rem_list)

            # Check Straggler HBM Promotion condition BEFORE streaming from DRAM!
            # When survivors drop below B and their full L-layer Doc KV fits in free HBM,
            # capture them into HBM during THIS sweep so all subsequent sweeps use 0 PCIe bytes!
            capture_promote_this_sweep = False
            if (
                promoted_hbm is None
                and straggler_promote
                and max_rem >= 2
                and l_pin < num_layers
                and n_act < M
            ):
                act_p_sum = sum(sub_doc_limits[m] for m in active_ms)
                need_promote_bytes = (
                    (num_layers - l_pin) * act_p_sum * 2 * KH * D
                    * (2 if dtype == torch.bfloat16 else 4)
                )
                cur_free = free_vram
                if is_cuda:
                    try:
                        cur_free, _ = torch.cuda.mem_get_info(device)
                    except Exception:
                        pass
                promo_budget = int(cur_free * 0.40) if is_cuda else (64 << 20)
                if arena_cap_bytes > 0:
                    used_kv = (
                        stats.pingpong_hbm_bytes
                        + stats.tail_kv_hbm_bytes
                        + stats.pinned_layers_hbm_bytes
                    )
                    promo_budget = min(promo_budget, max(0, int((arena_cap_bytes - used_kv) * 0.65)))
                if need_promote_bytes <= promo_budget and act_p_sum > 0:
                    capture_promote_this_sweep = True
                    promoted_hbm = {}
                    promoted_doc_order = list(active_ms)
                    promoted_doc_limits = [sub_doc_limits[m] for m in active_ms]
                    stats.straggler_promoted_docs = n_act
                    stats.straggler_promoted_sweep = sweep_idx

            act_doc_indices = [sub_doc_indices[m] for m in active_ms]
            act_doc_limits = [sub_doc_limits[m] for m in active_ms]
            is_hbm_only_sweep = (
                promoted_hbm is not None and not capture_promote_this_sweep
            )
            use_self_spec_this_sweep = (
                eff_mode == "self_spec"
                and max_rem >= 2
                and not (capture_promote_this_sweep and l_pin < l_draft)
            )

            if use_self_spec_this_sweep:
                gamma_req = (
                    req_w
                    if (req_w is not None and req_w >= 2)
                    else columnar_self_spec_gamma()
                )
                win_cap = min(max_rem, gamma_req)
            else:
                win_cap = 1

            sw_pcie_bytes = 0
            sw_act_toks = 0
            sw_rg_toks = 0
            sw_h2d_s = 0.0
            sw_comp_s = 0.0
            self_spec_saved_h: Any | None = None
            self_spec_saved_r: Any | None = None

            if use_self_spec_this_sweep:
                # =============================================================
                # PHASE A: Synchronized Shallow Early-Exit Draft (`0..l_draft-1`)
                # =============================================================
                doc_windows = [[answers_list[m][-1]] for m in active_ms]
                saved_h_per_doc: list[list[Any]] = [[] for _ in range(n_act)]
                saved_r_per_doc: list[list[Any]] = [[] for _ in range(n_act)]

                for d_step in range(win_cap):
                    part_ias = [ia for ia in range(n_act) if d_step < rem_list[ia]]
                    n_part = len(part_ias)
                    if n_part == 0:
                        break
                    step_ms = [active_ms[ia] for ia in part_ias]
                    step_toks = np.asarray(
                        [doc_windows[ia][d_step] for ia in part_ias], dtype=np.int64
                    )
                    step_pos = np.asarray(
                        [
                            sub_doc_limits[m] + sub_suffix_lens[m] + (len(answers_list[m]) - 1) + d_step
                            for m in step_ms
                        ],
                        dtype=np.int64,
                    )
                    step_tail_seq = [
                        sub_suffix_lens[m] + (len(answers_list[m]) - 1) + d_step + 1
                        for m in step_ms
                    ]
                    step_write = np.asarray(
                        [
                            target_locals[m] * tail_kv.stride_tokens + step_tail_seq[k] - 1
                            for k, m in enumerate(step_ms)
                        ],
                        dtype=np.int64,
                    )
                    step_ids_t = torch.from_numpy(step_toks).to(device=device, non_blocking=is_cuda)
                    step_pos_t = torch.from_numpy(step_pos).to(device=device, non_blocking=is_cuda)
                    step_write_t = torch.from_numpy(step_write).to(device=device, non_blocking=is_cuda)

                    cu_step_t = torch.arange(0, n_part + 1, dtype=torch.int32, device=device)
                    step_g_slots = torch.tensor(
                        [target_locals[m] for m in step_ms], dtype=torch.int64, device=device
                    )
                    step_bt = tail_kv.all_block_tables.index_select(0, step_g_slots)
                    step_tseq_t = torch.tensor(step_tail_seq, dtype=torch.int32, device=device)

                    step_d_indices = [sub_doc_indices[m] for m in step_ms]
                    step_d_limits = [sub_doc_limits[m] for m in step_ms]
                    cu_k_step = [0]
                    for pl in step_d_limits:
                        cu_k_step.append(cu_k_step[-1] + pl)
                    cu_k_step_t = torch.tensor(cu_k_step, dtype=torch.int32, device=device)
                    max_k_step = max(step_d_limits, default=0)

                    step_map = {m: 1 for m in step_ms}
                    cu_qp_step = [0]
                    cu_kp_step = [0]
                    for m_all in range(M):
                        cu_qp_step.append(cu_qp_step[-1] + step_map.get(m_all, 0))
                        cu_kp_step.append(cu_kp_step[-1] + sub_doc_limits[m_all])
                    cu_qp_step_t = torch.tensor(cu_qp_step, dtype=torch.int32, device=device)
                    cu_kp_step_t = torch.tensor(cu_kp_step, dtype=torch.int32, device=device)
                    max_kp_step = max(sub_doc_limits, default=0)

                    cu_qpr_step_t = cu_kpr_step_t = None
                    max_kpr_step = 0
                    if is_hbm_only_sweep and promoted_doc_order is not None:
                        c_qp = [0]
                        c_kp = [0]
                        for pm, plim in zip(promoted_doc_order, promoted_doc_limits or []):
                            c_qp.append(c_qp[-1] + step_map.get(pm, 0))
                            c_kp.append(c_kp[-1] + plim)
                        cu_qpr_step_t = torch.tensor(c_qp, dtype=torch.int32, device=device)
                        cu_kpr_step_t = torch.tensor(c_kp, dtype=torch.int32, device=device)
                        max_kpr_step = max(promoted_doc_limits or [0])

                    h_step = pipeline.embed(step_ids_t)
                    r_step = None

                    for l_sh in range(l_draft):
                        if slab_cache.has_hbm_layer(l_sh):
                            k_p, v_p = slab_cache.get_hbm_layer(l_sh)
                            sh_meta = {
                                "cu_q": cu_step_t,
                                "max_q": 1,
                                "tail_block_table": step_bt,
                                "tail_seqused_k": step_tseq_t,
                                "max_tail_k": max(step_tail_seq),
                                "cu_q_doc": cu_qp_step_t,
                                "cu_k_pre": cu_kp_step_t,
                                "max_q_doc": 1,
                                "max_k_pre": max_kp_step,
                            }
                            sh_slot = -1
                        elif is_hbm_only_sweep and promoted_hbm is not None and l_sh in promoted_hbm:
                            k_p, v_p = promoted_hbm[l_sh]
                            sh_meta = {
                                "cu_q": cu_step_t,
                                "max_q": 1,
                                "tail_block_table": step_bt,
                                "tail_seqused_k": step_tseq_t,
                                "max_tail_k": max(step_tail_seq),
                                "cu_q_doc": cu_qpr_step_t,
                                "cu_k_pre": cu_kpr_step_t,
                                "max_q_doc": 1,
                                "max_k_pre": max_kpr_step,
                            }
                            sh_slot = -1
                        else:
                            sh_slot = l_sh & 1
                            td0 = time.perf_counter()
                            dma_b, pln, a_tk, r_tk, st_s = slab_cache.build_active_plan(
                                l_sh, step_d_indices, step_d_limits, active_rg_filter=active_rg_filter
                            )
                            k_p, v_p, h_ev = pool.decode_layer_into(
                                dma_b, pln, index.codec_id, sh_slot,
                                host_slot=(st_s if st_s >= 0 else None),
                            )
                            slab_cache.record_stage_event(st_s, h_ev)
                            pool.wait_restore(sh_slot)
                            td1 = time.perf_counter()
                            sw_pcie_bytes += pln.total_payload_bytes
                            sw_act_toks += a_tk
                            sw_rg_toks += r_tk
                            sw_h2d_s += td1 - td0
                            stats.h2d_decode_s += td1 - td0
                            sh_meta = {
                                "cu_q": cu_step_t,
                                "max_q": 1,
                                "tail_block_table": step_bt,
                                "tail_seqused_k": step_tseq_t,
                                "max_tail_k": max(step_tail_seq),
                                "cu_q_doc": cu_step_t,
                                "cu_k_pre": cu_k_step_t,
                                "max_q_doc": 1,
                                "max_k_pre": max_k_step,
                            }

                        tc0 = time.perf_counter()
                        h_step, r_step, _ = _run_layer_forward_decode(
                            torch,
                            pipeline,
                            l_sh,
                            h_step,
                            r_step,
                            step_pos_t,
                            k_p,
                            v_p,
                            tail_kv,
                            step_write_t,
                            sh_meta,
                            num_docs=n_part,
                            stats=stats,
                            is_cuda=is_cuda,
                            on_attn_done=(
                                (lambda s=sh_slot: pool.mark_compute_done(s))
                                if sh_slot >= 0 else None
                            ),
                        )
                        sw_comp_s += time.perf_counter() - tc0

                    for k_row, ia in enumerate(part_ias):
                        saved_h_per_doc[ia].append(h_step[k_row : k_row + 1].clone())
                        saved_r_per_doc[ia].append(r_step[k_row : k_row + 1].clone())

                    if d_step + 1 < win_cap:
                        t_dlm0 = time.perf_counter()
                        # Pass clones because vLLM's CUDA `fused_add_rms_norm` mutates
                        # `residual` (and `hidden`) in-place!
                        normed_sh, _ = engine.fused_add_rms_norm(
                            h_step.clone(), r_step.clone(), pipeline.final_norm
                        )
                        trans_sh = self_spec_lens.translate(torch, normed_sh)
                        w_proj = subvocab_w if subvocab_w is not None else head_weight
                        logits_sh = torch.nn.functional.linear(trans_sh.to(w_proj.dtype), w_proj)
                        probs_sh = torch.softmax(logits_sh.float(), dim=-1)
                        top1_p, local_argmax = probs_sh.max(dim=-1)
                        if subvocab_ids is not None:
                            draft_toks_d = subvocab_ids.index_select(0, local_argmax)
                        else:
                            draft_toks_d = local_argmax
                        draft_toks_list = draft_toks_d.cpu().tolist()
                        mean_conf = float(top1_p.mean().item())
                        stats.lmhead_s += time.perf_counter() - t_dlm0
                        stats.self_spec_draft_steps += 1

                        # Kangaroo Second Early-Exit: halt shallow drafting BEFORE appending
                        # `d_step + 1` when shallow confidence drops below threshold!
                        if ss_conf > 0.0 and d_step >= 1 and mean_conf < ss_conf:
                            break

                        for k_row, ia in enumerate(part_ias):
                            if d_step + 1 < rem_list[ia]:
                                m_doc = active_ms[ia]
                                if trie_stopper is not None:
                                    pref_so_far = answers_list[m_doc] + doc_windows[ia][1:]
                                    dtok = _constrained_argmax_row(trans_sh[k_row], pref_so_far)
                                else:
                                    dtok = int(draft_toks_list[k_row])
                                doc_windows[ia].append(dtok)

                w_lens = [len(w) for w in doc_windows]
                pos_parts = []
                write_parts = []
                tail_seqused = []
                for m, wm in zip(active_ms, w_lens):
                    ans_prev_idx = len(answers_list[m]) - 1
                    base_pos = sub_doc_limits[m] + sub_suffix_lens[m] + ans_prev_idx
                    pos_parts.append(np.arange(base_pos, base_pos + wm, dtype=np.int64))
                    tail_off = sub_suffix_lens[m] + ans_prev_idx
                    slot_base = target_locals[m] * tail_kv.stride_tokens + tail_off
                    write_parts.append(np.arange(slot_base, slot_base + wm, dtype=np.int64))
                    tail_seqused.append(tail_off + wm)

                self_spec_saved_h = torch.cat(
                    [t for lst in saved_h_per_doc for t in lst], dim=0
                )
                self_spec_saved_r = torch.cat(
                    [t for lst in saved_r_per_doc for t in lst], dim=0
                )
            else:
                # Exact 1-token lockstep Col-AR (plus deterministic Trie forced-chain steps)
                doc_windows = []
                w_lens = []
                pos_parts = []
                write_parts = []
                tail_seqused = []

                for m, rem_m in zip(active_ms, rem_list):
                    if trie_stopper is not None:
                        forced = trie_stopper.forced_chain(answers_list[m])
                        if forced:
                            win_toks = [answers_list[m][-1], *forced[: max(0, rem_m - 1)]]
                        else:
                            win_toks = [answers_list[m][-1]]
                        wm = len(win_toks)
                    else:
                        win_toks = [int(answers_list[m][-1])]
                        wm = 1
                    doc_windows.append(win_toks)
                    w_lens.append(wm)
                    ans_prev_idx = len(answers_list[m]) - 1
                    base_pos = sub_doc_limits[m] + sub_suffix_lens[m] + ans_prev_idx
                    pos_parts.append(np.arange(base_pos, base_pos + wm, dtype=np.int64))
                    tail_off = sub_suffix_lens[m] + ans_prev_idx
                    slot_base = target_locals[m] * tail_kv.stride_tokens + tail_off
                    write_parts.append(np.arange(slot_base, slot_base + wm, dtype=np.int64))
                    tail_seqused.append(tail_off + wm)

            flat_ids_np = np.asarray(
                [tok for w in doc_windows for tok in w], dtype=np.int64
            )
            flat_pos_np = np.concatenate(pos_parts)
            flat_write_np = np.concatenate(write_parts)

            ids_t = torch.from_numpy(flat_ids_np).to(device=device, non_blocking=is_cuda)
            pos_t = torch.from_numpy(flat_pos_np).to(device=device, non_blocking=is_cuda)
            write_t = torch.from_numpy(flat_write_np).to(device=device, non_blocking=is_cuda)

            cu_w = [0]
            for wm in w_lens:
                cu_w.append(cu_w[-1] + wm)
            cu_w_t = torch.tensor(cu_w, dtype=torch.int32, device=device)

            act_global_slots = torch.tensor(
                [target_locals[m] for m in active_ms], dtype=torch.int64, device=device
            )
            tail_bt = tail_kv.all_block_tables.index_select(0, act_global_slots)
            tail_seq_t = torch.tensor(tail_seqused, dtype=torch.int32, device=device)

            # Build Call B metadata for BOTH streamed (`active_ms` densely packed)
            # AND HBM-pinned layers (which hold all `M` docs or `promoted_doc_order`!)
            cu_k_act = [0]
            for p_lim in act_doc_limits:
                cu_k_act.append(cu_k_act[-1] + p_lim)
            cu_k_act_t = torch.tensor(cu_k_act, dtype=torch.int32, device=device)
            max_k_act = max(act_doc_limits, default=0)

            # Metadata for HBM-pinned full-group layers (`l < l_pin`): 0-query entries for finished docs
            act_map_w = {m: wm for m, wm in zip(active_ms, w_lens)}
            cu_q_pinned = [0]
            cu_k_pinned = [0]
            for m in range(M):
                cu_q_pinned.append(cu_q_pinned[-1] + act_map_w.get(m, 0))
                cu_k_pinned.append(cu_k_pinned[-1] + sub_doc_limits[m])
            cu_q_pinned_t = torch.tensor(cu_q_pinned, dtype=torch.int32, device=device)
            cu_k_pinned_t = torch.tensor(cu_k_pinned, dtype=torch.int32, device=device)
            max_k_pinned = max(sub_doc_limits, default=0)

            # Metadata for promoted HBM straggler layers (if already promoted in an earlier sweep)
            cu_q_promo_t = cu_k_promo_t = None
            max_k_promo = 0
            if promoted_hbm is not None and not capture_promote_this_sweep and promoted_doc_order is not None:
                cu_qp = [0]
                cu_kp = [0]
                for pm, plim in zip(promoted_doc_order, promoted_doc_limits or []):
                    cu_qp.append(cu_qp[-1] + act_map_w.get(pm, 0))
                    cu_kp.append(cu_kp[-1] + plim)
                cu_q_promo_t = torch.tensor(cu_qp, dtype=torch.int32, device=device)
                cu_k_promo_t = torch.tensor(cu_kp, dtype=torch.int32, device=device)
                max_k_promo = max(promoted_doc_limits or [0])

            verify_start_layer = l_draft if use_self_spec_this_sweep else 0

            # Layer-0 vocabulary deduplication hoisting (when starting from Layer 0)
            sw_hoist_ids = None
            sw_hoist_r2b = None
            if (
                verify_start_layer == 0
                and columnar_hoist_l0()
                and len(flat_ids_np) >= 64
                and kv_columnar._supports_indexed_l0_hoist(pipeline)
            ):
                uniq_ids, inv_idx = np.unique(flat_ids_np, return_inverse=True)
                if 0 < len(uniq_ids) <= (len(flat_ids_np) // 2):
                    sw_hoist_ids = torch.from_numpy(uniq_ids.astype(np.int64)).to(
                        device=device, non_blocking=is_cuda
                    )
                    sw_hoist_r2b = torch.from_numpy(inv_idx.astype(np.int32)).to(
                        device=device, non_blocking=is_cuda
                    )
                    stats.l0_hoisted_sweeps += 1

            decoded_sw: dict[int, tuple[Any, Any]] = {}

            def _enqueue_dram_layer(l_idx: int) -> None:
                nonlocal sw_pcie_bytes, sw_act_toks, sw_rg_toks, sw_h2d_s
                if slab_cache.has_hbm_layer(l_idx):
                    return
                if is_hbm_only_sweep and promoted_hbm is not None and l_idx in promoted_hbm:
                    return
                td0 = time.perf_counter()
                dma_buf, plan, act_toks, rg_toks, st_slot = slab_cache.build_active_plan(
                    l_idx,
                    act_doc_indices,
                    act_doc_limits,
                    active_rg_filter=active_rg_filter,
                )
                k_view, v_view, h2d_ev = pool.decode_layer_into(
                    dma_buf, plan, index.codec_id, l_idx & 1,
                    host_slot=(st_slot if st_slot >= 0 else None),
                )
                slab_cache.record_stage_event(st_slot, h2d_ev)
                td1 = time.perf_counter()
                decoded_sw[l_idx] = (k_view, v_view)
                sw_pcie_bytes += plan.total_payload_bytes
                sw_act_toks += act_toks
                sw_rg_toks += rg_toks
                sw_h2d_s += td1 - td0
                stats.h2d_decode_s += td1 - td0

            # Pre-enqueue first DRAM-streamed layer >= `verify_start_layer`
            first_dram_l = (
                max(l_pin, verify_start_layer)
                if (not is_hbm_only_sweep and max(l_pin, verify_start_layer) < num_layers)
                else -1
            )
            if first_dram_l >= 0:
                _enqueue_dram_layer(first_dram_l)

            if use_self_spec_this_sweep:
                hidden = self_spec_saved_h
                residual = self_spec_saved_r
                stats.self_spec_verify_passes += 1
            else:
                hidden = None if sw_hoist_ids is not None else pipeline.embed(ids_t)
                residual = None

            for layer_i in range(verify_start_layer, num_layers):
                if slab_cache.has_hbm_layer(layer_i):
                    k_pre, v_pre = slab_cache.get_hbm_layer(layer_i)
                    l_meta = {
                        "cu_q": cu_w_t,
                        "max_q": max(w_lens),
                        "tail_block_table": tail_bt,
                        "tail_seqused_k": tail_seq_t,
                        "max_tail_k": max(tail_seqused),
                        "cu_q_doc": cu_q_pinned_t,
                        "cu_k_pre": cu_k_pinned_t,
                        "max_q_doc": max(w_lens),
                        "max_k_pre": max_k_pinned,
                    }
                    used_slot = -1
                elif is_hbm_only_sweep and promoted_hbm is not None and layer_i in promoted_hbm:
                    k_pre, v_pre = promoted_hbm[layer_i]
                    l_meta = {
                        "cu_q": cu_w_t,
                        "max_q": max(w_lens),
                        "tail_block_table": tail_bt,
                        "tail_seqused_k": tail_seq_t,
                        "max_tail_k": max(tail_seqused),
                        "cu_q_doc": cu_q_promo_t,
                        "cu_k_pre": cu_k_promo_t,
                        "max_q_doc": max(w_lens),
                        "max_k_pre": max_k_promo,
                    }
                    used_slot = -1
                else:
                    slot = layer_i & 1
                    tw0 = time.perf_counter()
                    pool.wait_restore(slot)
                    if record_events and is_cuda:
                        torch.cuda.current_stream(device).synchronize()
                    tw1 = time.perf_counter()
                    stats.wait_restore_s += tw1 - tw0
                    k_pre, v_pre = decoded_sw.pop(layer_i)
                    if capture_promote_this_sweep and promoted_hbm is not None:
                        kp_c = k_pre.clone()
                        vp_c = v_pre.clone()
                        promoted_hbm[layer_i] = (kp_c, vp_c)
                        stats.promoted_hbm_bytes += (
                            kp_c.numel() * kp_c.element_size()
                            + vp_c.numel() * vp_c.element_size()
                        )
                    l_meta = {
                        "cu_q": cu_w_t,
                        "max_q": max(w_lens),
                        "tail_block_table": tail_bt,
                        "tail_seqused_k": tail_seq_t,
                        "max_tail_k": max(tail_seqused),
                        "cu_q_doc": cu_w_t,
                        "cu_k_pre": cu_k_act_t,
                        "max_q_doc": max(w_lens),
                        "max_k_pre": max_k_act,
                    }
                    used_slot = slot

                t_c0 = time.perf_counter()
                hidden, residual, _ = _run_layer_forward_decode(
                    torch,
                    pipeline,
                    layer_i,
                    hidden,
                    residual,
                    pos_t,
                    k_pre,
                    v_pre,
                    tail_kv,
                    write_t,
                    l_meta,
                    hoist_ids=sw_hoist_ids if layer_i == 0 else None,
                    hoist_row_to_base=sw_hoist_r2b if layer_i == 0 else None,
                    num_docs=n_act,
                    stats=stats,
                    is_cuda=is_cuda,
                    on_attn_done=(
                        (lambda s=used_slot: pool.mark_compute_done(s))
                        if used_slot >= 0 else None
                    ),
                )
                sw_comp_s += time.perf_counter() - t_c0

                # Launch next DRAM layer H2D+nvCOMP AFTER current layer's GPU compute is queued!
                if (
                    not is_hbm_only_sweep
                    and layer_i + 1 < num_layers
                    and not slab_cache.has_hbm_layer(layer_i + 1)
                ):
                    if layer_i + 1 != first_dram_l:
                        _enqueue_dram_layer(layer_i + 1)

            # FinalNorm + Chunked/Sub-vocab LMHead + Argmax across all `[sum(w_lens)]` rows
            t_lm0 = time.perf_counter()
            ev_lm0 = torch.cuda.Event(enable_timing=True) if is_cuda else None
            ev_lm1 = torch.cuda.Event(enable_timing=True) if is_cuda else None
            if ev_lm0 is not None:
                ev_lm0.record()
            normed, _ = engine.fused_add_rms_norm(hidden, residual, pipeline.final_norm)
            preds_d = project_argmax_chunked(
                torch, normed, head_weight, subvocab_ids=subvocab_ids, subvocab_weight=subvocab_w
            )
            if ev_lm1 is not None:
                ev_lm1.record()
            preds_host = preds_d.cpu().tolist()
            t_lm1 = time.perf_counter()
            stats.lmhead_s += t_lm1 - t_lm0
            if ev_lm0 is not None and ev_lm1 is not None:
                stats.lmhead_gpu_s += ev_lm0.elapsed_time(ev_lm1) * 1e-3

            # Exact Greedy Causal / Self-Speculative Verification & Early-Stopper Updates
            t_v0 = time.perf_counter()
            sw_accepted_total = 0
            cursor = 0
            for m, wm, win_in in zip(active_ms, w_lens, doc_windows):
                doc_start_row = cursor
                doc_preds = preds_host[cursor : cursor + wm]
                cursor += wm

                # Slot 0 (`win_in[0]`) is guaranteed exact -> `doc_preds[0]` is ALWAYS exact!
                # Check contiguous matches `win_in[j] == doc_preds[j - 1]` for `j = 1..wm-1`.
                accepted = 0
                for j in range(wm):
                    if trie_stopper is not None:
                        tok_j = _constrained_argmax_row(normed[doc_start_row + j], answers_list[m])
                    else:
                        tok_j = int(doc_preds[j])
                    accepted += 1
                    if tok_j in stop_ids:
                        finished[m] = True
                        break
                    answers_list[m].append(tok_j)
                    stats.total_tokens_generated += 1
                    if len(answers_list[m]) >= sub_max_ans[m]:
                        finished[m] = True
                        break
                    _apply_token_early_stoppers(m, normed[doc_start_row + j])
                    if finished[m]:
                        break
                    # Can we also accept `doc_preds[j + 1]`? Only if `win_in[j + 1] == tok_j`!
                    if j + 1 < wm and win_in[j + 1] != tok_j:
                        break

                sw_accepted_total += accepted
                stats.accept_len_hist[accepted] = stats.accept_len_hist.get(accepted, 0) + 1

            if use_self_spec_this_sweep and sw_accepted_total > n_act:
                stats.self_spec_upper_layer_sweeps_saved += (sw_accepted_total - n_act)

            t_v1 = time.perf_counter()
            stats.verify_s += t_v1 - t_v0
            stats.total_tokens_evaluated += int(len(flat_ids_np))
            stats.num_sweeps += 1
            stats.total_pcie_bytes += sw_pcie_bytes
            stats.active_prefix_tokens_swept += sw_act_toks
            stats.read_rg_tokens_swept += sw_rg_toks
            if sw_comp_s > sw_h2d_s and not is_hbm_only_sweep:
                stats.compute_overrun_s += sw_comp_s - sw_h2d_s

            t_sw_end = time.perf_counter()
            sw_dt = t_sw_end - t_sw_start
            if is_hbm_only_sweep:
                stats.promote_tail_s += sw_dt
            else:
                stats.decode_sweeps_s += sw_dt
            t_prev_sweep_end = t_sw_end

            stats.per_sweep.append({
                "sweep": sweep_idx,
                "kind": "hbm_promoted" if is_hbm_only_sweep else (
                    "dram_capture_promote" if capture_promote_this_sweep else "dram_stream"
                ),
                "active_docs": n_act,
                "window": max(w_lens, default=1),
                "tokens_evaluated": int(len(flat_ids_np)),
                "tokens_accepted": sw_accepted_total,
                "mean_accept": round(sw_accepted_total / max(1, n_act), 3),
                "pcie_MB": round(sw_pcie_bytes / (1 << 20), 2),
                "sweep_ms": round(sw_dt * 1e3, 3),
            })
    finally:
        slab_cache.close()
        if promoted_hbm is not None:
            promoted_hbm.clear()

    return [np.asarray(answers_list[m], dtype=np.int32) for m in range(B)], stats


# ---------------------------------------------------------------- StageExecutor & SQL Planner Auto-Wiring
def allow_columnar_copy_extract(decoder: Any) -> bool:
    """Whether `ExtractOperator` (`decoder.constrained`) may route through Columnar Decode.

    `QUAIL_KV_COL_DECODE_ALLOW_COPY`:
      - '1' / 'on': always allow
      - '0' / 'off': never allow
      - 'auto' (default): automatically allow when SQL `WHERE` / `JOIN` pushdown
        (`decoder.answer_stops`) is active so `WHERE AI_EXTRACT(...) = 'val'`
        short-circuits on `QCOL2` without manual flags.
    """
    raw = (_env("QUAIL_KV_COL_DECODE_ALLOW_COPY") or "auto").strip().lower()
    if raw in ("1", "true", "on", "all"):
        return True
    if raw in ("0", "false", "off"):
        return False
    return bool(getattr(decoder, "answer_stops", None))


def has_columnar_trie_classify(stages: Any) -> Any | None:
    """Return `ClassifyStages` (`trie_decode`) metadata when `stages` is a multi-token classify group."""
    if not stages:
        return None
    meta = getattr(stages[0], "columnar_trie_classify", None)
    if meta is None or getattr(meta, "head_weight", None) is None:
        return None
    if len(stages) != int(getattr(meta, "num_stages", 0)):
        return None
    if not all(getattr(st, "_trie_classify_member", None) is meta for st in stages):
        return None
    return meta


def _decode_tokens_incremental(tokenizer: Any, tokens: list[int], state: tuple[str, int, int]) -> tuple[str, tuple[str, int, int]]:
    """UTF-8-safe incremental detokenizer matching `MapDecoder._partial_texts`."""
    text, start, held = state
    cur_len = len(tokens)
    if cur_len <= held:
        return text, state
    if hasattr(tokenizer, "decode_batch"):
        before, now = tokenizer.decode_batch([tokens[start:held], tokens[start:cur_len]])
    else:
        before = tokenizer.decode(tokens[start:held]) if held > start else ""
        now = tokenizer.decode(tokens[start:cur_len])
    if isinstance(before, bytes):
        before = before.decode("utf-8", errors="replace")
    if isinstance(now, bytes):
        now = now.decode("utf-8", errors="replace")
    if not str(now).endswith("\ufffd"):
        text = text + str(now)[len(str(before)):]
        return text, (text, held, cur_len)
    return text, state


def _build_auto_answer_stop_predicate(
    decoder: Any,
    active_anchors: list[int],
    anchor_map_indices: list[int],
) -> tuple[PredicateShortCircuitStopper | None, Callable[[list[int]], None] | None]:
    """Auto-wire `decoder.answer_stops` (SQL `WHERE` / `JOIN` pushdown) to `PredicateShortCircuitStopper`."""
    if decoder is None or not getattr(decoder, "answer_stops", None):
        return None, None
    tokenizer = getattr(decoder, "tokenizer", None)
    if tokenizer is None:
        return None, None
    if not any(m_i in decoder.answer_stops for m_i in anchor_map_indices):
        return None, None

    from lore.core.early_exit import PredicateShortCircuitStopper
    from lore.core.types import get_stop_enum
    Stop = get_stop_enum()

    # Optional extraction document texts per `(map_idx, slot)` for span-continuation pruning
    extract_doc_texts: dict[tuple[int, int], str] = {}
    for first, cfg_slots, documents, specs in getattr(decoder, "copy_inputs", ()):
        for q_off in range(len(specs)):
            m_idx = first + q_off
            for d_i, s in enumerate(np.asarray(cfg_slots[q_off]).tolist()):
                if 0 <= d_i < len(documents.documents):
                    extract_doc_texts[(m_idx, int(s))] = documents.documents[d_i].text
    for m_idx, st in getattr(decoder, "copy_constraints", {}).items():
        docs_list = st.constraint.documents.documents
        for slot_i, d_i in enumerate(np.asarray(decoder.copy_document).tolist()):
            if 0 <= int(d_i) < len(docs_list):
                extract_doc_texts[(int(m_idx), int(slot_i))] = docs_list[int(d_i)].text

    batch_ref: dict[str, Any] = {"b_indices": [], "partial": {}, "counted": set()}

    def _keep_row(local_doc_id: int, ans_tokens: list[int]) -> bool:
        b_indices: list[int] = batch_ref["b_indices"]
        if local_doc_id < 0 or local_doc_id >= len(b_indices):
            return True
        idx_i = b_indices[local_doc_id]
        anchor = active_anchors[idx_i]
        m_i = anchor_map_indices[idx_i]
        stop = decoder.answer_stops.get(m_i)
        if stop is None:
            return True
        prev_state = batch_ref["partial"].get(local_doc_id, ("", 0, 0))
        text, next_state = _decode_tokens_incremental(tokenizer, ans_tokens, prev_state)
        batch_ref["partial"][local_doc_id] = next_state
        stripped = text.strip()
        if not stripped:
            return True

        doc_text = extract_doc_texts.get((m_i, anchor))
        completions: list[dict[str, Any]] | None = None
        if doc_text:
            starts: list[int] = []
            pos = doc_text.find(stripped)
            while pos >= 0 and len(starts) < 32:
                starts.append(pos)
                pos = doc_text.find(stripped, pos + 1)
            if starts:
                completions = [
                    {"prefix": stripped, "tails": [doc_text[p + len(stripped):]]}
                    for p in starts
                ]
        if completions is None:
            completions = [{"prefix": stripped}]

        decision = stop.decide_any(completions)
        if decision is Stop.CONTINUE:
            return True
        if (m_i, anchor) not in batch_ref["counted"]:
            batch_ref["counted"].add((m_i, anchor))
            if hasattr(decoder, "stopped_early") and m_i < len(decoder.stopped_early):
                decoder.stopped_early[m_i] += 1
        return False

    stopper = PredicateShortCircuitStopper(
        keep_predicate=_keep_row,
        check_at_len=1,
        check_every_step=True,
    )

    def _bind_batch(b_indices: list[int]) -> None:
        batch_ref["b_indices"] = b_indices
        batch_ref["partial"] = {}
        stopper._checked.clear()

    return stopper, _bind_batch


def _tokenize_plain(tokenizer: Any, text: str) -> list[int]:
    """Tokenize `text` without special BOS/EOS wrappers across Quail & HF tokenizers."""
    if callable(tokenizer):
        try:
            return [int(x) for x in tokenizer(text)]
        except Exception:
            pass
    if hasattr(tokenizer, "encode"):
        try:
            return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        except TypeError:
            return [int(x) for x in tokenizer.encode(text)]
    return []


def _build_auto_reasoning_stopper(
    decoder: Any,
    suffix_ids_list: list[np.ndarray],
    trie_stopper: TrieUniqueBranchStopper | None,
    pipeline: Any,
) -> ReasoningEarlyStopper | None:
    """Auto-wire `ReasoningEarlyStopper` when prompt suffix leaves an unclosed `<think>` tag."""
    mode_raw = (_env("QUAIL_KV_COL_REASONING_EXIT") or "auto").strip().lower()
    if mode_raw in ("0", "off", "false"):
        return None
    tokenizer = getattr(decoder, "tokenizer", None) if decoder is not None else None
    if tokenizer is None or not suffix_ids_list:
        return None

    force_on = mode_raw in ("1", "on", "true")
    tail_sample = suffix_ids_list[0][-min(len(suffix_ids_list[0]), 24):].tolist()
    try:
        tail_txt = (
            tokenizer.decode_batch([tail_sample])[0]
            if hasattr(tokenizer, "decode_batch")
            else tokenizer.decode(tail_sample)
        )
        if isinstance(tail_txt, bytes):
            tail_txt = tail_txt.decode("utf-8", errors="replace")
        tail_txt = str(tail_txt)
    except Exception:
        if not force_on:
            return None
        tail_txt = ""

    has_open_think = tail_txt.rfind("<think>") > tail_txt.rfind("</think>")
    if not has_open_think and not force_on:
        return None

    close_ids = _tokenize_plain(tokenizer, "</think>\n\n")
    if not close_ids:
        return None

    decision_ids: list[int] = []
    targets_env = _env("QUAIL_KV_COL_REASONING_TARGETS")
    if targets_env:
        for part in targets_env.split(","):
            s = part.strip()
            if not s:
                continue
            if s.isdigit():
                decision_ids.append(int(s))
            else:
                toks = _tokenize_plain(tokenizer, s)
                if toks:
                    decision_ids.append(toks[0])
    elif trie_stopper is not None:
        decision_ids = sorted({int(seq[0]) for seq in trie_stopper.labels if seq})
    else:
        mspec = getattr(pipeline, "model_spec", None)
        spellings = getattr(mspec, "answer_spellings", None) or (("true", "yes"), ("false", "no"))
        seen: set[int] = set()
        for grp in spellings:
            for word in grp:
                for cand in (word, f" {word}", word.capitalize(), f" {word.capitalize()}"):
                    toks = _tokenize_plain(tokenizer, cand)
                    if len(toks) == 1 and toks[0] not in seen:
                        seen.add(toks[0])
                        decision_ids.append(toks[0])

    if len(decision_ids) < 2:
        return None

    from lore.core.early_exit import ReasoningEarlyStopper

    return ReasoningEarlyStopper(
        decision_token_ids=decision_ids,
        close_think_ids=close_ids,
    )


def has_auto_decode_short_circuit(stages: Any, decoder: Any = None, pipeline: Any = None) -> bool:
    """Return True when an upper SQL operator or prompt enables a `T > 1` short-circuiter."""
    if has_columnar_trie_classify(stages) is not None:
        return True
    if decoder is not None:
        if getattr(decoder, "answer_stops", None):
            return True
        if any(
            getattr(decoder, attr, None) is not None
            for attr in ("trie_stopper", "predicate_stopper", "reasoning_stopper")
        ):
            return True
        tokenizer = getattr(decoder, "tokenizer", None)
        if tokenizer is not None and stages and len(stages) == 1:
            st0 = stages[0]
            for attr in ("trie_stopper", "predicate_stopper", "reasoning_stopper"):
                if getattr(st0, attr, None) is not None:
                    return True
            raw_sufs = getattr(st0, "suffixes", None)
            sample_ids = None
            if isinstance(raw_sufs, (list, tuple)) and raw_sufs:
                sample_ids = list(raw_sufs[0])
            elif callable(raw_sufs):
                for probe_key in (("c", 0), 0):
                    try:
                        req = raw_sufs(probe_key)
                        seqs = getattr(req, "suffixes", getattr(req, "requests", req))
                        ids_arr = getattr(seqs, "ids", None)
                        if ids_arr is not None and len(ids_arr) > 0:
                            sample_ids = [int(x) for x in ids_arr.tolist()]
                            break
                        if seqs:
                            sample_ids = list(seqs[0])
                            break
                    except Exception:
                        sample_ids = None
            if sample_ids:
                tail_s = sample_ids[-min(len(sample_ids), 24):]
                try:
                    txt = (
                        tokenizer.decode_batch([tail_s])[0]
                        if hasattr(tokenizer, "decode_batch")
                        else tokenizer.decode(tail_s)
                    )
                    s_txt = txt.decode("utf-8", errors="replace") if isinstance(txt, bytes) else str(txt)
                    if s_txt.rfind("<think>") > s_txt.rfind("</think>"):
                        return True
                except Exception:
                    pass
    return False


def effective_columnar_decode_mode(stages: Any, decoder: Any = None, pipeline: Any = None) -> str:
    """Resolve decode mode, auto-activating `'auto'` on SQL short-circuit queries when env is unset."""
    raw = _env("QUAIL_KV_COL_DECODE")
    if raw is not None:
        return columnar_decode_mode()
    if has_auto_decode_short_circuit(stages, decoder, pipeline):
        return "auto"
    return "off"


def eligible_for_columnar_decode(executor: Any) -> bool:
    """Whether `executor` can run its `AI.MAP`/`AI.EXTRACT` or multi-token `AI.CLASSIFY` via Columnar Decode."""
    mode = effective_columnar_decode_mode(executor.stages, executor.decoder, executor.pipeline)
    if mode == "off":
        return False
    if not getattr(executor.pipeline, "supports_columnar", False):
        return False
    if executor.whole_sequences or executor.canvas:
        return False
    if getattr(executor.arena, "num_state_slots", 0):
        return False
    if getattr(executor.arena, "sliding_layers", ()):
        return False
    if getattr(executor.sched, "limit", None) is not None:
        return False
    if getattr(executor.sched, "stop_groups", None) is not None:
        return False

    trie_meta = has_columnar_trie_classify(executor.stages)
    if executor.decoder is None and not executor.answer_maps and trie_meta is not None:
        return True

    if executor.decoder is None or not executor.answer_maps:
        return False
    if len(executor.stages) != 1 or len(executor.answer_maps) != 1:
        return False
    # Copy-constrained extract uses specialized FSM unless SQL WHERE AnswerStop is active or opted-in
    if executor.decoder.constrained.any() and not allow_columnar_copy_extract(executor.decoder):
        return False
    return True


def run_columnar_decode_stage(
    executor: Any,
    index: ColumnarIndex,
    loaded_anchors: list[int],
) -> ColumnarDecodeStats:
    """Execute loaded `AI.MAP` or multi-token `AI.CLASSIFY` (`trie_decode`) anchors via Columnar Decode."""
    torch = executor.torch
    pipeline = executor.pipeline
    decoder = executor.decoder
    dev = executor.arena.k[0].device
    dtype = executor.arena.k[0].dtype
    sched = executor.sched

    trie_cls_meta = (
        has_columnar_trie_classify(executor.stages)
        if (decoder is None and not executor.answer_maps)
        else None
    )
    is_trie_classify = trie_cls_meta is not None
    stage_j = 0 if is_trie_classify else next(iter(executor.answer_maps.keys()))
    map_idx = -1 if is_trie_classify else executor.answer_maps[stage_j]

    # Filter anchors that belong to this loaded columnar decode batch (exclude dependent branches
    # unless explicitly sharing parent prefix — each anchor gets its own suffix & doc_idx).
    active_anchors: list[int] = []
    doc_indices: list[int] = []
    doc_limits: list[int] = []
    doc_prefixes: list[Any] = []
    suffix_ids_list: list[np.ndarray] = []
    max_ans_list: list[int] = []
    anchor_map_indices: list[int] = []

    trie_cls_suffix = (
        np.asarray([*trie_cls_meta.frame, int(trie_cls_meta.cue)], dtype=np.int64)
        if is_trie_classify
        else None
    )

    for a in loaded_anchors:
        if sched._stage[a] == -2:
            continue
        khex = executor.kv_store.key_hex(executor.prefixes[a])
        if not index.has_key(khex):
            continue
        start_j = int(sched._starts[a])
        if not sched._page_cost[a]:
            sched._zero_cost -= 1
        settled = sched._enter(a, start_j)
        if settled is not None:
            from lore.core.types import make_settlement as Settlement
            ev = Settlement(settled, a, bool(sched._true[a][-1]))
            sched._settle_group(ev.anchor, ev.survived)
            executor._event(ev)
            continue

        if is_trie_classify:
            s_ids = trie_cls_suffix
            m_i = 0
            max_a = int(trie_cls_meta.max_label_tokens)
        else:
            sufs = executor._suffixes_of(stage_j, a)
            frame = executor.frame_ids[stage_j]
            s_ids = (
                np.concatenate([frame, sufs.ids]) if len(frame) > 0 else np.asarray(sufs.ids, dtype=np.int64)
            )
            m_i = decoder.slot_maps.get(map_idx, {}).get(a, map_idx)
            max_a = int(decoder.limits[m_i])
        active_anchors.append(a)
        doc_indices.append(index.doc_index(khex))
        doc_limits.append(executor.prefix_lengths[a])
        doc_prefixes.append(executor.prefixes[a])
        suffix_ids_list.append(s_ids)
        max_ans_list.append(max_a)
        anchor_map_indices.append(m_i)

    if not active_anchors:
        return ColumnarDecodeStats(
            mode=effective_columnar_decode_mode(executor.stages, decoder, pipeline)
        )

    stage_obj = executor.stages[stage_j]
    r_stopper = getattr(stage_obj, "reasoning_stopper", None) or (
        getattr(decoder, "reasoning_stopper", None) if decoder is not None else None
    )
    t_stopper = getattr(stage_obj, "trie_stopper", None) or (
        getattr(decoder, "trie_stopper", None) if decoder is not None else None
    )
    p_stopper = getattr(stage_obj, "predicate_stopper", None) or (
        getattr(decoder, "predicate_stopper", None) if decoder is not None else None
    )

    auto_wired: list[str] = []
    bind_pred_batch: Callable[[list[int]], None] | None = None

    if t_stopper is None and is_trie_classify:
        t_stopper = trie_cls_meta.trie_stopper
        auto_wired.append("trie_unique_branch")

    if p_stopper is None and not is_trie_classify:
        auto_p, bind_pred_batch = _build_auto_answer_stop_predicate(
            decoder, active_anchors, anchor_map_indices
        )
        if auto_p is not None:
            p_stopper = auto_p
            auto_wired.append("sql_predicate_short_circuit")

    if r_stopper is None and not is_trie_classify:
        auto_r = _build_auto_reasoning_stopper(
            decoder, suffix_ids_list, t_stopper, pipeline
        )
        if auto_r is not None:
            r_stopper = auto_r
            auto_wired.append("reasoning_early_stop")

    # Resolve execution mode (`ar` vs `self_spec` vs cost-model `auto`)
    req_mode = effective_columnar_decode_mode(executor.stages, decoder, pipeline)
    if req_mode == "ar":
        eff_mode = "ar"
    elif req_mode == "self_spec":
        eff_mode = "self_spec" if len(pipeline.layers) >= 2 else "ar"
    elif (
        is_trie_classify
        or t_stopper is not None
        or p_stopper is not None
        or r_stopper is not None
    ):
        # Token-level short-circuiting (Trie unique-branch, SQL WHERE pushdown, DEER `<think>`)
        # terminates in 1-3 steps; exact Col-AR (with Trie forced-chain) avoids draft overhead.
        eff_mode = "ar"
    else:
        eff_mode = "self_spec" if len(pipeline.layers) >= 2 else "ar"

    arena_gb_raw = _env("QUAIL_KV_ARENA_GB")
    arena_cap_bytes = int(float(arena_gb_raw) * 1e9) if arena_gb_raw else 0

    # Partition into prefix groups that fit in `FlatPingPongPool` 2-layer budget
    bytes_per_tok_layer = max(1, 2 * index.heads * index.dim * 2)
    layer_budget_bytes = int(columnar_layer_gb() * 1e9)
    if arena_cap_bytes > 0:
        layer_budget_bytes = min(layer_budget_bytes, max(128 << 20, int(arena_cap_bytes * 0.30)))
    max_p_cap = max(max(doc_limits), layer_budget_bytes // bytes_per_tok_layer)
    alloc_p = max(1, min(sum(doc_limits), max_p_cap))

    arena_alias = None
    whole = getattr(executor.arena, "kv_all", None)
    if (
        whole is not None
        and whole.is_contiguous()
        and not sched.pending
        and getattr(executor.arena, "free_pages", 0) == getattr(executor.arena, "num_pages", -1)
    ):
        arena_alias = executor.arena

    pool = FlatPingPongPool(
        torch,
        alloc_p,
        index.heads,
        index.dim,
        dtype=dtype,
        device=dev,
        arena_alias=arena_alias,
        piece_bytes=index.piece_bytes,
    )

    if is_trie_classify:
        head_w = trie_cls_meta.head_weight
        stop_set: set[int] = set()
    else:
        head_w = _extract_head_weight(pipeline, decoder)
        stop_set = set(int(x) for x in decoder.stop_ids.tolist())

    # Group anchors into macro-batches within `alloc_p`
    batches: list[list[int]] = []
    cur_batch: list[int] = []
    cur_p = 0
    for idx_i, p_len in enumerate(doc_limits):
        if cur_batch and cur_p + p_len > alloc_p:
            batches.append(cur_batch)
            cur_batch = []
            cur_p = 0
        cur_batch.append(idx_i)
        cur_p += p_len
    if cur_batch:
        batches.append(cur_batch)

    req_window = columnar_self_spec_gamma() if eff_mode == "self_spec" else 1
    agg_stats = ColumnarDecodeStats(
        mode=eff_mode,
        window_requested=req_window,
        num_docs=len(active_anchors),
        pingpong_hbm_bytes=pool.bytes_allocated,
        auto_wired_stoppers=auto_wired,
    )

    for b_indices in batches:
        if bind_pred_batch is not None:
            bind_pred_batch(b_indices)

        answers, b_stats = execute_columnar_decode_batch(
            torch,
            pipeline,
            index,
            executor.kv_store.source,
            pool,
            doc_indices=[doc_indices[i] for i in b_indices],
            doc_prefix_limits=[doc_limits[i] for i in b_indices],
            doc_prefixes=[doc_prefixes[i] for i in b_indices],
            suffix_ids_list=[suffix_ids_list[i] for i in b_indices],
            max_answer_tokens=[max_ans_list[i] for i in b_indices],
            stop_ids=stop_set,
            head_weight=head_w,
            mode=eff_mode,
            window=req_window,
            active_rg_filter=columnar_active_rg_enabled(),
            straggler_promote=columnar_straggler_promote_enabled(),
            subvocab_mode=columnar_subvocab_mode(),
            arena_cap_bytes=arena_cap_bytes,
            reasoning_stopper=r_stopper,
            trie_stopper=t_stopper,
            predicate_stopper=p_stopper,
        )

        # Write exact decoded answers into `MapDecoder` or `ClassifyStages` and settle anchors!
        transitions: list[Any] = []
        avg_eval_per_doc = max(1, int(round(b_stats.total_tokens_evaluated / max(1, len(b_indices)))))
        for local_pos, idx_i in enumerate(b_indices):
            a = active_anchors[idx_i]
            ans = answers[local_pos]
            ans_len = len(ans)
            if is_trie_classify:
                trie_cls_meta.settle_anchor(a, ans.tolist(), avg_eval_per_doc)
                sched._launch(a, 0, 1)
                transitions.extend(executor._record(a, 0, 0, 1, [0]))
            else:
                m_i = anchor_map_indices[idx_i]
                if ans_len > 0:
                    decoder.tokens[m_i][a, :ans_len] = ans
                decoder.written[m_i][a] = ans_len
                decoder.lengths[m_i][a] = ans_len
                decoder.rows_fed[m_i] += ans_len
                sched._launch(a, stage_j, 1)
                transitions.extend(executor._record(a, stage_j, 0, 1, [0]))

        executor._decide_waiting()
        if (transitions or executor.on_answers is not None) and executor.on_chunk is not None:
            executor.on_chunk(transitions)
        executor._release_skipped()

        # Aggregate telemetry across macro-batches
        agg_stats.num_sweeps += b_stats.num_sweeps
        agg_stats.total_tokens_generated += b_stats.total_tokens_generated
        agg_stats.total_tokens_evaluated += b_stats.total_tokens_evaluated
        agg_stats.sweep0_storage_s += b_stats.sweep0_storage_s
        agg_stats.decode_sweeps_s += b_stats.decode_sweeps_s
        agg_stats.promote_tail_s += b_stats.promote_tail_s
        agg_stats.wait_restore_s += b_stats.wait_restore_s
        agg_stats.h2d_decode_s += b_stats.h2d_decode_s
        agg_stats.qkv_attn_s += b_stats.qkv_attn_s
        agg_stats.mlp_s += b_stats.mlp_s
        agg_stats.lmhead_s += b_stats.lmhead_s
        agg_stats.lmhead_gpu_s += b_stats.lmhead_gpu_s
        agg_stats.verify_s += b_stats.verify_s
        agg_stats.inter_sweep_gap_s += b_stats.inter_sweep_gap_s
        agg_stats.compute_overrun_s += b_stats.compute_overrun_s
        agg_stats.storage_read_bytes += b_stats.storage_read_bytes
        agg_stats.total_pcie_bytes += b_stats.total_pcie_bytes
        agg_stats.active_prefix_tokens_swept += b_stats.active_prefix_tokens_swept
        agg_stats.read_rg_tokens_swept += b_stats.read_rg_tokens_swept
        agg_stats.tail_kv_hbm_bytes = max(agg_stats.tail_kv_hbm_bytes, b_stats.tail_kv_hbm_bytes)
        agg_stats.pinned_layers = max(agg_stats.pinned_layers, b_stats.pinned_layers)
        agg_stats.pinned_layers_hbm_bytes = max(
            agg_stats.pinned_layers_hbm_bytes, b_stats.pinned_layers_hbm_bytes
        )
        agg_stats.promoted_hbm_bytes = max(agg_stats.promoted_hbm_bytes, b_stats.promoted_hbm_bytes)
        agg_stats.dram_cache_bytes = max(agg_stats.dram_cache_bytes, b_stats.dram_cache_bytes)
        agg_stats.subvocab_size = max(agg_stats.subvocab_size, b_stats.subvocab_size)
        agg_stats.l0_hoisted_sweeps += b_stats.l0_hoisted_sweeps
        agg_stats.straggler_promoted_docs += b_stats.straggler_promoted_docs
        agg_stats.self_spec_draft_layers = max(
            agg_stats.self_spec_draft_layers, b_stats.self_spec_draft_layers
        )
        agg_stats.self_spec_draft_steps += b_stats.self_spec_draft_steps
        agg_stats.self_spec_verify_passes += b_stats.self_spec_verify_passes
        agg_stats.self_spec_upper_layer_sweeps_saved += (
            b_stats.self_spec_upper_layer_sweeps_saved
        )
        agg_stats.reasoning_truncated_docs = max(
            agg_stats.reasoning_truncated_docs, b_stats.reasoning_truncated_docs
        )
        agg_stats.trie_short_circuited_docs = max(
            agg_stats.trie_short_circuited_docs, b_stats.trie_short_circuited_docs
        )
        agg_stats.predicate_dropped_docs = max(
            agg_stats.predicate_dropped_docs, b_stats.predicate_dropped_docs
        )
        for k_acc, v_acc in b_stats.accept_len_hist.items():
            agg_stats.accept_len_hist[k_acc] = agg_stats.accept_len_hist.get(k_acc, 0) + v_acc
        agg_stats.per_sweep.extend(b_stats.per_sweep)
        executor.tokens += b_stats.total_tokens_evaluated

    return agg_stats
