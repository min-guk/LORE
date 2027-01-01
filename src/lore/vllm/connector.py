"""Standalone vLLM V1 KVConnector plugins for LORE and LMCache baselines."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

_PACK_16I = struct.Struct("<16i").pack
_TRIE_MISSING = object()


def _prefill_admission_cap(pf, primaries, chosen):
    """Translate Quail's EOQ pass bound to the public vLLM admission boundary."""
    fresh = sorted(
        (end - start, kv_store.incremental_prefill_seconds(end, start))
        for i, (_, _, _, end, _, start, _) in enumerate(primaries)
        if i not in chosen and end > start
    )
    if not fresh:
        return 0
    seconds = pf.safe_buffer_seconds(recompute_s=sum(s for _, s in fresh))
    top = fresh[int(0.75 * len(fresh)):]
    per_token = sum(s for _, s in top) / sum(n for n, _ in top)
    if not math.isfinite(seconds) or per_token <= 0:
        return 0
    p90 = fresh[int(0.90 * len(fresh))][0]
    return kv_store.analytical_pass_cap(
        seconds, per_token, knee_rows=max(kv_store.knee_tokens(), p90)
    )


class _LazyBlockTrieNode:
    """16-token tuple trie node memoizing rolling SHA-256 prefix matches."""

    __slots__ = ("sha", "hit", "children")

    def __init__(self, sha: Any, hit: Any = None) -> None:
        self.sha = sha
        self.hit = hit
        self.children: dict[tuple[int, ...], _LazyBlockTrieNode | None] = {}
import torch
try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only import fallback
    from lore.core.kv_scatter import tl, triton  # type: ignore
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from lore.core import kv_overlap, kv_store
from lore.core.types import lore_env


@triton.jit
def _vllm_join_scatter_kernel(
    lo_ptr,
    hi_ptr,
    slots_ptr,
    layer_ptrs,
    P_hdr,
    start_tok,
    s_kv,
    s_blk,
    s_off,
    s_h,
    H,
    D,
    BLOCK_SIZE: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    E8: tl.constexpr = False,
):
    """Fuse bf16z / bf16e8 (lo, hi) plane join and multi-layer paged scatter in one launch."""
    lk = tl.program_id(0)
    t = tl.program_id(1)
    l = lk // 2
    kv_idx = lk % 2
    slot = tl.load(slots_ptr + t).to(tl.int64)
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE

    oh = tl.arange(0, H_PAD)[:, None].to(tl.int64)
    od = tl.arange(0, D_PAD)[None, :].to(tl.int64)
    mask = (oh < H) & (od < D)

    src_base = (lk.to(tl.int64) * P_hdr + (start_tok + t)) * (H * D)
    src_idx = src_base + oh * D + od
    lo = tl.load(lo_ptr + src_idx, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(hi_ptr + src_idx, mask=mask, other=0).to(tl.uint16)
    if E8:
        val = (((lo & 0x80) << 8) | (hi << 7) | (lo & 0x7F)).to(tl.int16, bitcast=True)
    else:
        val = (lo | (hi << 8)).to(tl.int16, bitcast=True)

    dst_ptr = tl.load(layer_ptrs + l).to(tl.pointer_type(tl.int16))
    dst_idx = kv_idx.to(tl.int64) * s_kv + blk * s_blk + off * s_off + oh * s_h + od
    tl.store(dst_ptr + dst_idx, val, mask=mask)


@triton.jit
def _vllm_typed_scatter_kernel(
    kv_ptr,
    slots_ptr,
    layer_ptrs,
    P_hdr,
    start_tok,
    s_kv,
    s_blk,
    s_off,
    s_h,
    H,
    D,
    BLOCK_SIZE: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """Multi-layer paged scatter for decoded `[L, 2, P_hdr, H, D]` KV tensors of
    any element width (`1B`: fp8/int8, `2B`: bf16/fp16, `4B`: fp32).
    """
    t = tl.program_id(0)
    lk = tl.program_id(1)
    l = lk // 2
    kv_idx = lk % 2
    slot = tl.load(slots_ptr + t).to(tl.int64)
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE

    oh = tl.arange(0, H_PAD)[:, None].to(tl.int64)
    od = tl.arange(0, D_PAD)[None, :].to(tl.int64)
    mask = (oh < H) & (od < D)

    src_base = (lk.to(tl.int64) * P_hdr + (start_tok + t)) * (H * D)
    src_idx = src_base + oh * D + od
    dst_idx = kv_idx.to(tl.int64) * s_kv + blk * s_blk + off * s_off + oh * s_h + od

    if ELEM_BYTES == 1:
        s8 = kv_ptr.to(tl.pointer_type(tl.uint8))
        d8 = tl.load(layer_ptrs + l).to(tl.pointer_type(tl.uint8))
        tl.store(d8 + dst_idx, tl.load(s8 + src_idx, mask=mask, other=0), mask=mask)
    elif ELEM_BYTES == 2:
        s16 = kv_ptr.to(tl.pointer_type(tl.int16))
        d16 = tl.load(layer_ptrs + l).to(tl.pointer_type(tl.int16))
        tl.store(d16 + dst_idx, tl.load(s16 + src_idx, mask=mask, other=0), mask=mask)
    elif ELEM_BYTES == 4:
        s32 = kv_ptr.to(tl.pointer_type(tl.int32))
        d32 = tl.load(layer_ptrs + l).to(tl.pointer_type(tl.int32))
        tl.store(d32 + dst_idx, tl.load(s32 + src_idx, mask=mask, other=0), mask=mask)


@triton.jit
def _vllm_bf16_scatter_kernel(
    kv_ptr,
    slots_ptr,
    layer_ptrs,
    P_hdr,
    start_tok,
    s_kv,
    s_blk,
    s_off,
    s_h,
    H,
    D,
    BLOCK_SIZE: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
):
    """Multi-layer paged scatter for decoded [L, 2, P_hdr, H, D] bf16 tensors."""
    lk = tl.program_id(0)
    t = tl.program_id(1)
    l = lk // 2
    kv_idx = lk % 2
    slot = tl.load(slots_ptr + t).to(tl.int64)
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE

    oh = tl.arange(0, H_PAD)[:, None].to(tl.int64)
    od = tl.arange(0, D_PAD)[None, :].to(tl.int64)
    mask = (oh < H) & (od < D)

    src_base = (lk.to(tl.int64) * P_hdr + (start_tok + t)) * (H * D)
    src_idx = src_base + oh * D + od
    val = tl.load(kv_ptr + src_idx, mask=mask, other=0)

    dst_ptr = tl.load(layer_ptrs + l).to(tl.pointer_type(tl.int16))
    dst_idx = kv_idx.to(tl.int64) * s_kv + blk * s_blk + off * s_off + oh * s_h + od
    tl.store(dst_ptr + dst_idx, val, mask=mask)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


@dataclass
class _LoadSpec:
    """One external KV restore (single segment or contiguous segment chain) for the current step."""

    anchor: int
    start_token: int
    aligned_tokens: int
    slot_mapping: torch.Tensor
    segments: tuple[tuple[int, int, int], ...] = ()


def _restore_blocks(ids, start, end, block_size, *, full_table):
    """Translate the external interval into whole, distinct destination pages."""
    if start < 0 or end <= start or start % block_size or end % block_size:
        raise ValueError(f"Invalid LORE page interval [{start}, {end})")
    first = start // block_size if full_table else 0
    count = (end - start) // block_size
    pages = ids[first:first + count]
    if (len(pages) != count or len(set(pages)) != count or min(pages) < 0
            or (first and not set(pages).isdisjoint(ids[:first]))):
        raise ValueError(f"Invalid LORE page mapping for [{start}, {end})")
    return pages


@dataclass
class _DumpSpec:
    """One offline KV materialization scheduled after the current forward step."""

    req_id: str
    prompt_ids: list[int]
    dump_tokens: int
    slot_mapping: torch.Tensor
    mm_spans: list[tuple[str, int, int, str]] = field(default_factory=list)


@dataclass
class LOREConnectorMetadata(KVConnectorMetadata):
    """Per-step connector metadata carrying external KV restores and offline dumps."""

    loads: list[_LoadSpec] = field(default_factory=list)
    partial: list = field(default_factory=list)
    dumps: list[_DumpSpec] = field(default_factory=list)


def _extract_mm_spans(request: Request) -> list[tuple[str, int, int, str]]:
    """Extract `(mm_hash, offset, length, modality)` tuples from a vLLM V1 Request."""
    mm_features = getattr(request, "mm_features", None) or ()
    spans: list[tuple[str, int, int, str]] = []
    for feat in mm_features:
        ident = getattr(feat, "identifier", None)
        pos = getattr(feat, "mm_position", None)
        if not ident or pos is None:
            continue
        offset = int(getattr(pos, "offset", 0))
        length = int(getattr(pos, "length", 0))
        modality = str(getattr(feat, "modality", "image") or "image")
        if length > 0:
            spans.append((str(ident), offset, length, modality))
    return spans


def _clear_source_cancelled(src: Any) -> None:
    """Clear `.cancelled` and `.prefer` across wrapped S3/Tiered/LMCache sources."""
    seen: set[int] = set()
    stack = [src]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        cancelled = getattr(cur, "cancelled", None)
        if isinstance(cancelled, set):
            cancelled.clear()
        if hasattr(cur, "prefer"):
            cur.prefer = {}
        for attr in ("remote", "base", "raw", "local"):
            child = getattr(cur, attr, None)
            if child is not None:
                stack.append(child)


class _ConnectorHub:
    """In-process state shared by vLLM V1 scheduler and worker connectors."""

    def __init__(self) -> None:
        self.mode = "lore"
        self.model_spec = "qwen3-4b-fp8"
        self.layers = 36
        self.heads = 8
        self.dim = 128
        self.dtype = "bfloat16"
        self.device = None
        self.layer_caches: list[torch.Tensor] = []
        self.layer_name_to_idx: dict[str, int] = {}
        self.qcol_index: Any | None = None
        self.layer_ptrs: torch.Tensor | None = None
        self.slot_capacity: int | None = None
        self.kv_strides: tuple[int, int, int, int] | None = None
        self.prefetcher = None
        self.source = None
        self.store_path: str | None = None
        self.index_key: tuple[Any, ...] | None = None
        self.meta_index: dict[str, tuple[str, int, int, int, int, str]] = {}
        self.stored_b16_prefixes: set[str] = set()
        self.has_delta_segments: bool = False
        self._trie_root: _LazyBlockTrieNode | None = None
        self._trie_key: tuple[Any, ...] | None = None
        self.stored_block_positions: tuple[int, ...] = ()
        self.max_stored_tokens: int = 0
        self._match_cache: dict[tuple[int, bytes], Any] = {}
        self.next_anchor = 0
        self.anchor_pf: dict[int, Any] = {}
        self.older_pfs: list[Any] = []
        self.loaded_documents = 0
        self.loaded_tokens = 0
        self.loaded_bytes = 0
        self.payload_codecs = {}
        self.dumped_documents = 0
        self.dumped_bytes = 0
        self.dump_s = 0.0
        self.dump_async_write_s = 0.0
        self.dump_wait_s = 0.0
        self.s3_uploaded_documents = 0
        self.s3_uploaded_bytes = 0
        self.s3_upload_s = 0.0
        self._async_dump_sink = kv_store.AsyncDumpSink()
        self.wait_s = 0.0
        self.copy_s = 0.0
        self.fallback_documents = 0
        self.fallback_reasons = {}
        self.idle_fallback_documents = 0
        self.idle_io_waits = 0
        self.idle_io_wait_s = 0.0
        self.idle_io_progress = 0
        self.wave_plans = []
        self.partial_stats = dict(requests=0, loaded_layer_tokens=0, recomputed_layer_tokens=0,
                                  read_bytes=0, reads=0, verified_layer_tokens=0,
                                  expected_layer_tokens=0, staircases=0, encoded_media=0)
        self.resident_skips = 0
        self.redundant_loads = 0
        self.covered_prefix_segments = 0
        self.epoch = 0
        self.store_ready_epoch = -1
        self.dbg_match_s = 0.0
        self.dbg_plan_s = 0.0
        self.dbg_wait_ready_s = 0.0
        self.dbg_decode_s = 0.0
        self.dbg_scatter_s = 0.0
        self.restore_waves = self.max_wave_segments = self.prefence_segments = 0
        self.pacing_deferrals = 0
        self.dbg_meta_calls = 0
        self.dbg_match_calls = 0
        self.dbg_empty_steps = 0
        self.dbg_load_steps = 0
        self.dbg_recomp_steps = 0
        self.trace_restore_spans: list[tuple[Any, Any]] = []
        self.trace_restore_wall: list[tuple[float, float]] = []

    def configure_worker(self, kv_caches: dict[str, torch.Tensor], block_size: int):
        os.environ.setdefault("QUAIL_KV_CLOSE_EMPTY_CACHE", "0")
        if not kv_caches:
            return

        def _layer_order(item: tuple[str, torch.Tensor]) -> tuple[int, str]:
            match = re.search(r"layers\.(\d+)\.", item[0])
            return (int(match.group(1)) if match else 0, item[0])

        sorted_kv = sorted(kv_caches.items(), key=_layer_order)
        ordered = [tensor for _, tensor in sorted_kv]
        for tensor in ordered:
            kv_store.validate_bf16_kv(tensor.dtype, kv_store.codec())
        self.layer_caches = ordered
        self.layer_name_to_idx = {name: idx for idx, (name, _) in enumerate(sorted_kv)}
        first = ordered[0]
        self.device = first.device
        self.layers = len(ordered)
        self.dtype = str(first.dtype).replace("torch.", "")
        self.elem_bytes = int(first.element_size())
        self.slot_capacity = None
        if first.ndim == 4:
            self.slot_capacity = int(first.shape[0]) * block_size
            # [num_blocks, num_kv_heads, block_size, 2 * head_size]
            self.heads = int(first.shape[1])
            self.dim = int(first.shape[3]) // 2
        elif first.ndim == 5 and first.shape[0] == 2:
            self.slot_capacity = int(first.shape[1]) * block_size
            if int(first.shape[2]) == block_size:
                self.heads = int(first.shape[3])
            else:
                self.heads = int(first.shape[2])
            self.dim = int(first.shape[4])
        self.layer_ptrs = None
        self.kv_strides = None
        if (
            first.is_cuda
            and self.elem_bytes in (1, 2, 4)
            and first.stride(-1) == 1
            and all(
                t.shape == first.shape
                and t.stride() == first.stride()
                and t.element_size() == self.elem_bytes
                for t in ordered
            )
        ):
            if first.ndim == 4:
                self.kv_strides = (
                    int(self.dim),
                    int(first.stride(0)),
                    int(first.stride(2)),
                    int(first.stride(1)),
                )
            elif first.ndim == 5 and first.shape[0] == 2:
                if int(first.shape[2]) == block_size:
                    self.kv_strides = (
                        int(first.stride(0)),
                        int(first.stride(1)),
                        int(first.stride(2)),
                        int(first.stride(3)),
                    )
                else:
                    self.kv_strides = (
                        int(first.stride(0)),
                        int(first.stride(1)),
                        int(first.stride(3)),
                        int(first.stride(2)),
                    )
            if self.kv_strides is not None:
                self.layer_ptrs = torch.tensor(
                    [int(t.data_ptr()) for t in ordered],
                    dtype=torch.int64,
                    device=first.device,
                )
                # Pre-warm Triton scatter kernels on a 1-block scratch buffer during
                # worker init so Query 1 never incurs an 11s JIT compilation spike.
                try:
                    dummy_blk = torch.empty_like(
                        first[:1] if first.ndim == 4 else first[:, :1]
                    )
                    if dummy_blk.ndim == 4:
                        d_s_kv, d_s_blk, d_s_off, d_s_h = (
                            int(self.dim),
                            int(dummy_blk.stride(0)),
                            int(dummy_blk.stride(2)),
                            int(dummy_blk.stride(1)),
                        )
                    elif int(dummy_blk.shape[2]) == block_size:
                        d_s_kv, d_s_blk, d_s_off, d_s_h = (
                            int(dummy_blk.stride(0)),
                            int(dummy_blk.stride(1)),
                            int(dummy_blk.stride(2)),
                            int(dummy_blk.stride(3)),
                        )
                    else:
                        d_s_kv, d_s_blk, d_s_off, d_s_h = (
                            int(dummy_blk.stride(0)),
                            int(dummy_blk.stride(1)),
                            int(dummy_blk.stride(3)),
                            int(dummy_blk.stride(2)),
                        )
                    dummy_ptrs = torch.tensor(
                        [int(dummy_blk.data_ptr())] * self.layers,
                        dtype=torch.int64,
                        device=first.device,
                    )
                    h_pad = triton.next_power_of_2(self.heads)
                    d_pad = triton.next_power_of_2(self.dim)
                    p_warm = block_size
                    p_hdr_warm = 2 * p_warm
                    d_slots = torch.arange(p_warm, dtype=torch.int64, device=first.device)
                    d_lo = torch.zeros(
                        (self.layers * 2 * p_hdr_warm * self.heads * self.dim,),
                        dtype=torch.uint8,
                        device=first.device,
                    )
                    d_bf16 = torch.zeros(
                        (self.layers * 2 * p_hdr_warm * self.heads * self.dim,),
                        dtype=torch.int16,
                        device=first.device,
                    )
                    if self.elem_bytes == 2:
                        for start_warm in (0, p_warm):
                            _vllm_join_scatter_kernel[(self.layers * 2, p_warm)](
                                d_lo,
                                d_lo,
                                d_slots,
                                dummy_ptrs,
                                p_hdr_warm,
                                start_warm,
                                d_s_kv,
                                d_s_blk,
                                d_s_off,
                                d_s_h,
                                self.heads,
                                self.dim,
                                BLOCK_SIZE=block_size,
                                H_PAD=h_pad,
                                D_PAD=d_pad,
                                num_warps=4,
                            )
                            _vllm_bf16_scatter_kernel[(self.layers * 2, p_warm)](
                                d_bf16,
                                d_slots,
                                dummy_ptrs,
                                p_hdr_warm,
                                start_warm,
                                d_s_kv,
                                d_s_blk,
                                d_s_off,
                                d_s_h,
                                self.heads,
                                self.dim,
                                BLOCK_SIZE=block_size,
                                H_PAD=h_pad,
                                D_PAD=d_pad,
                                num_warps=4,
                            )
                    torch.cuda.synchronize(first.device)
                    del dummy_blk, dummy_ptrs, d_slots, d_lo, d_bf16
                except Exception:
                    pass
        self._refresh_hardware()
        kv_store.PinnedPool(torch)

    def resolve_layer_index(self, layer_name: str) -> int | None:
        idx = self.layer_name_to_idx.get(layer_name)
        if idx is not None:
            return idx
        m = re.search(r'layers\.(\d+)\.', layer_name)
        if m is not None:
            cand = int(m.group(1))
            if 0 <= cand < len(self.layer_caches):
                return cand
        return None

    def _refresh_hardware(self) -> None:
        self.model_spec = lore_env("QUAIL_VLLM_MODEL_SPEC", "qwen3-4b-fp8")
        if self.device is not None and torch.cuda.is_available():
            hw = kv_store.hardware_name(torch, self.device)
            kv_store.set_hardware(
                f"{self.model_spec} {hw} "
                f"{self.layers}x{self.heads}x{self.dim} {self.dtype}",
                engine="vllm", layout=self.kv_strides,
            )

    def close_prefetchers(self) -> tuple[float, float, float, int, dict, dict, dict | None]:
        kv_store.flush_async_dumps(self._async_dump_sink)
        kv_store.flush_async_dumps()
        snap = self._async_dump_sink.consume()
        self.dump_async_write_s += float(snap["async_write_s"])
        self.dump_wait_s += float(snap["wait_s"])
        self.s3_uploaded_documents += int(snap["s3_uploaded_documents"])
        self.s3_uploaded_bytes += int(snap["s3_uploaded_bytes"])
        self.s3_upload_s += float(snap["s3_upload_s"])
        read_s = 0.0
        slot_wait_s = 0.0
        blocked_s = 0.0
        uploaded_documents = 0
        tier_bytes: dict[str, int] = {}
        tier_s: dict[str, float] = {}
        cache_stats = None
        self.buffer_stats = []
        all_pfs = list(self.older_pfs)
        if self.prefetcher is not None:
            all_pfs.append(self.prefetcher)
        self.prefetcher = None
        self.older_pfs.clear()
        self.anchor_pf.clear()
        self.parent_reuse = {}
        for pf in all_pfs:
            pf.close()
            self.buffer_stats.append(
                dict(
                    pinned_bytes=getattr(getattr(pf, "pool", None), "capacity", 0),
                    upload_bytes=getattr(pf, "upload_capacity", 0),
                    budget=getattr(pf, "hbm_budget", {}),
                    gap_s=getattr(pf, "read_gap_seconds", lambda: 0.0)(),
                    ordered_reservations=getattr(pf, "_ordered_slots", False),
                    read_trace=sorted(getattr(pf, "read_trace", ()), key=lambda t: t["start_s"]),
                )
            )
            for key, count in getattr(pf, "parent_reuse", {}).items():
                previous = self.parent_reuse.get(key, 0)
                self.parent_reuse[key] = (
                    max(previous, count) if key == "peak_pinned_bytes" else previous + count
                )
            read_s += pf.read_s
            slot_wait_s += pf.slot_wait_s
            blocked_s += sum(b - a for a, b in getattr(pf, "blocked", ()))
            uploaded_documents += getattr(pf, "uploaded_documents", 0)
            for tier_name, (t_start, t_end, nbytes) in pf.tier_span.items():
                tier_bytes[tier_name] = tier_bytes.get(tier_name, 0) + nbytes
                tier_s[tier_name] = tier_s.get(tier_name, 0.0) + max(
                    0.0, t_end - t_start
                )
        cache = getattr(self.source, "cache", None)
        if cache is not None:
            cache.drain()
            cache_stats = cache.snapshot()
        return (
            read_s,
            slot_wait_s,
            blocked_s,
            uploaded_documents,
            tier_bytes,
            tier_s,
            cache_stats,
        )

    def reset_query(self, mode: str) -> None:
        self.close_prefetchers()
        _clear_source_cancelled(self.source)
        kv_store.apply_config_file()
        self.mode = mode
        self._refresh_hardware()
        self.store_path = kv_store.store_dir()
        self.loaded_documents = 0
        self.loaded_tokens = 0
        self.loaded_bytes = 0
        self.payload_codecs = {}
        self.dumped_documents = 0
        self.dumped_bytes = 0
        self.dump_s = 0.0
        self.dump_async_write_s = 0.0
        self.dump_wait_s = 0.0
        self.s3_uploaded_documents = 0
        self.s3_uploaded_bytes = 0
        self.s3_upload_s = 0.0
        self.wait_s = 0.0
        self.copy_s = 0.0
        self.fallback_documents = 0
        self.fallback_reasons = {}
        self.idle_fallback_documents = 0
        self.idle_io_waits = 0
        self.idle_io_wait_s = 0.0
        self.idle_io_progress = 0
        self.wave_plans = []
        self.partial_stats = dict(requests=0, loaded_layer_tokens=0, recomputed_layer_tokens=0,
                                  read_bytes=0, reads=0, verified_layer_tokens=0,
                                  expected_layer_tokens=0, staircases=0, encoded_media=0)
        self.resident_skips = 0
        self.redundant_loads = 0
        self.covered_prefix_segments = 0
        self.epoch += 1
        self.store_ready_epoch = -1
        self.dbg_match_s = 0.0
        self.dbg_plan_s = 0.0
        self.dbg_wait_ready_s = 0.0
        self.dbg_decode_s = 0.0
        self.dbg_scatter_s = 0.0
        self.restore_waves = self.max_wave_segments = self.prefence_segments = 0
        self.pacing_deferrals = 0
        self.dbg_meta_calls = 0
        self.dbg_match_calls = 0
        self.dbg_empty_steps = 0
        self.dbg_load_steps = 0
        self.dbg_recomp_steps = 0
        if self.trace_restore_spans:
            self.last_trace_restore_spans = list(self.trace_restore_spans)
        if self.trace_restore_wall:
            self.last_trace_restore_wall = list(self.trace_restore_wall)
        self.trace_restore_spans.clear()
        self.trace_restore_wall.clear()

    def flush_stats(self) -> None:
        (
            pf_read_s,
            slot_wait_s,
            blocked_s,
            uploaded_documents,
            tier_bytes,
            tier_s,
            cache_stats,
        ) = self.close_prefetchers()
        if lore_env("QUAIL_VLLM_DEBUG_TIMING"):
            print(
                f"[VLLM_KV_DBG] mode={self.mode} store={self.store_path} "
                f"docs={self.loaded_documents} tok={self.loaded_tokens} "
                f"match_calls={self.dbg_match_calls} match_s={self.dbg_match_s:.3f} "
                f"plan_s={self.dbg_plan_s:.3f} "
                f"wait_ready_s={self.dbg_wait_ready_s:.3f} "
                f"decode_s={self.dbg_decode_s:.3f} scatter_s={self.dbg_scatter_s:.3f} "
                f"meta_calls={self.dbg_meta_calls} empty={self.dbg_empty_steps} "
                f"load_steps={self.dbg_load_steps} "
                f"recomp_steps={self.dbg_recomp_steps}",
                flush=True,
            )
        stats_path = lore_env("QUAIL_KV_STATS")
        warm_marker = f"{stats_path}.warmup" if stats_path else ""
        raw_s3 = getattr(self.source, "remote", self.source) if self.source is not None else None
        if raw_s3 is not getattr(self, "_s3_stat_src", None):
            self._s3_stat_src = raw_s3
            self._prev_s3_requests = 0
            self._prev_s3_bytes = 0
            self._prev_s3_coalesced_batches = 0
            self._prev_s3_coalesced_docs = 0
        cur_s3_reqs = int(getattr(raw_s3, "requests", 0) or 0)
        cur_s3_bytes = int(getattr(raw_s3, "bytes_read", 0) or 0)
        cur_s3_cbatches = int(getattr(raw_s3, "coalesced_batches", 0) or 0)
        cur_s3_cdocs = int(getattr(raw_s3, "coalesced_docs", 0) or 0)
        d_s3_reqs = max(0, cur_s3_reqs - int(getattr(self, "_prev_s3_requests", 0)))
        d_s3_bytes = max(0, cur_s3_bytes - int(getattr(self, "_prev_s3_bytes", 0)))
        d_s3_cbatches = max(0, cur_s3_cbatches - int(getattr(self, "_prev_s3_coalesced_batches", 0)))
        d_s3_cdocs = max(0, cur_s3_cdocs - int(getattr(self, "_prev_s3_coalesced_docs", 0)))
        self._prev_s3_requests = cur_s3_reqs
        self._prev_s3_bytes = cur_s3_bytes
        self._prev_s3_coalesced_batches = cur_s3_cbatches
        self._prev_s3_coalesced_docs = cur_s3_cdocs
        if warm_marker and os.path.exists(warm_marker):
            try:
                os.unlink(warm_marker)
            except OSError:
                pass
            if lore_env("QUAIL_KV_SSD_CACHE"):
                ssd_dir = os.environ["QUAIL_KV_SSD_CACHE"]
                os.environ["QUAIL_KV_SSD_EPOCH"] = str(
                    int(lore_env("QUAIL_KV_SSD_EPOCH", "0")) + 1
                )
                if os.path.isdir(ssd_dir):
                    for fn in os.listdir(ssd_dir):
                        fp = os.path.join(ssd_dir, fn)
                        if os.path.isfile(fp):
                            try:
                                os.unlink(fp)
                            except OSError:
                                pass
                self.source = None
                self.store_ready_epoch = -1
            self.reset_query(self.mode)
            return
        if "s3" in tier_bytes and tier_s.get("s3", 0.0) > 0:
            kv_store.save_s3_rate(
                tier_bytes["s3"], tier_s["s3"], blocked_s=blocked_s
            )
        out_store = self.store_path or lore_env("QUAIL_KV_DUMP")
        has_activity = (
            self.loaded_documents > 0
            or self.dumped_documents > 0
            or bool(tier_bytes)
            or self.store_ready_epoch >= 0
            or bool(self.wave_plans)
            or self.resident_skips > 0
        )
        if stats_path and out_store and has_activity:
            record = dict(
                label=f"vllm_{self.mode}",
                calibration=kv_store.calibration_evidence(),
                loaded_documents=self.loaded_documents,
                loaded_tokens=self.loaded_tokens,
                loaded_bytes=self.loaded_bytes,
                read_s=0.0,
                copy_s=self.copy_s,
                missing=0,
                dumped_documents=self.dumped_documents,
                dumped_bytes=self.dumped_bytes,
                dump_s=self.dump_s,
                dump_async_write_s=self.dump_async_write_s,
                dump_wait_s=self.dump_wait_s,
                s3_uploaded_documents=self.s3_uploaded_documents,
                s3_uploaded_bytes=self.s3_uploaded_bytes,
                s3_upload_s=self.s3_upload_s,
                write_through_s3=kv_store.write_through_s3_url(),
                codec="bf16" if self.mode == "lmcache" else kv_store.codec(),
                payload_codecs=dict(self.payload_codecs),
                store=out_store,
                wait_s=self.wait_s + self.dbg_wait_ready_s,
                prefetch_read_s=pf_read_s,
                parent_reuse=self.parent_reuse,
                slot_wait_s=slot_wait_s,
                uploaded_documents=uploaded_documents,
                buffer_stats=self.buffer_stats,
                fallback_documents=self.fallback_documents,
                fallback_reasons=self.fallback_reasons,
                idle_fallback_documents=self.idle_fallback_documents,
                idle_io_waits=self.idle_io_waits,
                idle_io_wait_s=self.idle_io_wait_s,
                idle_io_progress=self.idle_io_progress,
                wave_plans=self.wave_plans,
                partial=self.partial_stats,
                restore_waves=self.restore_waves,
                max_wave_segments=self.max_wave_segments,
                prefence_segments=self.prefence_segments,
                pacing_deferrals=self.pacing_deferrals,
                resident_skips=self.resident_skips,
                redundant_loads=self.redundant_loads,
                covered_prefix_segments=self.covered_prefix_segments,
                tier_bytes=tier_bytes,
                tier_s=tier_s,
                s3_requests=d_s3_reqs,
                s3_bytes=d_s3_bytes,
                s3_slabs=bool(getattr(raw_s3, "slabs", None)),
                s3_coalesced_batches=d_s3_cbatches,
                s3_coalesced_docs=d_s3_cdocs,
                ssd_cache=cache_stats,
            )
            with open(stats_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        self.reset_query(self.mode)

    def ensure_store(self, mode: str, block_size: int) -> bool:
        if self.store_ready_epoch == self.epoch:
            return self.source is not None
        kv_store.apply_config_file()
        store = kv_store.store_dir()
        self.store_ready_epoch = self.epoch
        is_s3 = bool(store and store.startswith("s3://"))
        if not store or (not is_s3 and not os.path.isdir(store)):
            self.store_path = None
            self.source = None
            return False
        self.store_path = store
        self._refresh_hardware()
        src_sig = (
            store,
            mode,
            lore_env("QUAIL_KV_EMULATE_GBPS"),
            lore_env("QUAIL_KV_EMULATE_S3"),
            lore_env("QUAIL_KV_EMULATE_SSD"),
            lore_env("QUAIL_KV_SSD_CACHE"),
            lore_env("QUAIL_KV_SSD_EPOCH"),
            lore_env("QUAIL_KV_DIRECT"),
            lore_env("QUAIL_KV_MANIFEST_REV"),
            lore_env("QUAIL_KV_S3_SLABS"),
            lore_env("QUAIL_KV_S3_CLIENT"),
        )
        if self.source is None or getattr(self, "_source_sig", None) != src_sig:
            raw = kv_store.open_raw_source(store)
            if mode == "lmcache":
                self.source = kv_store.LMCacheSource(
                    raw, self.layers, self.heads, self.dim
                )
            else:
                self.source = raw
            self._source_sig = src_sig
        else:
            _clear_source_cancelled(self.source)
        if mode == "lore":
            field_name = (
                "b64"
                if block_size == 64
                else ("b32" if block_size == 32 else "b16")
            )

            def _ingest_meta_infos(
                infos_iter: Any,
                resolve_qkey_fn: Any,
                exists_fn: Any = None,
            ) -> None:
                idx: dict[str, tuple[str, int, int, int, int, str]] = {}
                b16_pref: set[str] = set()
                has_delta = False
                for info in infos_iter:
                    if not isinstance(info, dict):
                        continue
                    try:
                        digest = str(info.get(field_name) or "")
                        tokens = int(info["tokens"])
                        s_tok = max(0, int(info.get("start_tok") or 0))
                        p_b16 = str(info.get("parent_b16") or "")
                        aligned = (tokens // block_size) * block_size
                        qname = str(info["name"])
                        qkey = resolve_qkey_fn(qname)
                        if (
                            digest
                            and aligned > s_tok
                            and aligned >= block_size
                            and (exists_fn is None or exists_fn(qkey))
                        ):
                            if s_tok > 0:
                                has_delta = True
                            # Prefer exact block-aligned segment end when a non-aligned
                            # leaf shares the same last full 16-token block digest.
                            prev = idx.get(digest)
                            if prev is None or (tokens == aligned and prev[2] != prev[3]):
                                idx[digest] = (
                                    qkey,
                                    s_tok,
                                    tokens,
                                    aligned,
                                    int(info["bytes"]),
                                    p_b16,
                                )
                            if block_size == 16:
                                b16_pref.add(digest)
                                ch = info.get("b16_chain")
                                if isinstance(ch, list):
                                    b16_pref.update(str(x) for x in ch if x)
                    except (ValueError, KeyError, TypeError):
                        continue
                self.meta_index = idx
                self.parent_links = kv_store.parent_record_links(idx)
                self.stored_b16_prefixes = b16_pref
                self.has_delta_segments = has_delta
                self._trie_root = None
                self._trie_key = None
                self.stored_block_positions = tuple(
                    sorted(
                        {
                            (v[3] // block_size) - 1
                            for v in idx.values()
                            if v[3] >= block_size
                        }
                    )
                )
                self.max_stored_tokens = max(
                    (v[3] for v in idx.values()), default=0
                )
                self._match_cache.clear()

            if is_s3:
                raw_s3 = getattr(self.source, "remote", self.source)
                manifest_meta = getattr(raw_s3, "manifest_meta", None)
                prefix = getattr(raw_s3, "prefix", "").strip("/")
                if manifest_meta is not None:
                    key = (
                        store,
                        block_size,
                        len(manifest_meta),
                        lore_env("QUAIL_KV_MANIFEST_REV"),
                        "manifest",
                    )
                    if self.index_key != key:
                        _ingest_meta_infos(
                            manifest_meta.values(),
                            lambda qn: f"{prefix}/{qn}" if prefix else qn,
                            raw_s3.exists,
                        )
                        self.index_key = key
                else:
                    meta_keys = sorted(
                        k for k in getattr(raw_s3, "index", {}) if k.endswith(".meta")
                    )
                    key = (store, block_size, len(meta_keys), "parallel_meta")
                    if self.index_key != key:
                        import concurrent.futures as _cf

                        def _fetch_meta(mkey: str):
                            try:
                                body = raw_s3.client.get_object(
                                    Bucket=raw_s3.bucket, Key=mkey
                                )["Body"].read()
                                return json.loads(body)
                            except (OSError, ValueError):
                                return None

                        workers = min(64, max(1, len(meta_keys)))
                        with _cf.ThreadPoolExecutor(workers) as ex:
                            fetched = [x for x in ex.map(_fetch_meta, meta_keys) if x]
                        _ingest_meta_infos(
                            fetched,
                            lambda qn: f"{prefix}/{qn}" if prefix else qn,
                            raw_s3.exists,
                        )
                        self.index_key = key
            else:
                try:
                    dir_mtime = os.stat(store).st_mtime_ns
                except OSError:
                    dir_mtime = 0
                fast_key = (store, block_size, dir_mtime, "mtime")
                if self.index_key != fast_key:
                    mpath_local = os.path.join(store, kv_store.MANIFEST_NAME)
                    local_infos: list[dict] = []
                    if os.path.isfile(mpath_local):
                        try:
                            with open(mpath_local) as mf:
                                mpayload = json.load(mf)
                            if isinstance(mpayload.get("meta"), dict):
                                local_infos = list(mpayload["meta"].values())
                        except (OSError, ValueError):
                            local_infos = []
                    if not local_infos:
                        entries = [
                            e.name for e in os.scandir(store) if e.name.endswith(".meta")
                        ]
                        for mname in entries:
                            try:
                                with open(os.path.join(store, mname)) as mf:
                                    local_infos.append(json.load(mf))
                            except (OSError, ValueError):
                                continue
                    _ingest_meta_infos(
                        local_infos,
                        lambda qn: os.path.join(store, qn),
                        None,
                    )
                    self.index_key = fast_key
        return True

    def _resolve_hit_chain(
        self, deepest: tuple[str, int, int, int, int, str]
    ) -> list[tuple[str, int, int, int, int]] | None:
        """Resolve `(qkey, start_tok, stored_tok, aligned_end, nbytes)` chain from token 0."""
        qkey, s_tok, stored_p, aligned_p, nbytes, p_b16 = deepest
        if s_tok == 0:
            return [(qkey, 0, stored_p, aligned_p, nbytes)]
        chain_rev = [(qkey, s_tok, stored_p, aligned_p, nbytes)]
        cur_start = s_tok
        cur_pb16 = p_b16
        guard = 0
        while cur_start > 0 and guard < 4096:
            guard += 1
            if not cur_pb16:
                return None
            anc = self.meta_index.get(cur_pb16)
            if anc is None or anc[3] != cur_start:
                return None
            chain_rev.append((anc[0], anc[1], anc[2], anc[3], anc[4]))
            cur_start = anc[1]
            cur_pb16 = anc[5]
        if cur_start != 0:
            return None
        chain_rev.reverse()
        return chain_rev

    def match_prompt_chain(
        self,
        prompt_ids: Sequence[int],
        mode: str,
        block_size: int,
        mm_spans: list[tuple[str, int, int, str]] | tuple = (),
    ) -> list[tuple[str, int, int, int, int]] | None:
        """Return contiguous stored segment chain `[(qkey, start_tok, stored_p, aligned_end, nbytes), ...]`."""
        usable = len(prompt_ids) - 1
        if usable < block_size or not self.ensure_store(mode, block_size):
            return None
        if mode == "lmcache":
            if usable < kv_store.LMCACHE_CHUNK:
                return None
            max_lmc = (usable // kv_store.LMCACHE_CHUNK) * kv_store.LMCACHE_CHUNK
            aug_ids = (
                kv_store.mm_augmented_token_ids(prompt_ids, mm_spans, max_tokens=max_lmc)
                if mm_spans
                else prompt_ids[:max_lmc]
            )
            digests = kv_store.rolling_block_digests(
                aug_ids, kv_store.LMCACHE_CHUNK, self.model_spec
            )
            chunks = []
            assert isinstance(self.source, kv_store.LMCacheSource)
            has_fn = getattr(self.source, "has_chunk", self.source.base.exists)
            for digest in digests:
                cfile = self.source.chunk_name(digest)
                if not has_fn(cfile):
                    break
                chunks.append(cfile)
            if not chunks:
                return None
            matched = (len(chunks) * kv_store.LMCACHE_CHUNK // block_size) * block_size
            if matched < block_size:
                return None
            vname = f"{chunks[-1]}.v"
            self.source.bind(vname, chunks)
            stored_tokens = len(chunks) * kv_store.LMCACHE_CHUNK
            return [(vname, 0, stored_tokens, matched, self.source.size(vname))]
        if not self.meta_index or self.max_stored_tokens < block_size:
            return None
        scan_len = ((min(usable, self.max_stored_tokens)) // block_size) * block_size
        if scan_len < block_size:
            return None
        eff_spec = kv_store.salted_model_id(
            self.model_spec, getattr(self, "dtype", None)
        )
        # Fast O(matched_blocks) lazy 16-token tuple trie for text queries:
        # avoids copying 15K-token prompt lists or calling numpy on join probes,
        # stopping immediately at the first 16-token block that diverges from the store.
        if not mm_spans and block_size == 16 and self.stored_b16_prefixes:
            t_key = (self.index_key, eff_spec)
            if self._trie_root is None or self._trie_key != t_key:
                base_sha = hashlib.sha256(
                    f"{eff_spec}\0".encode() if eff_spec else b""
                )
                self._trie_root = _LazyBlockTrieNode(base_sha, None)
                self._trie_key = t_key
                self._last_stop_slice = None
                self._last_stop_exact = False
                self._last_chain = None
            last_slice = getattr(self, "_last_stop_slice", None)
            if last_slice is not None:
                stop_n = len(last_slice)
                if (
                    (scan_len == stop_n if self._last_stop_exact else scan_len >= stop_n)
                    and prompt_ids[stop_n - 16 : stop_n] == last_slice[stop_n - 16 : stop_n]
                    and prompt_ids[:stop_n] == last_slice
                ):
                    return self._last_chain
            node = self._trie_root
            num_blocks = scan_len >> 4
            deepest_hit = None
            stopped_dead = False
            stop_end = scan_len
            for b_idx in range(num_blocks):
                off = b_idx << 4
                blk = tuple(prompt_ids[off : off + 16])
                nxt = node.children.get(blk, _TRIE_MISSING)
                if nxt is None:
                    stopped_dead = True
                    stop_end = off + 16
                    break
                if nxt is _TRIE_MISSING:
                    h = node.sha.copy()
                    h.update(_PACK_16I(*blk))
                    dig = h.hexdigest()[:32]
                    if dig not in self.stored_b16_prefixes:
                        node.children[blk] = None
                        stopped_dead = True
                        stop_end = off + 16
                        break
                    nxt = _LazyBlockTrieNode(h, self.meta_index.get(dig))
                    node.children[blk] = nxt
                node = nxt
                if node.hit is not None and node.hit[3] <= scan_len:
                    deepest_hit = node.hit
            res_chain = self._resolve_hit_chain(deepest_hit) if deepest_hit is not None else None
            self._last_stop_slice = prompt_ids[:stop_end]
            self._last_stop_exact = (not stopped_dead) and (scan_len < self.max_stored_tokens)
            self._last_chain = res_chain
            return res_chain

        aug_ids = (
            kv_store.mm_augmented_token_ids(prompt_ids, mm_spans, max_tokens=scan_len)
            if mm_spans
            else prompt_ids[:scan_len]
        )
        raw_bytes = np.asarray(aug_ids, dtype=np.int32).tobytes()
        ckey = (block_size, hashlib.blake2b(raw_bytes, digest_size=16).digest())
        if ckey in self._match_cache:
            cached_chain = self._match_cache[ckey]
            return (
                cached_chain
                if (cached_chain is not None and cached_chain[-1][3] <= usable)
                else None
            )
        num_blocks = len(aug_ids) // block_size
        cand_positions = [
            p for p in self.stored_block_positions if 0 <= p < num_blocks
        ]
        matched_hit = None
        if cand_positions:
            step_b = block_size * 4
            digest = hashlib.sha256(
                f"{eff_spec}\0".encode() if eff_spec else b""
            )
            prev_b = 0
            for pos in cand_positions:
                end_b = (pos + 1) * step_b
                digest.update(raw_bytes[prev_b:end_b])
                prev_b = end_b
                hit = self.meta_index.get(digest.hexdigest()[:32])
                if hit is not None and hit[3] <= scan_len:
                    matched_hit = hit
        resolved = self._resolve_hit_chain(matched_hit) if matched_hit is not None else None
        if len(self._match_cache) >= 8192:
            self._match_cache.clear()
        self._match_cache[ckey] = resolved
        return resolved

    def match_prompt(
        self,
        prompt_ids: Sequence[int],
        mode: str,
        block_size: int,
        mm_spans: list[tuple[str, int, int, str]] | tuple = (),
    ) -> tuple[str, int, int, int] | None:
        chain = self.match_prompt_chain(prompt_ids, mode, block_size, mm_spans)
        if not chain:
            return None
        last = chain[-1]
        return (last[0], last[2], last[3], sum(seg[4] for seg in chain))


_HUB = _ConnectorHub()
_IDLE_POLL_S = 0.005


def _running_prefill_s(output, prefix_end):
    """Price only uncomputed prefixes, starting before the just-scheduled step."""
    cached = output.scheduled_cached_reqs
    starts = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    starts.update((r.req_id, r.num_computed_tokens) for r in output.scheduled_new_reqs)
    return sum(
        kv_store.incremental_prefill_seconds(prefix_end[rid], int(start))
        for rid, start in starts.items()
        if rid in output.num_scheduled_tokens and rid in prefix_end and start < prefix_end[rid]
    )


def _record_rebalance(reason, decision):
    if decision and getattr(_HUB, "wave_plans", None):
        trace = _HUB.wave_plans[-1].setdefault("rebalance", [])
        if len(trace) < 16 or decision.get("demotions"):
            trace.append({"reason": reason, **decision})


def _record_fallback(reason, count=1):
    """Count abandoned load requests once, irrespective of segment count."""
    if count:
        if kv_overlap.mode() == "all":
            raise RuntimeError(f"Load All would recompute {count} requests ({reason})")
        _HUB.fallback_documents += count
        reasons = _HUB.fallback_reasons
        reasons[reason] = reasons.get(reason, 0) + count


def flush_vllm_kv_stats() -> None:
    """Flush external KV stats after a request-backend query finishes."""
    _HUB.flush_stats()


class _BaseExternalKVConnectorV1(KVConnectorBase_V1):
    """Shared vLLM V1 scheduler/worker connector mechanics for LORE and LMCache."""

    connector_mode = "lore"
    default_layerwise = False

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        os.environ.setdefault("QUAIL_KV_CLOSE_EMPTY_CACHE", "0")
        _HUB.mode = self.connector_mode
        cfg = getattr(vllm_config, "scheduler_config", None)
        self._chunk_tokens = int(getattr(cfg, "max_num_batched_tokens", 0) or 8192)
        self._block_size = int(vllm_config.cache_config.block_size)
        self._arrived_reqs: dict[str, Request] = {}
        self._pending_wave: dict[
            str,
            tuple[
                Any,
                int,
                list[tuple[str, int, int, int, int]],
                list[tuple[str, int, int, str]],
                int,
            ],
        ] = {}
        self._decided: dict[str, tuple[Any, ...]] = {}
        self._partial_pending = {}
        self._variant = os.getenv("LORE_HYBRID_VARIANT") if self.connector_mode == "lore" else None
        if self._variant:
            self._layers = int(vllm_config.model_config.hf_text_config.num_hidden_layers)
            if self._variant == "lore_cf_grid":
                from lore.vllm.hybrid_plan import warm_planner

                warm_planner()
        self._alloc_loads: dict[str, tuple[int, int, int, tuple[tuple[int, int, int], ...]]] = {}
        self._req_load_segs: dict[str, tuple[tuple[int, int, int], ...]] = {}
        # File offsets in _req_load_segs never include APC hits or virtual
        # tree edges. Those only limit the work priced by the scheduler.
        self._req_priced_start: dict[str, int] = {}
        self._req_load_stores: dict[str, tuple[str, ...]] = {}
        self._req_prereq: dict[str, str | None] = {}
        self._req_enc_s: dict[int, float] = {}
        self._anchor_group_reqs: dict[int, int] = {}
        self._anchor_suffix: dict[int, int] = {}
        self._anchor_gen_toks: dict[int, int] = {}
        self._req_store_name: dict[str, str] = {}
        self._hbm_resident_stores: set[str] = set()
        self._dump_reqs: dict[
            str, tuple[list[int], list[tuple[str, int, int, str]], int]
        ] = {}
        self._dump_blocks: dict[str, list[int]] = {}
        self._dumped_reqs: set[str] = set()
        self._dispatched: set[str] = set()
        self._active_recomputes: set[str] = set()
        self._active_loads: dict[int, str] = {}
        self._recompute_prefix_end: dict[str, int] = {}
        self._promotable: dict[str, tuple[str, int, float, int]] = {}
        self._next_rebalance = 0.0
        self._live_running_ids: set[str] = set()
        self._pass_cap = self._step_prefill = 0
        self._pending_prefill: dict[str, int] = {}
        self._step_admitted: int = 0
        self._consecutive_empty_steps: int = 0
        self._idle_read_progress = None
        self._step_waited_pf = None
        self._seen_epoch = -1
        extra_cfg = (getattr(self._kv_transfer_config, 'kv_connector_extra_config', None) or {})
        from lore.core.types import lore_env
        lw_env = (lore_env('LORE_VLLM_LAYERWISE') or '').strip().lower() in ('1', 'true', 'yes')
        lws_env = (lore_env('LORE_VLLM_LAYERWISE_SAVE') or '').strip().lower() in ('1', 'true', 'yes')
        self._layerwise_load: bool = bool(self.default_layerwise or extra_cfg.get('layerwise', False) or lw_env)
        self._layerwise_save: bool = bool(self.default_layerwise or extra_cfg.get('layerwise_save', False) or lws_env or lw_env)
        self._layer_load_events: dict[int, Any] = {}
        self._layer_load_callbacks: dict[int, Any] = {}
        self._staged_layer_dumps: dict[str, dict[int, torch.Tensor]] = {}
        self._xfer_stream: Any | None = None
        self._save_stream: Any | None = None
        self._unmatched_wave_gpu_s: float = 0.0

    def _clear_scheduler_state(self) -> None:
        self._arrived_reqs.clear()
        self._unmatched_wave_gpu_s = 0.0
        self._pending_wave.clear()
        self._decided.clear()
        getattr(self, "_partial_pending", {}).clear()
        self._alloc_loads.clear()
        self._req_load_segs = {}
        self._req_priced_start = {}
        self._req_load_stores = {}
        self._req_prereq = {}
        self._req_enc_s.clear()
        self._anchor_group_reqs = {}
        self._anchor_suffix = {}
        self._anchor_gen_toks = {}
        self._req_store_name.clear()
        self._hbm_resident_stores.clear()
        self._dump_reqs.clear()
        self._dump_blocks.clear()
        self._dumped_reqs.clear()
        self._dispatched.clear()
        self._active_recomputes.clear()
        self._active_loads.clear()
        self._recompute_prefix_end.clear()
        self._promotable = {}
        self._next_rebalance = 0.0
        self._live_running_ids.clear()
        self._step_admitted = self._pass_cap = self._step_prefill = 0
        self._pending_prefill = {}
        self._consecutive_empty_steps = 0
        self._idle_read_progress = None
        self._step_waited_pf = None

    def _sync_epoch(self) -> None:
        if self._seen_epoch != _HUB.epoch:
            self._clear_scheduler_state()
            self._seen_epoch = _HUB.epoch

    def reset_cache(self) -> bool | None:
        kv_store.flush_async_dumps(_HUB._async_dump_sink)
        kv_store.flush_async_dumps()
        self._clear_scheduler_state()
        if self.role == KVConnectorRole.SCHEDULER:
            # In vLLM V1 multiprocess EngineCore, the live _HUB resides in the
            # EngineCore child process; flush stats here before resetting epoch.
            _HUB.flush_stats()
            self._seen_epoch = _HUB.epoch
        return True

    def handle_preemptions(
        self, kv_connector_metadata: KVConnectorMetadata
    ) -> None:
        del kv_connector_metadata
        self._hbm_resident_stores.clear()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        _HUB.configure_worker(kv_caches, self._block_size)

    # ---- scheduler side ---------------------------------------------------
    @staticmethod
    def _effective_gen_tokens(request: Request) -> int:
        max_gen = max(1, int(getattr(request, "max_tokens", 1) or 1))
        sp = getattr(request, "sampling_params", None)
        so = getattr(sp, "structured_outputs", None) if sp is not None else None
        if so is not None and getattr(so, "choice", None):
            return min(max_gen, 2)
        return max_gen

    def _resolve_online_dump_prefix_tokens(
        self, prompt_ids: list[int]
    ) -> int | None:
        """Return reusable record prefix token count during online Pass-1 Lazy Write-Through."""
        # 1) Multimodal ALIGN_PAD_TEXT marker subsequence (QUAIL_KV_PREFIX_END_TOKENS)
        delim_raw = lore_env("QUAIL_KV_PREFIX_END_TOKENS")
        if delim_raw:
            cache_attr = getattr(self, "_delim_cache", None)
            if cache_attr is None or cache_attr[0] != delim_raw:
                d_ids = [int(x) for x in delim_raw.split(",") if x.strip()]
                self._delim_cache = (delim_raw, d_ids)
            else:
                d_ids = cache_attr[1]
            m = len(d_ids)
            if m > 0 and len(prompt_ids) >= m:
                first_tok = d_ids[0]
                limit = len(prompt_ids) - m
                for i in range(self._block_size, limit + 1):
                    if prompt_ids[i] == first_tok and prompt_ids[i : i + m] == d_ids:
                        return i + m
        # 2) QUAIL-B scan-table prefix index (QUAIL_KV_DOC_PREFIX_INDEX)
        idx_path = lore_env("QUAIL_KV_DOC_PREFIX_INDEX")
        if idx_path and os.path.isfile(idx_path):
            try:
                mt = os.stat(idx_path).st_mtime_ns
            except OSError:
                mt = 0
            p_cache = getattr(self, "_doc_prefix_cache", None)
            if p_cache is None or p_cache[0] != (idx_path, mt):
                try:
                    with open(idx_path) as pf:
                        pdata = json.load(pf)
                    bsize = int(pdata.get("block_size", 16))
                    digs = dict(pdata.get("digests", {}))
                    pos_list = sorted(
                        {(int(v) // bsize) - 1 for v in digs.values() if int(v) >= bsize}
                    )
                    self._doc_prefix_cache = ((idx_path, mt), bsize, pos_list, digs)
                except (OSError, ValueError, TypeError):
                    self._doc_prefix_cache = None
            p_cache = getattr(self, "_doc_prefix_cache", None)
            if p_cache is not None:
                _, bsize, pos_list, digs = p_cache
                max_pos = (len(prompt_ids) // bsize) - 1
                cand_pos = [p for p in pos_list if p <= max_pos]
                if cand_pos:
                    raw_b = np.asarray(prompt_ids[: (cand_pos[-1] + 1) * bsize], dtype="<i4").tobytes()
                    step_b = bsize * 4
                    h = hashlib.sha256()
                    prev_b = 0
                    matched_len: int | None = None
                    for pos in cand_pos:
                        end_b = (pos + 1) * step_b
                        h.update(raw_b[prev_b:end_b])
                        prev_b = end_b
                        got = digs.get(h.hexdigest()[:24])
                        if got is not None:
                            matched_len = int(got)
                    if matched_len is not None:
                        return matched_len
        return None

    def _register_dump_if_needed(
        self,
        req_id: str,
        prompt_ids: list[int],
        mm_spans: list[tuple[str, int, int, str]],
    ) -> bool:
        dump_to = lore_env("QUAIL_KV_DUMP")
        if dump_to and req_id not in self._dumped_reqs:
            dump_cap = int(lore_env("QUAIL_KV_DUMP_TOKENS", "0") or 0)
            usable = max(0, len(prompt_ids) - 1)
            prefix_only = self._resolve_online_dump_prefix_tokens(prompt_ids)
            if prefix_only is not None:
                usable = min(usable, prefix_only)
            target = min(usable, dump_cap) if dump_cap > 0 else usable
            aligned_dump = kv_store.align_mm_prefix_tokens(
                target, mm_spans, self._block_size, len(prompt_ids)
            )
            if aligned_dump >= self._block_size:
                if kv_store.dump_target_has(
                    dump_to,
                    prompt_ids[:aligned_dump],
                    _HUB.model_spec,
                    self.connector_mode,
                    mm_spans,
                    kv_dtype=getattr(_HUB, "dtype", None),
                ):
                    self._dumped_reqs.add(req_id)
                    return False
                self._dump_reqs[req_id] = (prompt_ids, mm_spans, aligned_dump)
                return True
        return False

    def on_new_request(self, request: Request) -> None:
        self._sync_epoch()
        req_id = request.request_id
        if req_id not in self._decided:
            self._arrived_reqs[req_id] = request

    def _ingest_arrived_wave(
        self, first_req: Request, first_computed: int
    ) -> None:
        """Match and plan the entire arrived operator batch upfront in Step 1.

        Eliminates the empty 0-token Step-1 round-trip and LIFO queue reversal
        when `chosen_indices == empty` or when recomputes start in Step 1.
        """
        arrived = dict(self._arrived_reqs)
        self._arrived_reqs.clear()
        if first_req.request_id not in arrived and first_req.request_id not in self._decided:
            arrived[first_req.request_id] = first_req
        if not arrived:
            return

        first_pids = first_req.prompt_token_ids or ()
        shared_sys_prefix = (
            first_pids[:first_computed] if first_computed > 0 else ()
        )
        dump_active = bool(lore_env("QUAIL_KV_DUMP"))
        kv_store.apply_config_file()

        new_dump_rids: list[str] = []
        for r_id, req in arrived.items():
            if r_id in self._decided:
                continue
            t_m0 = time.perf_counter()
            raw_pids = req.prompt_token_ids or ()
            mm_spans = _extract_mm_spans(req)
            if dump_active:
                prompt_ids = list(raw_pids)
                if self._register_dump_if_needed(r_id, prompt_ids, mm_spans):
                    new_dump_rids.append(r_id)
            else:
                prompt_ids = raw_pids
            chain = _HUB.match_prompt_chain(
                prompt_ids, self.connector_mode, self._block_size, mm_spans
            )
            _HUB.dbg_match_s += time.perf_counter() - t_m0
            _HUB.dbg_match_calls += 1
            if not chain:
                if self.connector_mode == "lore" and kv_store.calibrated():
                    est_u = (
                        first_computed
                        if (
                            first_computed > 0
                            and len(prompt_ids) >= first_computed
                            and prompt_ids[:first_computed] == shared_sys_prefix
                        )
                        else 0
                    )
                    self._unmatched_wave_gpu_s = float(
                        getattr(self, "_unmatched_wave_gpu_s", 0.0)
                    ) + float(
                        kv_store.incremental_prefill_seconds(len(prompt_ids), est_u)
                    )
                self._decided[r_id] = ("recompute",)
                self._active_recomputes.add(r_id)
                continue
            store_name = chain[-1][0]
            aligned_p = chain[-1][3]
            self._req_store_name[r_id] = store_name
            est_comp = 0
            if r_id == first_req.request_id:
                est_comp = first_computed
            elif (
                first_computed > 0
                and len(prompt_ids) >= first_computed
                and prompt_ids[:first_computed] == shared_sys_prefix
            ):
                est_comp = first_computed
            # The first request has an authoritative APC result. A prior
            # allocation is only an estimate for other arrivals in this wave.
            if r_id != first_req.request_id:
                for seg_qkey, _seg_s, _seg_sp, seg_end, _seg_b in chain:
                    if seg_qkey in self._hbm_resident_stores and seg_end > est_comp:
                        est_comp = seg_end
                    elif seg_end > est_comp:
                        break
            if aligned_p <= est_comp:
                _HUB.resident_skips += 1
                self._decided[r_id] = ("recompute",)
                self._active_recomputes.add(r_id)
                continue
            rem_chain = [seg for seg in chain if seg[3] > est_comp]
            if not rem_chain:
                self._decided[r_id] = ("recompute",)
                self._active_recomputes.add(r_id)
                continue
            self._pending_wave[r_id] = (
                prompt_ids,
                est_comp,
                rem_chain,
                mm_spans,
                self._effective_gen_tokens(req),
            )

        contract_bw = (
            kv_store.dump_contract_bw_bps()
            if (
                kv_store.dump_dir()
                and not (kv_store.store_dir() or getattr(_HUB, "store_path", None))
            )
            else None
        )
        wt_bw = (
            contract_bw
            if contract_bw is not None
            else kv_store.write_through_contract_bw_bps()
        )
        if wt_bw is not None and new_dump_rids:
            lengths = [self._dump_reqs[rid][2] for rid in new_dump_rids]
            enc_s = [
                kv_store.spans_encoder_seconds(
                    self._dump_reqs[rid][1], covered_until=self._dump_reqs[rid][2]
                )
                for rid in new_dump_rids
            ]
            elem_b = int(getattr(_HUB, "elem_bytes", 2) or 2)
            raw_b = (
                elem_b * _HUB.layers * 2 * _HUB.heads * _HUB.dim
                if (_HUB.layers > 0 and _HUB.heads > 0 and _HUB.dim > 0)
                else 147456
            )
            c_name = kv_store.codec()
            if self.connector_mode == "lmcache" or c_name in ("bf16", "raw"):
                est_beta = float(raw_b)
            elif c_name == "bf16z":
                est_beta = raw_b / 1.44
            else:
                from lore.core import kv_codec

                dt_id = kv_codec.NAME_TO_DTYPE_ID.get(
                    str(getattr(_HUB, "dtype", "bfloat16")).lower(),
                    kv_codec.DTypeId.BF16,
                )
                est_beta = raw_b / kv_codec.EXPECTED_COMPRESSION_RATIO.get(dt_id, 1.0)
            keep_idx = kv_store.plan_contract_materialization(
                lengths,
                hw_bandwidth_cap_bps=wt_bw,
                contract_max_suffix_tokens=kv_store.contract_max_suffix_tokens(),
                beta_bytes_per_tok=est_beta,
                encoder_s=enc_s,
            )
            for idx, rid in enumerate(new_dump_rids):
                if idx not in keep_idx:
                    self._dump_reqs.pop(rid, None)
                    self._dumped_reqs.add(rid)

        if self._pending_wave:
            t_p0 = time.perf_counter()
            self._plan_pending_wave()
            _HUB.dbg_plan_s += time.perf_counter() - t_p0

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        self._sync_epoch()
        req_id = request.request_id
        if req_id not in self._decided and req_id not in self._arrived_reqs:
            self._arrived_reqs[req_id] = request
        if self._arrived_reqs:
            self._ingest_arrived_wave(request, num_computed_tokens)

        state = self._decided.get(req_id)
        if state is None:
            self._decided[req_id] = ("recompute",)
            self._active_recomputes.add(req_id)
            return 0, False

        kind = state[0]
        if kind == "recompute":
            # Pace *new* work only. vLLM owns chunking and previously admitted
            # requests. Always allow the first prefix, even if larger than the cap.
            cap = getattr(self, "_pass_cap", 0)
            if cap and self._active_loads:
                end = self._recompute_prefix_end.get(req_id, 0)
                cost = max(0, end - num_computed_tokens)
                if cost and self._step_prefill and self._step_prefill + cost > cap:
                    _HUB.pacing_deferrals += 1
                    return None, False
                self._pending_prefill[req_id] = cost
            # vLLM may admit this request immediately after we return.
            getattr(self, "_promotable", {}).pop(req_id, None)
            st_name = self._req_store_name.get(req_id)
            if st_name:
                self._hbm_resident_stores.add(st_name)
            return 0, False
        if kind == "partial":
            return max(0, state[2] - num_computed_tokens), False
        if kind == "follow":
            primary_id = state[1]
            if primary_id in self._dispatched or (
                self._consecutive_empty_steps >= 4
                and primary_id not in self._live_running_ids
                and primary_id not in self._active_loads.values()
            ):
                self._decided[req_id] = ("recompute",)
                return 0, False
            return None, False

        # kind == "load": (kind, anchor, aligned_tokens)
        _, anchor, aligned_tokens = state
        req_prereq = self.__dict__.setdefault("_req_prereq", {})
        req_load_segs = self.__dict__.setdefault("_req_load_segs", {})
        prereq_id = req_prereq.get(req_id)
        if prereq_id is not None and prereq_id not in self._dispatched:
            if (
                getattr(self, "_consecutive_empty_steps", 0) >= 4
                and prereq_id not in self._live_running_ids
                and prereq_id not in self._active_loads.values()
            ):
                req_prereq[req_id] = None
            else:
                return None, False
        load_segs = req_load_segs.get(req_id) or ((anchor, 0, aligned_tokens),)
        seg_anchors = [s[0] for s in load_segs]
        first_seg_start = self._req_priced_start.get(req_id, load_segs[0][1])
        if any(a_s not in self._active_loads for a_s in seg_anchors):
            # Already dispatched/consumed (e.g., request later preempted or chunked).
            for a_s in seg_anchors:
                self._active_loads.pop(a_s, None)
            self._decided[req_id] = ("recompute",)
            self._active_recomputes.add(req_id)
            return 0, False
        pf = _HUB.anchor_pf.get(anchor)
        if (
            pf is None
            or aligned_tokens <= num_computed_tokens
            or num_computed_tokens < first_seg_start
        ):
            if pf is not None:
                for a_s in seg_anchors:
                    pf.claim(a_s)
            for a_s in seg_anchors:
                self._active_loads.pop(a_s, None)
            self._decided[req_id] = ("recompute",)
            self._dispatched.add(req_id)
            if aligned_tokens <= num_computed_tokens:
                _HUB.redundant_loads += len(seg_anchors)
                for st_n in self._req_load_stores.get(req_id, ()):
                    self._hbm_resident_stores.add(st_n)
            else:
                self._active_recomputes.add(req_id)
                _record_fallback("missing_prefetcher" if pf is None else "prefix_shortfall")
            return 0, False

        # Never stall the CPU scheduler thread if recomputes or live GPU requests run.
        # If >=2 consecutive steps scheduled 0 tokens, no recompute in waiting could run,
        # so do not treat _active_recomputes as keeping the GPU busy.
        gpu_busy_now = bool(
            (self._active_recomputes and self._consecutive_empty_steps < 2)
            or self._pending_wave
            or self._live_running_ids
            or self._step_admitted > 0
        )
        naive_overlap = lore_env("QUAIL_KV_NAIVE_OVERLAP", "0") == "1"
        ready_request = all(a in pf.ready or a in pf.uploaded for a in seg_anchors)
        if ready_request and (gpu_busy_now or naive_overlap or self.connector_mode != "lore"
                              or not getattr(pf, "reading", None) or pf.full()):
            return aligned_tokens - num_computed_tokens, False

        if (gpu_busy_now and not naive_overlap) or (naive_overlap and self._alloc_loads):
            return None, False

        # vLLM can visit the entire queue in a single scheduler step. A
        # first-arrival timeout covers all anchors of this prefetcher. Do not
        # poll it again per request, but admit newly completed chains now.
        if (getattr(self, "_step_waited_pf", None) is pf
                and not pf.closed and (pf.reading or pf._uploading)):
            if pf.error is not None:
                raise pf.error
            if ready_request:
                return aligned_tokens - num_computed_tokens, False
            return None, False

        # GPU is currently idle (`gpu_busy_now == False`). Before admitting a tiny
        # 1-doc trickle from a slow tier, evaluate batch slow-tier demotion first
        # so unstarted/stalled S3 tails demote cleanly onto the idle GPU.
        if (
            not ready_request and self.connector_mode == "lore"
            and kv_store.fallback_enabled()
            and pf.slower_than_planned()
        ):
            unready_q = [
                anc
                for anc in self._active_loads
                if _HUB.anchor_pf.get(anc) is pf
                and anc not in pf.ready
                and anc not in pf.uploaded
            ]
            if unready_q:
                gen_map = getattr(self, "_anchor_gen_toks", {})
                max_unready_gen = max(
                    (int(gen_map.get(anc, 1)) for anc in unready_q),
                    default=1,
                )
                new_wave_ovh_s = kv_store.wave_setup_s() + (
                    max(0, max_unready_gen - 1) * kv_store.decode_step_s()
                    if kv_store.plan_suffix()
                    else 0.0
                )

                def _pref_fn(anc: int) -> float:
                    r_id_a = self._active_loads.get(anc, "")
                    tok_a = self._decided.get(r_id_a, ("", 0, aligned_tokens))[2]
                    start = self._req_priced_start.get(r_id_a, 0)
                    return kv_store.incremental_prefill_seconds(tok_a, start)

                decision = {}
                reb = pf.rebalance_plan(
                    remaining_gpu_s=new_wave_ovh_s,
                    withheld=set(unready_q),
                    pending_recompute=(),
                    prefill_fn=_pref_fn, trace=decision,
                    encoder_fn=lambda anc: float(self._req_enc_s.get(anc, 0.0)),
                )
                demoted = reb.get("demote") or []
                # Do not bypass the cost and in-flight guards with a second
                # single-document fallback when the joint plan rejects a move.
                _record_rebalance("slow_read", decision)
                if demoted:
                    demoted_this = False
                    for d_anc in demoted:
                        d_req_id = self._active_loads.pop(d_anc, None)
                        if d_req_id is not None:
                            pf.claim(d_anc)
                            _record_fallback("slow_read")
                            for sib_a, _, _ in getattr(self, "_req_load_segs", {}).get(d_req_id, ()):
                                if sib_a != d_anc:
                                    pf.claim(sib_a)
                                    self._active_loads.pop(sib_a, None)
                            self._decided[d_req_id] = ("recompute",)
                            self._active_recomputes.add(d_req_id)
                            self._dispatched.add(d_req_id)
                            if d_req_id == req_id:
                                demoted_this = True
                        elif d_anc in seg_anchors:
                            demoted_this = True
                    if demoted_this:
                        return 0, False
                    return None, False

        if not ready_request and any(
            all(
                (a_s in pf.ready or a_s in pf.uploaded)
                for a_s, _, _ in (getattr(self, "_req_load_segs", {}).get(r_cand) or ((anc_c, 0, 0),))
            )
            for anc_c, r_cand in self._active_loads.items()
            if _HUB.anchor_pf.get(anc_c) is pf
            and (
                getattr(self, "_req_prereq", {}).get(r_cand) is None
                or getattr(self, "_req_prereq", {}).get(r_cand) in self._dispatched
            )
        ):
            return None, False

        waiting_anchors = [
            anc for anc in self._active_loads if _HUB.anchor_pf.get(anc) is pf
        ]
        coal_target, wait_limit = 1, 0.0
        if not naive_overlap and self.connector_mode == "lore" and waiting_anchors:
            # Estimate the suffix work exposed by one ready leader. Followers
            # can use the same prefix only after the engine registers its pages.
            suffixes = getattr(self, "_anchor_suffix", {})
            groups = getattr(self, "_anchor_group_reqs", {})
            leaders = {self._active_loads[a] for a in waiting_anchors}
            planned = [self._decided[r] for r in leaders if self._decided.get(r, (None,))[0] == "load"]
            if planned:
                mean_prefix = sum(d[2] for d in planned) / len(planned)
                suffix = max(1, math.ceil(sum(
                    suffixes.get(d[1], 1) * groups.get(d[1], 1) for d in planned
                ) / len(planned)))
                target, hold_idle = kv_store.suffix_coalescing(
                    pf, mean_prefix, suffix, len(planned)
                )
                if (target > suffix and (hold_idle or getattr(pf, "reading", None))
                        and not pf.full()):
                    coal_target = min(len(planned), math.ceil(target / suffix))
                    staged = (kv_store.document_suffix_seconds(mean_prefix, suffix)
                              if kv_store.prefill_coefficients() is not None else 0.0)
                    wait_limit = kv_store.suffix_wait_s(pf, staged_gpu_s=staged)
                    if not hold_idle:
                        wait_limit = min(wait_limit, 0.35 * (kv_store.pass_host_s() or 0.0))
        # Yield to the scheduler even if no segment has arrived. Otherwise
        # the idle guard never runs when the very first read stops progressing.
        first_timeout = None
        if self.connector_mode == "lore" and not naive_overlap:
            first_timeout = 0.0 if self._consecutive_empty_steps >= 8 else _IDLE_POLL_S
        t_w0 = time.perf_counter()
        ready_now = pf.wait_ready(
            waiting_anchors or seg_anchors,
            block=True,
            min_ready=max(coal_target, len(seg_anchors)),
            coalesce_s=wait_limit if coal_target > 1 else 0.0,
            first_timeout_s=first_timeout,
        )
        _HUB.dbg_wait_ready_s += time.perf_counter() - t_w0
        if ready_now is None:
            self._step_waited_pf = pf
            return None, False
        if all((a_s in ready_now or a_s in pf.ready or a_s in pf.uploaded) for a_s in seg_anchors):
            return aligned_tokens - num_computed_tokens, False
        if not ready_now:
            _record_fallback("no_pending_read")
            for a_s in seg_anchors:
                pf.claim(a_s)
                self._active_loads.pop(a_s, None)
            self._decided[req_id] = ("recompute",)
            self._active_recomputes.add(req_id)
            self._dispatched.add(req_id)
            return 0, False
        return None, False

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        self._step_admitted += 1
        req_id = request.request_id
        if getattr(self, "_pending_prefill", None):
            self._step_prefill += self._pending_prefill.pop(req_id, 0)
        state = self._decided.get(req_id)
        if state and state[0] == "partial":
            from lore.vllm.hybrid_plan import Hit

            _, row, end, path = state
            if num_external_tokens > 0:
                start = end - int(num_external_tokens)
                pages = tuple(blocks.get_block_ids()[0][:end // self._block_size])
                hit = Hit(req_id, path, pages, start, end, 0)
                cuts = tuple(max(start, k) for k in row)
                self._partial_pending[req_id] = (hit, cuts, request.mm_features)
            self._dispatched.add(req_id)
            self._hbm_resident_stores.add(path)
            return
        if num_external_tokens > 0 and state is not None and state[0] == "load":
            _, anchor, aligned_tokens = state
            start_token = aligned_tokens - int(num_external_tokens)
            if start_token < 0:
                raise ValueError("External KV allocation exceeds the matched prefix")
            load_segs = getattr(self, "_req_load_segs", {}).get(req_id) or ((anchor, 0, aligned_tokens),)
            self._alloc_loads[req_id] = (anchor, start_token, aligned_tokens, load_segs)
            # vLLM allocate_slots(delay_cache_blocks=False) already registered
            # the restored blocks in BlockPool APC, so sibling join/tree followers
            # can immediately hit local APC in this exact step!
            self._dispatched.add(req_id)
            for st_n in getattr(self, "_req_load_stores", {}).get(req_id, ()):
                self._hbm_resident_stores.add(st_n)
            st_name = self._req_store_name.get(req_id)
            if st_name:
                self._hbm_resident_stores.add(st_name)

    def _plan_pending_wave(self) -> None:
        if not self._pending_wave:
            return
        # As in Quail, a required calibration cannot silently degrade to load-all.
        if self.connector_mode == "lore" and kv_store.plan_mode() != "all":
            kv_store.require_profile()
        wave = dict(self._pending_wave)
        self._pending_wave.clear()
        primaries: list[tuple[str, str, int, int, int, int, float]] = []
        payload_origins: list[int] = []
        primary_sfx_s: list[float] = []
        primary_req_cnt: list[int] = []
        primary_foll_toks: list[int] = []
        primary_gen_tok: list[int] = []
        primary_b16_chains: list[list[str]] = []
        explicit_parent: dict[int, int] = {}
        seen_names: dict[str, int] = {}
        req_chain_pidxs: dict[str, list[int]] = {}
        req_total_len: dict[str, int] = {}
        max_gen_wave = 1
        plan_sfx = kv_store.plan_suffix()
        is_cal = self.connector_mode == "lore" and kv_store.calibrated()
        use_tree_plan = kv_store.tree_plan_enabled()

        for req_id, (prompt_ids, computed, rem_chain, mm_spans, gen_toks) in wave.items():
            g_tok = int(gen_toks)
            max_gen_wave = max(max_gen_wave, g_tok)
            aligned_p = rem_chain[-1][3]
            req_total_len[req_id] = len(prompt_ids)
            sfx_tokens = max(1, len(prompt_ids) - aligned_p)
            req_sfx_s = (
                kv_store.suffix_seconds(aligned_p, sfx_tokens)
                if (is_cal and plan_sfx)
                else 0.0
            )
            p_chain: list[int] = []
            prev_pidx: int | None = None
            for seg_pos, (seg_qkey, seg_start, seg_stored_p, seg_end, seg_bytes) in enumerate(rem_chain):
                is_terminal = seg_pos == len(rem_chain) - 1
                p_idx = seen_names.get(seg_qkey)
                if p_idx is None:
                    p_idx = len(primaries)
                    seen_names[seg_qkey] = p_idx
                    # Store the on-disk origin before discounting local hits.
                    # An inferred parent can later change primaries[i][5].
                    payload_origins.append(int(seg_start))
                    eff_start = max(int(computed), int(seg_start))
                    enc_saved_s = kv_store.spans_encoder_seconds(
                        mm_spans, covered_until=seg_end, already_computed=eff_start
                    )
                    primaries.append(
                        (
                            req_id,
                            seg_qkey,
                            seg_stored_p,
                            seg_end,
                            seg_bytes,
                            eff_start,
                            enc_saved_s,
                        )
                    )
                    primary_sfx_s.append(req_sfx_s if is_terminal else 0.0)
                    primary_req_cnt.append(1 if is_terminal else 0)
                    primary_foll_toks.append(0)
                    primary_gen_tok.append(g_tok)
                    if (
                        use_tree_plan
                        and not _HUB.has_delta_segments
                        and seg_start == 0
                        and seg_end >= self._block_size
                    ):
                        aug_p = (
                            kv_store.mm_augmented_token_ids(prompt_ids[:seg_end], mm_spans)
                            if mm_spans
                            else prompt_ids[:seg_end]
                        )
                        primary_b16_chains.append(
                            kv_store.rolling_block_digests(
                                aug_p, self._block_size, _HUB.model_spec
                            )
                        )
                    else:
                        primary_b16_chains.append([])
                else:
                    if is_terminal:
                        primary_sfx_s[p_idx] += req_sfx_s
                        if primary_req_cnt[p_idx] >= 1:
                            primary_foll_toks[p_idx] += len(prompt_ids)
                        primary_req_cnt[p_idx] += 1
                    primary_gen_tok[p_idx] = max(primary_gen_tok[p_idx], g_tok)
                if prev_pidx is not None and p_idx not in explicit_parent and prev_pidx != p_idx:
                    explicit_parent[p_idx] = prev_pidx
                prev_pidx = p_idx
                p_chain.append(p_idx)
            req_chain_pidxs[req_id] = p_chain

        if not primaries:
            return

        partial = {}
        buffer_order = None

        if self.connector_mode == "lmcache" or kv_store.plan_mode() in (
            "fraction",
            "all",
        ):
            chosen_indices = set(range(len(primaries)))
        elif not kv_store.calibrated():
            chosen_indices = set(range(len(primaries)))
        else:
            prof_ovh = kv_store.restore_overhead_s()
            fused_on = lore_env("QUAIL_KV_FUSED_SCATTER", "1") != "0"
            default_ovh = 0.00025 if fused_on else 0.0045
            launch_overhead_s = (
                max(prof_ovh, 8e-5)
                if (prof_ovh > 0 and fused_on)
                else max(prof_ovh, default_ovh)
            )
            t_dec_s = kv_store.decode_us() * 1e-6
            n_prim = len(primaries)
            # First detect any cross-row 16-token prefix-tree edges among flat primaries
            # so marginal prefill savings never double-count shared prefix tokens.
            prim_parent: dict[int, int] = dict(explicit_parent)
            if use_tree_plan and not prim_parent and n_prim > 1:
                full_digest_to_prim: dict[str, int] = {}
                for idx_p in range(n_prim):
                    ch = primary_b16_chains[idx_p]
                    if ch and ch[-1] not in full_digest_to_prim:
                        full_digest_to_prim[ch[-1]] = idx_p
                for idx_p in range(n_prim):
                    ch = primary_b16_chains[idx_p]
                    for k_blk in range(len(ch) - 2, -1, -1):
                        anc = full_digest_to_prim.get(ch[k_blk])
                        if anc is not None and anc != idx_p:
                            prim_parent[idx_p] = anc
                            eff_sh = max(primaries[idx_p][5], (k_blk + 1) * self._block_size)
                            if eff_sh < primaries[idx_p][3]:
                                r0, sn0, sp0, ap0, nb0, _, es0 = primaries[idx_p]
                                primaries[idx_p] = (r0, sn0, sp0, ap0, nb0, eff_sh, es0)
                            break
            p_costs = [
                kv_store.incremental_prefill_seconds(
                    primaries[i][3], primaries[i][5]
                )
                + primaries[i][6]
                for i in range(n_prim)
            ]
            g_costs = [
                max(0, primaries[i][3] - primaries[i][5]) * t_dec_s
                + launch_overhead_s
                + (
                    (primary_foll_toks[i] // max(1, self._block_size)) * 3.0e-6
                    if primary_foll_toks[i] > 0
                    else 0.0
                )
                for i in range(n_prim)
            ]
            # Keep any ancestor segment that has children so Tree-DP can price
            # shared roots jointly with their descendants (§5.3 Eq. 7).
            has_child_prim = set(prim_parent.values())
            eligible = [
                i for i in range(n_prim) if (p_costs[i] > g_costs[i] or i in has_child_prim)
            ]
            lengths = [primaries[i][3] for i in range(n_prim)]
            assert _HUB.store_path is not None
            model = kv_store.read_model(_HUB.store_path)
            cache = getattr(_HUB.source, "cache", None)
            tiers: dict[int, str] | None = None
            models: dict[str, dict[str, Any]] | None = None
            if cache is not None:
                if eligible:
                    cache.note_requests(
                        [
                            (primaries[i][1], lengths[i], primaries[i][6])
                            for i in eligible
                        ]
                    )
                models = {
                    "s3": model,
                    "ssd": kv_store.ssd_model(writing_active=cache.writing_active()),
                }
                tiers = {
                    i: _HUB.source.tier(primaries[i][1])
                    for i in range(n_prim)
                }

            eff_models = models or {"store": model}
            default_tier = next(iter(eff_models))
            assignment: dict[int, str] = {}

            # Price engine-specific costs here. The selector, tree bundles,
            # tier assignment and materialization horizon are shared with Quail.
            policy = kv_store.kv_policy.selector()
            stats_path = lore_env("QUAIL_KV_STATS")
            warmup = bool(stats_path and os.path.exists(f"{stats_path}.warmup"))
            if policy != "native" and cache is not None and not warmup:
                raise ValueError("KV selection requires one storage tier")
            sizes = {i: p[4] for i, p in enumerate(primaries)}
            parents = [prim_parent.get(i) for i in range(n_prim)]
            fixed = float(getattr(self, "_unmatched_wave_gpu_s", 0.0)) + sum(primary_sfx_s)
            if plan_sfx:
                fixed += max(0, max_gen_wave - 1) * kv_store.decode_step_s()
            setup = (kv_store.wave_setup_s()
                     if _HUB.prefetcher is None or _HUB.prefetcher.closed else 0.0)
            trace: dict[str, Any] = {}
            if warmup:
                chosen_indices = {0}
                assignment = {0: default_tier}
            else:
                prior = None
                variant = getattr(self, "_variant", None)
                if policy in ("native", "guarded") and variant not in ("lore_cf_doc", "lore_cf_grid"):
                    prior = kv_store.cost_plan(
                        lengths, range(n_prim), sizes, model, tiers=tiers, models=models,
                        assignment=assignment, suffix_s=fixed, parent=parents,
                        shared_tokens=[p[5] for p in primaries],
                        encoder_s=[p[6] for p in primaries], restore_costs=g_costs,
                        makespan_out=trace,
                    )
                if variant:
                    from lore.vllm.hybrid_variants import choose

                    if cache is not None or policy != "native" or _HUB.has_delta_segments:
                        raise ValueError("This planner comparison requires a flat local LORE store")
                    def order(chosen):
                        return kv_store.prefetch_order(
                            sorted(chosen), [i for i in range(n_prim) if i not in chosen],
                            parents, lengths, _HUB.source, lambda i: primaries[i][1],
                            shared=bool(explicit_parent),
                        )

                    chosen_indices, partial = choose(
                        variant, primaries, wave, parents, fixed, p_costs, g_costs,
                        model, prior, trace, self._layers, self._block_size, order,
                    )
                elif policy == "native":
                    chosen_indices = set(prior or ())
                    if (
                        self.connector_mode == "lore"
                        and kv_store.overlap_enabled()
                        and not warmup
                        and model.get("agg_Bps", 0) > 0
                    ):
                        snapshot = time.perf_counter()
                        win = kv_store.overlap_window(
                            torch,
                            "vllm",
                            list(sizes.values()),
                            model,
                            getattr(self, "_chunk_tokens", 8192),
                            source=_HUB.source,
                            prefetcher=_HUB.prefetcher,
                            local_names={i: primaries[i][1] for i in sizes},
                            pending_costs={
                                a: launch_overhead_s + (end - start) * t_dec_s
                                for rid in set(self._active_loads.values())
                                for a, start, end in self._req_load_segs.get(rid, ())
                                if a in self._active_loads
                            },
                            tier_jobs=kv_store.overlap_tiers(sizes, tiers, models, assignment),
                        )
                        ordered, detail = kv_overlap.choose(
                            lengths,
                            sizes,
                            dict(enumerate(p_costs)),
                            g_costs,
                            chosen_indices,
                            fixed,
                            win,
                            parents=parents,
                            shared=[p[5] for p in primaries],
                            force_all=kv_overlap.mode() == "all",
                        )
                        detail["snapshot_s"] = snapshot
                        detail["elapsed_gap_s"] = (
                            _HUB.prefetcher.read_gap_seconds() if _HUB.prefetcher is not None else 0.0
                        )
                        if win.schedule and not any(p is not None for p in parents):
                            buffer_order = ordered
                        chosen_indices = set(ordered)
                        if tiers is not None:
                            for i in ordered:
                                assignment.setdefault(i, tiers[i])
                        trace.update(overlap=detail, before_overlap=len(prior or ()))
                        trace.update({k: detail[k] for k in ("gpu_s", "io_s", "makespan_s")})
                    trace.update(
                        selector=policy,
                        chosen_count=len(chosen_indices),
                        T_lore=trace["makespan_s"],
                        candidate_s=trace["makespan_s"],
                    )
                    if os.environ.get("QUAIL_KV_TRACE_PLAN") == "1":
                        trace["chosen_ids"] = [primaries[i][1] for i in sorted(chosen_indices)]
                else:
                    batch = kv_store.kv_policy.Batch.price(p_costs, g_costs, list(sizes.values()), parents)
                    chosen_indices, trace = kv_store.select_batch(
                        batch, range(n_prim), fixed + kv_store.decode_seconds(), model, sizes,
                        ids=[p[1] for p in primaries], prior=prior, setup_s=setup,
                    )
                trace.update(scope="wave_before_reads", overlap_mode=kv_overlap.mode(), price_source="matched_segments",
                             requests=len(wave), fixed_tail_s=fixed,
                             excluded_prefix_tokens=sum(p[5] for p in primaries))
                _HUB.wave_plans.append(trace)
            if cache is not None:
                _HUB.source.prefer = {
                    primaries[i][1]: t for i, t in assignment.items() if i in chosen_indices
                }

        # Enforce ancestor closure on chosen_indices whenever tree edges exist
        _tree_par_map = locals().get("prim_parent") or {}
        if _tree_par_map and chosen_indices:
            valid_chosen: set[int] = set()
            for idx_c in list(chosen_indices):
                cur_p = idx_c
                chain_ok = True
                hops = 0
                while cur_p is not None and hops <= len(primaries):
                    if cur_p not in chosen_indices:
                        chain_ok = False
                        break
                    cur_p = _tree_par_map.get(cur_p)
                    hops += 1
                if chain_ok:
                    valid_chosen.add(idx_c)
            chosen_indices = valid_chosen

        dependent = set(explicit_parent.values())
        # Group wave requests by their deepest chosen segment `top_pidx`
        reqs_by_top: dict[int, list[tuple[int, int, str, list[int]]]] = {}
        for r_id, p_chain in req_chain_pidxs.items():
            top_pos = -1
            for pos_c, p_idx in enumerate(p_chain):
                if p_idx in chosen_indices:
                    top_pos = pos_c
                else:
                    break
            if top_pos < 0:
                self._decided[r_id] = ("recompute",)
                self._active_recomputes.add(r_id)
                self._recompute_prefix_end[r_id] = primaries[p_chain[-1]][3]
                # Only a whole, independent segment can change admission after
                # planning. Never split a dependency or duplicate a sibling read.
                i = p_chain[-1]
                if (len(p_chain) == 1 and primaries[i][5] == 0 and primary_req_cnt[i] == 1
                        and i not in dependent and self.connector_mode == "lore"
                        and kv_store.fallback_mode() == 1):
                    _, name, _, end, _, _, enc = primaries[i]
                    self.__dict__.setdefault("_promotable", {})[r_id] = (name, end, enc, primary_gen_tok[i])
            else:
                top_p = p_chain[top_pos]
                is_exact_end = 0 if (top_pos == len(p_chain) - 1) else 1
                reqs_by_top.setdefault(top_p, []).append(
                    (is_exact_end, req_total_len.get(r_id, 0), r_id, p_chain[: top_pos + 1])
                )

        if not reqs_by_top:
            for f_req_id, st in list(self._decided.items()):
                if st and st[0] == "follow":
                    self._decided[f_req_id] = ("recompute",)
            return

        # Elect exactly one leader request per inhabited `top_pidx`
        leader_of_top: dict[int, tuple[str, list[int], int]] = {}
        for top_p, grp in reqs_by_top.items():
            grp.sort(key=lambda x: (x[0], x[1]))
            lead_rid = grp[0][2]
            lead_chain = grp[0][3]
            leader_of_top[top_p] = (lead_rid, lead_chain, len(grp))
            for _, _, f_rid, _ in grp[1:]:
                self._decided[f_rid] = ("follow", lead_rid)

        load_plan: list[tuple[int, str]] = []
        ordered_tops = kv_store.prefetch_order(
            list(leader_of_top),
            [chain[-1] for chain in req_chain_pidxs.values()
             if chain and chain[-1] not in chosen_indices],
            [explicit_parent.get(i) for i in range(len(primaries))],
            [item[3] for item in primaries], _HUB.source,
            lambda i: primaries[i][1], shared=bool(explicit_parent),
        )

        if (buffer_order is not None and set(buffer_order) == set(ordered_tops)
                and buffer_order != ordered_tops):
            ordered_tops = buffer_order
            if _HUB.wave_plans:
                _HUB.wave_plans[-1]["overlap_read_order"] = list(ordered_tops)
        # A sibling can own the common ancestor even when no request ends there.
        owner: dict[int, str] = {}
        for top_p in ordered_tops:
            lead_rid, lead_chain, grp_cnt = leader_of_top[top_p]
            if top_p in partial:
                if len(lead_chain) != 1:
                    raise ValueError("Cannot split a dependent LORE segment")
                _, path, _, end, *_ = primaries[top_p]
                self._decided[lead_rid] = ("partial", partial[top_p], end, path)
                continue
            split_pos = 0
            prereq_rid: str | None = None
            for pos_a in range(len(lead_chain) - 2, -1, -1):
                anc_p = lead_chain[pos_a]
                if anc_p in owner:
                    prereq_rid = owner[anc_p]
                    split_pos = pos_a + 1
                    break
            owned_pidxs = lead_chain[split_pos:]
            seg_tuples: list[tuple[int, int, int]] = []
            seg_stores: list[str] = []
            tot_enc_s = 0.0
            max_g_tok = 1
            for p_i in owned_pidxs:
                owner[p_i] = lead_rid
                _, s_name, _, s_end, _, _, s_enc = primaries[p_i]
                anc_id = _HUB.next_anchor
                _HUB.next_anchor += 1
                seg_tuples.append((anc_id, payload_origins[p_i], s_end))
                seg_stores.append(s_name)
                tot_enc_s += s_enc
                max_g_tok = max(max_g_tok, primary_gen_tok[p_i])
                self._req_enc_s[anc_id] = s_enc
                if hasattr(self, "_anchor_group_reqs"):
                    self._anchor_group_reqs[anc_id] = grp_cnt
                self.__dict__.setdefault("_anchor_suffix", {})[anc_id] = max(
                    1, req_total_len[lead_rid] - primaries[top_p][3]
                )
                if hasattr(self, "_anchor_gen_toks"):
                    self._anchor_gen_toks[anc_id] = primary_gen_tok[p_i]
                self._active_loads[anc_id] = lead_rid
                load_plan.append((anc_id, s_name))
            head_anc = seg_tuples[-1][0]
            aligned_end = seg_tuples[-1][2]
            self._req_priced_start[lead_rid] = primaries[owned_pidxs[0]][5]
            self.__dict__.setdefault("_req_load_segs", {})[lead_rid] = tuple(seg_tuples)
            self.__dict__.setdefault("_req_load_stores", {})[lead_rid] = tuple(seg_stores)
            self.__dict__.setdefault("_req_prereq", {})[lead_rid] = prereq_rid
            self._decided[lead_rid] = ("load", head_anc, aligned_end)

        if _HUB.wave_plans:
            _HUB.wave_plans[-1].update(
                planned_reads=len(load_plan),
                distinct_reads=len({name for _, name in load_plan}),
            )
        if load_plan and _HUB.source is not None:
            if _HUB.prefetcher is not None and not _HUB.prefetcher.closed:
                pf = _HUB.prefetcher
                pf.append_plan(load_plan)
            else:
                pf = kv_store.Prefetcher(
                    torch,
                    load_plan,
                    _HUB.source,
                    planned=len(load_plan),
                    persistent=True,
                    parent_links=getattr(_HUB, "parent_links", None) if _HUB.mode == "lore" else None,
                )
                _HUB.prefetcher = pf
            for anchor, _ in load_plan:
                _HUB.anchor_pf[anchor] = pf
            if (is_cal and kv_store.pass_cap_enabled()
                    and kv_store.kv_policy.selector() == "native"
                    and lore_env("QUAIL_KV_NAIVE_OVERLAP", "0") != "1"
                    and hasattr(pf, "safe_buffer_seconds")):
                self._pass_cap = _prefill_admission_cap(pf, primaries, chosen_indices)
                if kv_overlap.mode() == "auto" and self._pass_cap:
                    # vLLM controls running requests. Limit only the next group of starts.
                    self._pass_cap = min(self._pass_cap, getattr(self, "_chunk_tokens", 8192))
                if _HUB.wave_plans:
                    _HUB.wave_plans[-1]["eoq_pass_cap"] = self._pass_cap

    def _demote_pending(self, pf, scheduled, running_s=0.0) -> None:
        """Reprice pending, independently owned loads before vLLM allocates blocks."""
        protected = set(self._req_prereq.values()) | set(self._alloc_loads)
        costs = {}
        for anchor, rid in self._active_loads.items():
            if (rid in scheduled or rid in self._dispatched or rid in protected
                    or rid in self._live_running_ids or self._req_prereq.get(rid) is not None
                    or self._anchor_group_reqs.get(anchor, 1) > 1
                    or _HUB.anchor_pf.get(anchor) is not pf):
                continue
            chain = self._req_load_segs.get(rid, ())
            if len(chain) != 1 or chain[0][0] != anchor:
                continue
            _, start, end = chain[0]
            priced_start = getattr(self, "_req_priced_start", {}).get(rid, start)
            costs[anchor] = kv_store.incremental_prefill_seconds(end, priced_start)
        if not costs:
            return
        remaining = running_s + sum(
            kv_store.prefill_seconds(row[1]) + row[2] for row in self._promotable.values()
        )
        remaining += sum(kv_store.restore_overhead_s() + kv_store.decode_us() * 1e-6
                         * self._req_load_segs[self._active_loads[a]][0][2] for a in costs)
        decision = {}
        plan = pf.rebalance_plan(
            remaining_gpu_s=remaining, withheld=set(costs), pending_recompute=(), trace=decision,
            prefill_fn=costs.__getitem__, encoder_fn=lambda a: self._req_enc_s.get(a, 0.0),
        )
        _record_rebalance("early_demote", decision)
        for a in plan["demote"]:
            if a not in costs or a in pf.ready or a in pf.uploaded:
                continue
            rid = self._active_loads.pop(a)
            pf.claim(a)
            self._decided[rid] = ("recompute",)
            self._active_recomputes.add(rid)
            self._req_load_segs.pop(rid, None)
            getattr(self, "_req_priced_start", {}).pop(rid, None)
            self._req_load_stores.pop(rid, None)
            _record_fallback("early_demotion")
            if _HUB.wave_plans:
                trace = _HUB.wave_plans[-1]
                trace["early_demotions"] = trace.get("early_demotions", 0) + 1

    def _promote_pending(self, scheduler_output) -> None:
        scheduled = set(scheduler_output.num_scheduled_tokens) | set(scheduler_output.finished_req_ids)
        pending = self._promotable
        for rid in scheduled:
            pending.pop(rid, None)
        now = time.perf_counter()
        pf = _HUB.prefetcher
        if (now < getattr(self, "_next_rebalance", 0.0) or pf is None or pf.closed
                or now - getattr(pf, "_wave_started", pf.started) < 0.5
                or kv_store.fallback_mode() != 1):
            return
        self._next_rebalance = now + 0.25
        _, _, slow, fast = kv_store.rebalance_rates(
            pf, withheld=self._active_loads, pending=pending
        )
        if not (slow or fast):
            return
        # This hook runs *before* the scheduled GPU step. Scheduled requests
        # have left the waiting pool, but their prefill chunks are still due.
        running_s = _running_prefill_s(scheduler_output, self._recompute_prefix_end)
        if slow:
            self._demote_pending(pf, scheduled, running_s)
        if not fast or not pending:
            return
        used = set(self._hbm_resident_stores)
        used.update(name for stores in self._req_load_stores.values() for name in stores)
        choices = {}
        for rid, (name, end, enc, gen) in pending.items():
            if (rid in self._dispatched or rid not in self._active_recomputes
                    or name in used or self._decided.get(rid) != ("recompute",)):
                continue
            used.add(name)
            anchor = _HUB.next_anchor + len(choices)
            choices[anchor] = (rid, name, end, enc, gen)
        if not choices:
            return
        costs = {a: kv_store.prefill_seconds(row[2]) for a, row in choices.items()}
        result = pf.rebalance_plan(
            remaining_gpu_s=running_s + sum(costs[a] + row[3] for a, row in choices.items()),
            withheld=set(), pending_recompute=[(a, row[1]) for a, row in choices.items()],
            prefill_fn=costs.__getitem__, encoder_fn=lambda a: choices[a][3],
        )
        accepted = pf.promote(result["promote"]) if result["promote"] else []
        if accepted:
            _HUB.next_anchor += len(choices)
        for a in accepted:
            rid, name, end, enc, gen = choices[a]
            pending.pop(rid)
            self._active_recomputes.discard(rid)
            self._recompute_prefix_end.pop(rid, None)
            self._decided[rid] = ("load", a, end)
            self._active_loads[a] = rid
            self._req_load_segs[rid] = ((a, 0, end),)
            self._req_load_stores[rid] = (name,)
            self._req_prereq[rid] = None
            self._req_enc_s[a] = enc
            self.__dict__.setdefault("_anchor_group_reqs", {})[a] = 1
            self.__dict__.setdefault("_anchor_gen_toks", {})[a] = gen
            _HUB.anchor_pf[a] = pf
        if accepted and _HUB.wave_plans:
            trace = _HUB.wave_plans[-1]
            trace["promotions"] = trace.get("promotions", 0) + len(accepted)

    def _idle_load_stalled(self) -> bool:
        """Distinguish a partial chain still arriving from a stuck scheduler.

        Called only after eight empty scheduler steps. A ready segment can
        make wait_ready return immediately even though no whole request can
        run. Give the reader a bounded opportunity to finish, and retain the
        64-step escape for a stuck scheduler. Active I/O also gets the
        shared no-progress interval before its requests can be cancelled.
        """
        step = self._consecutive_empty_steps
        pf = _HUB.prefetcher
        if (self.connector_mode != "lore" or not self._active_loads or pf is None
                or lore_env("QUAIL_KV_NAIVE_OVERLAP", "0") == "1"):
            return step >= 64

        with pf.cv:
            if pf.error is not None:
                raise pf.error
            # Do not delay a leader whose entire chain is available.
            missing = self._active_loads.keys() - pf.ready.keys() - pf.uploaded.keys()
            incomplete = {self._active_loads[a] for a in missing}
            waiting = (not pf.closed and (pf.reading or pf._uploading)
                       and all(r in incomplete for r in self._active_loads.values()))
            if waiting:
                start = time.perf_counter()
                pf.cv.wait_for(
                    lambda: pf.closed or pf.error is not None
                    or any(a in pf.ready or a in pf.uploaded for a in missing),
                    timeout=_IDLE_POLL_S,
                )
                _HUB.idle_io_wait_s += time.perf_counter() - start
                _HUB.idle_io_waits += 1
            if pf.error is not None:
                raise pf.error
            marker = (pf.read_bytes, pf.last_ready_at)
            now = time.perf_counter()
        previous, last_step, last_time = self._idle_read_progress or (marker, 0, now)
        if marker != previous:
            last_step, last_time = step, now
            _HUB.idle_io_progress += 1
        self._idle_read_progress = (marker, last_step, last_time)
        if step - last_step < 64:
            return False
        return not waiting or now - last_time >= kv_store.io_stall_seconds(pf.model)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        self._sync_epoch()
        self._step_admitted = self._step_prefill = 0
        self._step_waited_pf = None
        if getattr(self, "_pending_prefill", None):
            self._pending_prefill.clear()
        _HUB.dbg_meta_calls += 1
        for done_id in scheduler_output.finished_req_ids:
            self._active_recomputes.discard(done_id)
            self._live_running_ids.discard(done_id)
            self._recompute_prefix_end.pop(done_id, None)
            self._dispatched.add(done_id)
        # Reconstruct exact running request set so preempted requests never linger
        # as ghost IDs in _live_running_ids.
        scheduled_now = set(scheduler_output.num_scheduled_tokens.keys())
        if scheduled_now and getattr(_HUB, "wave_plans", None):
            wave = _HUB.wave_plans[-1]
            steps = wave.setdefault("scheduled_steps", [])
            if len(steps) < 32:
                steps.append({"tokens": sum(scheduler_output.num_scheduled_tokens.values()),
                              "requests": len(scheduled_now),
                              "restores": len(self._alloc_loads)})
        self._live_running_ids = scheduled_now - set(scheduler_output.finished_req_ids)
        if (self.connector_mode == "lore" and (self._promotable or self._active_loads)
                and lore_env("QUAIL_KV_NAIVE_OVERLAP", "0") != "1"):
            self._promote_pending(scheduler_output)
        if scheduled_now:
            self._consecutive_empty_steps = 0
            self._idle_read_progress = None
        else:
            self._consecutive_empty_steps += 1
            if self._consecutive_empty_steps >= 8:
                self._active_recomputes.clear()
                for f_id, st in list(self._decided.items()):
                    if st and st[0] == "follow":
                        p_id = st[1]
                        if p_id in self._dispatched or (
                            p_id not in self._live_running_ids
                            and p_id not in self._active_loads.values()
                        ):
                            self._decided[f_id] = ("recompute",)
            if self._consecutive_empty_steps >= 8 and self._idle_load_stalled():
                cancelled = len(set(self._active_loads.values()))
                _record_fallback("idle_stall", cancelled)
                _HUB.idle_fallback_documents += cancelled
                for anc, l_req_id in list(self._active_loads.items()):
                    pf_a = _HUB.anchor_pf.get(anc)
                    if pf_a is not None:
                        pf_a.claim(anc)
                    self._active_loads.pop(anc, None)
                    self._decided[l_req_id] = ("recompute",)
                    self._dispatched.add(l_req_id)
                for f_id, st in list(self._decided.items()):
                    if st and st[0] == "follow":
                        self._decided[f_id] = ("recompute",)
        for new_req in scheduler_output.scheduled_new_reqs:
            self._live_running_ids.add(new_req.req_id)
            sched_end_new = int(new_req.num_computed_tokens) + int(
                scheduler_output.num_scheduled_tokens.get(new_req.req_id, 0)
            )
            need_p = self._recompute_prefix_end.get(new_req.req_id)
            if need_p is None or sched_end_new >= need_p:
                self._active_recomputes.discard(new_req.req_id)
                self._dispatched.add(new_req.req_id)
                self._recompute_prefix_end.pop(new_req.req_id, None)

        meta = LOREConnectorMetadata()
        for req in scheduler_output.scheduled_new_reqs:
            info = getattr(self, "_partial_pending", {}).pop(req.req_id, None)
            if info:
                hit, cuts, features = info
                if features:
                    req.mm_features = features
                meta.partial.append((hit, cuts))
        req_sched_end: dict[str, int] = {}
        for new_req in scheduler_output.scheduled_new_reqs:
            b_ids = list(new_req.block_ids[0])
            if new_req.req_id in self._dump_reqs:
                self._dump_blocks[new_req.req_id] = list(b_ids)
            req_sched_end[new_req.req_id] = int(
                new_req.num_computed_tokens
            ) + int(scheduler_output.num_scheduled_tokens.get(new_req.req_id, 0))
            spec = self._alloc_loads.pop(new_req.req_id, None)
            if spec is None:
                continue
            anchor, start_token, aligned_tokens, load_segs = spec
            for a_s, _, _ in load_segs:
                self._active_loads.pop(a_s, None)
            pages = _restore_blocks(b_ids, start_token, aligned_tokens,
                                    self._block_size, full_table=True)
            blk_tensor = torch.tensor(pages, dtype=torch.int64)
            offsets = torch.arange(0, self._block_size, dtype=torch.int64)
            slots = (
                blk_tensor.unsqueeze(1) * self._block_size + offsets.unsqueeze(0)
            ).reshape(-1)[: aligned_tokens - start_token]
            meta.loads.append(
                _LoadSpec(
                    anchor=anchor,
                    start_token=start_token,
                    aligned_tokens=aligned_tokens,
                    slot_mapping=slots,
                    segments=load_segs,
                )
            )

        cached_reqs = scheduler_output.scheduled_cached_reqs
        resumed_ids = getattr(cached_reqs, "resumed_req_ids", None)
        resumed_flags = getattr(cached_reqs, "resumed_from_preemption", None)
        for idx, req_id in enumerate(cached_reqs.req_ids):
            if req_id not in scheduler_output.finished_req_ids:
                self._live_running_ids.add(req_id)
            sched_end_cached = int(cached_reqs.num_computed_tokens[idx]) + int(
                scheduler_output.num_scheduled_tokens.get(req_id, 0)
            )
            need_p = self._recompute_prefix_end.get(req_id)
            if need_p is None or sched_end_cached >= need_p:
                self._active_recomputes.discard(req_id)
                self._dispatched.add(req_id)
                self._recompute_prefix_end.pop(req_id, None)
            new_blocks = cached_reqs.new_block_ids[idx]
            is_resumed = (
                (req_id in resumed_ids)
                if resumed_ids is not None
                else (bool(resumed_flags[idx]) if resumed_flags is not None else False)
            )
            if req_id in self._dump_reqs and new_blocks:
                if is_resumed:
                    self._dump_blocks[req_id] = list(new_blocks[0])
                else:
                    self._dump_blocks.setdefault(req_id, []).extend(new_blocks[0])
            req_sched_end[req_id] = int(
                cached_reqs.num_computed_tokens[idx]
            ) + int(scheduler_output.num_scheduled_tokens.get(req_id, 0))
            spec = self._alloc_loads.pop(req_id, None)
            if spec is None:
                continue
            anchor, start_token, aligned_tokens, load_segs = spec
            for a_s, _, _ in load_segs:
                self._active_loads.pop(a_s, None)
            if not new_blocks:
                raise ValueError(f"No destination blocks for scheduled LORE restore {req_id}")
            # vLLM gives a resumed request its full table, including APC pages.
            pages = _restore_blocks(list(new_blocks[0]), start_token, aligned_tokens,
                                    self._block_size, full_table=is_resumed)
            blk_tensor = torch.tensor(pages, dtype=torch.int64)
            offsets = torch.arange(0, self._block_size, dtype=torch.int64)
            slots = (
                blk_tensor.unsqueeze(1) * self._block_size + offsets.unsqueeze(0)
            ).reshape(-1)[: aligned_tokens - start_token]
            meta.loads.append(
                _LoadSpec(
                    anchor=anchor,
                    start_token=start_token,
                    aligned_tokens=aligned_tokens,
                    slot_mapping=slots,
                    segments=load_segs,
                )
            )

        if self._dump_reqs:
            for req_id in list(self._dump_reqs):
                p_ids, mm_spans, dump_tok = self._dump_reqs[req_id]
                end_tok = req_sched_end.get(req_id, 0)
                b_ids = self._dump_blocks.get(req_id)
                need_b = dump_tok // self._block_size
                if end_tok >= dump_tok and b_ids and len(b_ids) >= need_b:
                    blk_tensor = torch.tensor(b_ids[:need_b], dtype=torch.int64)
                    offsets = torch.arange(0, self._block_size, dtype=torch.int64)
                    slots = (
                        blk_tensor.unsqueeze(1) * self._block_size
                        + offsets.unsqueeze(0)
                    ).reshape(-1)[:dump_tok]
                    meta.dumps.append(
                        _DumpSpec(
                            req_id=req_id,
                            prompt_ids=p_ids[:dump_tok],
                            dump_tokens=dump_tok,
                            slot_mapping=slots,
                            mm_spans=mm_spans,
                        )
                    )
                    self._dump_reqs.pop(req_id, None)
                    self._dump_blocks.pop(req_id, None)
                    self._dumped_reqs.add(req_id)

        for done_id in scheduler_output.finished_req_ids:
            self._dump_reqs.pop(done_id, None)
            self._dump_blocks.pop(done_id, None)

        if self._pending_wave:
            t_p0 = time.perf_counter()
            self._plan_pending_wave()
            _HUB.dbg_plan_s += time.perf_counter() - t_p0
        if meta.loads:
            _HUB.dbg_load_steps += 1
        elif scheduler_output.total_num_scheduled_tokens > 0:
            _HUB.dbg_recomp_steps += 1
        else:
            _HUB.dbg_empty_steps += 1
        return meta

    # ---- worker side ------------------------------------------------------
    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        metadata = self._get_connector_metadata()
        self._ordinary_restore(metadata)
        if isinstance(metadata, LOREConnectorMetadata) and metadata.partial:
            self.partial_restore.run(forward_context, metadata.partial)

    def _ordinary_restore(self, metadata):
        if not isinstance(metadata, LOREConnectorMetadata) or not metadata.loads:
            return
        if not _HUB.layer_caches:
            raise RuntimeError("Scheduled LORE restore has no registered layer cache")
        dev = _HUB.layer_caches[0].device
        comp_stream = torch.cuda.current_stream(dev)
        work_stream = kv_store.restore_stream(torch, dev)
        if work_stream is None:
            self._restore_items(metadata, dev, comp_stream)
            return
        # Only writes to recycled pages depend on the prior forward. Slot
        # mappings are built on CPU. Defend against a device mapping too.
        previous = kv_store.prior_compute_event(torch, work_stream, comp_stream)
        try:
            with torch.cuda.stream(work_stream):
                if any(item.slot_mapping.is_cuda for item in metadata.loads):
                    work_stream.wait_event(previous)
                    previous = None
                self._restore_items(metadata, dev, work_stream, previous)
        finally:
            comp_stream.wait_stream(work_stream)

    def _restore_items(self, metadata, dev, work_stream, previous=None):

        active_items: list[tuple[int, int, int, torch.Tensor, Any]] = []
        for item in metadata.loads:
            n_item_slots = int(item.slot_mapping.numel())
            base_tok = int(item.start_token)
            if n_item_slots <= 0 or base_tok < 0 or base_tok + n_item_slots != item.aligned_tokens:
                raise ValueError("Incomplete LORE destination slot mapping")
            segs = item.segments or ((item.anchor, 0, item.aligned_tokens),)
            cursor = base_tok
            for seg_anc, seg_s, seg_e in segs:
                pf_s = _HUB.anchor_pf.get(seg_anc)
                if seg_s < 0 or seg_e <= seg_s:
                    raise ValueError("Invalid LORE segment interval")
                eff_s = max(base_tok, int(seg_s))
                eff_e = min(base_tok + n_item_slots, int(seg_e))
                if eff_e <= eff_s:
                    # A prefix can grow between planning and block allocation.
                    # Whole-request skips are already counted by redundant_loads.
                    if seg_e <= base_tok:
                        _HUB.covered_prefix_segments += 1
                    if pf_s is not None:
                        pf_s.claim(seg_anc)
                    continue
                if pf_s is None or eff_s != cursor:
                    raise ValueError("Missing or overlapping LORE segment in scheduled restore")
                cursor = eff_e
                sub_slots = item.slot_mapping[eff_s - base_tok : eff_e - base_tok]
                # For a full record seg_s is zero, including when APC owns
                # its first blocks. Only a stored delta has a nonzero origin.
                payload_start = eff_s - int(seg_s)
                active_items.append((seg_anc, payload_start, eff_e - eff_s, sub_slots, pf_s))
            if cursor != item.aligned_tokens:
                raise ValueError("Incomplete LORE segment coverage")
        if not active_items:
            return

        # Batch-upload all slot mappings for this step in a single H2D transfer.
        naive_overlap = lore_env("QUAIL_KV_NAIVE_OVERLAP", "0") == "1"
        trace_tl = lore_env("QUAIL_KV_TRACE_TIMELINE", "0") == "1"
        tl_ev_s = None
        tl_t0 = 0.0
        if trace_tl:
            tl_t0 = time.perf_counter()
            tl_ev_s = torch.cuda.Event(enable_timing=True)
            tl_ev_s.record(work_stream)
        slot_lens = [int(it[3].numel()) for it in active_items]
        all_slots_cpu = torch.cat([it[3] for it in active_items], dim=0)
        capacity = getattr(_HUB, "slot_capacity", None)
        if capacity is not None:
            low, high = torch.aminmax(all_slots_cpu)
            if int(low) < 0 or int(high) >= capacity:
                raise ValueError("LORE destination slot outside registered KV cache")
        use_fused = (
            not naive_overlap
            and lore_env("QUAIL_KV_FUSED_SCATTER", "1") != "0"
            and _HUB.layer_ptrs is not None
            and _HUB.kv_strides is not None
        )
        all_slots_gpu = all_slots_cpu.to(dev, non_blocking=True)

        # Hold decoded planes only to the same HBM / EOQ limit as Quail.
        # The connector has no remaining-forward-time estimate. Use the common
        # fallback window and never hold slots while blocking on another read.
        wave = []
        wave_bytes = 0
        limit = 0
        if use_fused and kv_store.batch_restore() and len(active_items) > 1:
            first_pf = active_items[0][4]
            estimated = getattr(first_pf, "_mean_file_bytes", lambda: 0)() or 0
            _, limit = kv_store.restore_batch_bounds(
                torch,
                stage_bytes=getattr(first_pf, "upload_capacity", 0),
                preuploaded=all(a in getattr(pf, "uploaded", {}) for a, *_, pf in active_items),
                queued_bytes=int(estimated * len(active_items)),
            )

        def flush_planes():
            nonlocal previous, wave_bytes
            if not wave:
                return
            begin = time.perf_counter()
            if previous is not None:
                _HUB.prefence_segments = getattr(_HUB, "prefence_segments", 0) + len(wave)
                work_stream.wait_event(previous)
                previous = None
            _HUB.restore_waves = getattr(_HUB, "restore_waves", 0) + 1
            _HUB.max_wave_segments = max(getattr(_HUB, "max_wave_segments", 0), len(wave))
            strides = _HUB.kv_strides
            try:
                for lo, hi, dst, p, off, layers, n, heads, dim, e8, _, _ in wave:
                    _vllm_join_scatter_kernel[(layers * 2, n)](
                        lo, hi, dst, _HUB.layer_ptrs, p, off, *strides, heads, dim,
                        BLOCK_SIZE=self._block_size, H_PAD=triton.next_power_of_2(heads),
                        D_PAD=triton.next_power_of_2(dim), E8=e8, num_warps=4,
                    )
                    if getattr(_HUB, "checked_tokens", None) is not None:
                        from lore.vllm.hybrid_io import verify_lore_scatter

                        verify_lore_scatter(
                            _HUB.layer_caches, self._block_size, dst, lo, hi, p, off, e8,
                        )
                        _HUB.checked_tokens += n
            finally:
                # A preuploaded low plane aliases its HBM slot through scatter.
                if any(row[-1] is not None for row in wave):
                    done = torch.cuda.Event()
                    done.record(work_stream)
                    for *_, owner, held in wave:
                        if held is not None:
                            owner.release(held, done)
                wave.clear()
                wave_bytes = 0
                elapsed = time.perf_counter() - begin
                _HUB.dbg_scatter_s += elapsed
                _HUB.copy_s += elapsed

        slot_cursor = 0
        for idx_item, (seg_anc, payload_start, req_n_tok, _sub_cpu, pf) in enumerate(active_items):
            n_slots = slot_lens[idx_item]
            slots = all_slots_gpu[slot_cursor : slot_cursor + n_slots]
            slot_cursor += n_slots

            if wave and hasattr(pf, "is_ready") and not pf.is_ready(seg_anc):
                flush_planes()
            t0 = time.perf_counter()
            payload, hdr, nbytes, pieces, handle = pf.take_payload(seg_anc)
            t1 = time.perf_counter()
            wait_s = t1 - t0
            _, p_hdr, layers, heads, dim, cid, ext = hdr
            h2d_ev = handle[2]
            start = int(payload_start)
            if (start < 0 or start + req_n_tok > int(p_hdr) or n_slots != req_n_tok
                    or layers != len(_HUB.layer_caches)
                    or heads != _HUB.heads or dim != _HUB.dim):
                # A truncated file or invalid mapping must not silently move
                # the restore to another token range, or leave stale pages.
                done_ev = torch.cuda.Event()
                if h2d_ev is not None:
                    work_stream.wait_event(h2d_ev)
                done_ev.record(work_stream)
                pf.release(handle, done_ev)
                flush_planes()
                raise ValueError(
                    f"Invalid LORE KV span: offset={start}, tokens={req_n_tok}, "
                    f"stored={p_hdr}, slots={n_slots}, shape={(layers, heads, dim)}"
                )
            n_tok = req_n_tok
            padded = kv_store._pad16(nbytes)
            if wave and wave_bytes + padded > limit:
                flush_planes()
                t1 = time.perf_counter()
            if h2d_ev is not None:
                work_stream.wait_event(h2d_ev)
            if n_tok <= 0:
                done_ev = torch.cuda.Event()
                done_ev.record(work_stream)
                pf.release(handle, done_ev)
                continue
            g = (
                payload[:nbytes]
                if getattr(payload, "is_cuda", False)
                else payload[:nbytes].to(dev, non_blocking=True)
            )
            t_d0 = time.perf_counter()
            magic_hdr = hdr[0]
            if (
                use_fused
                and magic_hdr == kv_store.MAGIC
                and getattr(_HUB, "elem_bytes", 2) == 2
                and layers == len(_HUB.layer_caches)
                and cid in (kv_store.CODECS.get("bf16z", -1), kv_store.CODECS.get("bf16e8", -1))
            ):
                if handle[0] == "cpu" and getattr(g, "is_cuda", False):
                    copied = torch.cuda.Event()
                    copied.record(work_stream)
                    pf.release(handle, copied)
                    handle = None
                pcs = pieces
                if pcs is None:
                    pcs = kv_store.piece_table(g[: 4 + 8 * 4096].cpu().numpy().tobytes())
                lo, hi = kv_store.decode_planes(torch, g, ext, pcs)
                _HUB.dbg_decode_s += time.perf_counter() - t_d0
                wave.append((lo, hi, slots, p_hdr, start, layers, n_tok, heads, dim,
                             cid == kv_store.CODECS.get("bf16e8", -1), pf, handle))
                wave_bytes += padded
                del lo, hi, g
                handle = None  # flush_planes now owns any unreleased slot.
            else:
                flush_planes()
                if magic_hdr == kv_store.MAGIC3:
                    from lore.core import kv_codec

                    assert isinstance(pieces, tuple) and len(pieces) == 2
                    qhdr, qmeta = pieces
                    decoded_groups = kv_codec.decode_qkv3_groups(torch, g, qhdr, qmeta)
                    kv = decoded_groups[0][1]
                else:
                    kv = kv_store.decode(
                        torch, g, cid, layers, heads, dim, p_hdr, ext, pieces
                    )
                del g
                t_d1 = time.perf_counter()
                _HUB.dbg_decode_s += t_d1 - t_d0
                if previous is not None:
                    work_stream.wait_event(previous)
                    previous = None
                elem_b = int(kv.element_size())
                if (
                    use_fused
                    and layers == len(_HUB.layer_caches)
                    and elem_b == getattr(_HUB, "elem_bytes", 2)
                    and elem_b in (1, 2, 4)
                    and kv.is_contiguous()
                ):
                    s_kv, s_blk, s_off, s_h = _HUB.kv_strides
                    h_pad = triton.next_power_of_2(heads)
                    d_pad = triton.next_power_of_2(dim)
                    if elem_b == 2:
                        _vllm_bf16_scatter_kernel[(layers * 2, n_tok)](
                            kv.view(torch.int16),
                            slots,
                            _HUB.layer_ptrs,
                            p_hdr,
                            start,
                            s_kv,
                            s_blk,
                            s_off,
                            s_h,
                            heads,
                            dim,
                            BLOCK_SIZE=self._block_size,
                            H_PAD=h_pad,
                            D_PAD=d_pad,
                            num_warps=4,
                        )
                    else:
                        view_t = kv.view(torch.uint8) if elem_b == 1 else kv.view(torch.int32)
                        _vllm_typed_scatter_kernel[(n_tok, layers * 2)](
                            view_t,
                            slots,
                            _HUB.layer_ptrs,
                            p_hdr,
                            start,
                            s_kv,
                            s_blk,
                            s_off,
                            s_h,
                            heads,
                            dim,
                            BLOCK_SIZE=self._block_size,
                            H_PAD=h_pad,
                            D_PAD=d_pad,
                            ELEM_BYTES=elem_b,
                            num_warps=4,
                        )
                else:
                    block_idxs = slots[:: self._block_size] // self._block_size
                    num_blocks = int(block_idxs.numel())
                    eff_end = start + num_blocks * self._block_size
                    first = _HUB.layer_caches[0]
                    if first.ndim == 4:
                        for layer_index, dst in enumerate(_HUB.layer_caches):
                            k_b = kv[layer_index, 0, start:eff_end].reshape(
                                num_blocks, self._block_size, heads, dim
                            )
                            v_b = kv[layer_index, 1, start:eff_end].reshape(
                                num_blocks, self._block_size, heads, dim
                            )
                            dst[block_idxs] = torch.cat((k_b, v_b), dim=-1).transpose(1, 2)
                    elif first.ndim == 5 and first.shape[0] == 2:
                        if int(first.shape[2]) == self._block_size:
                            for layer_index, dst in enumerate(_HUB.layer_caches):
                                dst[0, block_idxs] = kv[layer_index, 0, start:eff_end].reshape(
                                    num_blocks, self._block_size, heads, dim
                                )
                                dst[1, block_idxs] = kv[layer_index, 1, start:eff_end].reshape(
                                    num_blocks, self._block_size, heads, dim
                                )
                        else:
                            for layer_index, dst in enumerate(_HUB.layer_caches):
                                dst[0, block_idxs] = (
                                    kv[layer_index, 0, start:eff_end]
                                    .reshape(num_blocks, self._block_size, heads, dim)
                                    .transpose(1, 2)
                                )
                                dst[1, block_idxs] = (
                                    kv[layer_index, 1, start:eff_end]
                                    .reshape(num_blocks, self._block_size, heads, dim)
                                    .transpose(1, 2)
                                )
                del kv
                _HUB.dbg_scatter_s += time.perf_counter() - t_d1
            if handle is not None:
                done_ev = torch.cuda.Event()
                done_ev.record(work_stream)
                if naive_overlap:
                    work_stream.synchronize()
                pf.release(handle, done_ev)
            _HUB.wait_s += wait_s
            _HUB.copy_s += time.perf_counter() - t1
            _HUB.loaded_documents += 1
            _HUB.payload_codecs[cid] = _HUB.payload_codecs.get(cid, 0) + 1
            _HUB.loaded_tokens += n_tok
            _HUB.loaded_bytes += nbytes + kv_store.HEADER_BYTES
            if wave and wave_bytes >= limit:
                flush_planes()
        flush_planes()
        if trace_tl and tl_ev_s is not None:
            tl_ev_e = torch.cuda.Event(enable_timing=True)
            tl_ev_e.record(work_stream)
            _HUB.trace_restore_spans.append((tl_ev_s, tl_ev_e))
            _HUB.trace_restore_wall.append((tl_t0, time.perf_counter()))

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        from lore.core.types import lore_env

        if cls.default_layerwise:
            return True
        extra = extra_config or {}
        if extra.get("layerwise") or extra.get("layerwise_save"):
            return True
        lw = (lore_env("LORE_VLLM_LAYERWISE") or "").strip().lower()
        lws = (lore_env("LORE_VLLM_LAYERWISE_SAVE") or "").strip().lower()
        return lw in ("1", "true", "yes") or lws in ("1", "true", "yes")

    def _extract_single_layer_kv(
        self,
        src: torch.Tensor,
        block_idxs: torch.Tensor,
        P: int,
        heads: int,
        dim: int,
        cast_bf16: bool,
    ) -> torch.Tensor:
        if src.ndim == 4:
            picked = src[block_idxs].transpose(1, 2).contiguous()
            picked = picked.reshape(P, heads, 2, dim).permute(2, 0, 1, 3)
            return picked.to(torch.bfloat16) if cast_bf16 else picked
        if src.ndim == 5 and src.shape[0] == 2:
            if int(src.shape[2]) == self._block_size:
                k_t = src[0, block_idxs].reshape(P, heads, dim)
                v_t = src[1, block_idxs].reshape(P, heads, dim)
            else:
                k_t = src[0, block_idxs].transpose(1, 2).reshape(P, heads, dim)
                v_t = src[1, block_idxs].transpose(1, 2).reshape(P, heads, dim)
            stacked = torch.stack((k_t, v_t), dim=0)
            return stacked.to(torch.bfloat16) if cast_bf16 else stacked
        raise ValueError(f"Unsupported vLLM paged KV layer shape: {tuple(src.shape)}")

    def register_layer_load_callback(self, layer_idx: int, fn: Any, event: Any = None) -> None:
        """Register a lazy per-layer load callback and/or CUDA event for `wait_for_layer_load`."""
        if fn is not None:
            self._layer_load_callbacks[int(layer_idx)] = fn
        if event is not None:
            self._layer_load_events[int(layer_idx)] = event

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self._layer_load_callbacks and not self._layer_load_events:
            return
        l_idx = _HUB.resolve_layer_index(layer_name)
        if l_idx is None:
            return
        cb = self._layer_load_callbacks.pop(l_idx, None)
        if cb is not None:
            ev_cb = cb()
            if ev_cb is not None:
                self._layer_load_events[l_idx] = ev_cb
        ev = self._layer_load_events.pop(l_idx, None)
        if ev is not None and torch.cuda.is_available():
            torch.cuda.current_stream().wait_event(ev)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        del attn_metadata, kwargs
        if not self._layerwise_save:
            return
        from lore.core.types import lore_env

        dump_dir = lore_env("LORE_KV_DUMP")
        if not dump_dir or not _HUB.layer_caches:
            return
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, LOREConnectorMetadata) or not metadata.dumps:
            return
        l_idx = _HUB.resolve_layer_index(layer_name)
        if l_idx is None:
            return
        dev = kv_layer.device
        heads, dim = _HUB.heads, _HUB.dim
        cast_bf16 = self.connector_mode == "lmcache"
        if dev.type == "cuda" and torch.cuda.is_available():
            if self._save_stream is None:
                self._save_stream = torch.cuda.Stream(device=dev)
            self._save_stream.wait_stream(torch.cuda.current_stream(dev))
            ctx = torch.cuda.stream(self._save_stream)
        else:
            import contextlib

            ctx = contextlib.nullcontext()
        with ctx:
            for item in metadata.dumps:
                slots = item.slot_mapping.to(dev, non_blocking=True)
                block_idxs = slots[:: self._block_size] // self._block_size
                P = int(block_idxs.numel()) * self._block_size
                picked = self._extract_single_layer_kv(
                    kv_layer, block_idxs, P, heads, dim, cast_bf16
                )
                # Stage to host asynchronously when on CUDA so paged HBM can be reused
                staged = (
                    picked.to("cpu", non_blocking=True)
                    if dev.type == "cuda"
                    else picked.clone()
                )
                self._staged_layer_dumps.setdefault(item.req_id, {})[l_idx] = staged

    def wait_for_save(self) -> None:
        kv_store.apply_config_file()
        from lore.core.types import lore_env

        dump_dir = lore_env("LORE_KV_DUMP")
        if not dump_dir or not _HUB.layer_caches:
            return
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, LOREConnectorMetadata) or not metadata.dumps:
            return
        dev = _HUB.layer_caches[0].device
        first = _HUB.layer_caches[0]
        heads, dim = _HUB.heads, _HUB.dim
        if self._save_stream is not None and torch.cuda.is_available():
            self._save_stream.synchronize()
        for item in metadata.dumps:
            t0 = time.perf_counter()
            staged_map = self._staged_layer_dumps.pop(item.req_id, None)
            if staged_map and len(staged_map) == len(_HUB.layer_caches):
                layers_kv = [staged_map[i] for i in range(len(_HUB.layer_caches))]
                kv = torch.stack(layers_kv, dim=0).contiguous()
                codec_name = "bf16" if self.connector_mode == "lmcache" else kv_store.codec()
                _, nbytes = kv_store.dump_kv_tensor(
                    torch,
                    kv,
                    item.prompt_ids,
                    dump_to=dump_dir,
                    model=_HUB.model_spec,
                    codec_name=codec_name,
                    dump_mode=self.connector_mode,
                    mm_spans=item.mm_spans,
                    async_write=kv_store.async_dump_enabled(),
                    stats_sink=_HUB._async_dump_sink,
                )
                del kv, layers_kv
                if nbytes > 0:
                    _HUB.dumped_documents += 1
                    _HUB.dumped_bytes += nbytes
                _HUB.dump_s += time.perf_counter() - t0
                continue
            slots = item.slot_mapping.to(dev, non_blocking=True)
            block_idxs = slots[:: self._block_size] // self._block_size
            num_blocks = int(block_idxs.numel())
            P = num_blocks * self._block_size
            layers_kv: list[torch.Tensor] = []
            cast_bf16 = self.connector_mode == "lmcache"
            if first.ndim == 4:
                # [num_blocks, heads, block_size, 2 * dim] -> [2, P, heads, dim]
                for src in _HUB.layer_caches:
                    picked = src[block_idxs].transpose(1, 2).contiguous()
                    picked = picked.reshape(P, heads, 2, dim).permute(2, 0, 1, 3)
                    layers_kv.append(picked.to(torch.bfloat16) if cast_bf16 else picked)
            elif first.ndim == 5 and first.shape[0] == 2:
                if int(first.shape[2]) == self._block_size:
                    for src in _HUB.layer_caches:
                        k_t = src[0, block_idxs].reshape(P, heads, dim)
                        v_t = src[1, block_idxs].reshape(P, heads, dim)
                        stacked = torch.stack((k_t, v_t), dim=0)
                        layers_kv.append(stacked.to(torch.bfloat16) if cast_bf16 else stacked)
                else:
                    for src in _HUB.layer_caches:
                        k_t = src[0, block_idxs].transpose(1, 2).reshape(P, heads, dim)
                        v_t = src[1, block_idxs].transpose(1, 2).reshape(P, heads, dim)
                        stacked = torch.stack((k_t, v_t), dim=0)
                        layers_kv.append(stacked.to(torch.bfloat16) if cast_bf16 else stacked)
            if not layers_kv:
                continue
            kv = torch.stack(layers_kv, dim=0).contiguous()  # [L, 2, P, H, D]
            codec_name = "bf16" if self.connector_mode == "lmcache" else kv_store.codec()
            _, nbytes = kv_store.dump_kv_tensor(
                torch,
                kv,
                item.prompt_ids,
                dump_to=dump_dir,
                model=_HUB.model_spec,
                codec_name=codec_name,
                dump_mode=self.connector_mode,
                mm_spans=item.mm_spans,
                async_write=kv_store.async_dump_enabled(),
                stats_sink=_HUB._async_dump_sink,
            )
            del kv, layers_kv
            if nbytes > 0:
                _HUB.dumped_documents += 1
                _HUB.dumped_bytes += nbytes
            _HUB.dump_s += time.perf_counter() - t0


class LOREKVConnectorV1(_BaseExternalKVConnectorV1):
    """Standalone vLLM V1 connector using LORE cost-based bf16e8 (RBP-ANS) / TBP-ANS KV restoration."""

    connector_mode = "lore"


class LMCacheKVConnectorV1(_BaseExternalKVConnectorV1):
    """Local comparison path emulating fixed-size chunks. Use lmcache_official for MP."""

    connector_mode = "lmcache"



class CLOREKVConnectorV1(LOREKVConnectorV1):
    """Paged restore with layer save hooks and optional external load callbacks."""

    connector_mode = "lore"
    default_layerwise = True
