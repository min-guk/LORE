"""Zero-intermediate QCOL2-to-Paged KVArena direct wave restore engine.

Enables a SINGLE physical QCOL2 columnar KV store to serve BOTH:
  - Prefill-only workloads (`AI.FILTER`, `AI.JOIN`, `T=1`) via transient 2-layer
    Columnar Execution (`kv_columnar.py`), AND
  - Multi-token Autoregressive Decoding (`AI.MAP`, `AI.EXTRACT`, `T>1`) via
    Document-Major Paged `KVArena` + `MapDecoder` Execution — WITHOUT storing
    duplicate `.qkv` files and WITHOUT the naïve fallback's synchronous reads,
    pageable H2D copies, per-doc `cuda.synchronize()`, or multi-GB dense buffers.

Key architectural properties:
  1. RG-Aligned Wave Partitioning: orders stored anchors by `(doc_rg, doc_in_rg_tok)`
     and packs them into HBM-fitting Waves so no Row Group is unnecessarily split
     across waves.
  2. Zero-Intermediate Layer-Wise Direct Paged Scatter: streams layers `0..L-1`
     through a tiny 2-slot staging pool (`~100-300 MB` HBM) using decoupled
     `h2d_stream` (gap-free DMA) -> `meta_stream` + `restore_stream` (sync-free
     zero-view Batched `nvcomp.as_arrays` decode) -> fused Triton
     `join_scatter_layer_kv` writing directly into `arena.layer_kv(layer)`.
  3. Cross-Wave CPU/GPU Overlap (`mode="async"`): feeds ALL waves' layer plans
     into a single persistent `LayerPrefetcher` so Wave `w+1`'s storage I/O runs
     concurrently in pinned Host DRAM while the GPU decodes Wave `w`.
"""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lore.core import kv_store
from lore.core.kv_columnar import (
    _ALIGN4K,
    ColumnarIndex,
    HBMLayerSlabCache,
    LayerPrefetcher,
    LayerReadPlan,
    _pad16,
    _shared_cuda_streams,
    build_layer_read_plan,
    columnar_coalesce_gap_bytes,
    ensure_hbm_slab_cache,
    lookup_hbm_slab_cache,
)


def _env(name: str) -> str | None:
    from lore.core.types import lore_env
    return lore_env(name)


def qcol_paged_mode() -> str:
    """Return configured QCOL2->Paged mode ('auto', 'rolling', 'async', etc.)."""
    v = (_env("QUAIL_KV_COL_PAGED") or "auto").strip().lower()
    if v not in ("auto", "rolling", "async", "wave", "naive", "off"):
        raise ValueError(
            f"QUAIL_KV_COL_PAGED must be auto|rolling|async|wave|naive|off, got {v!r}"
        )
    return v


def resolve_qcol_paged_mode(executor: Any, index: ColumnarIndex) -> str:
    """Resolve `QUAIL_KV_COL_PAGED` for `(executor, index)` from storage & HBM.

    Under `auto` (default):
      - High-latency S3 (`s3://` or emulated S3): always `'async'` so adjacent RGs
        coalesce into `L` parallel Range-GETs instead of thousands of GETs.
      - Tight HBM (`waves >= 2` on local RAM/NVMe) with an independently-addressable
        per-doc layout (`QCOL2-Doc` `bf16z`/`bf16zc` or ANY `bf16` store): `'rolling'`,
        feeding `StageExecutor`'s continuous-batching `Prefetcher` 1 document at a time
        with zero multi-wave drain barriers!
      - Ample HBM (`waves == 1`, e.g. 24 GB Arena or selective decode): `'async'`,
        streaming `L` coalesced layer slabs with 64-way Batched `nvCOMP`.
    """
    mode = qcol_paged_mode()
    if mode in ("async", "wave", "naive", "off"):
        return mode
    can_roll = index.can_rolling_doc_restore()
    if mode == "rolling":
        return "rolling" if can_roll else "async"
    # mode == "auto"
    if not can_roll:
        return "async"
    is_s3 = index.root.startswith("s3://") or bool(_env("QUAIL_KV_EMULATE_S3"))
    if is_s3:
        return "async"
    arena = executor.arena
    fill = qcol_paged_wave_fill()
    if executor.decoder is None:
        fill = max(fill, 0.90)
    usable_pages = max(1, int(arena.num_pages * fill))
    expected_ans = 0
    if executor.decoder is not None and len(executor.decoder.expected_tokens) > 0:
        expected_ans = int(max(executor.decoder.expected_tokens))
    ans_pages = int(arena.page_cost(expected_ans)) + 1 if expected_ans > 0 else 0
    total_need = 0
    for a in executor.from_store:
        cap = int(executor.prefix_lengths[a]) + int(executor.capacity_extra)
        total_need += int(arena.page_cost(cap)) + ans_pages
    col_mode = kv_store.columnar_execution_mode()
    if col_mode == "memory_efficient":
        min_waves_for_rolling = 1
    else:
        # Uncompressed bf16 pays 0 nvCOMP pointer-table cost -> rolling wins from 2+ waves;
        # compressed bf16z wins with rolling at 3+ waves (tight HBM <= 6-7 GB on CUAD-M).
        min_waves_for_rolling = 1 if index.codec == "bf16" else 2
    return "rolling" if total_need > usable_pages * min_waves_for_rolling else "async"


def qcol_paged_wave_fill() -> float:
    """Fraction of KVArena pages usable per QCOL->Paged wave.

    Empirically tuned to 0.88 on H100: reclaims +10% capacity over 0.80 (reducing
    wave counts on 8 GB and 4 GB arenas) while leaving enough free pages for
    HeadroomAdmission to admit the entire wave in a single decode batch (0 hold-back).
    """
    raw = _env("QUAIL_KV_COL_PAGED_FILL")
    if raw is not None:
        return max(0.25, min(0.98, float(raw)))
    return 0.88


@dataclass
class QcolPagedStats:
    """Telemetry for QCOL2-to-Paged KVArena wave restores."""

    mode: str = "async"
    waves: int = 0
    restored_docs: int = 0
    restored_tokens: int = 0
    total_read_bytes: int = 0
    total_payload_bytes: int = 0
    useful_bytes: int = 0
    io_requests: int = 0
    pcie_bytes: int = 0
    wait_io_s: float = 0.0
    h2d_scatter_s: float = 0.0
    total_restore_s: float = 0.0
    peak_staging_hbm_bytes: int = 0
    nvcomp_batched_layers: int = 0
    hbm_cache_hits: int = 0
    per_wave: list[dict[str, Any]] = field(default_factory=list)

    @property
    def read_amplification(self) -> float:
        return self.total_read_bytes / max(1, self.useful_bytes)

    @property
    def decode_amplification(self) -> float:
        return self.total_payload_bytes / max(1, self.useful_bytes)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "waves": self.waves,
            "restored_docs": self.restored_docs,
            "restored_tokens": self.restored_tokens,
            "total_read_MB": round(self.total_read_bytes / (1 << 20), 2),
            "total_payload_MB": round(self.total_payload_bytes / (1 << 20), 2),
            "useful_MB": round(self.useful_bytes / (1 << 20), 2),
            "read_amplification": round(self.read_amplification, 3),
            "decode_amplification": round(self.decode_amplification, 3),
            "io_requests": self.io_requests,
            "pcie_MB": round(self.pcie_bytes / (1 << 20), 2),
            "wait_io_s": round(self.wait_io_s, 4),
            "h2d_scatter_s": round(self.h2d_scatter_s, 4),
            "total_restore_s": round(self.total_restore_s, 4),
            "peak_staging_hbm_MB": round(self.peak_staging_hbm_bytes / (1 << 20), 2),
            "nvcomp_batched_layers": self.nvcomp_batched_layers,
            "hbm_cache_hits": self.hbm_cache_hits,
            "per_wave": self.per_wave,
        }


class PagedLayerRestorePool:
    """Two-slot zero-intermediate GPU staging pool scattering QCOL2 layers into KVArena.

    Allocates NO dense `[L, 2, rg_P, H, D]` KV tensor — only two small uint8 staging
    buffers (`_g_stage[2]`, `_hi_stage[2]`) reused across all L layers and all waves.
    Decouples `h2d_stream` (PCIe Copy Engine), `meta_stream` (BatchArray pointer table),
    and `restore_stream` (Batched nvCOMP + fused Triton `join_scatter_layer_kv`).
    """

    def __init__(
        self,
        torch,
        heads: int,
        dim: int,
        dtype: Any,
        device: Any,
        *,
        piece_bytes: int = kv_store.PIECE_BYTES,
    ):
        self.torch = torch
        self.heads = int(heads)
        self.dim = int(dim)
        self.dtype = dtype
        self.device = device
        self.piece_bytes = int(piece_bytes)
        self.is_cuda = str(device).startswith("cuda")

        self._g_stage: list[Any] = [None, None]
        self._hi_stage: list[Any] = [None, None]
        self._stage_used = [False, False]
        self._table_pin: dict[int, Any] = {}
        self._table_dev: list[Any] = [None, None]
        self._host_events: dict[int, Any] = {}
        self._dst_ba_cache: list[tuple[tuple[int, ...], Any] | None] = [None, None]
        self.peak_staging_bytes = 0
        self.batched_nvcomp_calls = 0
        self.hbm_cache_hits = 0
        self.hbm_cache: HBMLayerSlabCache | None = None

        if self.is_cuda:
            high = _env("QUAIL_KV_RESTORE_PRIORITY") != "0"
            self.h2d_stream, self.meta_stream, self.restore_stream = (
                _shared_cuda_streams(torch, device, high)
            )
            self.h2d_done = [torch.cuda.Event() for _ in range(2)]
            self.meta_done = [torch.cuda.Event() for _ in range(2)]
            self.stage_free = [torch.cuda.Event() for _ in range(2)]
            self.wave_done = torch.cuda.Event()
        else:
            self.h2d_stream = None
            self.meta_stream = None
            self.restore_stream = None
            self.h2d_done = [None, None]
            self.meta_done = [None, None]
            self.stage_free = [None, None]
            self.wave_done = None

    def _stage_buf(self, cache: list[Any], slot: int, nbytes: int):
        buf = cache[slot]
        if buf is None or buf.numel() < nbytes:
            if self.is_cuda and buf is not None and hasattr(buf, "record_stream"):
                if self.h2d_stream is not None:
                    buf.record_stream(self.h2d_stream)
                if self.restore_stream is not None:
                    buf.record_stream(self.restore_stream)
            alloc = max(nbytes + (nbytes >> 2), 1 << 20)
            buf = self.torch.empty(alloc, dtype=self.torch.uint8, device=self.device)
            cache[slot] = buf
            cur_total = sum(
                (b.numel() for b in self._g_stage + self._hi_stage if b is not None),
                0,
            )
            if cur_total > self.peak_staging_bytes:
                self.peak_staging_bytes = cur_total
        return buf[:nbytes]

    def _get_host_event(self, host_slot: int | None, slot: int) -> Any:
        key = host_slot if host_slot is not None else (-1 - slot)
        ev = self._host_events.get(key)
        if ev is None:
            ev = self.torch.cuda.Event()
            self._host_events[key] = ev
        return ev

    def _upload_table_async(
        self, slot: int, host_slot: int | None, arr_2d: np.ndarray
    ) -> Any:
        t = self.torch
        rows, cols = arr_2d.shape
        ring_ev = None
        if host_slot is not None:
            pkey = host_slot
        else:
            ridx = getattr(self, "_zero_io_cursor", 0) & 63
            self._zero_io_cursor = ridx + 1
            pkey = -100 - ridx
            ring_evs = getattr(self, "_zero_io_evs", None)
            if ring_evs is None:
                ring_evs = {}
                self._zero_io_evs = ring_evs
            ring_ev = ring_evs.get(ridx)
            if ring_ev is not None:
                if not ring_ev.query():
                    ring_ev.synchronize()
            elif self.is_cuda:
                ring_ev = t.cuda.Event()
                ring_evs[ridx] = ring_ev
        pin = self._table_pin.get(pkey)
        if pin is None or pin.shape[0] < rows or pin.shape[1] < cols:
            cap = max(cols * 2, 256)
            pin = t.empty((6, cap), dtype=t.int64, pin_memory=True)
            self._table_pin[pkey] = pin
        dev = self._table_dev[slot]
        if dev is None or dev.shape[0] < rows or dev.shape[1] < cols:
            if self.is_cuda and dev is not None and hasattr(dev, "record_stream"):
                if self.h2d_stream is not None:
                    dev.record_stream(self.h2d_stream)
                if self.restore_stream is not None:
                    dev.record_stream(self.restore_stream)
            cap = max(cols * 2, 256)
            dev = t.empty((6, cap), dtype=t.int64, device=self.device)
            self._table_dev[slot] = dev
        pin_view = pin[:rows, :cols]
        pin_view.numpy()[:] = arr_2d
        dev_view = dev[:rows, :cols]
        dev_view.copy_(pin_view, non_blocking=True)
        if ring_ev is not None and self.h2d_stream is not None:
            ring_ev.record(self.h2d_stream)
        return dev_view

    def _copy_payload_h2d(
        self, g: Any, host_buf: Any, plan: LayerReadPlan
    ) -> tuple[list[int], int]:
        """Copy compressed payload to GPU `g`, skipping dead gap bytes > 64 KiB."""
        if plan.gap_bytes <= (256 << 10) or len(plan.rg_entries) <= 1:
            total_b = (
                plan.spans[-1].buf_offset + _pad16(plan.spans[-1].length)
                if plan.spans
                else 0
            )
            g[:total_b].copy_(host_buf[:total_b], non_blocking=True)
            return [rg.buf_offset for rg in plan.rg_entries], total_b

        gpu_offs: list[int] = []
        pcie_bytes = 0
        run_src_start = plan.rg_entries[0].buf_offset
        run_src_end = run_src_start + _pad16(plan.rg_entries[0].payload_bytes)
        run_dst_start = 0
        gpu_offs.append(0)
        for rg in plan.rg_entries[1:]:
            off = rg.buf_offset
            end = off + _pad16(rg.payload_bytes)
            if off - run_src_end <= (64 << 10):
                gpu_offs.append(run_dst_start + (off - run_src_start))
                run_src_end = max(run_src_end, end)
            else:
                seg_len = run_src_end - run_src_start
                g[run_dst_start : run_dst_start + seg_len].copy_(
                    host_buf[run_src_start:run_src_end], non_blocking=True
                )
                pcie_bytes += seg_len
                run_dst_start = run_dst_start + _pad16(seg_len)
                run_src_start = off
                run_src_end = end
                gpu_offs.append(run_dst_start)
        seg_len = run_src_end - run_src_start
        g[run_dst_start : run_dst_start + seg_len].copy_(
            host_buf[run_src_start:run_src_end], non_blocking=True
        )
        pcie_bytes += seg_len
        return gpu_offs, pcie_bytes

    def _stage_with_hbm_cache(
        self,
        g: Any,
        host_buf: Any,
        plan: LayerReadPlan,
        pieces_of: list[Any] | None = None,
    ) -> tuple[list[int], int]:
        """Stage RG payloads into GPU `g` using `self.hbm_cache` hits + H2D misses."""
        cache = self.hbm_cache
        host_c = getattr(self, "host_rg_cache", None)
        has_cached = (cache is not None and any(rg.hbm_cached for rg in plan.rg_entries)) or (
            host_c is not None and any(rg.host_cached for rg in plan.rg_entries)
        )
        if not has_cached:
            gpu_offs, pcie_bytes = self._copy_payload_h2d(g, host_buf, plan)
            if cache is not None:
                for idx_r, (rg, g_off) in enumerate(zip(plan.rg_entries, gpu_offs)):
                    p_tup = (
                        tuple(int(x) for x in pieces_of[idx_r])
                        if pieces_of is not None
                        else None
                    )
                    cache.put(
                        plan.layer,
                        rg.rg_id,
                        g[g_off : g_off + rg.payload_bytes],
                        pieces=p_tup,
                        allow_evict=False,
                    )
            return gpu_offs, pcie_bytes

        gpu_offs = []
        pcie_bytes = 0
        cur_dst = 0
        for idx_r, rg in enumerate(plan.rg_entries):
            cached_t = (
                cache.get(plan.layer, rg.rg_id)
                if (cache is not None and rg.hbm_cached)
                else None
            )
            host_t = (
                host_c.get_tensor(plan.layer, rg.rg_id)
                if (cached_t is None and host_c is not None and rg.host_cached)
                else None
            )
            n = rg.payload_bytes
            if cached_t is not None:
                g[cur_dst : cur_dst + n].copy_(
                    cached_t[:n], non_blocking=self.is_cuda
                )
                self.hbm_cache_hits += 1
            elif host_t is not None:
                g[cur_dst : cur_dst + n].copy_(
                    host_t[:n], non_blocking=self.is_cuda
                )
                pcie_bytes += n
            else:
                if rg.buf_offset < 0:
                    raise RuntimeError(
                        f"HBM-planned RG (layer={plan.layer}, rg={rg.rg_id}) missing from HBMLayerSlabCache"
                    )
                g[cur_dst : cur_dst + n].copy_(
                    host_buf[rg.buf_offset : rg.buf_offset + n],
                    non_blocking=self.is_cuda,
                )
                pcie_bytes += n
                if cache is not None:
                    p_tup = (
                        tuple(int(x) for x in pieces_of[idx_r])
                        if pieces_of is not None
                        else None
                    )
                    cache.put(
                        plan.layer,
                        rg.rg_id,
                        g[cur_dst : cur_dst + n],
                        pieces=p_tup,
                        allow_evict=False,
                    )
            gpu_offs.append(cur_dst)
            cur_dst += _pad16(n)
        return gpu_offs, pcie_bytes

    def scatter_layer_into_arena(
        self,
        host_buf: Any,
        plan: LayerReadPlan,
        codec_id: int,
        slot: int,
        rows_d: Any,
        k_layer: Any,
        v_layer: Any,
        *,
        host_slot: int | None = None,
    ) -> tuple[Any, int]:
        """Async H2D-copy, batch-decompress, and scatter a layer to `KVArena`.

        Returns `(host_release_event, pcie_bytes_transferred)`.
        """
        t = self.torch
        if plan.total_prefix_tokens == 0 or not plan.rg_entries:
            return None, 0

        total_buf_bytes = (
            plan.spans[-1].buf_offset + _pad16(plan.spans[-1].length)
            if plan.spans
            else 0
        )
        cache = self.hbm_cache
        host_c = getattr(self, "host_rg_cache", None)
        has_hbm_only = cache is not None and any(
            rg.hbm_cached for rg in plan.rg_entries
        )
        has_cached = has_hbm_only or (
            host_c is not None and any(rg.host_cached for rg in plan.rg_entries)
        )

        # Fast path 1: CUDA + bf16z (contiguous DMA + Batched nvCOMP + Triton scatter)
        if (
            self.is_cuda
            and codec_id == kv_store.CODECS["bf16z"]
            and kv_store.sync_free()
        ):
            from lore.core.kv_scatter import join_scatter_layer_kv

            host_np = (
                host_buf[:total_buf_bytes].numpy() if total_buf_bytes > 0 else None
            )
            pieces_of: list[Any] = []
            hi_at = 0
            rg_hi_offs: list[int] = []
            for rg in plan.rg_entries:
                cached_p = (
                    cache.get_pieces(plan.layer, rg.rg_id)
                    if (cache is not None and rg.hbm_cached)
                    else None
                )
                if cached_p is not None:
                    pieces = cached_p
                elif rg.hbm_cached and cache is not None:
                    ct = cache.get(plan.layer, rg.rg_id)
                    if ct is not None:
                        cache.hits -= 1
                        h_np = ct[: min(rg.payload_bytes, 4 + 8 * 4096)].cpu().numpy()
                        pieces = (
                            (int.from_bytes(h_np[4:12].data, "little"),)
                            if rg.lo_bytes <= self.piece_bytes
                            else tuple(kv_store.piece_table(h_np.tobytes()))
                        )
                    else:
                        pieces = (0,)
                elif rg.host_cached and host_c is not None:
                    hp = host_c.get_pieces(plan.layer, rg.rg_id)
                    if hp is not None:
                        pieces = hp
                    else:
                        h_np = host_c.get(plan.layer, rg.rg_id)
                        if h_np is not None:
                            host_c.hits -= 1
                            pieces = (
                                (int.from_bytes(h_np[4:12].data, "little"),)
                                if rg.lo_bytes <= self.piece_bytes
                                else tuple(
                                    kv_store.piece_table(
                                        h_np[: min(rg.payload_bytes, 4 + 8 * 4096)].tobytes()
                                    )
                                )
                            )
                            host_c.set_pieces(plan.layer, rg.rg_id, pieces)
                        else:
                            pieces = (0,)
                elif rg.lo_bytes <= self.piece_bytes:
                    m0 = int.from_bytes(
                        host_np[rg.buf_offset + 4 : rg.buf_offset + 12].data, "little"
                    )
                    pieces = (m0,)
                else:
                    head = host_np[
                        rg.buf_offset : rg.buf_offset
                        + min(rg.payload_bytes, 4 + 8 * 4096)
                    ].tobytes()
                    pieces = kv_store.piece_table(head)
                pieces_of.append(pieces)
                rg_hi_offs.append(hi_at)
                hi_at += _pad16(rg.lo_bytes)

            direct_hbm = (
                self.hbm_cache.get_direct_slab_offsets(plan.layer, plan.rg_entries)
                if (
                    has_hbm_only
                    and not any(rg.host_cached for rg in plan.rg_entries)
                    and not plan.spans
                    and self.hbm_cache is not None
                )
                else None
            )
            hi = self._stage_buf(self._hi_stage, slot, hi_at)
            host_ev = self._get_host_event(host_slot, slot)

            if direct_hbm is not None:
                g, gpu_rg_offs = direct_hbm
                pcie_bytes = 0
                self.hbm_cache_hits += len(plan.rg_entries)
                with t.cuda.stream(self.h2d_stream):
                    if self._stage_used[slot]:
                        self.h2d_stream.wait_event(self.stage_free[slot])
                    rg_lo_offs = [
                        g_off + rg.hi_bytes
                        for g_off, rg in zip(gpu_rg_offs, plan.rg_entries)
                    ]
                    n_sl = len(plan.slices)
                    tbl_np = np.empty((6, n_sl), dtype=np.int64)
                    for idx_s, s in enumerate(plan.slices):
                        p_i = s.rg_plan_idx
                        tbl_np[0, idx_s] = rg_lo_offs[p_i]
                        tbl_np[1, idx_s] = rg_hi_offs[p_i]
                        tbl_np[2, idx_s] = s.tokens
                        tbl_np[3, idx_s] = s.dst_tok_off
                        tbl_np[4, idx_s] = s.src_tok_off
                        tbl_np[5, idx_s] = s.rg_tokens
                    table_d = self._upload_table_async(slot, host_slot, tbl_np)
                    host_ev.record(self.h2d_stream)
                    self.h2d_done[slot].record(self.h2d_stream)
            else:
                need_g_bytes = (
                    sum(_pad16(rg.payload_bytes) + (64 << 10) for rg in plan.rg_entries)
                    + _ALIGN4K
                    if (
                        has_cached
                        or (plan.gap_bytes > (256 << 10) and len(plan.rg_entries) > 1)
                    )
                    else total_buf_bytes
                )
                g = self._stage_buf(self._g_stage, slot, need_g_bytes)

                with t.cuda.stream(self.h2d_stream):
                    if self._stage_used[slot]:
                        self.h2d_stream.wait_event(self.stage_free[slot])
                    gpu_rg_offs, pcie_bytes = self._stage_with_hbm_cache(
                        g, host_buf, plan, pieces_of
                    )
                    rg_lo_offs = [
                        g_off + rg.hi_bytes
                        for g_off, rg in zip(gpu_rg_offs, plan.rg_entries)
                    ]
                    n_sl = len(plan.slices)
                    tbl_np = np.empty((6, n_sl), dtype=np.int64)
                    for idx_s, s in enumerate(plan.slices):
                        p_i = s.rg_plan_idx
                        tbl_np[0, idx_s] = rg_lo_offs[p_i]
                        tbl_np[1, idx_s] = rg_hi_offs[p_i]
                        tbl_np[2, idx_s] = s.tokens
                        tbl_np[3, idx_s] = s.dst_tok_off
                        tbl_np[4, idx_s] = s.src_tok_off
                        tbl_np[5, idx_s] = s.rg_tokens
                    table_d = self._upload_table_async(slot, host_slot, tbl_np)
                    host_ev.record(self.h2d_stream)
                    self.h2d_done[slot].record(self.h2d_stream)

            src_offs: list[int] = []
            src_sizes: list[int] = []
            dst_offs: list[int] = []
            uncomp_sizes: list[int] = []
            for rg, g_off, pieces, h_at in zip(
                plan.rg_entries, gpu_rg_offs, pieces_of, rg_hi_offs
            ):
                offset = g_off + _pad16(4 + 8 * len(pieces))
                done = 0
                for m in pieces:
                    size = min(self.piece_bytes, rg.lo_bytes - done)
                    src_offs.append(offset)
                    src_sizes.append(int(m))
                    dst_offs.append(h_at + done)
                    uncomp_sizes.append(int(size))
                    done += size
                    offset += _pad16(m)

            with t.cuda.stream(self.restore_stream):
                self.restore_stream.wait_event(self.h2d_done[slot])
                nv, c = kv_store._nvcomp_codec(t)
                bnv_env = _env("QUAIL_KV_COL_BATCH_NVCOMP")
                use_batched = (
                    bnv_env == "always"
                    and len(src_offs) >= 2
                    and hasattr(nv, "as_arrays")
                )
                if use_batched:
                    ms = self.meta_stream.cuda_stream
                    src_ba = nv.as_arrays(g, src_offs, src_sizes, cuda_stream=ms)
                    dst_ba = nv.as_arrays(hi, dst_offs, uncomp_sizes, cuda_stream=ms)
                    self.meta_done[slot].record(self.meta_stream)
                    self.restore_stream.wait_event(self.meta_done[slot])
                    dcfg = kv_store._decompress_config_batch(c, uncomp_sizes)
                    c.decode(src_ba, decompression_config=dcfg, out=dst_ba)
                    self.batched_nvcomp_calls += 1
                else:
                    for so, sm, do, sz in zip(
                        src_offs, src_sizes, dst_offs, uncomp_sizes
                    ):
                        c.decode(
                            nv.as_array(g[so : so + sm]),
                            decompression_config=kv_store._decompress_config(c, sz),
                            out=hi[do : do + sz],
                        )
                join_scatter_layer_kv(
                    t, g, hi, rows_d, table_d, k_layer, v_layer, plan.max_slice_tokens
                )
                self.stage_free[slot].record(self.restore_stream)
                self._stage_used[slot] = True
            return host_ev, pcie_bytes

        # Fast path 2: CUDA + raw bf16 (gap-free DMA + fused Triton unpack scatter)
        if self.is_cuda and codec_id == kv_store.CODECS["bf16"]:
            from lore.core.kv_scatter import (
                unpack_scatter_layer_bf16,
            )

            need_g_bytes = (
                sum(_pad16(rg.payload_bytes) + (64 << 10) for rg in plan.rg_entries)
                + _ALIGN4K
                if (
                    has_cached
                    or (plan.gap_bytes > (256 << 10) and len(plan.rg_entries) > 1)
                )
                else total_buf_bytes
            )
            g = self._stage_buf(self._g_stage, slot, need_g_bytes)
            host_ev = self._get_host_event(host_slot, slot)
            with t.cuda.stream(self.h2d_stream):
                if self._stage_used[slot]:
                    self.h2d_stream.wait_event(self.stage_free[slot])
                gpu_rg_offs, pcie_bytes = self._stage_with_hbm_cache(
                    g, host_buf, plan, None
                )
                n_sl = len(plan.slices)
                tbl_np = np.empty((5, n_sl), dtype=np.int64)
                for idx_s, s in enumerate(plan.slices):
                    tbl_np[0, idx_s] = gpu_rg_offs[s.rg_plan_idx]
                    tbl_np[1, idx_s] = s.tokens
                    tbl_np[2, idx_s] = s.dst_tok_off
                    tbl_np[3, idx_s] = s.src_tok_off
                    tbl_np[4, idx_s] = s.rg_tokens
                table_d = self._upload_table_async(slot, host_slot, tbl_np)
                host_ev.record(self.h2d_stream)
                self.h2d_done[slot].record(self.h2d_stream)

            with t.cuda.stream(self.restore_stream):
                self.restore_stream.wait_event(self.h2d_done[slot])
                unpack_scatter_layer_bf16(
                    t, g, rows_d, table_d, k_layer, v_layer, plan.max_slice_tokens
                )
                self.stage_free[slot].record(self.restore_stream)
                self._stage_used[slot] = True
            return host_ev, pcie_bytes

        # Generic fallback (CPU tests, fp8, int4, bf16zc)
        ctx = (
            t.cuda.stream(self.restore_stream)
            if self.restore_stream is not None
            else contextlib.nullcontext()
        )
        pcie_bytes = 0
        with ctx:
            decoded_rgs: list[Any] = []
            for rg in plan.rg_entries:
                cached_t = (
                    cache.get(plan.layer, rg.rg_id)
                    if (cache is not None and rg.hbm_cached)
                    else None
                )
                host_t = (
                    host_c.get_tensor(plan.layer, rg.rg_id)
                    if (cached_t is None and host_c is not None and rg.host_cached)
                    else None
                )
                if cached_t is not None:
                    g_rg = cached_t
                    cached_p = cache.get_pieces(plan.layer, rg.rg_id)
                    pieces = list(cached_p) if cached_p else None
                    if pieces is None and codec_id in (
                        kv_store.CODECS["bf16z"],
                        kv_store.CODECS["bf16zc"],
                    ):
                        pieces = kv_store.piece_table(
                            g_rg[: min(rg.payload_bytes, 4 + 8 * 4096)]
                            .cpu()
                            .numpy()
                            .tobytes()
                        )
                    self.hbm_cache_hits += 1
                elif host_t is not None:
                    raw = (
                        host_t[: rg.payload_bytes]
                        if hasattr(host_t, "view")
                        else t.from_numpy(host_t[: rg.payload_bytes])
                    )
                    pcie_bytes += rg.payload_bytes
                    hp = host_c.get_pieces(plan.layer, rg.rg_id)
                    pieces = list(hp) if hp else None
                    if pieces is None and codec_id in (
                        kv_store.CODECS["bf16z"],
                        kv_store.CODECS["bf16zc"],
                    ):
                        pieces = kv_store.piece_table(
                            raw[: min(rg.payload_bytes, 4 + 8 * 4096)].numpy().tobytes()
                        )
                    g_rg = (
                        raw.to(self.device, non_blocking=self.is_cuda)
                        if self.is_cuda
                        else raw
                    )
                else:
                    raw = host_buf[rg.buf_offset : rg.buf_offset + rg.payload_bytes]
                    pcie_bytes += rg.payload_bytes
                    pieces = None
                    if codec_id in (
                        kv_store.CODECS["bf16z"],
                        kv_store.CODECS["bf16zc"],
                    ):
                        pieces = kv_store.piece_table(
                            raw[: min(rg.payload_bytes, 4 + 8 * 4096)].numpy().tobytes()
                        )
                    g_rg = (
                        raw.to(self.device, non_blocking=self.is_cuda)
                        if self.is_cuda
                        else raw
                    )
                    if cache is not None:
                        cache.put(
                            plan.layer,
                            rg.rg_id,
                            g_rg,
                            pieces=tuple(int(x) for x in pieces) if pieces else None,
                        )
                kv_rg = kv_store.decode(
                    t,
                    g_rg,
                    codec_id,
                    1,
                    self.heads,
                    self.dim,
                    rg.rg_tokens,
                    (rg.hi_bytes, rg.lo_bytes),
                    pieces,
                    piece_bytes=self.piece_bytes,
                )[0]  # [2, rg_tokens, H, D]
                decoded_rgs.append(kv_rg)
            for s in plan.slices:
                kv_rg = decoded_rgs[s.rg_plan_idx]
                dst_rows = rows_d[s.dst_tok_off : s.dst_tok_off + s.tokens]
                k_layer.index_copy_(
                    0, dst_rows, kv_rg[0, s.src_tok_off : s.src_tok_off + s.tokens]
                )
                v_layer.index_copy_(
                    0, dst_rows, kv_rg[1, s.src_tok_off : s.src_tok_off + s.tokens]
                )
            host_ev = None
            if self.is_cuda:
                host_ev = self._get_host_event(host_slot, slot)
                host_ev.record(self.restore_stream)
        return host_ev, pcie_bytes

    def sync_inputs_from_current_stream(self) -> None:
        """Ensure restore/H2D streams observe `rows_d` and recently freed pages."""
        if self.is_cuda and self.restore_stream is not None:
            cur = self.torch.cuda.current_stream(self.device)
            self.restore_stream.wait_stream(cur)
            if self.h2d_stream is not None:
                self.h2d_stream.wait_stream(cur)

    def finish_wave(self) -> None:
        """Make the compute stream wait for all scattered layers of the current wave."""
        if self.is_cuda and self.restore_stream is not None:
            self.wave_done.record(self.restore_stream)
            self.torch.cuda.current_stream(self.device).wait_event(self.wave_done)

    def close(self) -> None:
        """Synchronize restore streams, then safely release GPU staging buffers."""
        if self.is_cuda:
            if self.restore_stream is not None:
                self.restore_stream.synchronize()
            if self.h2d_stream is not None:
                self.h2d_stream.synchronize()
            if self.meta_stream is not None:
                self.meta_stream.synchronize()
        self._g_stage = [None, None]
        self._hi_stage = [None, None]
        self._dst_ba_cache = [None, None]
        self._table_dev = [None, None]
        self._table_pin.clear()
        self._host_events.clear()
        self._stage_used = [False, False]


class QcolPagedWaveController:
    """Orchestrates RG-aligned Wave scheduling and overlapped QCOL2->Paged."""

    def __init__(
        self,
        executor: Any,
        index: ColumnarIndex,
        anchors: list[int],
        *,
        mode: str = "async",
        already_counted_load: bool = False,
    ):
        self.torch = executor.torch
        self.arena = executor.arena
        self.index = index
        self.source = executor.kv_store.source
        self.mode = mode
        self.already_counted_load = bool(already_counted_load)
        self.num_layers = index.layers
        self.device = self.arena.k[0].device
        self.dtype = self.arena.k[0].dtype
        self.is_cuda = str(self.device).startswith("cuda")
        from lore.core.kv_columnar import (
            get_active_query_host_cache,
        )

        self.host_rg_cache = (
            getattr(executor, "_ephemeral_host_rg_cache", None)
            or get_active_query_host_cache()
        )
        self.hbm_cache = lookup_hbm_slab_cache(index, self.device)
        if self.hbm_cache is None and _env("QUAIL_KV_COL_HBM_CACHE_GB") is not None:
            free_vram = 0
            if self.is_cuda:
                try:
                    free_vram, _ = self.torch.cuda.mem_get_info(self.device)
                except Exception:
                    free_vram = 0
            arena_gb_raw = _env("QUAIL_KV_ARENA_GB")
            arena_cap_b = int(float(arena_gb_raw) * 1e9) if arena_gb_raw else 0
            budget = kv_store.hbm_layer_cache_budget_bytes(
                self.torch,
                free_vram_bytes=free_vram,
                arena_cap_bytes=arena_cap_b,
            )
            if budget > 0:
                self.hbm_cache = ensure_hbm_slab_cache(
                    self.torch, index, self.device, budget
                )

        # 1. Sort anchors by (RG, in-RG token offset) for maximum RG locality!
        anchor_docs: list[tuple[int, int, int, int]] = []
        for a in anchors:
            khex = executor.kv_store.key_hex(executor.prefixes[a])
            if not index.has_key(khex):
                continue
            d_idx = index.doc_index(khex)
            anchor_docs.append(
                (int(index.doc_rg[d_idx]), int(index.doc_in_rg_tok[d_idx]), a, d_idx)
            )
        anchor_docs.sort(key=lambda x: (x[0], x[1]))

        # 2. RG-Atomic Wave Partitioning within KVArena capacity & decode headroom:
        #    Group selected docs by Row Group so an RG is NEVER split across two
        #    waves (avoiding duplicate reads/decompression) whenever the full RG
        #    fits in `usable_pages`. Oversized RGs fall back to doc-level split.
        fill = qcol_paged_wave_fill()
        if executor.decoder is None:
            fill = max(fill, 0.90)
        usable_pages = max(1, int(self.arena.num_pages * fill))
        expected_ans = 0
        if executor.decoder is not None and len(executor.decoder.expected_tokens) > 0:
            expected_ans = int(max(executor.decoder.expected_tokens))

        rg_groups: list[
            list[tuple[int, int, int, int]]
        ] = []  # [(a, d_idx, p_len, need_pages)]
        last_rg = -1
        ans_pages = (
            int(self.arena.page_cost(expected_ans)) + 1 if expected_ans > 0 else 0
        )
        self._extra_floor_pages = (
            int(self.arena.page_cost(int(executor.capacity_extra))) + 2
        )
        for rg_id, _, a, d_idx in anchor_docs:
            p_len = int(executor.prefix_lengths[a])
            cap = p_len + int(executor.capacity_extra)
            # Separate prefix + answer costs match AnswerAdmission's exact reserve!
            need = int(self.arena.page_cost(cap)) + ans_pages
            if rg_id != last_rg:
                rg_groups.append([])
                last_rg = rg_id
            rg_groups[-1].append((a, d_idx, p_len, need))

        self.waves: list[
            list[tuple[int, int, int]]
        ] = []  # list of [(anchor, doc_idx, prefix_len)]
        cur_wave: list[tuple[int, int, int]] = []
        cur_pages = 0
        for grp in rg_groups:
            grp_pages = sum(x[3] for x in grp)
            if grp_pages <= usable_pages:
                if cur_wave and cur_pages + grp_pages > usable_pages:
                    self.waves.append(cur_wave)
                    cur_wave = []
                    cur_pages = 0
                for a, d_idx, p_len, need in grp:
                    cur_wave.append((a, d_idx, p_len))
                    cur_pages += need
            else:
                # Single RG > usable_pages: flush wave, then split RG cleanly
                if cur_wave:
                    self.waves.append(cur_wave)
                    cur_wave = []
                    cur_pages = 0
                for a, d_idx, p_len, need in grp:
                    if cur_wave and cur_pages + need > usable_pages:
                        self.waves.append(cur_wave)
                        cur_wave = []
                        cur_pages = 0
                    cur_wave.append((a, d_idx, p_len))
                    cur_pages += need
        if cur_wave:
            self.waves.append(cur_wave)

        # Storage coalescing parameters & calibrated Wave-0 I/O time
        self.is_s3 = (
            index.root.startswith("s3://") or _env("QUAIL_KV_EMULATE_S3") is not None
        )
        self.rm = kv_store.read_model(index.root)
        self.rate_bps = kv_store.planned_bps(self.rm)
        self.gap_bytes = columnar_coalesce_gap_bytes(
            is_s3=self.is_s3,
            rate_bps=self.rate_bps,
            alpha_s=self.rm.get("alpha_s", 0.0),
            per_conn_bps=self.rm.get("conn_Bps"),
        )

        # Ignition Sub-Wave 0: on high-TTFB S3 OR slow cold NVMe (`w0_io_s >= 0.30s`),
        # split Wave 0 at an RG boundary into [Ignition (~25%), Remainder (~75%)] so GPU
        # starts decoding in ~25% of cold I/O latency while Remainder streams into the
        # SAME active KVArena via `try_admit_nonblocking()`. Disabled on fast tmpfs/DRAM
        # and when Wave 0 is already 100% resident in `HBMLayerSlabCache`!
        w0_uncached_bytes = (
            sum(
                int(index.doc_bytes[d_idx])
                for _, d_idx, _ in self.waves[0]
                if (
                    self.hbm_cache is None
                    or not self.hbm_cache.has(0, int(index.doc_rg[d_idx]))
                )
                and (
                    self.host_rg_cache is None
                    or not self.host_rg_cache.has(0, int(index.doc_rg[d_idx]))
                )
            )
            if self.waves
            else 0
        )
        conns = max(1, int(self.rm.get("connections", 8)))
        alpha_s = float(self.rm.get("alpha_s", 0.0))
        w0_io_s = (
            (self.num_layers / conns) * alpha_s
            + w0_uncached_bytes / max(self.rate_bps, 1e6)
            if w0_uncached_bytes > 0
            else 0.0
        )
        # Splitting Wave 0 adds L extra layer Range-GET TTFBs across prefetcher workers;
        # auto-enable only when overlapped sub-wave GPU decode exceeds extra TTFB!
        extra_wave_ttfb_s = (self.num_layers / max(1.0, min(float(conns), 2.0))) * alpha_s
        est_ign_gpu_s = max(1, int(expected_ans)) * 0.010
        ign_env = _env("QUAIL_KV_COL_PAGED_IGNITION")
        auto_ign = (
            w0_uncached_bytes > 0
            and alpha_s <= 0.002
            and kv_store.columnar_execution_mode() != "memory_efficient"
            and w0_io_s >= 0.30
            and est_ign_gpu_s > extra_wave_ttfb_s + 0.08
        )
        want_ignition = (
            mode == "async"
            and (ign_env == "1" or (ign_env != "0" and auto_ign))
            and self.waves
            and len(self.waves[0]) >= 16
        )
        if want_ignition:
            w0 = self.waves[0]
            target_k = max(4, len(w0) // 4)
            best_k = 0
            for k in range(1, len(w0)):
                if int(index.doc_rg[w0[k][1]]) != int(index.doc_rg[w0[k - 1][1]]):
                    if best_k == 0 or abs(k - target_k) < abs(best_k - target_k):
                        best_k = k
                    if k >= target_k:
                        break
            if 0 < best_k < len(w0):
                self.waves = [w0[:best_k], w0[best_k:]] + self.waves[1:]

        self.expected_ans = expected_ans
        self.wave_pages: list[int] = [
            sum(
                int(
                    self.arena.page_cost(
                        p_len + int(executor.capacity_extra) + expected_ans
                    )
                )
                + 1
                for _, _, p_len in w_items
            )
            for w_items in self.waves
        ]

        self.next_wave_idx = 0
        self.stats = QcolPagedStats(mode=mode)
        self.pool = PagedLayerRestorePool(
            self.torch,
            index.heads,
            index.dim,
            self.dtype,
            self.device,
            piece_bytes=index.piece_bytes,
        )
        self.pool.hbm_cache = self.hbm_cache
        self.pool.host_rg_cache = self.host_rg_cache

        # Pre-build LayerReadPlans for ALL waves
        self.wave_plans: list[list[LayerReadPlan]] = []
        all_plans: list[LayerReadPlan] = []
        step_id = 0
        for w_items in self.waves:
            doc_idxs = [d_idx for _, d_idx, _ in w_items]
            doc_lims = [p_len for _, _, p_len in w_items]
            w_plans: list[LayerReadPlan] = []
            for layer_i in range(self.num_layers):
                plan = build_layer_read_plan(
                    index,
                    layer_i,
                    doc_idxs,
                    self.gap_bytes,
                    doc_prefix_limits=doc_lims,
                    step_id=step_id,
                    hbm_cache=self.hbm_cache,
                    host_rg_cache=self.host_rg_cache,
                    tiered_source=self.source,
                )
                w_plans.append(plan)
                all_plans.append(plan)
                step_id += 1
            self.wave_plans.append(w_plans)

        # In 'async' mode, launch ONE persistent LayerPrefetcher across ALL waves with
        # enough pinned ring depth to buffer an entire next wave (up to L layers) in
        # pinned Host DRAM while the GPU decodes the current wave!
        self._persistent_prefetcher: LayerPrefetcher | None = None
        if self.mode == "async" and all_plans:
            max_layer_b = max(
                (p.spans[-1].buf_offset + p.spans[-1].length if p.spans else _ALIGN4K)
                for p in all_plans
            )
            gb_raw = _env("QUAIL_KV_PINNED_GB")
            pinned_budget = int(float(gb_raw) * 1e9) if gb_raw else (12 << 30)
            # Reserve 85% of pinned budget for layer ring, capped at len(all_plans)
            max_slots = max(4, int(pinned_budget * 0.85) // max(1, max_layer_b))
            want_depth = min(len(all_plans), max(self.num_layers, 8), max_slots)
            from lore.core.kv_columnar import make_layer_prefetcher

            self._persistent_prefetcher = make_layer_prefetcher(
                self.torch,
                all_plans,
                self.source,
                depth=want_depth,
                pinned=self.is_cuda,
                is_s3=self.is_s3,
                has_interleave=False,
                codec_id=index.codec_id,
                piece_bytes=index.piece_bytes,
                heads=index.heads,
                dim=index.dim,
                cpu_decode=False,
                alpha_s=self.rm.get("alpha_s", 0.0),
                host_rg_cache=self.host_rg_cache,
            )

    def has_next_wave(self) -> bool:
        return self.next_wave_idx < len(self.waves)

    def try_admit_nonblocking(self, executor: Any) -> int:
        """Admit the next wave iff the arena has room and I/O is already ready.

        Allows Ignition Sub-Wave 0's Remainder (and subsequent waves as finished
        docs free KVArena pages) to join MapDecoder with zero GPU barrier stalls.
        """
        if self.mode != "async" or not self.has_next_wave():
            return 0
        if getattr(executor, "recomputing", None):
            return 0
        pf = self._persistent_prefetcher
        if pf is None:
            return 0
        w_idx = self.next_wave_idx
        # Subtract decode-growth headroom still needed by currently resident docs so we
        # NEVER steal answer-growth pages from in-flight decoding documents!
        growth_per_doc = (
            max(
                1,
                (self.expected_ans + self.arena.page_tokens - 1)
                // self.arena.page_tokens
                + 1,
            )
            if self.expected_ans > 0
            else 0
        )
        reserved_growth = len(self.arena.resident_keys()) * growth_per_doc
        if (self.arena.free_pages - reserved_growth) < (
            self.wave_pages[w_idx] + self._extra_floor_pages
        ):
            return 0
        w_plans = self.wave_plans[w_idx]
        if not w_plans:
            return 0
        # Check if next wave's layers (up to prefetcher ring depth) are in DRAM
        check_n = min(len(w_plans), max(1, pf.depth - 2))
        if not pf.ready_layer(w_plans[check_n - 1].step_id):
            return 0
        if not all(pf.ready_layer(p.step_id) for p in w_plans[:check_n]):
            return 0
        return self.load_next_wave(executor)

    def load_next_wave(self, executor: Any) -> int:
        """Reserve KVArena pages for the next Wave, scatter layers, and queue."""
        if not self.has_next_wave():
            return 0

        w_idx = self.next_wave_idx
        self.next_wave_idx += 1
        w_items = self.waves[w_idx]
        w_plans = self.wave_plans[w_idx]

        t_wave0 = time.perf_counter()

        # 1. Reserve KVArena pages for wave docs and gather GPU row indices
        reserved_items: list[tuple[int, int, int]] = []
        row_parts: list[Any] = []
        for a, d_idx, p_len in w_items:
            key = executor.keys[a]
            capacity = p_len + int(executor.capacity_extra)
            points = tuple(t for t in executor.share_points[a] if 0 < t < p_len)
            if not self.arena.is_resident(key):
                need_cap_pages = int(self.arena.page_cost(capacity))
                if (
                    reserved_items
                    and (self.arena.free_pages - need_cap_pages)
                    < self._extra_floor_pages
                ):
                    rem_items = w_items[len(reserved_items) :]
                    if rem_items:
                        self._requeue_overflow(rem_items)
                    break
                ok = self.arena.reserve(
                    key,
                    p_len,
                    capacity_tokens=capacity,
                    borrow=None,
                    extension=executor._extends,
                    share_points=points,
                )
                if not ok:
                    # Try evicting retained KV if any, then retry once
                    self.arena.evict_retained(self.arena.page_cost(capacity))
                    ok = self.arena.reserve(
                        key,
                        p_len,
                        capacity_tokens=capacity,
                        borrow=None,
                        extension=executor._extends,
                        share_points=points,
                    )
                if not ok:
                    # Push remaining items into a follow-up wave so we never fail!
                    rem_items = w_items[len(reserved_items) :]
                    if rem_items:
                        self._requeue_overflow(rem_items)
                    break
            row_parts.append(self.arena.capacity_rows(key)[:p_len])
            reserved_items.append((a, d_idx, p_len))
            executor._qcol_paged_restored.add(a)
            if executor.sched._page_cost[a] != 0:
                executor.sched._page_cost[a] = 0
                executor.sched._zero_cost += 1

        if not reserved_items:
            return 0

        # If partial reserve occurred, rebuild exact plans for `reserved_items`
        if len(reserved_items) != len(w_items):
            doc_idxs = [d_idx for _, d_idx, _ in reserved_items]
            doc_lims = [p_len for _, _, p_len in reserved_items]
            active_plans = [
                build_layer_read_plan(
                    self.index,
                    l_i,
                    doc_idxs,
                    self.gap_bytes,
                    doc_prefix_limits=doc_lims,
                    step_id=l_i,
                    hbm_cache=self.hbm_cache,
                    host_rg_cache=self.host_rg_cache,
                    tiered_source=self.source,
                )
                for l_i in range(self.num_layers)
            ]
            use_local_pf = True
        else:
            active_plans = w_plans
            use_local_pf = self._persistent_prefetcher is None

        rows_cpu = self.torch.cat(row_parts, dim=0)
        rows_d = (
            rows_cpu.to(self.device, non_blocking=self.is_cuda)
            if self.is_cuda
            else rows_cpu
        )
        if self.is_cuda and self.pool.restore_stream is not None:
            self.pool.sync_inputs_from_current_stream()
            rows_d.record_stream(self.pool.restore_stream)

        # 2. Stream L layers through PagedLayerRestorePool directly into KVArena!
        from lore.core.kv_columnar import make_layer_prefetcher

        pf = (
            make_layer_prefetcher(
                self.torch,
                active_plans,
                self.source,
                pinned=self.is_cuda,
                is_s3=self.is_s3,
                has_interleave=False,
                codec_id=self.index.codec_id,
                piece_bytes=self.index.piece_bytes,
                heads=self.index.heads,
                dim=self.index.dim,
                cpu_decode=False,
                alpha_s=self.rm.get("alpha_s", 0.0),
                host_rg_cache=self.host_rg_cache,
            )
            if use_local_pf
            else self._persistent_prefetcher
        )

        w_read_b = 0
        w_pay_b = 0
        w_pcie_b = 0
        w_reqs = 0
        w_wait_s = 0.0
        w_scat_s = 0.0
        try:
            for layer_i, plan in enumerate(active_plans):
                tw0 = time.perf_counter()
                host_slot, host_buf, plan_out, _ = pf.take_layer_ex(plan.step_id)
                tw1 = time.perf_counter()
                k_layer, v_layer = self.arena.layer_kv(layer_i)
                h2d_ev, pcie_b = self.pool.scatter_layer_into_arena(
                    host_buf,
                    plan_out,
                    self.index.codec_id,
                    layer_i & 1,
                    rows_d,
                    k_layer,
                    v_layer,
                    host_slot=host_slot,
                )
                tw2 = time.perf_counter()
                pf.release_layer(host_slot, h2d_ev)
                pf.poll_reap()
                w_wait_s += tw1 - tw0
                w_scat_s += tw2 - tw1
                from_host_cache = (
                    self.host_rg_cache is not None
                    and all(
                        rg.hbm_cached
                        or self.host_rg_cache.has(plan_out.layer, rg.rg_id)
                        for rg in plan_out.rg_entries
                    )
                )
                w_read_b += 0 if from_host_cache else plan_out.total_read_bytes
                w_pay_b += plan_out.total_payload_bytes
                w_pcie_b += pcie_b
                w_reqs += 0 if from_host_cache else len(plan_out.spans)
            self.pool.finish_wave()
        finally:
            if use_local_pf:
                pf.close()

        t_wave1 = time.perf_counter()
        w_useful_b = sum(
            int(self.index.doc_bytes[d_idx]) for _, d_idx, _ in reserved_items
        )
        w_toks = sum(p_len for _, _, p_len in reserved_items)

        # 3. Enqueue restored wave anchors onto StageExecutor's scheduler
        for a, _, _ in reserved_items:
            cur_st = int(executor.sched._stage[a])
            if cur_st > int(executor.sched._starts[a]):
                executor.sched._starts[a] = cur_st
                executor.sched._first[a] = executor.sched._first_cost(a, cur_st, 0)
                executor.sched._min_fresh = min(
                    executor.sched._min_fresh,
                    max(1, int(executor.sched._first[a])),
                )
            if cur_st >= 0:
                executor.sched._stage[a] = -1
            executor.sched.pending.append(a)

        # 4. Update telemetry & KVStore counters
        self.stats.waves += 1
        self.stats.restored_docs += len(reserved_items)
        self.stats.restored_tokens += w_toks
        self.stats.total_read_bytes += w_read_b
        self.stats.total_payload_bytes += w_pay_b
        self.stats.useful_bytes += w_useful_b
        self.stats.io_requests += w_reqs
        self.stats.pcie_bytes += w_pcie_b
        self.stats.wait_io_s += w_wait_s
        self.stats.h2d_scatter_s += w_scat_s
        self.stats.total_restore_s += t_wave1 - t_wave0
        self.stats.peak_staging_hbm_bytes = self.pool.peak_staging_bytes
        self.stats.nvcomp_batched_layers = self.pool.batched_nvcomp_calls
        self.stats.hbm_cache_hits = self.pool.hbm_cache_hits
        self.stats.per_wave.append(
            {
                "wave": w_idx,
                "docs": len(reserved_items),
                "tokens": w_toks,
                "read_MB": round(w_read_b / (1 << 20), 2),
                "useful_MB": round(w_useful_b / (1 << 20), 2),
                "read_amp": round(w_read_b / max(1, w_useful_b), 3),
                "io_requests": w_reqs,
                "wait_io_ms": round(w_wait_s * 1e3, 2),
                "scatter_ms": round(w_scat_s * 1e3, 2),
                "wave_restore_ms": round((t_wave1 - t_wave0) * 1e3, 2),
            }
        )

        ks = executor.kv_store
        if not self.already_counted_load:
            ks.loaded_documents += len(reserved_items)
            ks.loaded_tokens += w_toks
        ks.loaded_bytes += w_read_b
        ks.wait_s += w_wait_s
        ks.copy_s += w_scat_s
        ks.qcol_paged_stats = self.stats.as_dict()
        return len(reserved_items)

    def _requeue_overflow(self, rem_items: list[tuple[int, int, int]]) -> None:
        """Append overflow docs from an oversized wave into a new follow-up wave."""
        if self._persistent_prefetcher is not None:
            # Close persistent prefetcher since remaining wave boundaries shifted
            self._persistent_prefetcher.close()
            self._persistent_prefetcher = None
        doc_idxs = [d_idx for _, d_idx, _ in rem_items]
        doc_lims = [p_len for _, _, p_len in rem_items]
        w_plans = [
            build_layer_read_plan(
                self.index,
                l_i,
                doc_idxs,
                self.gap_bytes,
                doc_prefix_limits=doc_lims,
                step_id=l_i,
                hbm_cache=self.hbm_cache,
                host_rg_cache=self.host_rg_cache,
                tiered_source=self.source,
            )
            for l_i in range(self.num_layers)
        ]
        self.waves.insert(self.next_wave_idx, rem_items)
        self.wave_plans.insert(self.next_wave_idx, w_plans)
        self.wave_pages.insert(
            self.next_wave_idx,
            sum(int(self.arena.page_cost(p_len)) for _, _, p_len in rem_items),
        )

    def close(self) -> None:
        if self._persistent_prefetcher is not None:
            self._persistent_prefetcher.close()
            self._persistent_prefetcher = None
        self.pool.close()
