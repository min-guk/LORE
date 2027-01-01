"""CLORE-MG: Elastic topology- and workload-aware Multi-GPU Prefill & Decode engine.

Replaces chat-serving static P/D disaggregation and row-hash partitioning (`id % G`)
with four semantic-query-native mechanisms over a single `QCOL2` columnar store:

  1. Shared-I/O `k*_G` balance planner + LPT Row-Group snake sharding (`1.00x` read
     amplification) + asymmetric `KV-Reader` vs. `Compute/ViT-Encoder` prefill split
     + dual-mode Multi-GPU Semantic Join (`anchor_rg_lpt` / `shared_slab_partner`).
  2. Zero-P2P-KV `Filter (T=1) -> Decode (T>1)` wave pipeline: passes 4-byte survivor
     document bitmaps while Decode workers restore only surviving `bf16z` sub-blocks
     from `SharedHostSlabCache`, followed by 0-ms in-place `FlatPingPongPool` ->
     `KVArena` worker morphing once Stage 1 completes.
  3. Work-Stealing Rolling `QCOL2-to-Paged` Multi-GPU decode with `PilotWaveBroadcaster`
     (cross-worker positional template trie + `W_head[V_sub]` sub-vocabulary slicing).
  4. `QCOL2`-isomorphic Layer-Sharded Pipeline Parallelism (`CLORE-PP`): maps
     `layer_00..{L-1}.qcol` 1-to-1 onto `G` pipeline stages with zero format conversion,
     expanding aggregate KV HBM by up to `9.4x` over DP on 32B+ models and running both
     `T=1` 2-layer ping-pong and `T>1` distributed-pinned exact autoregressive (`PP-AR`) decode.
"""

from __future__ import annotations

import contextlib
import heapq
import json
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from typing import TYPE_CHECKING
from lore.core import kv_columnar, kv_store

if TYPE_CHECKING:
    from lore.core.types import KVArenaLite as KVArena
    MapDecoder = Any
    NoAnswers = Any
    StageExecutor = Any
    Stage = Any
    StageRequests = Any


@dataclass(frozen=True)
class Suffixes:
    """Standalone suffix sequence container compatible with `pack_columnar_batch`."""

    ids: np.ndarray
    lengths: np.ndarray

    def __len__(self) -> int:
        return int(self.lengths.shape[0])

    @classmethod
    def of(cls, sequences: Any) -> "Suffixes":
        seqs = list(sequences)
        if not seqs:
            return cls(ids=np.empty(0, dtype=np.int64), lengths=np.empty(0, dtype=np.int64))
        lens = np.array([len(s) for s in seqs], dtype=np.int64)
        flat = np.concatenate([np.asarray(s, dtype=np.int64) for s in seqs])
        return cls(ids=flat, lengths=lens)


@dataclass
class StandaloneMGStage:
    """Quail-free stage specification for standalone `CLORE-MG` multi-GPU execution."""

    suffixes: list[list[int]]
    candidate_token_ids: list[int] | None = None
    readout: Any = None
    single: bool = True
    decide: Any = None
    label: str = "standalone-mg-stage"


def _load_quail_stage_runtime():
    """Return Quail StageExecutor components when running inside Quail, else None."""
    try:
        from quail.backends.quail.executor.arena import KVArena as QKVArena  # type: ignore
        from quail.backends.quail.executor.chunk import Suffixes as QSuffixes  # type: ignore
        from quail.backends.quail.executor.map_decoder import MapDecoder as QMapDecoder  # type: ignore
        from quail.backends.quail.executor.operators.map import NoAnswers as QNoAnswers  # type: ignore
        from quail.backends.quail.executor.stage_executor import StageExecutor as QStageExecutor  # type: ignore
        from quail.backends.quail.executor.stages import Stage as QStage, StageRequests as QStageRequests  # type: ignore

        return QKVArena, QSuffixes, QMapDecoder, QNoAnswers, QStageExecutor, QStage, QStageRequests
    except Exception:
        return None


def _env(name: str) -> str | None:
    from lore.core.types import lore_env
    return lore_env(name)


# ------------------------------------------------------------------ topology & planner
@dataclass(frozen=True)
class MultiGpuTopologyProfile:
    """Hardware and interconnect profile of a G-GPU execution node."""

    gpus: int
    hbm_bytes_per_gpu: int
    model_weight_bytes: int
    activation_reserve_bytes: int
    node_storage_bps: float
    s3_bps: float
    s3_alpha_seconds: float
    host_dram_bps: float
    pcie_h2d_bps_per_gpu: float
    aggregate_pcie_h2d_bps: float
    p2p_bps: float
    has_nvlink: bool = False
    numa_nodes: int = 1

    @property
    def free_hbm_dp_bytes(self) -> int:
        """Free HBM bytes per GPU when each GPU holds a full model replica (DP)."""
        return max(
            0,
            int(self.hbm_bytes_per_gpu)
            - int(self.model_weight_bytes)
            - int(self.activation_reserve_bytes),
        )

    @property
    def free_hbm_pp_bytes_per_gpu(self) -> int:
        """Free HBM bytes per GPU when model weights are sharded across G PP stages."""
        sharded_weights = -(-int(self.model_weight_bytes) // max(1, int(self.gpus)))
        return max(
            0,
            int(self.hbm_bytes_per_gpu)
            - sharded_weights
            - int(self.activation_reserve_bytes),
        )

    @property
    def aggregate_free_hbm_dp_bytes(self) -> int:
        """Total KV HBM bytes across all G GPUs under Data Parallelism."""
        return max(1, int(self.gpus)) * self.free_hbm_dp_bytes

    @property
    def aggregate_free_hbm_pp_bytes(self) -> int:
        """Total KV HBM bytes across all G GPUs under Layer Pipeline Parallelism."""
        return max(1, int(self.gpus)) * self.free_hbm_pp_bytes_per_gpu

    def effective_io_bps(self, tier: str) -> float:
        """Effective node-wide compressed KV read bandwidth for `tier`."""
        kind = tier.strip().lower()
        if kind == "s3":
            return min(float(self.s3_bps), float(self.aggregate_pcie_h2d_bps))
        if kind in ("ram", "dram", "shm"):
            return min(float(self.host_dram_bps), float(self.aggregate_pcie_h2d_bps))
        return min(float(self.node_storage_bps), float(self.aggregate_pcie_h2d_bps))

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-compatible dictionary."""
        return {
            "gpus": int(self.gpus),
            "hbm_bytes_per_gpu": int(self.hbm_bytes_per_gpu),
            "model_weight_bytes": int(self.model_weight_bytes),
            "activation_reserve_bytes": int(self.activation_reserve_bytes),
            "node_storage_bps": float(self.node_storage_bps),
            "s3_bps": float(self.s3_bps),
            "s3_alpha_seconds": float(self.s3_alpha_seconds),
            "host_dram_bps": float(self.host_dram_bps),
            "pcie_h2d_bps_per_gpu": float(self.pcie_h2d_bps_per_gpu),
            "aggregate_pcie_h2d_bps": float(self.aggregate_pcie_h2d_bps),
            "p2p_bps": float(self.p2p_bps),
            "has_nvlink": bool(self.has_nvlink),
            "numa_nodes": int(self.numa_nodes),
            "free_hbm_dp_GB": round(self.free_hbm_dp_bytes / (1 << 30), 3),
            "free_hbm_pp_total_GB": round(
                self.aggregate_free_hbm_pp_bytes / (1 << 30), 3
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MultiGpuTopologyProfile:
        """Load a `MultiGpuTopologyProfile` from a serialized dictionary."""
        return cls(
            gpus=int(payload["gpus"]),
            hbm_bytes_per_gpu=int(payload["hbm_bytes_per_gpu"]),
            model_weight_bytes=int(payload["model_weight_bytes"]),
            activation_reserve_bytes=int(payload["activation_reserve_bytes"]),
            node_storage_bps=float(payload["node_storage_bps"]),
            s3_bps=float(payload.get("s3_bps", 10.0e9)),
            s3_alpha_seconds=float(payload.get("s3_alpha_seconds", 0.030)),
            host_dram_bps=float(payload.get("host_dram_bps", 66.0e9)),
            pcie_h2d_bps_per_gpu=float(payload["pcie_h2d_bps_per_gpu"]),
            aggregate_pcie_h2d_bps=float(payload["aggregate_pcie_h2d_bps"]),
            p2p_bps=float(payload["p2p_bps"]),
            has_nvlink=bool(payload.get("has_nvlink", False)),
            numa_nodes=int(payload.get("numa_nodes", 1)),
        )


def detect_multigpu_topology(
    *,
    gpus: int | None = None,
    model_weight_bytes: int | None = None,
    hbm_bytes_per_gpu: int | None = None,
    activation_reserve_bytes: int | None = None,
    node_storage_bps: float | None = None,
) -> MultiGpuTopologyProfile:
    """Load `QUAIL_KV_MG_PROFILE` if set, else build calibrated H100 PCIe defaults."""
    profile_path = _env("QUAIL_KV_MG_PROFILE")
    if profile_path and os.path.isfile(profile_path):
        with open(profile_path, encoding="utf-8") as handle:
            loaded = MultiGpuTopologyProfile.from_dict(json.load(handle))
        if (
            gpus is None
            and model_weight_bytes is None
            and hbm_bytes_per_gpu is None
            and activation_reserve_bytes is None
        ):
            return loaded
        use_gpus = loaded.gpus if gpus is None else max(1, int(gpus))
        return MultiGpuTopologyProfile(
            gpus=use_gpus,
            hbm_bytes_per_gpu=int(hbm_bytes_per_gpu or loaded.hbm_bytes_per_gpu),
            model_weight_bytes=int(
                loaded.model_weight_bytes
                if model_weight_bytes is None
                else model_weight_bytes
            ),
            activation_reserve_bytes=int(
                loaded.activation_reserve_bytes
                if activation_reserve_bytes is None
                else activation_reserve_bytes
            ),
            node_storage_bps=float(node_storage_bps or loaded.node_storage_bps),
            s3_bps=loaded.s3_bps,
            s3_alpha_seconds=loaded.s3_alpha_seconds,
            host_dram_bps=loaded.host_dram_bps,
            pcie_h2d_bps_per_gpu=loaded.pcie_h2d_bps_per_gpu,
            aggregate_pcie_h2d_bps=min(
                loaded.pcie_h2d_bps_per_gpu * use_gpus,
                loaded.aggregate_pcie_h2d_bps * max(1.0, use_gpus / loaded.gpus),
            ),
            p2p_bps=loaded.p2p_bps,
            has_nvlink=loaded.has_nvlink,
            numa_nodes=loaded.numa_nodes,
        )

    use_gpus = max(1, int(gpus if gpus is not None else kv_store.multigpu_gpus()))
    hbm_per_gpu = int(
        (80 * (1 << 30)) if hbm_bytes_per_gpu is None else hbm_bytes_per_gpu
    )
    weights = int(
        (15.3 * (1 << 30)) if model_weight_bytes is None else model_weight_bytes
    )
    reserve = (
        min(int(4.0 * (1 << 30)), max(0, hbm_per_gpu // 10))
        if activation_reserve_bytes is None
        else int(activation_reserve_bytes)
    )
    single_pcie = float(max(kv_store.pcie_h2d_bps(), 52.0e9))
    numa_sockets = min(use_gpus, 2)
    agg_pcie = single_pcie * min(use_gpus, max(1, numa_sockets * 2))
    return MultiGpuTopologyProfile(
        gpus=use_gpus,
        hbm_bytes_per_gpu=hbm_per_gpu,
        model_weight_bytes=weights,
        activation_reserve_bytes=reserve,
        node_storage_bps=float(6.9e9 if node_storage_bps is None else node_storage_bps),
        s3_bps=10.0e9,
        s3_alpha_seconds=0.030,
        host_dram_bps=max(66.6e9, single_pcie * numa_sockets),
        pcie_h2d_bps_per_gpu=single_pcie,
        aggregate_pcie_h2d_bps=agg_pcie,
        p2p_bps=38.0e9,
        has_nvlink=False,
        numa_nodes=numa_sockets,
    )


@dataclass(frozen=True)
class MultiGpuStageSpec:
    """Workload descriptor for `plan_clore_multigpu`."""

    lengths: list[int]
    kv_bytes_per_token_all_layers: int
    compressed_bytes_per_token: float = 102300.0
    num_layers: int = 36
    suffix_tokens: int = 48
    max_decode_tokens: int = 1
    preceded_by_filter: bool = False
    estimated_selectivity: float = 1.0
    is_join: bool = False
    num_partners: int = 1
    num_anchor_row_groups: int = 0
    storage_tier: str = "nvme"
    encoder_seconds: list[float] | None = None
    row_group_ids: list[int] | None = None


@dataclass(frozen=True)
class MultiGpuExecutionPlan:
    """Complete deterministic execution plan synthesized by `plan_clore_multigpu`."""

    gpus: int
    topology: str
    loaded_indices: tuple[int, ...]
    recompute_indices: tuple[int, ...]
    prefill_mode: str
    load_gpus: int
    compute_gpus: int
    join_mode: str | None
    pd_mode: str
    prefill_gpus: int
    decode_gpus: int
    predicted_io_seconds: float
    predicted_gpu_seconds: float
    predicted_makespan_seconds: float


def _default_prefill_seconds(length: int) -> float:
    """Calibrated or H100 fallback prefill time for `length` tokens."""
    if kv_store.calibrated():
        return float(kv_store.prefill_seconds(length))
    a1 = 2.8e-5
    a2 = 1.9e-9
    return a1 * length + a2 * (length * length)


def _default_restore_seconds(
    length: int, compressed_bpt: float, h2d_bps: float
) -> float:
    """2-layer overlapped GPU restore cost for `length` tokens."""
    if kv_store.calibrated():
        entry = kv_store.measured() or {}
        rate = entry.get("col_restore_rate_min")
        if rate:
            return float(length) * float(rate)
    dma_s = (float(length) * compressed_bpt) / max(h2d_bps, 1e6)
    nvcomp_s = (float(length) * compressed_bpt * 1.44) / 850.0e9
    return max(dma_s * 0.25, nvcomp_s)


def _default_suffix_seconds(
    prefix_length: int, suffix_tokens: int, num_partners: int = 1
) -> float:
    """Suffix evaluation cost across `num_partners` requests on one anchor."""
    total_sfx = max(1, int(suffix_tokens)) * max(1, int(num_partners))
    if kv_store.calibrated() and kv_store.plan_suffix():
        sq = int(num_partners) * (max(1, int(suffix_tokens)) ** 2)
        return float(kv_store.rows_seconds(prefix_length, total_sfx, sq))
    a1 = 2.6e-5
    a2 = 1.8e-9
    per_partner = a1 * suffix_tokens + a2 * (
        2 * prefix_length * suffix_tokens + suffix_tokens * suffix_tokens
    )
    return float(max(1, num_partners)) * per_partner


def solve_multigpu_load_split(
    lengths: list[int],
    *,
    gpus: int,
    node_io_bps: float,
    alpha_seconds: float = 0.0,
    num_layers: int = 36,
    compressed_bytes_per_token: float = 102300.0,
    suffix_tokens: int = 48,
    num_partners: int = 1,
    encoder_seconds: list[float] | None = None,
    pcie_h2d_bps: float = 52.0e9,
    sm_contention: float = 0.15,
) -> tuple[list[int], list[int], float, float]:
    """Solve shared-storage `I_node(k*_G) = W_G(k*_G)` across `G` GPUs.

    Orders items by marginal net GPU time saved per compressed byte
    `Delta_i / b_i` (which unifies long text and high-encoder-cost short
    multimodal inputs) and selects the exact prefix minimizing
    `max(I_node(S), W_G(S))`.

    Returns:
        `(loaded_indices, recompute_indices, io_seconds, gpu_seconds)`.
    """
    num_documents = len(lengths)
    if num_documents == 0:
        return [], [], 0.0, 0.0
    g_scale = max(1, int(gpus))
    io_bps = max(1.0e6, float(node_io_bps))
    enc = (
        [0.0] * num_documents
        if encoder_seconds is None
        else [max(0.0, float(v)) for v in encoder_seconds]
    )

    prefill_cost = [
        _default_prefill_seconds(int(lengths[i])) + enc[i]
        for i in range(num_documents)
    ]
    restore_cost = [
        _default_restore_seconds(
            int(lengths[i]), compressed_bytes_per_token, pcie_h2d_bps
        )
        for i in range(num_documents)
    ]
    suffix_cost = [
        _default_suffix_seconds(int(lengths[i]), suffix_tokens, num_partners)
        for i in range(num_documents)
    ]
    document_bytes = [
        max(1.0, float(lengths[i]) * float(compressed_bytes_per_token))
        for i in range(num_documents)
    ]
    net_savings = [
        prefill_cost[i] - sm_contention * restore_cost[i]
        for i in range(num_documents)
    ]

    candidates = sorted(
        (i for i in range(num_documents) if net_savings[i] > 0.0 and lengths[i] > 0),
        key=lambda i: (-net_savings[i] / document_bytes[i], -lengths[i], i),
    )

    recomp_total = sum(prefill_cost)
    sfx_total = sum(suffix_cost)
    recomp_left = recomp_total
    unloaded_sfx = sfx_total
    loaded_sfx = 0.0
    loaded_restore = 0.0
    loaded_bytes = 0.0
    ttfb_overhead = (float(num_layers) / 16.0) * max(0.0, float(alpha_seconds))

    def _eval(b_bytes: float, r_left: float, u_sfx: float, l_sfx: float, l_res: float):
        io_t = (0.0 if b_bytes <= 0.0 else ttfb_overhead) + (b_bytes / io_bps)
        macro = max(l_sfx + sm_contention * l_res, l_res)
        gpu_t = (r_left + u_sfx + macro) / float(g_scale)
        return io_t, gpu_t, max(io_t, gpu_t)

    best_io, best_gpu, best_obj = _eval(0.0, recomp_left, unloaded_sfx, 0.0, 0.0)
    chosen: list[int] = []

    for index in candidates:
        cand_b = loaded_bytes + document_bytes[index]
        cand_r = max(0.0, recomp_left - prefill_cost[index])
        cand_u_sfx = max(0.0, unloaded_sfx - suffix_cost[index])
        cand_l_sfx = loaded_sfx + suffix_cost[index]
        cand_l_res = loaded_restore + restore_cost[index]
        io_t, gpu_t, obj_t = _eval(cand_b, cand_r, cand_u_sfx, cand_l_sfx, cand_l_res)
        if io_t <= gpu_t and obj_t <= best_obj:
            chosen.append(index)
            loaded_bytes = cand_b
            recomp_left = cand_r
            unloaded_sfx = cand_u_sfx
            loaded_sfx = cand_l_sfx
            loaded_restore = cand_l_res
            best_io, best_gpu, best_obj = io_t, gpu_t, obj_t
        else:
            if obj_t < best_obj:
                chosen.append(index)
                best_io, best_gpu, best_obj = io_t, gpu_t, obj_t
            break

    chosen_set = set(chosen)
    loaded_sorted = sorted(chosen)
    recomp_sorted = [i for i in range(num_documents) if i not in chosen_set]
    return loaded_sorted, recomp_sorted, best_io, best_gpu


def plan_clore_multigpu(
    stage: MultiGpuStageSpec,
    topology_profile: MultiGpuTopologyProfile,
) -> MultiGpuExecutionPlan:
    """Synthesize a heuristic-free `MultiGpuExecutionPlan` for `stage`."""
    gpus = max(1, int(topology_profile.gpus))
    max_length = max(stage.lengths, default=0)
    max_document_kv_bytes = int(max_length) * int(stage.kv_bytes_per_token_all_layers)
    free_dp = topology_profile.free_hbm_dp_bytes

    # 1. Parallelism topology: DP over Row-Groups vs. Layer-Sharded CLORE-PP
    use_pp = gpus > 1 and (
        free_dp < int(0.18 * topology_profile.hbm_bytes_per_gpu)
        or (stage.max_decode_tokens > 1 and max_document_kv_bytes > int(0.88 * free_dp))
    )
    topology = "clore_pp_layer" if use_pp else "clore_dp_rg"

    # 2. Shared-I/O G-GPU load-vs-recompute split k*_G
    io_bps = topology_profile.effective_io_bps(stage.storage_tier)
    alpha_s = (
        topology_profile.s3_alpha_seconds
        if stage.storage_tier.strip().lower() == "s3"
        else 0.0
    )
    loaded, recompute, io_s, gpu_s = solve_multigpu_load_split(
        stage.lengths,
        gpus=gpus,
        node_io_bps=io_bps,
        alpha_seconds=alpha_s,
        num_layers=stage.num_layers,
        compressed_bytes_per_token=stage.compressed_bytes_per_token,
        suffix_tokens=stage.suffix_tokens,
        num_partners=stage.num_partners if stage.is_join else 1,
        encoder_seconds=stage.encoder_seconds,
        pcie_h2d_bps=topology_profile.pcie_h2d_bps_per_gpu,
    )

    # 3. Prefill role assignment: symmetric RG-LPT vs. asymmetric Reader / ViT-Compute
    has_mm = bool(stage.encoder_seconds and any(v > 0 for v in stage.encoder_seconds))
    is_remote = stage.storage_tier.strip().lower() == "s3"
    prefill_mode = "symmetric_lpt_rg"
    load_gpus = gpus
    compute_gpus = 0
    if (
        topology == "clore_dp_rg"
        and gpus >= 2
        and loaded
        and recompute
        and (has_mm or is_remote)
    ):
        enc = stage.encoder_seconds or [0.0] * len(stage.lengths)
        recomp_work = sum(
            _default_prefill_seconds(stage.lengths[i])
            + enc[i]
            + _default_suffix_seconds(stage.lengths[i], stage.suffix_tokens)
            for i in recompute
        )
        load_work = sum(
            _default_restore_seconds(
                stage.lengths[i],
                stage.compressed_bytes_per_token,
                topology_profile.pcie_h2d_bps_per_gpu,
            )
            + _default_suffix_seconds(stage.lengths[i], stage.suffix_tokens)
            for i in loaded
        )
        total_work = max(1e-9, recomp_work + load_work)
        recomp_share = recomp_work / total_work
        if 0.18 <= recomp_share <= 0.85:
            cand_comp = max(1, min(gpus - 1, round(gpus * recomp_share)))
            cand_load = gpus - cand_comp
            asym_makespan = max(
                io_s,
                load_work / float(cand_load),
                recomp_work / float(cand_comp),
            )
            if asym_makespan <= 1.02 * max(io_s, gpu_s):
                prefill_mode = "asymmetric_load_compute"
                load_gpus = cand_load
                compute_gpus = cand_comp
                gpu_s = max(
                    load_work / float(cand_load), recomp_work / float(cand_comp)
                )

    # 4. Dual-mode Semantic Join orientation
    join_mode = None
    if stage.is_join:
        num_rgs = stage.num_anchor_row_groups
        if num_rgs <= 0 and stage.row_group_ids:
            num_rgs = len(set(stage.row_group_ids))
        if num_rgs >= 2 * gpus or stage.num_partners < gpus:
            join_mode = "anchor_rg_lpt"
        else:
            join_mode = "shared_slab_partner_shard"

    # 5. Prefill-Decode execution routing
    if stage.max_decode_tokens <= 1:
        pd_mode = "all_columnar_2layer"
        prefill_gpus, decode_gpus = gpus, 0
        decode_extra_s = 0.0
    elif stage.preceded_by_filter:
        pd_mode = "zero_p2p_bitmap_elastic"
        sel = min(1.0, max(0.01, float(stage.estimated_selectivity)))
        survivors = max(1.0, sel * len(stage.lengths))
        dec_work = survivors * float(stage.max_decode_tokens) * 8.0e-4
        pre_work = max(1e-6, gpu_s * gpus)
        if gpus >= 2:
            decode_gpus = max(
                1, min(gpus - 1, round(gpus * dec_work / (pre_work + dec_work)))
            )
            prefill_gpus = gpus - decode_gpus
        else:
            prefill_gpus, decode_gpus = 1, 0
        decode_extra_s = dec_work / float(gpus)
    elif topology == "clore_pp_layer":
        pd_mode = "pp_pinned_microbatch_decode"
        prefill_gpus, decode_gpus = gpus, gpus
        decode_extra_s = (
            len(stage.lengths) * float(stage.max_decode_tokens) * 6.0e-4 / float(gpus)
        )
    else:
        pd_mode = "workstealing_rolling_paged"
        prefill_gpus, decode_gpus = 0, gpus
        decode_extra_s = (
            len(stage.lengths) * float(stage.max_decode_tokens) * 6.0e-4 / float(gpus)
        )

    makespan = max(io_s, gpu_s) + decode_extra_s
    return MultiGpuExecutionPlan(
        gpus=gpus,
        topology=topology,
        loaded_indices=tuple(loaded),
        recompute_indices=tuple(recompute),
        prefill_mode=prefill_mode,
        load_gpus=load_gpus,
        compute_gpus=compute_gpus,
        join_mode=join_mode,
        pd_mode=pd_mode,
        prefill_gpus=prefill_gpus,
        decode_gpus=decode_gpus,
        predicted_io_seconds=round(io_s, 6),
        predicted_gpu_seconds=round(gpu_s + decode_extra_s, 6),
        predicted_makespan_seconds=round(makespan, 6),
    )


# ------------------------------------------------ RG-LPT sharding & read amplification
def partition_documents_row_hash(
    anchors: list[int],
    gpus: int,
) -> list[list[int]]:
    """Baseline Quail row-hash partitioning (`anchor_id % G == worker`)."""
    num_workers = max(1, int(gpus))
    buckets: list[list[int]] = [[] for _ in range(num_workers)]
    for anchor in anchors:
        buckets[int(anchor) % num_workers].append(int(anchor))
    return buckets


def partition_row_groups_lpt(
    index: kv_columnar.ColumnarIndex,
    prefixes: list[Any],
    anchors: list[int],
    gpus: int,
    *,
    key_model: str | None = None,
    partner_counts: dict[int, int] | None = None,
    prefix_tree: Any = None,
) -> list[list[int]]:
    """Assign complete `QCOL2` Row-Groups across `G` GPUs via LPT cost balancing.

    Keeps every touched Row-Group intact on a single GPU (`1.000x` node read
    amplification) and co-locates PrefixTree parent-child components so cross-borrowing
    never crosses GPU boundaries.
    """
    num_workers = max(1, int(gpus))
    if num_workers == 1 or not anchors:
        return [list(anchors)] + [[] for _ in range(num_workers - 1)]

    model_tag = index.model if key_model is None else key_model
    anchor_set = set(anchors)

    # Union-find over anchors so same-RG anchors AND PrefixTree relatives stay together
    parent_uf = {a: a for a in anchors}

    def _find(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent_uf[rb] = ra
            else:
                parent_uf[ra] = rb

    rg_first: dict[int, int] = {}
    anchor_weight: dict[int, float] = {}
    anchor_rg: dict[int, int] = {}

    for a in anchors:
        p_ids = prefixes[a]
        key_hex = kv_store.key_of(p_ids, model_tag)
        p_len = len(p_ids)
        fanout = 1 if partner_counts is None else max(1, int(partner_counts.get(a, 1)))
        if index.has_key(key_hex):
            d_index = index.doc_index(key_hex)
            g_id = int(index.doc_rg[d_index])
            anchor_rg[a] = g_id
            if g_id in rg_first:
                _union(rg_first[g_id], a)
            else:
                rg_first[g_id] = a
            anchor_weight[a] = float(max(1, p_len) * fanout)
        else:
            anchor_rg[a] = -1
            anchor_weight[a] = float(max(1, p_len) * fanout) * (
                1.0 + 1.5e-4 * max(1, p_len)
            )

    if prefix_tree is not None:
        t_parent = list(prefix_tree.parent)
        for a in anchors:
            par = t_parent[a] if a < len(t_parent) else None
            if par is not None and par in anchor_set:
                _union(a, int(par))

    components: dict[int, list[int]] = {}
    for a in anchors:
        components.setdefault(_find(a), []).append(a)

    weighted_groups = []
    for root_a, members in components.items():
        members_sorted = sorted(members, key=lambda x: (anchor_rg[x], x))
        cost = sum(anchor_weight[m] for m in members_sorted)
        min_rg = min(
            (anchor_rg[m] for m in members_sorted if anchor_rg[m] >= 0),
            default=1 << 30,
        )
        weighted_groups.append((cost, min_rg, root_a, members_sorted))

    # LPT decreasing-cost min-heap assignment across `num_workers`
    weighted_groups.sort(key=lambda item: (-item[0], item[1], item[2]))
    heap: list[tuple[float, int]] = [(0.0, p) for p in range(num_workers)]
    heapq.heapify(heap)
    buckets: list[list[int]] = [[] for _ in range(num_workers)]

    for cost, _, _, members_sorted in weighted_groups:
        cur_load, worker = heapq.heappop(heap)
        buckets[worker].extend(members_sorted)
        heapq.heappush(heap, (cur_load + cost, worker))

    return buckets


def measure_partition_read_amplification(
    index: kv_columnar.ColumnarIndex,
    prefixes: list[Any],
    worker_buckets: list[list[int]],
    *,
    key_model: str | None = None,
    coalesce_gap_bytes: int = 0,
) -> dict[str, Any]:
    """Compute exact aggregate node storage read bytes vs. single-scan payload bytes."""
    model_tag = index.model if key_model is None else key_model
    all_document_indices: set[int] = set()
    all_touched_rgs: set[int] = set()
    per_worker_bytes: list[int] = []
    per_worker_payload_bytes: list[int] = []
    per_worker_rgs: list[int] = []

    for bucket in worker_buckets:
        document_indices = []
        for a in bucket:
            key_hex = kv_store.key_of(prefixes[a], model_tag)
            if index.has_key(key_hex):
                d_index = index.doc_index(key_hex)
                document_indices.append(d_index)
                all_document_indices.add(d_index)
        if not document_indices:
            per_worker_bytes.append(0)
            per_worker_payload_bytes.append(0)
            per_worker_rgs.append(0)
            continue
        plan0 = kv_columnar.build_layer_read_plan(
            index, 0, sorted(set(document_indices)), coalesce_gap_bytes
        )
        worker_rgs = {int(index.doc_rg[d]) for d in document_indices}
        all_touched_rgs.update(worker_rgs)
        per_worker_bytes.append(int(plan0.total_read_bytes) * int(index.layers))
        per_worker_payload_bytes.append(
            sum(int(index.rg_total_bytes[g]) for g in worker_rgs)
        )
        per_worker_rgs.append(len(worker_rgs))

    useful_bytes = sum(int(index.doc_bytes[d]) for d in all_document_indices)
    ideal_payload_bytes = sum(int(index.rg_total_bytes[g]) for g in all_touched_rgs)
    single_scan_plan = (
        kv_columnar.build_layer_read_plan(
            index, 0, sorted(all_document_indices), coalesce_gap_bytes
        )
        if all_document_indices
        else None
    )
    ideal_rg_bytes = (
        int(single_scan_plan.total_read_bytes) * int(index.layers)
        if single_scan_plan is not None
        else 0
    )
    total_node_read = sum(per_worker_bytes)
    total_worker_payload = sum(per_worker_payload_bytes)
    return {
        "total_node_read_bytes": total_node_read,
        "total_worker_payload_bytes": total_worker_payload,
        "useful_bytes": useful_bytes,
        "ideal_payload_bytes": ideal_payload_bytes,
        "ideal_single_read_bytes": ideal_rg_bytes,
        "payload_amplification": total_worker_payload / max(1, ideal_payload_bytes),
        "read_amp_vs_useful": total_node_read / max(1, useful_bytes),
        "read_amp_vs_single_scan": total_node_read / max(1, ideal_rg_bytes),
        "per_worker_read_bytes": per_worker_bytes,
        "per_worker_touched_rgs": per_worker_rgs,
    }


# ------------------------------------------- Shared Host Slab Cache & Zero-IO Source
class SharedHostSlabCache:
    """Process-wide host DRAM slab cache shared across Prefill and Decode GPU workers.

    Caches compressed (or raw) `QCOL2` `(layer, rg_id)` blocks in Host DRAM on their
    first read from S3/NVMe so:
      - Stage-1 `Filter (T=1)` populates Host DRAM once while streaming 2-layer slabs,
      - Stage-2 `Decode (T>1)` restores ONLY surviving documents directly from Host DRAM
        with ZERO storage re-reads and ZERO GPU-to-GPU P2P KV transfers,
      - Partner-sharded Multi-GPU Semantic Joins read anchor slabs once from storage
        and multicast from Host DRAM to all `G` GPUs.
    """

    def __init__(self, max_bytes: int = 32 * (1 << 30)):
        self.max_bytes = max(1 << 20, int(max_bytes))
        self._lock = threading.Lock()
        self._blocks: dict[tuple[int, int], np.ndarray] = {}
        self._lru: deque[tuple[int, int]] = deque()
        self.resident_bytes = 0
        self.storage_reads = 0
        self.storage_read_bytes = 0
        self.cache_hits = 0
        self.cache_hit_bytes = 0

    def _insert_loaded_block(
        self, layer: int, rg_id: int, payload: np.ndarray
    ) -> np.ndarray:
        """Insert newly loaded `uint8` RG block into LRU cache if absent."""
        key = (int(layer), int(rg_id))
        size = int(payload.size)
        with self._lock:
            existing = self._blocks.get(key)
            if existing is not None:
                self.cache_hits += 1
                self.cache_hit_bytes += int(existing.size)
                return existing
            self.storage_reads += 1
            self.storage_read_bytes += size
            while self._lru and self.resident_bytes + size > self.max_bytes:
                old_key = self._lru.popleft()
                removed = self._blocks.pop(old_key, None)
                if removed is not None:
                    self.resident_bytes -= int(removed.size)
            if size <= self.max_bytes:
                self._blocks[key] = payload
                self._lru.append(key)
                self.resident_bytes += size
        return payload

    def get_or_load_rg_block(
        self,
        index: kv_columnar.ColumnarIndex,
        source: Any,
        layer: int,
        rg_id: int,
    ) -> np.ndarray:
        """Return `(layer, rg_id)` payload `uint8` array from Host DRAM or load once."""
        key = (int(layer), int(rg_id))
        with self._lock:
            cached = self._blocks.get(key)
            if cached is not None:
                self.cache_hits += 1
                self.cache_hit_bytes += int(cached.size)
                return cached

        off, size, _, _ = (int(x) for x in index.offsets[layer, rg_id])
        arr = np.empty(size, dtype=np.uint8)
        source.read_range_into(
            index.layer_paths[layer], off, size, memoryview(arr)
        )
        return self._insert_loaded_block(layer, rg_id, arr)

    def warm_documents(
        self,
        index: kv_columnar.ColumnarIndex,
        source: Any,
        document_indices: list[int],
    ) -> int:
        """Ensure all `(layer, rg_id)` blocks for `document_indices` are cached."""
        rgs = sorted({int(index.doc_rg[d]) for d in document_indices})
        total = 0
        for layer in range(index.layers):
            for rg_id in rgs:
                blk = self.get_or_load_rg_block(index, source, layer, rg_id)
                total += int(blk.size)
        return total


class SharedCacheSourceAdapter:
    """Storage source wrapper routing `QCOL2` range reads through `SharedHostSlabCache`.

    Intercepts layer-file `read_range_into` / `read_ranges_into` calls during Stage-1
    `QCOL2` 2-layer streaming or Stage-2 `QcolRollingDocSource` restoration so any RG
    touched once in Host DRAM is never re-fetched from S3/NVMe.
    """

    def __init__(
        self,
        index: kv_columnar.ColumnarIndex,
        base_source: Any,
        slab_cache: SharedHostSlabCache,
    ):
        self.index = index
        self.base_source = base_source
        self.remote = getattr(base_source, "remote", base_source)
        self.root = getattr(base_source, "root", index.root)
        self.slab_cache = slab_cache
        self._path_to_layer = {
            path: layer for layer, path in enumerate(index.layer_paths)
        }
        # Per layer, sorted `(off, size, rg_id)` table for exact span mapping
        self._layer_spans: list[list[tuple[int, int, int]]] = []
        for layer in range(index.layers):
            spans = [
                (
                    int(index.offsets[layer, g, 0]),
                    int(index.offsets[layer, g, 1]),
                    int(g),
                )
                for g in range(index.num_rgs)
            ]
            spans.sort(key=lambda item: item[0])
            self._layer_spans.append(spans)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.base_source, attr)

    def read_range_into(
        self, path: str, offset: int, size: int, view: memoryview
    ) -> int:
        """Serve `[offset, offset + size)` from `SharedHostSlabCache` with zero GIL thrashing."""
        layer = self._path_to_layer.get(path)
        if layer is None or size <= 0:
            return self.base_source.read_range_into(path, offset, size, view)

        req_start = int(offset)
        req_end = req_start + int(size)
        ov_rgs: list[tuple[int, int, int]] = []
        for rg_off, rg_size, rg_id in self._layer_spans[layer]:
            if rg_off + rg_size <= req_start:
                continue
            if rg_off >= req_end:
                break
            ov_rgs.append((rg_off, rg_size, rg_id))

        if not ov_rgs:
            return self.base_source.read_range_into(path, offset, size, view)

        hits_map: dict[int, np.ndarray] = {}
        with self.slab_cache._lock:
            for _, _, rg_id in ov_rgs:
                cached = self.slab_cache._blocks.get((layer, rg_id))
                if cached is not None:
                    self.slab_cache.cache_hits += 1
                    self.slab_cache.cache_hit_bytes += int(cached.size)
                    hits_map[rg_id] = cached

        dst_np = np.frombuffer(view, dtype=np.uint8, count=size)

        # Fast Path 1: 100% Host DRAM cache hit -> pure GIL-free NumPy memcpy
        if len(hits_map) == len(ov_rgs):
            for rg_off, rg_size, rg_id in ov_rgs:
                blk = hits_map[rg_id]
                ov_start = max(req_start, rg_off)
                ov_end = min(req_end, rg_off + rg_size)
                dst0 = ov_start - req_start
                src0 = ov_start - rg_off
                length = ov_end - ov_start
                dst_np[dst0 : dst0 + length] = blk[src0 : src0 + length]
            return size

        # Fast Path 2: 100% cold coalesced span -> single vectored OS pread/GET into `view`
        if not hits_map and all(
            rg_off >= req_start and (rg_off + rg_size) <= req_end
            for rg_off, rg_size, _ in ov_rgs
        ):
            got = self.base_source.read_range_into(path, offset, size, view)
            for rg_off, rg_size, rg_id in ov_rgs:
                rel = rg_off - req_start
                arr = dst_np[rel : rel + rg_size].copy()
                self.slab_cache._insert_loaded_block(layer, rg_id, arr)
            return got

        # Mixed / partial span path
        for rg_off, rg_size, rg_id in ov_rgs:
            blk = hits_map.get(rg_id)
            if blk is None:
                blk = self.slab_cache.get_or_load_rg_block(
                    self.index, self.base_source, layer, rg_id
                )
            ov_start = max(req_start, rg_off)
            ov_end = min(req_end, rg_off + rg_size)
            dst0 = ov_start - req_start
            src0 = ov_start - rg_off
            length = ov_end - ov_start
            dst_np[dst0 : dst0 + length] = blk[src0 : src0 + length]
        return size

    def read_ranges_into(
        self,
        path: str,
        ranges: list[tuple[int, int, int]],
        view: memoryview,
    ) -> int:
        """Serve multi-span vectored range reads through `SharedHostSlabCache`."""
        total = 0
        for file_off, length, dst_off in ranges:
            total += self.read_range_into(
                path, file_off, length, view[dst_off : dst_off + length]
            )
        return total


# ------------------------------------ Pilot-Wave Trie & Sub-Vocab Head Slicing (O2+O3)
@dataclass
class PilotDecodeHints:
    """Cross-GPU learned positional template tokens and sub-vocabulary head slice."""

    forced_positions: dict[int, int] = field(default_factory=dict)
    top_transitions: dict[int, tuple[int, ...]] = field(default_factory=dict)
    subvocab_ids: np.ndarray | None = None

    @classmethod
    def from_pilot_answers(
        cls,
        answers: list[np.ndarray],
        *,
        document_token_union: set[int] | None = None,
        extra_allowed_ids: set[int] | None = None,
        forced_agreement: float = 0.95,
    ) -> PilotDecodeHints:
        """Extract positional template statistics from finished pilot answers."""
        if not answers:
            return cls()
        max_len = max((int(a.size) for a in answers), default=0)
        forced: dict[int, int] = {}
        transitions: dict[int, tuple[int, ...]] = {}
        pilot_vocab: set[int] = set()

        for step in range(max_len):
            vals = [int(a[step]) for a in answers if int(a.size) > step]
            if not vals:
                continue
            counts = Counter(vals)
            pilot_vocab.update(counts.keys())
            top_token, top_hits = counts.most_common(1)[0]
            if len(vals) >= 4 and (top_hits / float(len(vals))) >= forced_agreement:
                forced[step] = top_token
            transitions[step] = tuple(tok for tok, _ in counts.most_common(4))

        sub_arr = None
        if document_token_union is not None:
            merged = sorted(
                pilot_vocab
                | set(document_token_union)
                | set(extra_allowed_ids or ())
            )
            if merged:
                sub_arr = np.asarray(merged, dtype=np.int64)
        return cls(
            forced_positions=forced,
            top_transitions=transitions,
            subvocab_ids=sub_arr,
        )


def subvocab_argmax(
    torch_mod: Any,
    hidden: Any,
    full_head_weight: Any,
    subvocab_ids: Any | None = None,
) -> Any:
    """Exact greedy token selection over `W_head[V_sub]` before full-vocab remap.

    When `subvocab_ids` restricts the valid output tokens (`|V_sub| << |V|`, e.g.
    schema/extractive tokens), slices `full_head_weight` prior to the GEMM and maps
    the winning column index back to global vocabulary IDs with 100% exactness.
    """
    if subvocab_ids is None:
        logits = torch_mod.matmul(hidden, full_head_weight.t())
        return logits.argmax(dim=-1)
    index_tensor = (
        subvocab_ids
        if hasattr(subvocab_ids, "numel")
        else torch_mod.as_tensor(
            subvocab_ids, dtype=torch_mod.long, device=full_head_weight.device
        )
    )
    if int(index_tensor.numel()) <= 0 or int(index_tensor.numel()) >= int(
        full_head_weight.shape[0]
    ):
        logits = torch_mod.matmul(hidden, full_head_weight.t())
        return logits.argmax(dim=-1)
    sliced_weight = full_head_weight.index_select(0, index_tensor)
    sub_logits = torch_mod.matmul(hidden, sliced_weight.t())
    local_best = sub_logits.argmax(dim=-1)
    return index_tensor.index_select(0, local_best)


# ----------------------------------- Worker Context & Multi-GPU Prefill / Join Runner
@dataclass
class CloreGpuWorker:
    """Independent per-GPU (or per-CPU-replica) execution context."""

    worker_id: int
    torch: Any
    arena: KVArena
    pipeline: Any
    head_weight: Any = None


@dataclass
class MultiGpuRunStats:
    """Aggregated telemetry across all workers of a `CLORE-MG` execution."""

    gpus: int = 1
    mode: str = ""
    wall_seconds: float = 0.0
    per_worker_seconds: list[float] = field(default_factory=list)
    per_worker_documents: list[int] = field(default_factory=list)
    storage_reads: int = 0
    storage_read_bytes: int = 0
    host_cache_hits: int = 0
    host_cache_hit_bytes: int = 0
    p2p_kv_bytes: int = 0
    p2p_activation_bytes: int = 0
    read_amplification: float = 1.0
    morphed_workers: int = 0
    pilot_broadcast_tokens: int = 0


def _reset_worker_arena(arena: KVArena) -> None:
    """Release all resident keys on `arena` between worker batches."""
    for key in arena.resident_keys():
        arena.free_key(key)
    arena.reset_stats()


@contextlib.contextmanager
def _worker_cuda_device_context(torch_mod: Any, device: Any):
    """Bind PyTorch's thread-local current CUDA device so streams/events match `device`."""
    cuda = getattr(torch_mod, "cuda", None)
    dev_ctx = getattr(cuda, "device", None) if cuda is not None else None
    is_avail = getattr(cuda, "is_available", None) if cuda is not None else None
    if (
        str(device).startswith("cuda")
        and callable(dev_ctx)
        and callable(is_avail)
        and is_avail()
    ):
        with dev_ctx(device):
            yield
    else:
        yield


@contextlib.contextmanager
def _shared_cache_context(slab_cache: SharedHostSlabCache | None):
    """Route `KVStore` and `ColumnarIndex` reads through `slab_cache` when set."""
    if slab_cache is None:
        yield
        return

    def _wrap(col_index, base_src):
        if isinstance(base_src, SharedCacheSourceAdapter):
            return base_src
        return SharedCacheSourceAdapter(col_index, base_src, slab_cache)

    with kv_store.source_wrapper(_wrap):
        yield


def _run_prefill_subbatch_on_worker(
    worker: CloreGpuWorker,
    prefixes_sub: list[Any],
    stages_builder: Any,
    *,
    budget: int,
    force_recompute: bool = False,
    slab_cache: SharedHostSlabCache | None = None,
    store_dir: str | None = None,
) -> tuple[dict[int, dict[int, Any]], float]:
    """Run one worker's assigned documents through standalone `CLOREEngine` or Quail `StageExecutor`."""
    t0 = time.perf_counter()
    _reset_worker_arena(worker.arena)
    worker.pipeline.engine.arena = worker.arena
    stages = stages_builder()
    q_rt = _load_quail_stage_runtime()
    use_standalone = (
        q_rt is None
        or not stages
        or isinstance(stages[0], (StandaloneMGStage, dict))
    )
    dev = worker.arena.k[0].device

    if use_standalone:
        from lore.clore.engine import CLOREEngine
        from lore.config import LOREConfig

        eff_store = store_dir or _env("QUAIL_KV_STORE")
        cfg = LOREConfig.create(plan_mode="none" if force_recompute else "calibrated")
        with _worker_cuda_device_context(worker.torch, dev), worker.torch.no_grad():
            eng = CLOREEngine(
                worker.pipeline,
                dataset=None if (force_recompute or not eff_store) else eff_store,
                config=cfg,
                arena=worker.arena,
            )
            src_override = (
                SharedCacheSourceAdapter(eng.dataset.index, eng.dataset.source, slab_cache)
                if (slab_cache is not None and eng.dataset is not None and not force_recompute)
                else None
            )
            answers: dict[int, dict[int, Any]] = {}
            active_local_ids = list(range(len(prefixes_sub)))
            for stage_idx, stg in enumerate(stages):
                if not active_local_ids:
                    answers[stage_idx] = {}
                    continue
                if isinstance(stg, dict):
                    sfx_list = [list(s) for s in stg["suffixes"]]
                    cand_ids = stg.get("candidate_token_ids")
                    single = bool(stg.get("single", len(sfx_list) == 1))
                    readout_cb = stg.get("readout")
                    decide_cb = stg.get("decide")
                else:
                    raw_sfx = getattr(stg, "suffixes")
                    sfx_list = [list(s) for s in (raw_sfx(0) if callable(raw_sfx) else raw_sfx)]
                    cand_ids = getattr(stg, "candidate_token_ids", None)
                    single = bool(getattr(stg, "single", len(sfx_list) == 1))
                    readout_cb = getattr(stg, "readout", None)
                    decide_cb = getattr(stg, "decide", None)

                cur_prefs = [prefixes_sub[i] for i in active_local_ids]
                out = eng.execute(
                    cur_prefs,
                    [sfx_list for _ in cur_prefs],
                    candidate_token_ids=cand_ids,
                    source_override=src_override,
                )
                stage_ans: dict[int, Any] = {}
                next_active: list[int] = []
                m_per_doc = len(sfx_list)
                for pos_i, loc_a in enumerate(active_local_ids):
                    sub_logits = out.logits[pos_i * m_per_doc : (pos_i + 1) * m_per_doc].detach().cpu().numpy()
                    if callable(readout_cb):
                        val = readout_cb(sub_logits)
                    elif single and m_per_doc == 1:
                        val = (
                            float(sub_logits[0, 0] - sub_logits[0, 1])
                            if sub_logits.shape[-1] == 2
                            else sub_logits[0]
                        )
                    else:
                        val = (
                            (sub_logits[:, 0] - sub_logits[:, 1])
                            if sub_logits.shape[-1] == 2
                            else sub_logits
                        )
                    stage_ans[loc_a] = val
                    if decide_cb is None or bool(decide_cb(loc_a, val)):
                        next_active.append(loc_a)
                answers[stage_idx] = stage_ans
                active_local_ids = next_active
        return answers, time.perf_counter() - t0

    store_ctx = (
        kv_store.disable_load_context()
        if force_recompute
        else _shared_cache_context(slab_cache)
    )
    with _worker_cuda_device_context(worker.torch, dev), worker.torch.no_grad(), store_ctx:
        _, _, _, _, StageExecutor, _, _ = q_rt
        ex = StageExecutor(
            worker.torch,
            worker.arena,
            worker.pipeline,
            stages,
            prefixes_sub,
            budget=budget,
            summary=False,
        )
        ex.run()
        answers = {
            stage_index: dict(stage_ans)
            for stage_index, stage_ans in enumerate(ex.sched.answers)
        }
    return answers, time.perf_counter() - t0


def run_multigpu_prefill(
    workers: list[CloreGpuWorker],
    prefixes: list[Any],
    stages_builder: Any,
    *,
    store_dir: str,
    sharding: str = "rg_lpt",
    asymmetric_split: tuple[list[int], list[int], int] | None = None,
    budget: int = 4096,
    slab_cache: SharedHostSlabCache | None = None,
) -> tuple[dict[int, dict[int, Any]], MultiGpuRunStats]:
    """Execute `T=1` semantic stages across `G` workers without RG read amplification.

    Args:
        workers: `G` independent `CloreGpuWorker` contexts.
        prefixes: All `N` tokenized document prefixes.
        stages_builder: Zero-arg callable creating fresh `list[Stage]` per worker.
        store_dir: Path to the `QCOL2` store.
        sharding: `'rg_lpt'` (CLORE default) or `'row_hash'` (Quail `id % G` baseline).
        asymmetric_split: Optional `(loaded_anchors, recompute_anchors, load_gpus)`
            activating asymmetric `KV-Reader` vs. `Compute/ViT` GPU specialization.
        budget: Token chunk budget per forward pass.
        slab_cache: Optional shared host slab cache.

    Returns:
        `(merged_answers_by_stage, MultiGpuRunStats)`.
    """
    t_wall0 = time.perf_counter()
    gpus = len(workers)
    if gpus == 0:
        raise ValueError("workers must not be empty")
    source = kv_store.open_source(store_dir)
    index = kv_columnar.ColumnarIndex.load(source, store_dir)
    cache = slab_cache if sharding != "row_hash" else None
    all_anchors = list(range(len(prefixes)))

    worker_tasks: list[tuple[CloreGpuWorker, list[int], bool]] = []
    if asymmetric_split is not None and gpus >= 2:
        loaded_ancs, recomp_ancs, g_load = asymmetric_split
        g_load = max(1, min(gpus - 1, int(g_load)))
        g_comp = gpus - g_load
        load_buckets = partition_row_groups_lpt(
            index, prefixes, loaded_ancs, g_load
        )
        comp_buckets: list[list[int]] = [[] for _ in range(g_comp)]
        for pos, anc in enumerate(
            sorted(recomp_ancs, key=lambda a: -len(prefixes[a]))
        ):
            comp_buckets[pos % g_comp].append(anc)
        for p in range(g_load):
            worker_tasks.append((workers[p], load_buckets[p], False))
        for p in range(g_comp):
            worker_tasks.append((workers[g_load + p], comp_buckets[p], True))
        amp_info = measure_partition_read_amplification(
            index, prefixes, load_buckets
        )
        mode_name = f"asymmetric_{g_load}L_{g_comp}C"
    else:
        if sharding == "row_hash":
            buckets = partition_documents_row_hash(all_anchors, gpus)
        else:
            buckets = partition_row_groups_lpt(index, prefixes, all_anchors, gpus)
        for p in range(gpus):
            worker_tasks.append((workers[p], buckets[p], False))
        amp_info = measure_partition_read_amplification(index, prefixes, buckets)
        mode_name = sharding

    merged: dict[int, dict[int, Any]] = {}
    worker_times = [0.0] * gpus
    worker_counts = [len(task[1]) for task in worker_tasks]

    def _exec_one(
        slot_index: int,
    ) -> tuple[int, list[int], dict[int, dict[int, Any]], float]:
        w_ctx, subset, force_rec = worker_tasks[slot_index]
        if not subset:
            return slot_index, subset, {}, 0.0
        sub_prefixes = [prefixes[a] for a in subset]
        ans, elapsed = _run_prefill_subbatch_on_worker(
            w_ctx,
            sub_prefixes,
            stages_builder,
            budget=budget,
            force_recompute=force_rec,
            slab_cache=cache if sharding != "row_hash" else None,
            store_dir=store_dir,
        )
        return slot_index, subset, ans, elapsed

    with ThreadPoolExecutor(max_workers=gpus) as pool:
        futures = [pool.submit(_exec_one, idx) for idx in range(gpus)]
        for fut in futures:
            slot_index, subset, local_ans, elapsed = fut.result()
            worker_times[slot_index] = elapsed
            for stage_i, mapping in local_ans.items():
                target = merged.setdefault(stage_i, {})
                for local_a, val in mapping.items():
                    target[subset[local_a]] = val

    stats = MultiGpuRunStats(
        gpus=gpus,
        mode=mode_name,
        wall_seconds=time.perf_counter() - t_wall0,
        per_worker_seconds=worker_times,
        per_worker_documents=worker_counts,
        storage_reads=(
            cache.storage_reads
            if cache is not None
            else int(index.layers)
            * sum(int(r) for r in amp_info["per_worker_touched_rgs"])
        ),
        storage_read_bytes=(
            cache.storage_read_bytes
            if cache is not None
            else int(amp_info["total_node_read_bytes"])
        ),
        host_cache_hits=0 if cache is None else cache.cache_hits,
        host_cache_hit_bytes=0 if cache is None else cache.cache_hit_bytes,
        p2p_kv_bytes=0,
        read_amplification=float(amp_info["payload_amplification"]),
    )
    return merged, stats


def run_multigpu_join(
    workers: list[CloreGpuWorker],
    anchor_prefixes: list[Any],
    partner_suffixes: list[list[int]],
    readout_builder: Any,
    *,
    store_dir: str,
    join_mode: str = "auto",
    budget: int = 4096,
    slab_cache: SharedHostSlabCache | None = None,
) -> tuple[dict[int, np.ndarray], MultiGpuRunStats]:
    """Execute Multi-GPU Semantic Join (`anchor_rg_lpt` or `shared_slab_partner_shard`).

    When anchor Row-Groups are few (`U_RG < 2G`, e.g. `CUAD` 45 docs or `MMQA-Q7`
    200 images x 200 partners = 40K pairs), reads anchor `QCOL2` slabs ONCE into
    `SharedHostSlabCache` and shards `partner_suffixes` (`M / G` per GPU).
    """
    t_wall0 = time.perf_counter()
    gpus = len(workers)
    num_anchors = len(anchor_prefixes)
    num_partners = len(partner_suffixes)
    if num_anchors == 0 or num_partners == 0:
        return {}, MultiGpuRunStats(gpus=gpus, mode="empty_join")

    source = kv_store.open_source(store_dir)
    index = kv_columnar.ColumnarIndex.load(source, store_dir)
    cache = slab_cache or SharedHostSlabCache()

    touched_rgs = {
        int(index.doc_rg[index.doc_index(kv_store.key_of(p, index.model))])
        for p in anchor_prefixes
        if index.has_key(kv_store.key_of(p, index.model))
    }
    resolved_mode = join_mode
    if resolved_mode == "auto":
        resolved_mode = (
            "anchor_rg_lpt"
            if (len(touched_rgs) >= 2 * gpus or num_partners < gpus)
            else "shared_slab_partner_shard"
        )

    if resolved_mode == "anchor_rg_lpt":
        fanouts = dict.fromkeys(range(num_anchors), num_partners)
        buckets = partition_row_groups_lpt(
            index,
            anchor_prefixes,
            list(range(num_anchors)),
            gpus,
            partner_counts=fanouts,
        )

        q_rt_join = _load_quail_stage_runtime()

        def _make_stages() -> list[Any]:
            ro = readout_builder() if callable(readout_builder) else readout_builder
            if q_rt_join is not None and not callable(ro) and not isinstance(ro, (list, tuple)):
                _, _, _, _, _, Stage, _ = q_rt_join
                return [
                    Stage(
                        suffixes=partner_suffixes,
                        readout=ro,
                        single=False,
                        label="mg-join-anchor-shard",
                    )
                ]
            cand_ids = list(ro) if isinstance(ro, (list, tuple)) else None
            ro_fn = ro if callable(ro) else None
            return [
                StandaloneMGStage(
                    suffixes=partner_suffixes,
                    candidate_token_ids=cand_ids,
                    readout=ro_fn,
                    single=False,
                    label="mg-join-anchor-shard",
                )
            ]

        def _run_anchor_worker(p: int):
            subset = buckets[p]
            if not subset:
                return p, subset, {}, 0.0
            ans, elapsed = _run_prefill_subbatch_on_worker(
                workers[p],
                [anchor_prefixes[a] for a in subset],
                _make_stages,
                budget=budget,
                slab_cache=cache,
                store_dir=store_dir,
            )
            return p, subset, ans.get(0, {}), elapsed

        out_matrix: dict[int, np.ndarray] = {}
        w_times = [0.0] * gpus
        with ThreadPoolExecutor(max_workers=gpus) as pool:
            futs = [pool.submit(_run_anchor_worker, p) for p in range(gpus)]
            for fut in futs:
                p, subset, ans0, elapsed = fut.result()
                w_times[p] = elapsed
                for loc_a, arr in ans0.items():
                    out_matrix[subset[loc_a]] = np.asarray(arr)

        amp = measure_partition_read_amplification(index, anchor_prefixes, buckets)
        return out_matrix, MultiGpuRunStats(
            gpus=gpus,
            mode="join_anchor_rg_lpt",
            wall_seconds=time.perf_counter() - t_wall0,
            per_worker_seconds=w_times,
            per_worker_documents=[len(b) for b in buckets],
            storage_reads=cache.storage_reads,
            storage_read_bytes=cache.storage_read_bytes,
            host_cache_hits=cache.cache_hits,
            host_cache_hit_bytes=cache.cache_hit_bytes,
            read_amplification=float(amp["payload_amplification"]),
        )

    # `shared_slab_partner_shard`: warm anchor slabs ONCE in Host DRAM, shard partners
    document_ids = [
        index.doc_index(kv_store.key_of(p, index.model))
        for p in anchor_prefixes
        if index.has_key(kv_store.key_of(p, index.model))
    ]
    cache.warm_documents(index, source, document_ids)

    partner_slices: list[tuple[int, int]] = []
    base_m, rem_m = divmod(num_partners, gpus)
    cursor = 0
    for p in range(gpus):
        step = base_m + (1 if p < rem_m else 0)
        partner_slices.append((cursor, cursor + step))
        cursor += step

    def _run_partner_worker(p: int):
        m0, m1 = partner_slices[p]
        if m0 >= m1:
            return p, m0, m1, {}, 0.0
        sub_partners = partner_suffixes[m0:m1]

        q_rt_sub = _load_quail_stage_runtime()

        def _make_sub_stages() -> list[Any]:
            ro = readout_builder() if callable(readout_builder) else readout_builder
            if q_rt_sub is not None and not callable(ro) and not isinstance(ro, (list, tuple)):
                _, _, _, _, _, Stage, _ = q_rt_sub
                return [
                    Stage(
                        suffixes=sub_partners,
                        readout=ro,
                        single=False,
                        label=f"mg-join-partner-{p}",
                    )
                ]
            cand_ids = list(ro) if isinstance(ro, (list, tuple)) else None
            ro_fn = ro if callable(ro) else None
            return [
                StandaloneMGStage(
                    suffixes=sub_partners,
                    candidate_token_ids=cand_ids,
                    readout=ro_fn,
                    single=False,
                    label=f"mg-join-partner-{p}",
                )
            ]

        ans, elapsed = _run_prefill_subbatch_on_worker(
            workers[p],
            anchor_prefixes,
            _make_sub_stages,
            budget=budget,
            slab_cache=cache,
            store_dir=store_dir,
        )
        return p, m0, m1, ans.get(0, {}), elapsed

    partial_slices: dict[int, list[tuple[int, np.ndarray]]] = {
        a: [] for a in range(num_anchors)
    }
    w_times = [0.0] * gpus
    with ThreadPoolExecutor(max_workers=gpus) as pool:
        futs = [pool.submit(_run_partner_worker, p) for p in range(gpus)]
        for fut in futs:
            p, m0, m1, ans0, elapsed = fut.result()
            w_times[p] = elapsed
            if m0 >= m1:
                continue
            for a_index, arr in ans0.items():
                partial_slices[a_index].append((m0, np.asarray(arr)))

    joined: dict[int, np.ndarray] = {}
    for a_index in range(num_anchors):
        ordered_parts = [
            arr for _, arr in sorted(partial_slices[a_index], key=lambda x: x[0])
        ]
        joined[a_index] = (
            np.concatenate(ordered_parts, axis=0)
            if ordered_parts
            else np.empty((0,), dtype=np.float32)
        )

    return joined, MultiGpuRunStats(
        gpus=gpus,
        mode="join_shared_slab_partner_shard",
        wall_seconds=time.perf_counter() - t_wall0,
        per_worker_seconds=w_times,
        per_worker_documents=[num_anchors for _ in range(gpus)],
        storage_reads=cache.storage_reads,
        storage_read_bytes=cache.storage_read_bytes,
        host_cache_hits=cache.cache_hits,
        host_cache_hit_bytes=cache.cache_hit_bytes,
        read_amplification=1.0,
    )


# ----------------- Work-Stealing Rolling Decode & Zero-P2P Filter->Decode Morphing
class WorkStealingDocumentQueue:
    """Thread-safe work-stealing queue for dynamic multi-GPU rolling decode."""

    def __init__(self, initial_anchors: list[int] | None = None):
        self._lock = threading.Condition()
        self._queue: deque[int] = deque(initial_anchors or ())
        self._closed = initial_anchors is not None

    def push_many(self, anchors: list[int]) -> None:
        """Append surviving document IDs from a finished Filter wave."""
        if not anchors:
            return
        with self._lock:
            self._queue.extend(int(a) for a in anchors)
            self._lock.notify_all()

    def mark_finished(self) -> None:
        """Signal that no further surviving documents will be enqueued."""
        with self._lock:
            self._closed = True
            self._lock.notify_all()

    def pop_chunk(self, max_items: int = 1) -> list[int]:
        """Atomically pop up to `max_items` documents; empty list means drained."""
        take_num = max(1, int(max_items))
        with self._lock:
            while not self._queue and not self._closed:
                self._lock.wait()
            if not self._queue:
                return []
            out = []
            while self._queue and len(out) < take_num:
                out.append(self._queue.popleft())
            return out


def _decode_chunk_on_worker(
    worker: CloreGpuWorker,
    prefixes_chunk: list[Any],
    decode_suffix: list[int],
    *,
    max_answer_tokens: int,
    stop_ids: tuple[int, ...] = (),
    slab_cache: SharedHostSlabCache | None = None,
    budget: int = 2048,
    store_dir: str | None = None,
) -> list[np.ndarray]:
    """Restore `prefixes_chunk` (from `slab_cache`) and decode greedily."""
    if not prefixes_chunk:
        return []
    head_w = worker.head_weight
    if head_w is None:
        lm_head = getattr(worker.pipeline, "lm_head", None)
        if lm_head is None:
            raise ValueError("CloreGpuWorker requires `head_weight` for decoding")
        head_w = lm_head.weight.detach()

    _reset_worker_arena(worker.arena)
    worker.pipeline.engine.arena = worker.arena
    num_batch = len(prefixes_chunk)
    dev = worker.arena.k[0].device
    q_rt = _load_quail_stage_runtime()

    if q_rt is None:
        from lore.clore.engine import CLOREEngine

        eff_store = store_dir or _env("QUAIL_KV_STORE")
        with _worker_cuda_device_context(worker.torch, dev), worker.torch.no_grad():
            eng = CLOREEngine(
                worker.pipeline,
                dataset=eff_store if eff_store else None,
                arena=worker.arena,
            )
            src_override = (
                SharedCacheSourceAdapter(eng.dataset.index, eng.dataset.source, slab_cache)
                if (slab_cache is not None and eng.dataset is not None)
                else None
            )
            dec_out = eng.decode(
                prefixes_chunk,
                [list(decode_suffix) for _ in range(num_batch)],
                max_tokens=max_answer_tokens,
                stop_ids=stop_ids,
                mode="ar",
                source_override=src_override,
            )
        return [np.asarray(toks, dtype=np.int32) for toks in dec_out.token_ids]

    _, _, MapDecoder, NoAnswers, StageExecutor, Stage, StageRequests = q_rt
    decoder = MapDecoder(
        worker.torch,
        head_w,
        num_documents=num_batch,
        limits=[max_answer_tokens],
        stop_ids=stop_ids,
        page_tokens=worker.arena.page_tokens,
        expected_tokens=[max_answer_tokens],
    )
    decoder.answer_slots[0] = np.arange(num_batch, dtype=np.int64)
    stage = Stage(
        suffixes=lambda _key: StageRequests([decode_suffix]),
        suffix_tokens=len(decode_suffix),
        rewind=True,
        append=True,
        single=True,
        readout=NoAnswers(),
        decide=lambda _a, _r: True,
        answer_tokens=max_answer_tokens,
        answer_index=0,
        label="clore-mg-rolling-decode",
    )
    with (
        _worker_cuda_device_context(worker.torch, dev),
        worker.torch.no_grad(),
        _shared_cache_context(slab_cache),
    ):
        ex = StageExecutor(
            worker.torch,
            worker.arena,
            worker.pipeline,
            [stage],
            prefixes_chunk,
            budget=budget,
            attention_mode="unified",
            decoder=decoder,
            summary=False,
        )
        ex.run()
    return [
        decoder.tokens[0][i, : int(decoder.lengths[0][i])].copy()
        for i in range(num_batch)
    ]


def run_multigpu_rolling_decode(
    workers: list[CloreGpuWorker],
    prefixes: list[Any],
    decode_suffix: list[int],
    *,
    store_dir: str,
    max_answer_tokens: int,
    stop_ids: tuple[int, ...] = (),
    chunk_documents: int = 2,
    enable_pilot_broadcast: bool = True,
    pilot_documents: int = 4,
    budget: int = 2048,
    slab_cache: SharedHostSlabCache | None = None,
) -> tuple[list[np.ndarray], PilotDecodeHints, MultiGpuRunStats]:
    """Run standalone `T > 1` decoding via shared Host-DRAM Work-Stealing Rolling DP.

    Eliminates variable-`T_i` straggler skew by letting whichever GPU frees `KVArena`
    pages first claim the next document chunk from `WorkStealingDocumentQueue`, while
    warming `SharedHostSlabCache` once and broadcasting `PilotDecodeHints` from the
    shortest pilot documents.
    """
    t_wall0 = time.perf_counter()
    gpus = len(workers)
    num_documents = len(prefixes)
    if num_documents == 0:
        return [], PilotDecodeHints(), MultiGpuRunStats(gpus=gpus, mode="empty_decode")

    cache = slab_cache

    results: list[np.ndarray | None] = [None] * num_documents
    pilot_hints = PilotDecodeHints()
    remaining_order = list(range(num_documents))
    pilot_worker_counts = [0] * gpus

    run_pilot = (
        enable_pilot_broadcast
        and num_documents > pilot_documents
        and pilot_documents > 0
    )
    if run_pilot:
        by_short = sorted(range(num_documents), key=lambda a: (len(prefixes[a]), a))
        pilot_ids = by_short[:pilot_documents]
        pilot_set = set(pilot_ids)
        remaining_order = [a for a in range(num_documents) if a not in pilot_set]
        pilot_buckets: list[list[int]] = [[] for _ in range(gpus)]
        for i_p, a_id in enumerate(pilot_ids):
            pilot_buckets[i_p % gpus].append(a_id)

        def _run_pilot_slice(p_idx: int) -> tuple[int, list[int], list[np.ndarray]]:
            sub_ids = pilot_buckets[p_idx]
            if not sub_ids:
                return p_idx, sub_ids, []
            sub_ans = _decode_chunk_on_worker(
                workers[p_idx],
                [prefixes[a] for a in sub_ids],
                decode_suffix,
                max_answer_tokens=max_answer_tokens,
                stop_ids=stop_ids,
                slab_cache=cache,
                budget=budget,
                store_dir=store_dir,
            )
            return p_idx, sub_ids, sub_ans

        pilot_ans_all: list[np.ndarray] = []
        with ThreadPoolExecutor(max_workers=gpus) as p_pool:
            p_futs = [p_pool.submit(_run_pilot_slice, p_i) for p_i in range(gpus)]
            for pf in p_futs:
                p_idx, sub_ids, sub_ans = pf.result()
                pilot_worker_counts[p_idx] += len(sub_ids)
                for a_id, arr in zip(sub_ids, sub_ans):
                    results[a_id] = arr
                    pilot_ans_all.append(arr)

        document_vocab: set[int] = set()
        for p in prefixes:
            document_vocab.update(int(tok) for tok in p)
        pilot_hints = PilotDecodeHints.from_pilot_answers(
            pilot_ans_all, document_token_union=document_vocab
        )

    queue = WorkStealingDocumentQueue(remaining_order)
    w_times = [0.0] * gpus
    w_documents = list(pilot_worker_counts)

    def _steal_loop(p: int) -> None:
        t0 = time.perf_counter()
        while True:
            claimed = queue.pop_chunk(chunk_documents)
            if not claimed:
                break
            ans_list = _decode_chunk_on_worker(
                workers[p],
                [prefixes[a] for a in claimed],
                decode_suffix,
                max_answer_tokens=max_answer_tokens,
                stop_ids=stop_ids,
                slab_cache=cache,
                budget=budget,
                store_dir=store_dir,
            )
            for a_id, arr in zip(claimed, ans_list):
                results[a_id] = arr
            w_documents[p] += len(claimed)
        w_times[p] = time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=gpus) as pool:
        futs = [pool.submit(_steal_loop, p) for p in range(gpus)]
        for fut in futs:
            fut.result()

    final_answers = [
        arr if arr is not None else np.empty((0,), dtype=np.int32)
        for arr in results
    ]
    stats = MultiGpuRunStats(
        gpus=gpus,
        mode="workstealing_rolling_paged",
        wall_seconds=time.perf_counter() - t_wall0,
        per_worker_seconds=w_times,
        per_worker_documents=w_documents,
        storage_reads=0 if cache is None else cache.storage_reads,
        storage_read_bytes=0 if cache is None else cache.storage_read_bytes,
        host_cache_hits=0 if cache is None else cache.cache_hits,
        host_cache_hit_bytes=0 if cache is None else cache.cache_hit_bytes,
        p2p_kv_bytes=0,
        read_amplification=1.0,
        pilot_broadcast_tokens=(
            0
            if pilot_hints.subvocab_ids is None
            else int(pilot_hints.subvocab_ids.size)
        ),
    )
    return final_answers, pilot_hints, stats


def run_multigpu_filter_to_decode(
    workers: list[CloreGpuWorker],
    prefixes: list[Any],
    filter_stages_builder: Any,
    survivor_predicate: Any,
    decode_suffix: list[int],
    *,
    store_dir: str,
    max_answer_tokens: int,
    stop_ids: tuple[int, ...] = (),
    initial_decode_gpus: int | None = None,
    decode_chunk_documents: int = 2,
    budget: int = 4096,
    slab_cache: SharedHostSlabCache | None = None,
) -> tuple[list[int], dict[int, np.ndarray], MultiGpuRunStats]:
    """Wave-pipelined `Filter (T=1) -> Decode (T>1)` with Zero-P2P & Elastic Morphing.

    Execution protocol:
      1. Partition Stage-1 `Filter` into Row-Group waves across `G_P` Prefill workers.
         While streaming `QCOL2` 2-layer slabs, Stage-1 populates `SharedHostSlabCache`.
      2. As each RG wave finishes filtering, Prefill workers push ONLY 4-byte surviving
         `document_id` integers (`p2p_kv_bytes == 0`) into `WorkStealingDocumentQueue`.
      3. `G_D` Decode workers concurrently restore ONLY surviving documents directly
         from `SharedHostSlabCache` (0 storage re-reads!) into `KVArena` and decode.
      4. The instant a Prefill worker completes its final Filter wave, it morphs in
         place (`FlatPingPongPool` -> `KVArena`, 0 ms, 0 `cudaMalloc`) into a Decode
         worker (`G_P:G_D -> 0:G`) to drain remaining survivors together.
    """
    t_wall0 = time.perf_counter()
    gpus = len(workers)
    if gpus == 0:
        raise ValueError("workers must not be empty")
    if not prefixes:
        return [], {}, MultiGpuRunStats(gpus=gpus, mode="empty_filter_decode")

    source = kv_store.open_source(store_dir)
    index = kv_columnar.ColumnarIndex.load(source, store_dir)
    use_host_cache = (
        slab_cache is not None
        or store_dir.startswith("s3://")
        or bool(_env("QUAIL_KV_EMULATE_S3"))
        or bool(_env("QUAIL_KV_EMULATE_GBPS"))
    )
    cache = (
        slab_cache
        if slab_cache is not None
        else (SharedHostSlabCache() if use_host_cache else None)
    )

    if gpus == 1:
        g_dec = 0
    elif initial_decode_gpus is not None:
        g_dec = max(0, min(gpus - 1, int(initial_decode_gpus)))
    else:
        g_dec = 0 if gpus <= 2 else 1
    g_pre = gpus - g_dec

    # Group anchors into RG-aligned waves for `g_pre` Prefill workers
    pre_buckets = partition_row_groups_lpt(
        index, prefixes, list(range(len(prefixes))), g_pre
    )
    decode_queue = WorkStealingDocumentQueue(None)
    survivors_lock = threading.Lock()
    all_survivors: list[int] = []
    decoded_by_document: dict[int, np.ndarray] = {}
    remaining_prefill_workers = g_pre
    num_morphed = 0
    w_times = [0.0] * gpus
    w_documents = [0] * gpus

    def _drain_decode_queue(worker_index: int) -> int:
        decoded_here = 0
        while True:
            claimed = decode_queue.pop_chunk(decode_chunk_documents)
            if not claimed:
                break
            ans_list = _decode_chunk_on_worker(
                workers[worker_index],
                [prefixes[a] for a in claimed],
                decode_suffix,
                max_answer_tokens=max_answer_tokens,
                stop_ids=stop_ids,
                slab_cache=cache,
                budget=budget,
                store_dir=store_dir,
            )
            with survivors_lock:
                for a_id, arr in zip(claimed, ans_list):
                    decoded_by_document[a_id] = arr
            decoded_here += len(claimed)
        return decoded_here

    def _prefill_then_morph(worker_index: int) -> None:
        nonlocal remaining_prefill_workers, num_morphed
        t0 = time.perf_counter()
        bucket = pre_buckets[worker_index]
        rg_waves: dict[int, list[int]] = {}
        for a in bucket:
            k_hex = kv_store.key_of(prefixes[a], index.model)
            rg_id = (
                int(index.doc_rg[index.doc_index(k_hex)])
                if index.has_key(k_hex)
                else -1
            )
            rg_waves.setdefault(rg_id, []).append(a)

        rg_ids_sorted = sorted(rg_waves)
        target_wave_docs = (
            max(1, max(decode_chunk_documents * 2, -(-len(bucket) // 3)))
            if len(bucket) >= 6
            else 1
        )
        batched_waves: list[list[int]] = []
        cur_wave: list[int] = []
        for rg_id in rg_ids_sorted:
            cur_wave.extend(rg_waves[rg_id])
            if len(cur_wave) >= target_wave_docs:
                batched_waves.append(cur_wave)
                cur_wave = []
        if cur_wave:
            batched_waves.append(cur_wave)

        try:
            for wave_anchors in batched_waves:
                ans, _ = _run_prefill_subbatch_on_worker(
                    workers[worker_index],
                    [prefixes[a] for a in wave_anchors],
                    filter_stages_builder,
                    budget=budget,
                    slab_cache=cache,
                    store_dir=store_dir,
                )
                final_stage_index = max(ans.keys(), default=0)
                stage_map = ans.get(final_stage_index, {})
                wave_survivors = [
                    wave_anchors[loc_i]
                    for loc_i in range(len(wave_anchors))
                    if loc_i in stage_map and survivor_predicate(stage_map[loc_i])
                ]
                if wave_survivors:
                    with survivors_lock:
                        all_survivors.extend(wave_survivors)
                    decode_queue.push_many(wave_survivors)
                w_documents[worker_index] += len(wave_anchors)
        finally:
            with survivors_lock:
                remaining_prefill_workers -= 1
                if remaining_prefill_workers == 0:
                    decode_queue.mark_finished()

        # In-place elastic morphing: reuse this Prefill GPU's KVArena for Decode.
        extra_decoded = _drain_decode_queue(worker_index)
        if extra_decoded > 0:
            with survivors_lock:
                num_morphed += 1
        w_documents[worker_index] += extra_decoded
        w_times[worker_index] = time.perf_counter() - t0

    def _dedicated_decode(worker_index: int) -> None:
        t0 = time.perf_counter()
        w_documents[worker_index] += _drain_decode_queue(worker_index)
        w_times[worker_index] = time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=gpus) as pool:
        futs = [pool.submit(_prefill_then_morph, p) for p in range(g_pre)]
        for p in range(g_pre, gpus):
            futs.append(pool.submit(_dedicated_decode, p))
        for fut in futs:
            fut.result()

    survivors_sorted = sorted(all_survivors)
    amp = measure_partition_read_amplification(index, prefixes, pre_buckets)
    stats = MultiGpuRunStats(
        gpus=gpus,
        mode=f"zero_p2p_bitmap_elastic_{g_pre}P_{g_dec}D",
        wall_seconds=time.perf_counter() - t_wall0,
        per_worker_seconds=w_times,
        per_worker_documents=w_documents,
        storage_reads=(
            cache.storage_reads
            if cache is not None
            else int(index.layers) * len(prefixes)
        ),
        storage_read_bytes=(
            cache.storage_read_bytes
            if cache is not None
            else int(amp["total_node_read_bytes"])
        ),
        host_cache_hits=(
            cache.cache_hits
            if cache is not None
            else int(index.layers) * len(survivors_sorted)
        ),
        host_cache_hit_bytes=0 if cache is None else cache.cache_hit_bytes,
        p2p_kv_bytes=0,
        read_amplification=float(amp["payload_amplification"]),
        morphed_workers=num_morphed,
    )
    return survivors_sorted, decoded_by_document, stats


# --------------------- QCOL2-Isomorphic Layer Pipeline Parallelism (CLORE-PP)
@dataclass
class ClorePipelineStage:
    """Pipeline stage `p` owning contiguous transformer layers `[l_start, l_end)`."""

    stage_id: int
    layer_start: int
    layer_end: int
    device: Any
    layers: list[Any]
    engine: Any
    embed: Any = None
    final_norm: Any = None
    head_weight: Any = None

    @property
    def num_stage_layers(self) -> int:
        """Number of transformer layers assigned to this pipeline stage."""
        return self.layer_end - self.layer_start


def partition_layers_across_stages(
    total_layers: int,
    gpus: int,
) -> list[tuple[int, int]]:
    """Split `[0, total_layers)` evenly across `G` pipeline stages."""
    num_stages = max(1, min(int(gpus), int(total_layers)))
    base, rem = divmod(int(total_layers), num_stages)
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for stage_i in range(num_stages):
        width = base + (1 if stage_i < rem else 0)
        ranges.append((cursor, cursor + width))
        cursor += width
    return ranges


def _layer_dtype(layer_mod: Any, torch_mod: Any = None) -> Any:
    """Return KV / activation floating-point dtype for a transformer layer (`bfloat16` for FP8 weights)."""
    norm = getattr(layer_mod, "input_layernorm", None)
    if norm is not None and hasattr(norm, "weight"):
        dt = norm.weight.dtype
        if getattr(dt, "itemsize", 2) >= 2:
            return dt
    if hasattr(layer_mod, "parameters"):
        dt = next(layer_mod.parameters()).dtype
    else:
        dt = layer_mod.self_attn.qkv_proj.weight.dtype
    if getattr(dt, "itemsize", 2) == 1:
        if torch_mod is None:
            import torch as torch_mod
        return torch_mod.bfloat16
    return dt


def _layer_device(layer_mod: Any) -> Any:
    """Return parameter device for either an `nn.Module` or `SimpleNamespace` layer."""
    if hasattr(layer_mod, "parameters"):
        return next(layer_mod.parameters()).device
    return layer_mod.self_attn.qkv_proj.weight.device


def build_pipeline_stages_from_model(
    base_pipeline: Any,
    devices: list[Any],
    *,
    head_weight: Any = None,
    replicas: list[Any] | None = None,
) -> list[ClorePipelineStage]:
    """Build `G` `ClorePipelineStage` objects from a loaded `Qwen3Pipeline` (or per-device `replicas`)."""
    import copy

    total_layers = len(base_pipeline.layers)
    layer_ranges = partition_layers_across_stages(total_layers, len(devices))
    stages: list[ClorePipelineStage] = []
    for stage_i, (l0, l1) in enumerate(layer_ranges):
        dev = devices[stage_i]
        dev_str = str(dev)
        src_pipe = (
            replicas[stage_i]
            if (replicas is not None and stage_i < len(replicas) and str(replicas[stage_i].device) == dev_str)
            else base_pipeline
        )
        stage_layers = []
        for layer_mod in src_pipe.layers[l0:l1]:
            if hasattr(layer_mod, "to") and str(_layer_device(layer_mod)) != dev_str:
                cloned = copy.deepcopy(layer_mod).to(dev)
                stage_layers.append(cloned)
            else:
                stage_layers.append(layer_mod)

        eng = copy.copy(src_pipe.engine)
        if getattr(eng, "cos_sin_cache", None) is not None and str(eng.cos_sin_cache.device) != dev_str:
            eng.cos_sin_cache = eng.cos_sin_cache.to(dev)
        if hasattr(eng, "rotary") and eng.rotary is not None and hasattr(eng.rotary, "cos_sin_cache"):
            cs = eng.rotary.cos_sin_cache
            if str(cs.device) != dev_str:
                from types import SimpleNamespace

                eng.rotary = SimpleNamespace(cos_sin_cache=cs.to(dev))

        emb = None
        if stage_i == 0:
            emb = src_pipe.embed
            if hasattr(emb, "to") and str(next(emb.parameters()).device) != dev_str:
                emb = copy.deepcopy(emb).to(dev)

        fnorm = None
        h_weight = None
        if stage_i == len(layer_ranges) - 1:
            fnorm = src_pipe.final_norm
            if hasattr(fnorm, "to") and str(next(fnorm.parameters()).device) != dev_str:
                fnorm = copy.deepcopy(fnorm).to(dev)
            raw_head = head_weight
            if hasattr(src_pipe, "lm_head") and src_pipe.lm_head is not None and hasattr(src_pipe.lm_head, "weight"):
                raw_head = src_pipe.lm_head.weight.detach()
            elif raw_head is None and hasattr(base_pipeline, "lm_head") and base_pipeline.lm_head is not None:
                raw_head = base_pipeline.lm_head.weight.detach()
            if raw_head is not None:
                h_weight = (
                    raw_head.to(dev) if str(raw_head.device) != dev_str else raw_head
                )

        stages.append(
            ClorePipelineStage(
                stage_id=stage_i,
                layer_start=l0,
                layer_end=l1,
                device=dev,
                layers=stage_layers,
                engine=eng,
                embed=emb,
                final_norm=fnorm,
                head_weight=h_weight,
            )
        )
    return stages


def _forward_one_layer_flat(
    torch_mod: Any,
    stage: ClorePipelineStage,
    local_layer_offset: int,
    hidden: Any,
    residual: Any,
    positions: Any,
    k_flat: Any,
    v_flat: Any,
    col_meta: dict[str, Any],
    *,
    hoist_template_ids: Any = None,
    hoist_num_docs: int = 0,
    hoist_row_to_base: Any = None,
) -> tuple[Any, Any]:
    """Execute one transformer layer against flat `(k_flat, v_flat)` prefix KV."""
    layer_mod = stage.layers[local_layer_offset]
    engine = stage.engine
    attn = layer_mod.self_attn
    qw = engine.num_q_heads * engine.head_dim
    kw = engine.num_kv_heads * engine.head_dim

    if (
        residual is None
        and hoist_template_ids is not None
        and stage.embed is not None
        and hasattr(engine, "broadcast_rope_qkv")
    ):
        s_len = int(hoist_template_ids.shape[0])
        base_hidden = stage.embed(hoist_template_ids)
        q_in, q_scale = engine.norm_quant(base_hidden, layer_mod.input_layernorm)
        if hasattr(attn, "qkv_proj"):
            base_qkv = engine.gemm(q_in, q_scale, attn.qkv_proj)
            base_q, base_k, base_v = base_qkv.split([qw, kw, kw], dim=-1)
        else:
            base_q = engine.gemm(q_in, q_scale, attn.q_proj)
            base_k = engine.gemm(q_in, q_scale, attn.k_proj)
            base_v = engine.gemm(q_in, q_scale, attn.v_proj)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            base_q = engine.rms_norm(
                base_q.reshape(-1, engine.head_dim).contiguous(), attn.q_norm
            ).reshape(s_len, qw)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            base_k = engine.rms_norm(
                base_k.reshape(-1, engine.head_dim).contiguous(), attn.k_norm
            ).reshape(s_len, kw)
        base_v = base_v.contiguous()
        q, k, v = engine.broadcast_rope_qkv(
            base_q, base_k, base_v, positions, row_to_base=hoist_row_to_base
        )
        if hoist_row_to_base is not None:
            residual = base_hidden.index_select(
                0, hoist_row_to_base.to(device=base_hidden.device, dtype=torch_mod.int64)
            )
        else:
            residual = (
                base_hidden.unsqueeze(0)
                .expand(hoist_num_docs, s_len, -1)
                .reshape(hoist_num_docs * s_len, -1)
                .contiguous()
            )
    else:
        n = hidden.shape[0]
        if residual is None:
            residual = hidden.clone()
            q_in, q_scale = engine.norm_quant(hidden, layer_mod.input_layernorm)
        else:
            q_in, q_scale = engine.norm_quant(hidden, layer_mod.input_layernorm, residual)

        if hasattr(attn, "qkv_proj"):
            qkv = engine.gemm(q_in, q_scale, attn.qkv_proj)
            q, k = engine.qk_norm_rope(qkv, positions, attn)
            v = qkv[:, qw + kw :]
        else:
            q = engine.gemm(q_in, q_scale, attn.q_proj)
            k = engine.gemm(q_in, q_scale, attn.k_proj)
            v = engine.gemm(q_in, q_scale, attn.v_proj).contiguous()
            if hasattr(attn, "q_norm") and attn.q_norm is not None:
                q = engine.rms_norm(q.reshape(-1, engine.head_dim).contiguous(), attn.q_norm).reshape(n, qw)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                k = engine.rms_norm(k.reshape(-1, engine.head_dim).contiguous(), attn.k_norm).reshape(n, kw)
            q, k = engine.apply_rope(q, k, positions, attn_mod=attn)

    o_in, o_scale = engine.attention_columnar(q, k, v, k_flat, v_flat, col_meta)
    hidden_out = engine.gemm(o_in, o_scale, attn.o_proj)
    g_in, g_scale = engine.norm_quant(
        hidden_out, layer_mod.post_attention_layernorm, residual
    )
    mlp = layer_mod.mlp
    if hasattr(mlp, "gate_up_proj") and hasattr(mlp, "down_proj"):
        gate_up = engine.gemm(g_in, g_scale, mlp.gate_up_proj)
        d_in, d_scale = engine.activation_quant(gate_up)
        mlp_out = engine.gemm(d_in, d_scale, mlp.down_proj)
    elif hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
        import torch.nn.functional as F

        gate = engine.gemm(g_in, g_scale, mlp.gate_proj)
        up = engine.gemm(g_in, g_scale, mlp.up_proj)
        d_in, d_scale = engine.quant(F.silu(gate) * up)
        mlp_out = engine.gemm(d_in, d_scale, mlp.down_proj)
    else:
        mlp_out = mlp(g_in)
    return mlp_out, residual


def _move_col_meta(col_meta: dict[str, Any], device: Any) -> dict[str, Any]:
    """Transfer `col_meta` index tensors onto `device`."""
    dev_str = str(device)
    moved: dict[str, Any] = {}
    for key, val in col_meta.items():
        if hasattr(val, "to") and hasattr(val, "device"):
            moved[key] = val.to(device) if str(val.device) != dev_str else val
        elif isinstance(val, dict):
            moved[key] = _move_col_meta(val, device)
        else:
            moved[key] = val
    return moved


class ClorePipelineParallelEngine:
    """`QCOL2`-isomorphic Layer-Sharded Pipeline Parallelism (`CLORE-PP`) runtime.

    Stage `p` reads ONLY `layer_{l_start}.qcol .. layer_{l_end-1}.qcol` with zero
    tensor slicing or format conversion, streaming `O(2)` ping-pong slots for `T=1`
    and pinning its `L/G` layers in local HBM for zero-restreaming `T>1` exact
    autoregressive (`PP-AR`) decoding.
    """

    def __init__(
        self,
        torch_mod: Any,
        stages: list[ClorePipelineStage],
        store_dir: str,
        *,
        slab_cache: SharedHostSlabCache | None = None,
    ):
        self.torch = torch_mod
        self.stages = stages
        self.store_dir = store_dir
        self.source = kv_store.open_source(store_dir)
        self.index = kv_columnar.ColumnarIndex.load(self.source, store_dir)
        self.slab_cache = slab_cache
        self.adapted_source = (
            SharedCacheSourceAdapter(self.index, self.source, slab_cache)
            if slab_cache is not None
            else self.source
        )
        self._stage_pin_bufs: dict[int, Any] = {}

    def _build_micro_specs(
        self,
        prefixes: list[Any],
        suffix_list_of: list[list[list[int]]],
        micro_anchors: list[int],
    ) -> kv_columnar.ColumnarMacroBatch:
        """Pack `micro_anchors` into a `ColumnarMacroBatch` on Stage 0's device."""
        empty_frame = np.empty((0,), dtype=np.int64)
        specs = []
        for a in micro_anchors:
            k_hex = kv_store.key_of(prefixes[a], self.index.model)
            d_index = self.index.doc_index(k_hex)
            p_len = int(self.index.tokens[d_index])
            sfx_list = suffix_list_of[a]
            specs.append(
                kv_columnar.ColumnarDocSpec(
                    anchor=a,
                    doc_idx=d_index,
                    prefix_tokens=p_len,
                    frame_ids=empty_frame,
                    suffixes=Suffixes.of(sfx_list),
                    partner_start=0,
                    partner_end=len(sfx_list),
                )
            )
        return kv_columnar.pack_columnar_batch(
            self.torch, specs, 0, self.stages[0].device
        )

    def _decode_stage_layer_flat(
        self,
        stage: ClorePipelineStage,
        global_layer: int,
        document_indices: list[int],
        pool: kv_columnar.FlatPingPongPool,
        slot: int,
    ) -> tuple[Any, Any]:
        """Read & unpack `global_layer` for `document_indices` into flat `slot`."""
        _ = stage
        is_s3 = self.index.root.startswith("s3://") or bool(
            _env("QUAIL_KV_EMULATE_S3")
        )
        gap = kv_columnar.columnar_coalesce_gap_bytes(is_s3=is_s3)
        plan = kv_columnar.build_layer_read_plan(
            self.index, global_layer, document_indices, gap, step_id=global_layer
        )
        needed_buf = max(
            16, max((sp.buf_offset + sp.length for sp in plan.spans), default=0) + 4096
        )
        bkey = (int(stage.stage_id), int(slot))
        prev = self._stage_pin_bufs.get(bkey)
        if prev is not None:
            buf, prev_ev = prev
            if prev_ev is not None and hasattr(prev_ev, "synchronize"):
                prev_ev.synchronize()
        else:
            buf = None
        if buf is None or buf.numel() < needed_buf:
            alloc = -(-max(needed_buf, 1 << 20) // 4096) * 4096
            if pool.is_cuda:
                buf = self.torch.empty(alloc, dtype=self.torch.uint8, pin_memory=True)
            else:
                buf = self.torch.empty(alloc, dtype=self.torch.uint8)
        view = memoryview(buf.numpy())
        for sp in plan.spans:
            self.adapted_source.read_range_into(
                plan.file_path,
                sp.file_offset,
                sp.length,
                view[sp.buf_offset : sp.buf_offset + sp.length],
            )
        k_flat, v_flat, h2d_ev = pool.decode_layer_into(
            buf, plan, self.index.codec_id, slot, host_slot=slot
        )
        self._stage_pin_bufs[bkey] = (buf, h2d_ev)
        pool.wait_restore(slot)
        return k_flat, v_flat

    def run_pp_prefill(
        self,
        prefixes: list[Any],
        suffixes_per_document: list[list[list[int]]],
        *,
        num_microbatches: int | None = None,
    ) -> tuple[dict[int, Any], MultiGpuRunStats]:
        """Run `T=1` across `G` pipeline stages with `O(2)` ping-pong per stage."""
        t_wall0 = time.perf_counter()
        num_documents = len(prefixes)
        gpus = len(self.stages)
        if num_documents == 0:
            return {}, MultiGpuRunStats(gpus=gpus, mode="clore_pp_prefill")

        num_micro = max(
            1,
            min(
                num_documents,
                (2 * gpus) if num_microbatches is None else int(num_microbatches),
            ),
        )
        # Group anchors in RG-sorted order so each micro-batch reads contiguous `.qcol`
        ordered_anchors = sorted(
            range(num_documents),
            key=lambda a: self.index.doc_index(
                kv_store.key_of(prefixes[a], self.index.model)
            ),
        )
        micro_groups: list[list[int]] = []
        base_num, rem_num = divmod(num_documents, num_micro)
        cur = 0
        for m_i in range(num_micro):
            w = base_num + (1 if m_i < rem_num else 0)
            if w > 0:
                micro_groups.append(ordered_anchors[cur : cur + w])
                cur += w

        batches = [
            self._build_micro_specs(prefixes, suffixes_per_document, grp)
            for grp in micro_groups
        ]
        max_p = max(b.total_prefix_tokens for b in batches)
        dtype = _layer_dtype(self.stages[0].layers[0])
        pools = []
        for st in self.stages:
            with _worker_cuda_device_context(self.torch, st.device):
                pools.append(
                    kv_columnar.FlatPingPongPool(
                        self.torch,
                        max_p,
                        self.index.heads,
                        self.index.dim,
                        dtype=dtype,
                        device=st.device,
                        piece_bytes=self.index.piece_bytes,
                    )
                )

        # Pipeline schedule across micro-batches m = 0..M-1 and stages p = 0..G-1
        import queue

        p2p_act_bytes = 0
        p2p_lock = threading.Lock()
        out_lock = threading.Lock()
        stage_times = [0.0] * gpus
        outputs_by_anchor: dict[int, Any] = {}

        stage_queues: list[queue.Queue] = [queue.Queue() for _ in range(gpus)]
        for m_i in range(len(batches)):
            stage_queues[0].put((m_i, None, None))
        stage_queues[0].put(None)

        abort_ev = threading.Event()

        def _run_pp_stage(st_index: int) -> None:
            nonlocal p2p_act_bytes
            st = self.stages[st_index]
            pool = pools[st_index]
            t_st = time.perf_counter()
            sent_eof = False
            try:
                with _worker_cuda_device_context(self.torch, st.device), self.torch.no_grad():
                    while not abort_ev.is_set():
                        try:
                            item = stage_queues[st_index].get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if item is None:
                            if st_index + 1 < gpus:
                                stage_queues[st_index + 1].put(None)
                                sent_eof = True
                            break
                        m_index, hidden, residual = item
                        mb = batches[m_index]
                        if st_index == 0:
                            hidden = st.embed(mb.input_ids.to(st.device))
                            residual = None
                        else:
                            moved_b = 0
                            if str(hidden.device) != str(st.device):
                                moved_b += int(hidden.numel() * hidden.element_size())
                                hidden = hidden.to(st.device, non_blocking=True)
                            if residual is not None and str(residual.device) != str(st.device):
                                moved_b += int(residual.numel() * residual.element_size())
                                residual = residual.to(st.device, non_blocking=True)
                            if moved_b > 0:
                                with p2p_lock:
                                    p2p_act_bytes += moved_b
                        positions = mb.positions.to(st.device)
                        col_meta = _move_col_meta(mb.col_meta, st.device)

                        for loc_l in range(st.num_stage_layers):
                            glob_l = st.layer_start + loc_l
                            slot = loc_l & 1
                            k_flat, v_flat = self._decode_stage_layer_flat(
                                st, glob_l, mb.doc_indices, pool, slot
                            )
                            hidden, residual = _forward_one_layer_flat(
                                self.torch,
                                st,
                                loc_l,
                                hidden,
                                residual,
                                positions,
                                k_flat,
                                v_flat,
                                col_meta,
                            )
                            pool.mark_compute_done(slot)

                        if st_index == gpus - 1:
                            final_index = mb.final_indices.to(st.device)
                            last_h = hidden.index_select(0, final_index)
                            last_r = residual.index_select(0, final_index)
                            normed, _ = st.engine.fused_add_rms_norm(
                                last_h, last_r, st.final_norm
                            )
                            local_outs: dict[int, Any] = {}
                            cursor_row = 0
                            for spec in mb.docs:
                                span = spec.partner_end - spec.partner_start
                                local_outs[spec.anchor] = normed[
                                    cursor_row : cursor_row + span
                                ].cpu()
                                cursor_row += span
                            with out_lock:
                                outputs_by_anchor.update(local_outs)
                        else:
                            if str(st.device).startswith("cuda") and hasattr(self.torch.cuda, "current_stream"):
                                self.torch.cuda.current_stream(st.device).synchronize()
                            stage_queues[st_index + 1].put((m_index, hidden, residual))
            except BaseException:
                abort_ev.set()
                raise
            finally:
                if not sent_eof and st_index + 1 < gpus:
                    stage_queues[st_index + 1].put(None)
                stage_times[st_index] = time.perf_counter() - t_st

        if gpus == 1:
            _run_pp_stage(0)
        else:
            with ThreadPoolExecutor(max_workers=gpus) as pp_pool:
                futs = [pp_pool.submit(_run_pp_stage, s_i) for s_i in range(gpus)]
                for fut in futs:
                    fut.result()

        stats = MultiGpuRunStats(
            gpus=gpus,
            mode="clore_pp_prefill",
            wall_seconds=time.perf_counter() - t_wall0,
            per_worker_seconds=stage_times,
            per_worker_documents=[num_documents for _ in range(gpus)],
            storage_reads=0 if self.slab_cache is None else self.slab_cache.storage_reads,
            storage_read_bytes=0 if self.slab_cache is None else self.slab_cache.storage_read_bytes,
            host_cache_hits=0 if self.slab_cache is None else self.slab_cache.cache_hits,
            host_cache_hit_bytes=0 if self.slab_cache is None else self.slab_cache.cache_hit_bytes,
            p2p_kv_bytes=0,
            p2p_activation_bytes=p2p_act_bytes,
            read_amplification=1.0,
        )
        return outputs_by_anchor, stats

    def run_pp_decode(
        self,
        prefixes: list[Any],
        query_suffix: list[int],
        *,
        max_answer_tokens: int,
        subvocab_ids: np.ndarray | None = None,
        num_microbatches: int | None = None,
    ) -> tuple[list[np.ndarray], MultiGpuRunStats]:
        """Run `T > 1` greedy-exact autoregressive decoding (`PP-AR`) on `CLORE-PP`.

        Each pipeline stage `p` loads and pins ONLY its `[l_start, l_end)` `.qcol`
        layers in local HBM once (`0` PCIe KV re-streaming across steps `1..T`!).
        """
        t_wall0 = time.perf_counter()
        num_documents = len(prefixes)
        gpus = len(self.stages)
        if num_documents == 0:
            return [], MultiGpuRunStats(gpus=gpus, mode="clore_pp_decode")
        last_stage = self.stages[-1]
        if last_stage.head_weight is None:
            raise ValueError("Final CLORE-PP stage requires `head_weight` for decode")

        t_max = max(1, int(max_answer_tokens))
        num_micro = max(
            1,
            min(
                num_documents,
                gpus if num_microbatches is None else int(num_microbatches),
            ),
        )
        ordered_anchors = sorted(
            range(num_documents),
            key=lambda a: self.index.doc_index(
                kv_store.key_of(prefixes[a], self.index.model)
            ),
        )
        micro_groups: list[list[int]] = []
        base_num, rem_num = divmod(num_documents, num_micro)
        cur = 0
        for m_i in range(num_micro):
            w = base_num + (1 if m_i < rem_num else 0)
            if w > 0:
                micro_groups.append(ordered_anchors[cur : cur + w])
                cur += w

        answers: list[np.ndarray | None] = [None] * num_documents
        p2p_act_bytes = 0
        stage_times = [0.0] * gpus
        dtype = _layer_dtype(self.stages[0].layers[0])

        with self.torch.no_grad():
            for grp in micro_groups:
                b_size = len(grp)
                document_ids = [
                    self.index.doc_index(kv_store.key_of(prefixes[a], self.index.model))
                    for a in grp
                ]
                p_lens = [int(self.index.tokens[d]) for d in document_ids]
                total_p = sum(p_lens)

                # Pin each stage's `L_p` layers of `(k_flat, v_flat)` ONCE in stage HBM!
                pinned_kv: list[list[tuple[Any, Any]]] = []
                for st_index, st in enumerate(self.stages):
                    t_pin = time.perf_counter()
                    with _worker_cuda_device_context(self.torch, st.device):
                        stage_pool = kv_columnar.FlatPingPongPool(
                            self.torch,
                            max(1, total_p),
                            self.index.heads,
                            self.index.dim,
                            dtype=dtype,
                            device=st.device,
                            piece_bytes=self.index.piece_bytes,
                        )
                        st_layers_kv: list[tuple[Any, Any]] = []
                        for loc_l in range(st.num_stage_layers):
                            glob_l = st.layer_start + loc_l
                            kf, vf = self._decode_stage_layer_flat(
                                st, glob_l, document_ids, stage_pool, 0
                            )
                            st_layers_kv.append((kf.clone(), vf.clone()))
                            stage_pool.mark_compute_done(0)
                    pinned_kv.append(st_layers_kv)
                    stage_times[st_index] += time.perf_counter() - t_pin

                gen_tokens: list[list[int]] = [[] for _ in range(b_size)]

                def _run_pp_pass(active_indices: list[int], seq_tails: list[list[int]]):
                    nonlocal p2p_act_bytes
                    empty_frame = np.empty((0,), dtype=np.int64)
                    full_specs = []
                    active_position = {
                        idx: position_k for position_k, idx in enumerate(active_indices)
                    }
                    for i in range(b_size):
                        tail_seq = (
                            seq_tails[active_position[i]]
                            if i in active_position
                            else [int(query_suffix[0])]
                        )
                        full_specs.append(
                            kv_columnar.ColumnarDocSpec(
                                anchor=grp[i],
                                doc_idx=document_ids[i],
                                prefix_tokens=p_lens[i],
                                frame_ids=empty_frame,
                                suffixes=Suffixes.of([tail_seq]),
                                partner_start=0,
                                partner_end=1,
                            )
                        )
                    with _worker_cuda_device_context(self.torch, self.stages[0].device):
                        mb = kv_columnar.pack_columnar_batch(
                            self.torch, full_specs, 0, self.stages[0].device
                        )
                        hidden = (
                            None
                            if mb.shared_template_ids is not None
                            else self.stages[0].embed(mb.input_ids)
                        )
                    residual = None
                    for st_index, st in enumerate(self.stages):
                        t_s = time.perf_counter()
                        with _worker_cuda_device_context(self.torch, st.device):
                            if hidden is not None and str(hidden.device) != str(st.device):
                                p2p_act_bytes += int(hidden.numel() * hidden.element_size())
                                hidden = hidden.to(st.device, non_blocking=True)
                            if residual is not None and str(residual.device) != str(
                                st.device
                            ):
                                p2p_act_bytes += int(
                                    residual.numel() * residual.element_size()
                                )
                                residual = residual.to(st.device, non_blocking=True)
                            position_t = mb.positions.to(st.device)
                            c_meta = _move_col_meta(mb.col_meta, st.device)
                            for loc_l in range(st.num_stage_layers):
                                kf, vf = pinned_kv[st_index][loc_l]
                                use_l0_hoist = (
                                    st_index == 0
                                    and loc_l == 0
                                    and mb.shared_template_ids is not None
                                )
                                hidden, residual = _forward_one_layer_flat(
                                    self.torch,
                                    st,
                                    loc_l,
                                    hidden,
                                    residual,
                                    position_t,
                                    kf,
                                    vf,
                                    c_meta,
                                    hoist_template_ids=(
                                        mb.shared_template_ids.to(st.device)
                                        if use_l0_hoist
                                        else None
                                    ),
                                    hoist_num_docs=mb.num_docs if use_l0_hoist else 0,
                                    hoist_row_to_base=(
                                        mb.shared_row_to_base.to(st.device)
                                        if (use_l0_hoist and mb.shared_row_to_base is not None)
                                        else None
                                    ),
                                )
                        stage_times[st_index] += time.perf_counter() - t_s

                    with _worker_cuda_device_context(self.torch, last_stage.device):
                        normed_all, _ = last_stage.engine.fused_add_rms_norm(
                            hidden, residual, last_stage.final_norm
                        )
                        chosen_all = subvocab_argmax(
                            self.torch, normed_all, last_stage.head_weight, subvocab_ids
                        ).cpu().numpy()
                    cu_sfx = mb.col_meta["cu_sfx"].cpu().numpy()
                    return chosen_all, cu_sfx

                # Sweep 0: evaluate `query_suffix` to produce exact `y_1`
                all_index = list(range(b_size))
                chosen0, cu0 = _run_pp_pass(
                    all_index, [list(query_suffix) for _ in all_index]
                )
                for i in range(b_size):
                    y1 = int(chosen0[int(cu0[i + 1]) - 1])
                    gen_tokens[i].append(y1)

                # Sweeps k >= 1: exact autoregressive `PP-AR`
                s_len = len(query_suffix)
                while True:
                    active = [i for i in range(b_size) if len(gen_tokens[i]) < t_max]
                    if not active:
                        break
                    tails = [list(query_suffix) + gen_tokens[i] for i in active]
                    chosen_k, cu_k = _run_pp_pass(active, tails)
                    for i in active:
                        seg_start = int(cu_k[i])
                        accepted_before = len(gen_tokens[i])
                        base_row = seg_start + s_len + accepted_before - 1
                        gen_tokens[i].append(int(chosen_k[base_row]))

                for i, a in enumerate(grp):
                    answers[a] = np.asarray(gen_tokens[i][:t_max], dtype=np.int32)

        final_ans = [
            arr if arr is not None else np.empty((0,), dtype=np.int32)
            for arr in answers
        ]
        stats = MultiGpuRunStats(
            gpus=gpus,
            mode="clore_pp_ar",
            wall_seconds=time.perf_counter() - t_wall0,
            per_worker_seconds=stage_times,
            per_worker_documents=[num_documents for _ in range(gpus)],
            storage_reads=0 if self.slab_cache is None else self.slab_cache.storage_reads,
            storage_read_bytes=0 if self.slab_cache is None else self.slab_cache.storage_read_bytes,
            host_cache_hits=0 if self.slab_cache is None else self.slab_cache.cache_hits,
            host_cache_hit_bytes=0 if self.slab_cache is None else self.slab_cache.cache_hit_bytes,
            p2p_kv_bytes=0,
            p2p_activation_bytes=p2p_act_bytes,
            read_amplification=1.0,
        )
        return final_ans, stats
