"""Standalone streaming execution, `T > 1` bit-exact columnar decode, `HBMLayerSlabCache`,
and `QCOL2 -> Paged KVArena` restoration over materialized `QCOL2` prefixes.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lore.clore.arena import KVArena
from lore.clore.pipeline import StandaloneCLOREPipeline
from lore.config import EarlyExitPolicy, LOREConfig
from lore.core import early_exit, kv_columnar, kv_columnar_decode, kv_qcol_paged, kv_store
from lore.format.stores import QCOL2Dataset
from lore.planner import BatchExecutionPlan


_EMPTY_I64 = np.empty(0, dtype=np.int64)


@dataclass(frozen=True)
class PackedSuffixes:
    """Lightweight suffix sequence container satisfying `pack_columnar_batch`'s protocol."""

    ids: np.ndarray      # 1D int64 concatenated token IDs across `K` suffixes
    lengths: np.ndarray  # 1D int64 `[L_0, ..., L_{K-1}]`

    def __len__(self) -> int:
        return int(self.lengths.shape[0])

    @classmethod
    def of(cls, sequences: Sequence[Sequence[int]]) -> "PackedSuffixes":
        n_seq = len(sequences)
        if n_seq == 0:
            return cls(
                ids=_EMPTY_I64,
                lengths=_EMPTY_I64,
            )
        if n_seq == 1:
            s0 = sequences[0]
            n0 = len(s0)
            if n0 <= 0:
                raise ValueError("Every suffix sequence must contain at least 1 token")
            return cls(
                ids=np.asarray(s0, dtype=np.int64),
                lengths=np.array([n0], dtype=np.int64),
            )
        lens = np.array([len(seq) for seq in sequences], dtype=np.int64)
        if np.any(lens <= 0):
            raise ValueError("Every suffix sequence must contain at least 1 token")
        flat = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in sequences])
        return cls(ids=flat, lengths=lens)


class CLOREBatchOutput:
    """Result of `CLOREEngine.execute(...)`."""

    def __init__(
        self,
        logits: torch.Tensor,
        predictions: list[int] | None = None,
        stats: kv_columnar.ColumnarRunStats | None = None,
        wall_s: float = 0.0,
        recomputed_anchors: int = 0,
        loaded_anchors: int = 0,
        early_exit_calibration: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.logits = logits
        self._predictions = predictions
        self.stats = stats if stats is not None else kv_columnar.ColumnarRunStats()
        self.wall_s = wall_s
        self.recomputed_anchors = recomputed_anchors
        self.loaded_anchors = loaded_anchors
        self.early_exit_calibration = (
            early_exit_calibration if early_exit_calibration is not None else {}
        )

    @property
    def predictions(self) -> list[int]:
        if self._predictions is None:
            self._predictions = [int(p) for p in self.logits.argmax(dim=-1).tolist()]
        return self._predictions


@dataclass
class CLOREDecodeOutput:
    """Generated tokens in input order and telemetry for each QCOL2 wave."""

    token_ids: list[list[int]]
    waves: list[kv_columnar_decode.ColumnarDecodeStats]
    recomputed: int
    wall_s: float


class CLOREEngine:
    """Standalone O(1) 2-Layer Columnar Execution & Bit-Exact Decode Engine."""

    def __init__(
        self,
        pipeline: StandaloneCLOREPipeline,
        dataset: QCOL2Dataset | str | Path | None = None,
        *,
        config: LOREConfig | None = None,
        arena: KVArena | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config or LOREConfig.create()
        self.arena = arena
        if arena is not None:
            self.pipeline.engine.arena = arena
        self.dataset: QCOL2Dataset | None = None
        self._decoded_cache: kv_columnar.DecodedLayerCache | None = None
        if dataset is not None:
            self.bind_dataset(dataset)

    def bind_dataset(self, dataset: QCOL2Dataset | str | Path) -> None:
        model = self.config.model_spec or self.pipeline.model_name
        if isinstance(dataset, (str, Path)):
            with self.config.activate():
                dataset = QCOL2Dataset.open(dataset, model=model, dtype=self.pipeline.dtype)
        geometry = (len(self.pipeline.layers), self.pipeline.num_kv_heads, self.pipeline.head_dim)
        if (dataset.layers, dataset.heads, dataset.dim) != geometry or self.pipeline.dtype != torch.bfloat16:
            raise ValueError("QCOL2 requires compatible layer and KV head geometry and BF16 activations")
        if model and dataset.index.model and dataset.index.model != model:
            raise ValueError(f"QCOL2 model mismatch: {dataset.index.model!r} vs {model!r}")
        self._decoded_cache = None
        self.dataset = dataset

    def _device_ctx(self, device: torch.device | None = None):
        dev = device if device is not None else self.pipeline.device
        return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()

    def _prefix_capacity(self) -> int:
        per_token = 2 * self.pipeline.num_kv_heads * self.pipeline.head_dim * 2
        capacity = int(self.config.clore.layer_slab_gb * (1 << 30)) // per_token
        if capacity <= 0:
            raise ValueError("layer_slab_gb is too small for one prefix token")
        return capacity

    @torch.no_grad()
    def materialize(
        self,
        documents: Iterable[Sequence[int]],
        dst_dir: str | Path,
        *,
        model: str | None = None,
        codec: str | None = None,
        row_group_tokens: int | None = None,
        batch_max_tokens: int = 16384,
    ) -> QCOL2Dataset:
        """Pass-1 Zero-ETL streaming write-through into `QCOL2Dataset`.

        Packs documents into varlen FlashAttention batches and copies each layer's KV
        into host buffers as soon as layer `l` finishes (`0` `O(L)` GPU KV residency,
        emitting a fixed set of `L + 2` files).
        """
        if self.pipeline.dtype != torch.bfloat16:
            raise ValueError("QCOL2 materialization requires BF16 activations")
        expected = self.config.model_spec or self.pipeline.model_name
        if expected and model and model != expected:
            raise ValueError("Explicit model key conflicts with configured model")
        eff_model = model or expected or "default"
        eff_codec = codec or (
            self.config.storage.codec
            if self.config.storage.codec in ("bf16", "bf16zc", "bf16z")
            else "bf16zc"
        )
        eff_rg = int(self.config.clore.row_group_tokens if row_group_tokens is None else row_group_tokens)

        if batch_max_tokens < 1:
            raise ValueError("batch_max_tokens must be positive")
        num_layers = len(self.pipeline.layers)
        kh = self.pipeline.num_kv_heads
        hd = self.pipeline.head_dim
        is_cuda = self.pipeline.device.type == "cuda"

        def records():
            cur_batch: list[list[int]] = []
            cur_toks = 0
            seen = set()
            for doc in documents:
                ids = [int(t) for t in doc]
                self.pipeline.check_length(len(ids))
                key = kv_store.key_of(ids, eff_model)
                if key in seen:
                    continue
                seen.add(key)
                if not is_cuda and not self.pipeline.engine.is_fp8:
                    yield ids, self.pipeline.compute_prefix_kv(ids)
                    continue
                if cur_batch and cur_toks + len(ids) > batch_max_tokens:
                    yield from _flush_batch(cur_batch)
                    cur_batch = []
                    cur_toks = 0
                cur_batch.append(ids)
                cur_toks += len(ids)
            if cur_batch:
                yield from _flush_batch(cur_batch)

        def _flush_batch(batch_docs: list[list[int]]):
            host_kvs = [
                torch.empty(
                    (num_layers, 2, len(d), kh, hd),
                    dtype=torch.bfloat16,
                    device="cpu",
                    pin_memory=is_cuda,
                )
                for d in batch_docs
            ]

            def _on_layer(l_idx: int, k3: torch.Tensor, v3: torch.Tensor, cu: list[int]) -> None:
                for d_i in range(len(batch_docs)):
                    s0, s1 = cu[d_i], cu[d_i + 1]
                    host_kvs[d_i][l_idx, 0].copy_(k3[s0:s1].to(torch.bfloat16), non_blocking=is_cuda)
                    host_kvs[d_i][l_idx, 1].copy_(v3[s0:s1].to(torch.bfloat16), non_blocking=is_cuda)

            self.pipeline.compute_prefix_kv_batch(batch_docs, on_layer_kv=_on_layer)
            if is_cuda:
                torch.cuda.synchronize(self.pipeline.device)
            for ids, h_kv in zip(batch_docs, host_kvs):
                yield ids, h_kv

        with self.config.activate(), self._device_ctx():
            ds = QCOL2Dataset.write(
                dst_dir,
                records(),
                model=eff_model,
                codec=eff_codec,
                row_group_tokens=eff_rg,
                config=self.config,
            )
        self.bind_dataset(ds)
        return ds

    @torch.no_grad()
    def execute(
        self,
        anchor_prefixes: Sequence[Sequence[int]],
        suffixes_per_anchor: Sequence[Sequence[Sequence[int]]],
        *,
        frame_ids_per_anchor: Sequence[Sequence[int]] | None = None,
        candidate_token_ids: Sequence[int] | None = None,
        early_exit_mode: EarlyExitPolicy | None = None,
        early_exit_alpha: float | None = None,
        early_exit_delta: float | None = None,
        early_exit_checkpoints: Sequence[int] | None = None,
        pilot_docs: int | None = None,
        tau_default: float = 2.0,
        plan: BatchExecutionPlan | None = None,
        execution_mode: str | None = None,
        hbm_cache_gb: float | None = None,
        source_override: Any = None,
    ) -> CLOREBatchOutput:
        """Execute single-suffix or multi-partner (CacheLine Join) queries over `QCOL2Dataset`.

        Supports:
          - `execution_mode='memory_efficient'` (strict O(1) 2-layer ping-pong)
          - `execution_mode='fast'` / `'auto'` (`HBMLayerSlabCache` inter-stage & cross-query
            compressed Row-Group slab caching in HBM for Kalypso & Stretto multi-query streams,
            plus zero-`cudaMalloc` in-place `arena.kv_all` backing slab aliasing when `self.arena`
            is attached and empty)
          - Wave-1 Pilot + Wave-2 `LTT`/`CRC` physical S3 Range-Cancel layer early-exit.
        """
        t_start = time.perf_counter()
        if len(anchor_prefixes) != len(suffixes_per_anchor):
            raise ValueError("anchor_prefixes and suffixes_per_anchor must have equal length")

        if frame_ids_per_anchor is not None and len(frame_ids_per_anchor) != len(anchor_prefixes):
            raise ValueError("Expected one frame per anchor")
        allowed = None
        if plan is not None:
            if plan.recommended_engine == "paged_lore":
                raise ValueError("A paged plan requires the paged backend")
            allowed = set(plan.load_indices)
            if (
                sorted(plan.load_indices + plan.recompute_indices) != list(range(len(anchor_prefixes)))
                or len(plan.decisions) != len(anchor_prefixes)
                or any(
                    d.index != i
                    or d.prefix_tokens != len(anchor_prefixes[i])
                    or (d.action == "load") != (i in allowed)
                    for i, d in enumerate(plan.decisions)
                )
            ):
                raise ValueError("Plan does not match anchor order, lengths or actions")

        capacity = self._prefix_capacity()
        anchor_query_offsets: list[int] = []
        total_queries = 0
        for sfx_group in suffixes_per_anchor:
            anchor_query_offsets.append(total_queries)
            total_queries += len(sfx_group)

        if total_queries == 0:
            empty_logits = torch.empty((0, 0), dtype=torch.float32, device=self.pipeline.device)
            return CLOREBatchOutput(
                logits=empty_logits,
                predictions=[],
                stats=kv_columnar.ColumnarRunStats(),
                wall_s=0.0,
            )

        out_logits_by_qid: dict[int, torch.Tensor] = {}
        doc_specs: list[kv_columnar.ColumnarDocSpec] = []
        recomputed_anchors = 0
        loaded_anchors = 0
        max_pos_limit = self.pipeline.max_position_limit()
        ds_active = (
            self.dataset
            if (self.dataset is not None and self.config.planner.mode != "none")
            else None
        )
        index_tokens = ds_active.index.tokens if ds_active is not None else None
        max_sfx_cap = self.config.clore.max_suffix_tokens

        with self.config.activate(), self._device_ctx():
            for a_idx, (p_ids, sfx_group) in enumerate(zip(anchor_prefixes, suffixes_per_anchor)):
                if not sfx_group:
                    continue
                frame_arr = (
                    np.asarray(frame_ids_per_anchor[a_idx], dtype=np.int64)
                    if frame_ids_per_anchor is not None and len(frame_ids_per_anchor[a_idx]) > 0
                    else _EMPTY_I64
                )
                pf_len = len(p_ids) + int(frame_arr.shape[0])
                for sfx in sfx_group:
                    s_len = len(sfx)
                    if not s_len:
                        raise ValueError("A suffix must contain at least one token")
                    if not 0 < pf_len + s_len <= max_pos_limit:
                        raise ValueError(
                            f"Sequence length {pf_len + s_len} exceeds max_positions {max_pos_limit}"
                        )
                d_idx = None
                if ds_active is not None and (allowed is None or a_idx in allowed):
                    d_idx = ds_active.lookup_doc_index(p_ids)
                if d_idx is not None and index_tokens is not None:
                    p_tok = int(index_tokens[d_idx])
                    if p_tok > capacity:
                        raise ValueError(
                            f"Anchor {a_idx} has {p_tok} tokens, exceeding slab capacity {capacity}"
                        )
                    cap = max_sfx_cap - int(frame_arr.shape[0])
                    start = used = 0
                    for end, suffix in enumerate(sfx_group):
                        s_len = len(suffix)
                        if s_len > cap:
                            raise ValueError("Frame and one suffix exceed max_suffix_tokens")
                        if used + s_len > cap:
                            doc_specs.append(
                                kv_columnar.ColumnarDocSpec(
                                    anchor=a_idx,
                                    doc_idx=d_idx,
                                    prefix_tokens=p_tok,
                                    frame_ids=frame_arr,
                                    suffixes=PackedSuffixes.of(sfx_group[start:end]),
                                    partner_start=start,
                                    partner_end=end,
                                )
                            )
                            start, used = end, 0
                        used += s_len
                    doc_specs.append(
                        kv_columnar.ColumnarDocSpec(
                            anchor=a_idx,
                            doc_idx=d_idx,
                            prefix_tokens=p_tok,
                            frame_ids=frame_arr,
                            suffixes=PackedSuffixes.of(sfx_group[start:]),
                            partner_start=start,
                            partner_end=len(sfx_group),
                        )
                    )
                    loaded_anchors += 1
                else:
                    if allowed is not None and a_idx in allowed:
                        raise ValueError(f"Planned load unavailable for anchor {a_idx}")
                    recomputed_anchors += 1
                    q_base = anchor_query_offsets[a_idx]
                    f_list = frame_arr.tolist()
                    for m_idx, s_ids in enumerate(sfx_group):
                        full_seq = list(p_ids) + f_list + list(s_ids)
                        out_logits_by_qid[q_base + m_idx] = self.pipeline.forward_full_sequence(
                            full_seq, candidate_token_ids=candidate_token_ids
                        )

            stats = kv_columnar.ColumnarRunStats()
            ee_cal_summary: dict[int, dict[str, Any]] = {}
            sb_chunks: list[torch.Tensor] = []
            qids_order: list[int] = []
            in_order = recomputed_anchors == 0
            expected_qid = 0

            if doc_specs and self.dataset is not None:
                index = self.dataset.index
                active_source = source_override if source_override is not None else index.source
                dev = self.pipeline.device
                max_prefix_tokens = capacity
                max_suffix_tokens = self.config.clore.max_suffix_tokens
                eff_col_mode = (execution_mode or self.config.clore.execution_mode).strip().lower()
                eff_hbm_gb = (
                    float(hbm_cache_gb)
                    if hbm_cache_gb is not None
                    else float(self.config.clore.hbm_cache_gb)
                )

                eff_ee_mode = (early_exit_mode or self.config.early_exit.mode).strip().lower()
                if eff_ee_mode == "auto":
                    eff_ee_mode = plan.early_exit_mode if plan is not None else "off"
                if eff_ee_mode not in ("off", "logit_lens", "pilot_ltt", "pilot_crc"):
                    raise ValueError(f"Unsupported early exit mode {eff_ee_mode!r}")
                if eff_ee_mode != "off" and (
                    candidate_token_ids is None or len(candidate_token_ids) < 2
                ):
                    raise ValueError("Early exit requires at least two candidate labels")
                stats.early_exit_requested_mode = early_exit_mode or self.config.early_exit.mode
                eff_alpha = float(
                    early_exit_alpha if early_exit_alpha is not None else self.config.early_exit.alpha
                )
                eff_delta = float(
                    early_exit_delta if early_exit_delta is not None else self.config.early_exit.delta
                )
                eff_pilot = int(
                    pilot_docs if pilot_docs is not None else self.config.early_exit.pilot_docs
                )
                eff_ckpts = (
                    list(early_exit_checkpoints)
                    if early_exit_checkpoints is not None
                    else (
                        list(self.config.early_exit.checkpoints)
                        if self.config.early_exit.checkpoints
                        else None
                    )
                )

                groups = kv_columnar.partition_prefix_groups(
                    doc_specs,
                    max_prefix_tokens=max_prefix_tokens,
                    max_suffix_tokens=max_suffix_tokens,
                    max_sub_batches=4,
                    index=index,
                )
                if (
                    eff_ee_mode in ("pilot_crc", "pilot_ltt")
                    and len(groups) == 1
                    and len(doc_specs) >= max(8, eff_pilot + 4)
                ):
                    ordered_specs = sorted(
                        doc_specs,
                        key=lambda s: (int(index.doc_rg[s.doc_idx]), s.doc_idx, s.anchor),
                    )
                    pilot_slice = ordered_specs[:eff_pilot]
                    rest_slice = ordered_specs[eff_pilot:]
                    groups = kv_columnar.partition_prefix_groups(
                        pilot_slice,
                        max_prefix_tokens=max_prefix_tokens,
                        max_suffix_tokens=max_suffix_tokens,
                        max_sub_batches=4,
                        index=index,
                    ) + kv_columnar.partition_prefix_groups(
                        rest_slice,
                        max_prefix_tokens=max_prefix_tokens,
                        max_suffix_tokens=max_suffix_tokens,
                        max_sub_batches=4,
                        index=index,
                    )

                max_group_toks = max(g.total_prefix_tokens for g in groups)
                hbm_cache = None
                fast = eff_col_mode in ("fast", "auto") and eff_hbm_gb > 0
                cpu_zstd = dev.type == "cuda" and index.codec_id == kv_store.CODECS["bf16zc"]
                if fast and cpu_zstd and eff_ee_mode == "off" and source_override is None:
                    budget = int(eff_hbm_gb * (1 << 30))
                    if self._decoded_cache is None or self._decoded_cache.budget_bytes != budget:
                        self._decoded_cache = kv_columnar.DecodedLayerCache(budget)
                else:
                    self._decoded_cache = None
                decoded_cache = self._decoded_cache
                if fast and not cpu_zstd:
                    hbm_cache = kv_columnar.ensure_hbm_slab_cache(
                        torch,
                        index,
                        dev,
                        int(eff_hbm_gb * (1 << 30)),
                    )

                arena_alias = None
                alias_full = False
                if (
                    self.arena is not None
                    and self.arena.kv_all is not None
                    and not self.arena.accounting.owned
                ):
                    arena_alias = self.arena.kv_all
                    alias_full = hbm_cache is None

                pool = kv_columnar.FlatPingPongPool(
                    torch,
                    max_prefix_tokens=max_group_toks,
                    heads=index.heads,
                    dim=index.dim,
                    dtype=torch.bfloat16,
                    device=dev,
                    arena_alias=arena_alias,
                    alias_full_arena=alias_full,
                    piece_bytes=index.piece_bytes,
                    num_slots=2,
                    hbm_cache=hbm_cache,
                )

                stats.pingpong_bytes = pool.bytes_allocated
                stats.window_slots = pool.num_slots
                stats.col_mode = (
                    eff_col_mode if hbm_cache is not None or decoded_cache is not None
                    else "memory_efficient"
                )

                controller: early_exit.ColumnarEarlyExitController | None = None
                if eff_ee_mode in ("logit_lens", "pilot_ltt", "pilot_crc") and index.layers >= 4:
                    w_ans = self.pipeline.answer_weight_matrix_np(candidate_token_ids)
                    controller = early_exit.ColumnarEarlyExitController(
                        index.layers,
                        mode=eff_ee_mode,
                        checkpoints=eff_ckpts,
                        alpha=eff_alpha,
                        delta=eff_delta,
                        tau_default=tau_default,
                        w_ans=w_ans,
                    )

                for g_idx, grp in enumerate(groups):
                    pack_start = time.perf_counter()
                    packed_sbs = [
                        kv_columnar.pack_columnar_batch(
                            torch,
                            sub_specs,
                            0,
                            dev,
                            shared_prefix_layout=(grp.doc_indices, grp.doc_prefix_limits),
                            pack_slot=k_i & 1,
                        )
                        for k_i, sub_specs in enumerate(grp.sub_batches)
                    ]

                    stats.pack_s += time.perf_counter() - pack_start
                    is_pilot_wave = (
                        controller is not None
                        and eff_ee_mode in ("pilot_ltt", "pilot_crc")
                        and not controller.is_calibrated
                        and g_idx == 0
                        and len(groups) >= 2
                    )
                    pilot_capture: dict[int, list[np.ndarray]] | None = (
                        {} if is_pilot_wave else None
                    )
                    capture_layers = (
                        list(controller.checkpoints)
                        if (is_pilot_wave and controller is not None)
                        else None
                    )

                    is_s3 = index.root.startswith("s3://")
                    rm = kv_store.read_model(index.root)
                    rate_bps = kv_store.planned_bps(rm)
                    gap_bytes = kv_columnar.columnar_coalesce_gap_bytes(
                        is_s3=is_s3,
                        rate_bps=rate_bps,
                        alpha_s=rm.get("alpha_s", 0.0),
                        per_conn_bps=rm.get("conn_Bps"),
                    )
                    plans = [
                        kv_columnar.build_layer_read_plan(
                            index,
                            l_i,
                            grp.doc_indices,
                            gap_bytes,
                            doc_prefix_limits=grp.doc_prefix_limits or None,
                            step_id=l_i,
                            hbm_cache=hbm_cache,
                        )
                        for l_i in range(index.layers)
                    ]
                    if decoded_cache is not None:
                        layout = (tuple(grp.doc_indices), tuple(grp.doc_prefix_limits))
                        for layer_plan in plans:
                            decoded_cache.prepare(layer_plan, layout)
                    use_cpu_dec = kv_store.should_cpu_decode_columnar(
                        index.codec_id,
                        max((p.total_read_bytes for p in plans), default=0),
                        grp.total_prefix_tokens * 2 * index.heads * index.dim * 2,
                        sum(sb.num_tokens for sb in packed_sbs),
                    )
                    if controller is not None and controller.is_calibrated:
                        stats.early_exit_mode = controller.mode
                    ee_pause = (
                        {
                            int(ck) + 1
                            for ck in controller.checkpoints
                            if int(ck) + 1 < index.layers
                        }
                        if (controller is not None and controller.is_calibrated)
                        else None
                    )
                    prefetcher = kv_columnar.make_layer_prefetcher(
                        torch,
                        plans,
                        active_source,
                        pinned=pool.is_cuda,
                        is_s3=is_s3,
                        has_interleave=False,
                        codec_id=index.codec_id,
                        piece_bytes=index.piece_bytes,
                        heads=index.heads,
                        dim=index.dim,
                        cpu_decode=use_cpu_dec and any(p.rg_entries for p in plans),
                        alpha_s=rm.get("alpha_s", 0.0),
                        pause_steps=ee_pause,
                    )
                    try:
                        normed_list = kv_columnar.execute_columnar_prefix_group(
                            torch,
                            self.pipeline,
                            packed_sbs,
                            index,
                            prefetcher,
                            0,
                            pool,
                            stats=stats,
                            planned_bps=rate_bps,
                            early_exiter=(
                                controller
                                if (controller is not None and controller.is_calibrated)
                                else None
                            ),
                            pilot_capture_layers=capture_layers,
                            pilot_capture_out=pilot_capture,
                            gap_bytes=gap_bytes,
                        )
                        stats.loaded_bytes += prefetcher.read_bytes
                        stats.gap_bytes += prefetcher.gap_bytes
                        stats.range_gets += prefetcher.range_gets
                        stats.layer_read_s += prefetcher.read_s
                        stats.cpu_decode_s += prefetcher.cpu_decode_s
                        stats.slot_wait_s += prefetcher.slot_wait_s
                    finally:
                        prefetcher.close()

                    if is_pilot_wave and controller is not None and pilot_capture:
                        pilot_final_np = torch.cat(normed_list, dim=0).detach().float().cpu().numpy()
                        ckpt_np = {
                            l_ck: np.concatenate(arrs, axis=0)
                            for l_ck, arrs in pilot_capture.items()
                            if arrs
                        }
                        ee_cal_summary = controller.calibrate_from_pilot(ckpt_np, pilot_final_np)
                        stats.early_exit_pilot_docs = len(grp.doc_indices)
                        stats.early_exit_mode = controller.mode
                        stats.early_exit_thresholds = dict(controller.thresholds)

                    for sb, normed_sb in zip(packed_sbs, normed_list):
                        sb_logits = self.pipeline.readout_logits(
                            normed_sb, candidate_token_ids=candidate_token_ids
                        )
                        if recomputed_anchors == 0:
                            sb_chunks.append(sb_logits)
                            for (anc_id, _stg, p_start, p_end, _carried) in sb.groups:
                                q_base = anchor_query_offsets[anc_id] + p_start
                                n_ans = p_end - p_start
                                if in_order and q_base == expected_qid:
                                    expected_qid += n_ans
                                else:
                                    in_order = False
                                qids_order.extend(range(q_base, q_base + n_ans))
                        else:
                            row_cur = 0
                            for (anc_id, _stg, p_start, p_end, _carried) in sb.groups:
                                q_base = anchor_query_offsets[anc_id] + p_start
                                n_ans = p_end - p_start
                                for m_off in range(n_ans):
                                    out_logits_by_qid[q_base + m_off] = sb_logits[row_cur + m_off]
                                row_cur += n_ans

                if hbm_cache is not None:
                    stats.hbm_cache_hits = hbm_cache.hits
                    stats.hbm_cache_bytes = hbm_cache.used_bytes
                elif decoded_cache is not None:
                    stats.hbm_cache_hits = decoded_cache.hits
                    stats.hbm_cache_bytes = decoded_cache.used_bytes

        if recomputed_anchors == 0 and sb_chunks:
            cat_logits = sb_chunks[0] if len(sb_chunks) == 1 else torch.cat(sb_chunks, dim=0)
            if in_order and expected_qid == total_queries:
                ordered_logits = cat_logits
            else:
                inv_perm = np.empty(total_queries, dtype=np.int64)
                inv_perm[np.asarray(qids_order, dtype=np.int64)] = np.arange(
                    total_queries, dtype=np.int64
                )
                perm_t = torch.from_numpy(inv_perm).to(device=cat_logits.device)
                ordered_logits = cat_logits.index_select(0, perm_t)
            del sb_chunks
        else:
            ordered_logits = torch.stack([out_logits_by_qid[i] for i in range(total_queries)], dim=0)
        return CLOREBatchOutput(
            logits=ordered_logits,
            predictions=None,
            stats=stats,
            wall_s=time.perf_counter() - t_start,
            recomputed_anchors=recomputed_anchors,
            loaded_anchors=loaded_anchors,
            early_exit_calibration=ee_cal_summary,
        )

    @torch.no_grad()
    def decode(
        self,
        prefixes: Sequence[Sequence[int]],
        suffixes: Sequence[Sequence[int]],
        *,
        max_tokens: int = 16,
        stop_ids: Sequence[int] = (),
        mode: str = "ar",
        window: int = 4,
        pin_layers_hbm: int | None = 0,
        straggler_promote: bool = False,
        subvocab_mode: str = "off",
        self_spec_layers: int | None = None,
        self_spec_conf: float | None = None,
        trie_stopper: early_exit.TrieUniqueBranchStopper | None = None,
        predicate_stopper: early_exit.PredicateShortCircuitStopper | None = None,
        reasoning_stopper: early_exit.ReasoningEarlyStopper | None = None,
        source_override: Any = None,
    ) -> CLOREDecodeOutput:
        """Multi-token Columnar Autoregressive (`mode='ar'`) and Lossless
        `Self-Speculative Double Early-Exit` (`mode='self_spec'`) decoding with SQL pushdown
        (`trie_stopper`, `predicate_stopper`, `reasoning_stopper`).
        """
        start = time.perf_counter()
        if len(prefixes) != len(suffixes) or max_tokens < 1 or window < 1:
            raise ValueError("Expected paired inputs, positive max_tokens and window")
        if mode not in {"ar", "self_spec"}:
            raise ValueError("Expected ar or self_spec")
        if mode == "self_spec" and trie_stopper is not None:
            raise ValueError("Trie constraints require ar mode")
        head = self.pipeline.lm_head
        if (
            head is None
            or getattr(head, "bias", None) is not None
            or not hasattr(head, "weight")
            or head.weight.dtype != self.pipeline.dtype
        ):
            raise ValueError("Decode requires a dense, bias-free language modeling head")
        stops = set(map(int, stop_ids))
        capacity = self._prefix_capacity()
        answers: list[list[int]] = [[] for _ in prefixes]
        waves: list[kv_columnar_decode.ColumnarDecodeStats] = []
        hits: list[int] = []
        misses: list[int] = []
        ds = self.dataset if self.config.planner.mode != "none" else None
        for i, (prefix, suffix) in enumerate(zip(prefixes, suffixes)):
            if not len(suffix):
                raise ValueError("Each suffix must be nonempty")
            self.pipeline.check_length(len(prefix) + len(suffix) + max_tokens - 1)
            if ds is None or not ds.has(prefix):
                misses.append(i)
            else:
                if len(prefix) > capacity or len(suffix) > self.config.clore.max_suffix_tokens:
                    raise ValueError("Decode row exceeds prefix or suffix capacity")
                hits.append(i)
        if (predicate_stopper or reasoning_stopper) and misses:
            raise ValueError("Predicate and reasoning stoppers require all prefixes to be materialized")
        groups: list[list[int]] = []
        p_tokens = s_tokens = 0
        for i in hits:
            if (
                not groups
                or p_tokens + len(prefixes[i]) > capacity
                or s_tokens + len(suffixes[i]) > self.config.clore.max_suffix_tokens
            ):
                groups.append([])
                p_tokens = s_tokens = 0
            groups[-1].append(i)
            p_tokens += len(prefixes[i])
            s_tokens += len(suffixes[i])
        if predicate_stopper is not None and len(groups) > 1:
            raise ValueError("Predicate stopper indices require one wave")

        with self.config.activate(), self._device_ctx():
            if hits:
                assert ds is not None
                active_source = source_override if source_override is not None else ds.source
                pool = kv_columnar.FlatPingPongPool(
                    torch,
                    max(sum(len(prefixes[i]) for i in group) for group in groups),
                    ds.heads,
                    ds.dim,
                    torch.bfloat16,
                    self.pipeline.device,
                    piece_bytes=ds.index.piece_bytes,
                    num_slots=2,
                )
                for group in groups:
                    tokens, stats = kv_columnar_decode.execute_columnar_decode_batch(
                        torch,
                        self.pipeline,
                        ds.index,
                        active_source,
                        pool,
                        doc_indices=[ds.doc_index(prefixes[i]) for i in group],
                        doc_prefix_limits=[len(prefixes[i]) for i in group],
                        doc_prefixes=[prefixes[i] for i in group],
                        suffix_ids_list=[np.asarray(suffixes[i], dtype=np.int64) for i in group],
                        max_answer_tokens=[max_tokens] * len(group),
                        stop_ids=stops,
                        head_weight=head.weight,
                        mode=mode,
                        window=window,
                        pin_layers_hbm=pin_layers_hbm,
                        straggler_promote=straggler_promote,
                        subvocab_mode=subvocab_mode,
                        self_spec_layers=self_spec_layers,
                        self_spec_conf=self_spec_conf,
                        trie_stopper=trie_stopper,
                        predicate_stopper=predicate_stopper,
                        reasoning_stopper=reasoning_stopper,
                    )
                    waves.append(stats)
                    for i, row in zip(group, tokens, strict=True):
                        answers[i] = row.tolist()
            for i in misses:
                context = list(prefixes[i]) + list(suffixes[i])
                for _ in range(max_tokens):
                    allowed = trie_stopper.allowed_next_tokens(answers[i]) if trie_stopper else None
                    if trie_stopper and not allowed:
                        break
                    logits = self.pipeline.forward_full_sequence(context, candidate_token_ids=allowed)
                    prediction = int(logits.argmax().item())
                    token = int(allowed[prediction]) if allowed else prediction
                    if token in stops:
                        break
                    answers[i].append(token)
                    if trie_stopper:
                        rest = trie_stopper.unique_completion(answers[i])
                        if rest is not None:
                            answers[i].extend(t for t in rest[:max_tokens - len(answers[i])] if t not in stops)
                            break
                    context.append(token)
        return CLOREDecodeOutput(answers, waves, len(misses), time.perf_counter() - start)

    @torch.no_grad()
    def restore_to_paged_arena(
        self,
        arena: KVArena,
        prefixes: Sequence[Sequence[int]],
        *,
        capacity_extra: int = 0,
        source_override: Any = None,
    ) -> tuple[list[str], kv_qcol_paged.QcolPagedStats]:
        """Single-format `QCOL2 -> Paged KVArena` Async Wave direct restoration
        (Quadrants `W3`/`W4` & Kalypso Two-Phase `Columnar Filter -> Survivor Paged Decode`).

        Streams `L` layers through `LayerPrefetcher` + `PagedLayerRestorePool` directly
        into `arena.layer_kv(layer)` with zero intermediate `.qkv` conversion.
        """
        if self.dataset is None:
            raise RuntimeError("No QCOL2Dataset bound to CLOREEngine")
        t0 = time.perf_counter()
        index = self.dataset.index
        active_source = source_override if source_override is not None else index.source
        keys: list[str] = []
        doc_idxs: list[int] = []
        doc_lims: list[int] = []
        row_parts: list[torch.Tensor] = []

        with self.config.activate(), self._device_ctx(arena.device):
            for pref in prefixes:
                khex = self.dataset.key_of(pref)
                d_idx = index.doc_index(khex)
                p_len = int(index.tokens[d_idx])
                if not arena.is_resident(khex):
                    ok = arena.reserve(khex, p_len, capacity_tokens=p_len + int(capacity_extra))
                    if not ok:
                        raise MemoryError(
                            f"KVArena ({arena.free_pages}/{arena.num_pages} free pages) "
                            f"cannot fit document {khex} ({p_len} tokens)"
                        )
                keys.append(khex)
                doc_idxs.append(d_idx)
                doc_lims.append(p_len)
                row_parts.append(arena.capacity_rows(khex)[:p_len])

            stats = kv_qcol_paged.QcolPagedStats(mode="async")
            if not doc_idxs:
                return keys, stats

            rows_cpu = torch.cat(row_parts, dim=0)
            is_cuda = arena.device.type == "cuda"
            rows_d = rows_cpu.to(arena.device, non_blocking=is_cuda) if is_cuda else rows_cpu
            restore_pool = kv_qcol_paged.PagedLayerRestorePool(
                torch,
                index.heads,
                index.dim,
                arena.dtype,
                arena.device,
                piece_bytes=index.piece_bytes,
            )
            if is_cuda and restore_pool.restore_stream is not None:
                restore_pool.sync_inputs_from_current_stream()
                rows_d.record_stream(restore_pool.restore_stream)

            is_s3 = index.root.startswith("s3://")
            rm = kv_store.read_model(index.root)
            rate_bps = kv_store.planned_bps(rm)
            gap_bytes = kv_columnar.columnar_coalesce_gap_bytes(
                is_s3=is_s3,
                rate_bps=rate_bps,
                alpha_s=rm.get("alpha_s", 0.0),
                per_conn_bps=rm.get("conn_Bps"),
            )
            plans = [
                kv_columnar.build_layer_read_plan(
                    index,
                    l_i,
                    doc_idxs,
                    gap_bytes,
                    doc_prefix_limits=doc_lims,
                    step_id=l_i,
                )
                for l_i in range(index.layers)
            ]
            pf = kv_columnar.make_layer_prefetcher(
                torch,
                plans,
                active_source,
                pinned=is_cuda,
                is_s3=is_s3,
                has_interleave=False,
                codec_id=index.codec_id,
                piece_bytes=index.piece_bytes,
                heads=index.heads,
                dim=index.dim,
                cpu_decode=False,
                alpha_s=rm.get("alpha_s", 0.0),
            )
            try:
                for layer_i, plan in enumerate(plans):
                    host_slot, host_buf, plan_out, _ = pf.take_layer_ex(plan.step_id)
                    k_layer, v_layer = arena.layer_kv(layer_i)
                    h2d_ev, pcie_b = restore_pool.scatter_layer_into_arena(
                        host_buf,
                        plan_out,
                        index.codec_id,
                        layer_i & 1,
                        rows_d,
                        k_layer,
                        v_layer,
                        host_slot=host_slot,
                    )
                    pf.release_layer(host_slot, h2d_ev)
                    pf.poll_reap()
                    stats.total_read_bytes += plan_out.total_read_bytes
                    stats.total_payload_bytes += plan_out.total_payload_bytes
                    stats.pcie_bytes += pcie_b
                    stats.io_requests += len(plan_out.spans)
                restore_pool.finish_wave()
            finally:
                pf.close()

            stats.waves = 1
            stats.restored_docs = len(doc_idxs)
            stats.restored_tokens = sum(doc_lims)
            stats.useful_bytes = sum(int(index.doc_bytes[d]) for d in doc_idxs)
            stats.total_restore_s = time.perf_counter() - t0
            return keys, stats
