"""`lore.clore.engine`: True Standalone `CLOREEngine` over `QCOL2Dataset` (0 Quail, 0 vLLM fork).

Drives the full H100/A100-validated `lore.core.kv_columnar` execution stack directly:
  - Row-Group-aligned `ColumnarPrefixGroup` partitioning (`0%` RG boundary read amplification)
  - Multi-threaded `LayerPrefetcher` (`O_DIRECT`, S3 `awscrt` Range-GETs, Tiered SSD+S3,
    GIL-free C/OpenMP+SIMD `bf16zc` CPU decode)
  - O(1) 2-layer `FlatPingPongPool` (`window_slots = 2`, decoupled H2D/Decode/Compute streams)
  - Universal Layer-0 shared-template & token-dedup RoPE hoisting (`pack_columnar_batch`)
  - Exact LSE Split-Attention & 1-to-many CacheLine Multi-Partner Semantic Joins
  - Wave-1 LOOCV Pilot Calibration + Wave-2 `LTT`/`CRC` Statistical Early-Exit Stream Compaction
    with dynamic `LayerPrefetcher.rewire_group_plans` storage byte skipping!
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lore.clore.pipeline import StandaloneCLOREPipeline
from lore.config import EarlyExitPolicy, LOREConfig
from lore.core import early_exit, kv_columnar, kv_store
from lore.format.stores import QCOL2Dataset


@dataclass(frozen=True)
class PackedSuffixes:
    """Lightweight suffix sequence container satisfying `pack_columnar_batch`'s protocol."""

    ids: np.ndarray      # 1D int64 concatenated token IDs across `K` suffixes
    lengths: np.ndarray  # 1D int64 `[L_0, ..., L_{K-1}]`

    def __len__(self) -> int:
        return int(self.lengths.shape[0])

    @classmethod
    def of(cls, sequences: Sequence[Sequence[int]]) -> "PackedSuffixes":
        if not sequences:
            return cls(
                ids=np.empty(0, dtype=np.int64),
                lengths=np.empty(0, dtype=np.int64),
            )
        lens = np.array([len(seq) for seq in sequences], dtype=np.int64)
        if np.any(lens <= 0):
            raise ValueError("Every suffix sequence must contain at least 1 token")
        flat = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in sequences])
        return cls(ids=flat, lengths=lens)


@dataclass
class CLOREBatchOutput:
    """Result of `CLOREEngine.execute(...)`."""

    logits: torch.Tensor                  # [total_queries, vocab_or_candidates]
    predictions: list[int]                # argmax index per query
    stats: kv_columnar.ColumnarRunStats   # exact I/O, layer decode, L0 hoist, and early-exit metrics
    wall_s: float
    recomputed_anchors: int = 0
    loaded_anchors: int = 0
    early_exit_calibration: dict[int, dict[str, Any]] = field(default_factory=dict)


class CLOREEngine:
    """Standalone O(1) 2-Layer Columnar Execution Engine."""

    def __init__(
        self,
        pipeline: StandaloneCLOREPipeline,
        dataset: QCOL2Dataset | str | Path | None = None,
        *,
        config: LOREConfig | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config or LOREConfig.create()
        if isinstance(dataset, (str, Path)):
            self.dataset: QCOL2Dataset | None = QCOL2Dataset.open(
                dataset, model=self.config.model_spec, dtype=pipeline.dtype
            )
        else:
            self.dataset = dataset

    def bind_dataset(self, dataset: QCOL2Dataset | str | Path) -> None:
        if isinstance(dataset, (str, Path)):
            self.dataset = QCOL2Dataset.open(
                dataset, model=self.config.model_spec, dtype=self.pipeline.dtype
            )
        else:
            self.dataset = dataset

    @torch.no_grad()
    def materialize(
        self,
        documents: Sequence[Sequence[int]],
        dst_dir: str | Path,
        *,
        model: str | None = None,
        codec: str | None = None,
        row_group_tokens: int | None = None,
    ) -> QCOL2Dataset:
        """Compute prefix KV for `documents` and spool directly into a `QCOL2Dataset`."""
        eff_model = model or self.config.model_spec or "default"
        eff_codec = codec or (
            self.config.storage.codec
            if self.config.storage.codec in ("bf16", "bf16zc", "bf16z")
            else "bf16zc"
        )
        eff_rg = int(row_group_tokens or self.config.clore.row_group_tokens)

        records: list[tuple[Sequence[int], torch.Tensor]] = []
        seen: set[tuple[int, ...]] = set()
        for doc_ids in documents:
            tup = tuple(int(t) for t in doc_ids)
            if tup in seen:
                continue
            seen.add(tup)
            kv = self.pipeline.compute_prefix_kv(tup)
            records.append((tup, kv))

        ds = QCOL2Dataset.write(
            dst_dir,
            records,
            model=eff_model,
            codec=eff_codec,
            row_group_tokens=eff_rg,
            config=self.config,
        )
        self.dataset = ds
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
    ) -> CLOREBatchOutput:
        """Execute a batch of single-suffix or multi-partner (CacheLine Join) queries over `QCOL2Dataset`.

        Unstored anchors (not present in `self.dataset`) automatically run exact full-sequence
        recompute, while stored anchors stream through the O(1) 2-layer `FlatPingPongPool` +
        `LayerPrefetcher` + Layer-0 RoPE hoisting + optional `LTT`/`CRC` statistical early-exit.
        """
        t_start = time.perf_counter()
        if len(anchor_prefixes) != len(suffixes_per_anchor):
            raise ValueError("anchor_prefixes and suffixes_per_anchor must have equal length")

        # Map each `(anchor_i, partner_m)` to a flat output slot `0 .. total_queries - 1`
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

        with self.config.activate():
            for a_idx, (p_ids, sfx_group) in enumerate(zip(anchor_prefixes, suffixes_per_anchor)):
                if not sfx_group:
                    continue
                frame_arr = (
                    np.asarray(frame_ids_per_anchor[a_idx], dtype=np.int64)
                    if frame_ids_per_anchor is not None and len(frame_ids_per_anchor[a_idx]) > 0
                    else np.empty(0, dtype=np.int64)
                )
                if self.dataset is not None and self.dataset.has(p_ids):
                    d_idx = self.dataset.doc_index(p_ids)
                    p_tok = self.dataset.doc_tokens(p_ids)
                    doc_specs.append(
                        kv_columnar.ColumnarDocSpec(
                            anchor=a_idx,
                            doc_idx=d_idx,
                            prefix_tokens=p_tok,
                            frame_ids=frame_arr,
                            suffixes=PackedSuffixes.of(sfx_group),
                            partner_start=0,
                            partner_end=len(sfx_group),
                        )
                    )
                    loaded_anchors += 1
                else:
                    # Seamless hybrid fallback for unstored documents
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

            if doc_specs and self.dataset is not None:
                index = self.dataset.index
                dev = self.pipeline.device
                slab_bytes = max(8 << 20, int(self.config.clore.layer_slab_gb * (1 << 30)))
                bytes_per_tok = max(1, 2 * index.heads * index.dim * 2)
                max_prefix_tokens = max(
                    max(sp.prefix_tokens for sp in doc_specs),
                    slab_bytes // bytes_per_tok,
                )
                max_suffix_tokens = max(
                    256,
                    int(self.config.clore.max_suffix_tokens or 16384),
                )

                eff_ee_mode = (early_exit_mode or self.config.early_exit.mode).strip().lower()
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

                # Partition into RG-aligned Prefix Groups (`0%` RG boundary read amplification).
                # If `pilot_ltt` / `pilot_crc` is requested on a single-wave batch with enough
                # documents (`len(doc_specs) > eff_pilot`), split off a pilot group first so
                # Wave 2 benefits from calibrated LTT/CRC early-exit pruning!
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
                # Strict O(1) 2-layer ping-pong pool (`window_slots=2`)!
                pool = kv_columnar.FlatPingPongPool(
                    torch,
                    max_prefix_tokens=max(16, max_group_toks),
                    heads=index.heads,
                    dim=index.dim,
                    dtype=torch.bfloat16,
                    device=dev,
                    piece_bytes=index.piece_bytes,
                    num_slots=2,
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
                        list(controller.checkpoints) if (is_pilot_wave and controller is not None) else None
                    )

                    # Build per-layer read plans for this group and run through `LayerPrefetcher`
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
                        )
                        for l_i in range(index.layers)
                    ]
                    use_cpu_dec = kv_store.should_cpu_decode_columnar(
                        index.codec_id,
                        max((p.total_read_bytes for p in plans), default=0),
                        grp.total_prefix_tokens * 2 * index.heads * index.dim * 2,
                        sum(sb.num_tokens for sb in packed_sbs),
                    )
                    ee_pause = (
                        {
                            int(ck) + 1
                            for ck in controller.checkpoints
                            if int(ck) + 1 < index.layers
                        }
                        if (controller is not None and controller.is_calibrated)
                        else None
                    )
                    prefetcher = kv_columnar.LayerPrefetcher(
                        torch,
                        plans,
                        index.source,
                        pinned=pool.is_cuda,
                        is_s3=is_s3,
                        has_interleave=False,
                        codec_id=index.codec_id,
                        piece_bytes=index.piece_bytes,
                        heads=index.heads,
                        dim=index.dim,
                        cpu_decode=use_cpu_dec,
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

                    # Calibrate LTT/CRC controller right after Wave-1 Pilot finishes!
                    if is_pilot_wave and controller is not None and pilot_capture:
                        pilot_final_np = torch.cat(normed_list, dim=0).detach().float().cpu().numpy()
                        ckpt_np = {
                            l_ck: np.concatenate(arrs, axis=0)
                            for l_ck, arrs in pilot_capture.items()
                            if arrs
                        }
                        ee_cal_summary = controller.calibrate_from_pilot(ckpt_np, pilot_final_np)
                        stats.early_exit_mode = controller.mode
                        stats.early_exit_thresholds = dict(controller.thresholds)

                    # Project each sub-batch's RMS-normed final hidden states back to original query slots!
                    for sb, normed_sb in zip(packed_sbs, normed_list):
                        sb_logits = self.pipeline.readout_logits(
                            normed_sb, candidate_token_ids=candidate_token_ids
                        )
                        row_cur = 0
                        for (anc_id, _stg, p_start, p_end, _carried) in sb.groups:
                            q_base = anchor_query_offsets[anc_id] + p_start
                            n_ans = p_end - p_start
                            for m_off in range(n_ans):
                                out_logits_by_qid[q_base + m_off] = sb_logits[row_cur + m_off]
                            row_cur += n_ans

        ordered_logits = torch.stack([out_logits_by_qid[i] for i in range(total_queries)], dim=0)
        preds = ordered_logits.argmax(dim=-1).tolist()
        return CLOREBatchOutput(
            logits=ordered_logits,
            predictions=[int(p) for p in preds],
            stats=stats,
            wall_s=round(time.perf_counter() - t_start, 4),
            recomputed_anchors=recomputed_anchors,
            loaded_anchors=loaded_anchors,
            early_exit_calibration=ee_cal_summary,
        )
