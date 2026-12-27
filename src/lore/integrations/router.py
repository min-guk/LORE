"""`lore.integrations.router`: Batch & Join Admission Router above vLLM, SGLang, and LMCache.

Online KV cache pipes (LMCache, Mooncake, SGLang HiCache) operate request-by-request: whenever
a prefix hash hits in L2/L3 storage, they unconditionally fetch it. On batch, multimodal, or
join workloads over NVMe/S3, unconditional fetching causes severe I/O bottlenecks and multi-wave
HBM thrashing (`T_load_all >> T_recompute_all` on text-heavy corpora like QUAIL-B).

`BatchAdmissionRouter` sits *above* any serving cluster (vLLM + LORE, vLLM + official LMCache,
SGLang + HiCache, or `CLOREEngine`) and applies `LOREPlanner` across the whole batch/join:
  1. Splits incoming batch items into `cache_load_wave` (ordered by `pi*` ROI density) vs
     `compute_bypass_wave` (routed directly to GPU prefill with external-KV lookup bypassed).
  2. Orders candidate join pairs into Anchor-grouped CacheLine waves (`deg >= min_degree`) so
     vLLM Automatic Prefix Caching / SGLang RadixAttention / `CLOREEngine` achieves 100% HBM
     anchor locality while keeping `deg == 1` unstored singletons out of the KV store.
  3. Automatically recommends switching from Paged serving (`vLLM`/`SGLang`) to `CLOREEngine`
     when corpus KV exceeds HBM arena capacity (`paged_waves_required >= 2`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lore.planner.optimizer import (
    BatchExecutionPlan,
    DocumentCostSpec,
    EngineChoice,
    HardwareProfile,
    JoinExecutionPlan,
    LOREPlanner,
    StorageTierProfile,
)


@dataclass(frozen=True)
class RoutedRequest:
    """One request annotated with LORE's admission and cache-bypass directive."""

    original_index: int
    doc_id: str
    payload: Any
    fetch_external_kv: bool
    vllm_extra_headers: dict[str, str]
    sglang_cache_hint: str


@dataclass(frozen=True)
class RoutedBatch:
    """Batch partitioned and ordered for vLLM, SGLang, LMCache, or `CLOREEngine`."""

    recommended_engine: EngineChoice
    plan: BatchExecutionPlan
    cache_load_wave: list[RoutedRequest]
    compute_bypass_wave: list[RoutedRequest]

    def ordered_requests(self) -> list[RoutedRequest]:
        """Dispatch high-ROI external KV loads first so storage I/O overlaps with bypass prefill."""
        return list(self.cache_load_wave) + list(self.compute_bypass_wave)


@dataclass(frozen=True)
class RoutedJoin:
    """Candidate join pairs ordered into HBM-local Anchor groups + singleton bypasses."""

    plan: JoinExecutionPlan
    ordered_pairs: list[tuple[int, int]]  # (left_idx, right_idx) ordered for max prefix cache hits
    anchor_first_pairs: list[tuple[int, int, bool]]  # (anchor_idx, partner_idx, cache_anchor)


class BatchAdmissionRouter:
    """Engine-independent batch & join admission coordinator for vLLM, SGLang, LMCache, and CLORE."""

    def __init__(
        self,
        hardware: HardwareProfile | None = None,
        tiers: dict[str, StorageTierProfile] | None = None,
    ) -> None:
        self.planner = LOREPlanner(
            hardware or HardwareProfile.h100_qwen3_8b_fp8(),
            tiers=tiers,
        )

    def route_batch(
        self,
        docs: Sequence[DocumentCostSpec],
        payloads: Sequence[Any] | None = None,
        *,
        suffix_tokens: int = 32,
        output_decode_tokens: int = 1,
        has_qcol2: bool = False,
        layer_slab_gb: float = 2.0,
        allow_early_exit: bool = False,
    ) -> RoutedBatch:
        """Compute cost-optimal batch split for vLLM / SGLang / LMCache / `CLOREEngine`."""
        items = list(payloads) if payloads is not None else [d.doc_id for d in docs]
        if len(items) != len(docs):
            raise ValueError("payloads length must match docs length")

        plan = self.planner.plan_batch(
            docs,
            suffix_tokens=suffix_tokens,
            output_decode_tokens=output_decode_tokens,
            has_qcol2=has_qcol2,
            layer_slab_gb=layer_slab_gb,
            allow_early_exit=allow_early_exit,
        )

        load_wave: list[RoutedRequest] = []
        for idx in plan.load_indices:
            load_wave.append(
                RoutedRequest(
                    original_index=idx,
                    doc_id=docs[idx].doc_id,
                    payload=items[idx],
                    fetch_external_kv=True,
                    vllm_extra_headers={"X-LORE-KV-Action": "load"},
                    sglang_cache_hint="hicache_fetch",
                )
            )

        bypass_wave: list[RoutedRequest] = []
        for idx in plan.recompute_indices:
            bypass_wave.append(
                RoutedRequest(
                    original_index=idx,
                    doc_id=docs[idx].doc_id,
                    payload=items[idx],
                    fetch_external_kv=False,
                    # Signals LMCache / LORE connector / gateway to skip L2/L3 lookup on this request!
                    vllm_extra_headers={
                        "X-LORE-KV-Action": "recompute",
                        "X-LMCache-Bypass": "1",
                    },
                    sglang_cache_hint="bypass_l3_storage",
                )
            )

        return RoutedBatch(
            recommended_engine=plan.recommended_engine,
            plan=plan,
            cache_load_wave=load_wave,
            compute_bypass_wave=bypass_wave,
        )

    def route_join(
        self,
        left_docs: Sequence[DocumentCostSpec],
        right_docs: Sequence[DocumentCostSpec],
        candidate_pairs: Sequence[tuple[int, int]],
        *,
        suffix_tokens: int = 24,
        min_reuse_degree: int = 2,
    ) -> RoutedJoin:
        """Order join candidate pairs into contiguous Anchor CacheLine waves + singleton bypasses."""
        jplan = self.planner.plan_join(
            left_docs,
            right_docs,
            candidate_pairs,
            suffix_tokens=suffix_tokens,
            min_reuse_degree=min_reuse_degree,
        )

        ordered_lr: list[tuple[int, int]] = []
        anchor_first: list[tuple[int, int, bool]] = []

        for anc_idx, partners in jplan.reused_anchor_groups:
            for p_idx in partners:
                if jplan.anchor_side == "right":
                    ordered_lr.append((p_idx, anc_idx))
                else:
                    ordered_lr.append((anc_idx, p_idx))
                anchor_first.append((anc_idx, p_idx, True))

        for li, rj in jplan.bypass_recompute_pairs:
            ordered_lr.append((li, rj))
            if jplan.anchor_side == "right":
                anchor_first.append((rj, li, False))
            else:
                anchor_first.append((li, rj, False))

        return RoutedJoin(
            plan=jplan,
            ordered_pairs=ordered_lr,
            anchor_first_pairs=anchor_first,
        )
