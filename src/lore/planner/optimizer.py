"""`lore.planner.optimizer`: Zero-Torch, Engine-Independent Batch & Multi-Query Cost Optimizer.

NOTE: This module intentionally has **ZERO dependency on `torch`, `vllm`, `sglang`, or `quail`**
so it can be imported in <5 ms inside SQL planners (DuckDB / DataFusion / Spark / Polars),
distributed orchestrators (Ray Data / WaggleHaus / LOTUS / Palimpzest), or HTTP API gateways.

Solves four core decisions that online block-cache pipes (LMCache / HiCache / Mooncake) do not:
  1. **Selective Materialization (`plan_materialization`)**: Contract & Tree-DP Lagrangian
     selection of which prefixes/branches are worth storing vs always recomputing.
  2. **Batch Load-vs-Recompute Crossover (`plan_batch`)**: Exact multi-tier makespan solver
     `min_k max(T_gpu(k), T_io(k))` ordering high-ROI loads (`pi*`) while overlapping GPU
     recompute on the remaining `N - k*` documents — plus honest detection when KV reuse is
     a net loss (`reuse_is_beneficial == False`).
  3. **Execution Engine Routing (`recommended_engine`)**: Selects `"recompute"` vs
     `"paged_lore"` (vLLM/SGLang) vs `"clore_2layer"` (O(1) 2-layer `QCOL2` streaming) and
     gates `LTT`/`CRC` statistical early-exit by storage bandwidth & wave count.
  4. **Candidate-Graph Join Planning (`plan_join`)**: Degree- and modality-aware join anchor
     orientation (`left` vs `right` vs `none`), grouping `deg >= min_degree` anchors into
     CacheLine waves while routing `deg == 1` unstored singletons directly to recompute.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

EngineChoice = Literal["recompute", "paged_lore", "clore_2layer"]
AnchorChoice = Literal["left", "right", "none"]


@dataclass(frozen=True)
class StorageTierProfile:
    """Bandwidth and latency parameters of one storage tier (`dram`, `nvme`, `s3`, `s3express`)."""

    name: str
    agg_bps: float
    conn_bps: float
    alpha_s: float = 0.0
    connections: int = 1
    chunk_bytes: int = 8 << 20

    def read_seconds(self, nbytes: int) -> float:
        """Single-object wall time (or serialized contribution) for `nbytes`."""
        if nbytes <= 0:
            return 0.0
        b = float(nbytes)
        if self.connections <= 1 or self.alpha_s <= 0.0:
            return self.alpha_s + b / max(1.0, self.agg_bps)
        chunks = max(1, math.ceil(b / max(1, self.chunk_bytes)))
        waves = math.ceil(chunks / max(1, self.connections))
        eff_bps = min(self.agg_bps, self.connections * self.conn_bps)
        return waves * self.alpha_s + b / max(1.0, eff_bps)

    def batch_makespan_seconds(self, sizes: Sequence[int], *, layer_coalesced_slabs: int = 0) -> float:
        """Aggregate wall-clock I/O time to fetch `sizes` across `self.connections`."""
        total_b = sum(max(0, int(s)) for s in sizes)
        if layer_coalesced_slabs:
            requests = 0
        elif self.connections <= 1:
            requests = len(sizes)
        else:
            requests = sum(self.chunks(s) for s in sizes)
        return self.makespan(total_b, requests, layer_coalesced_slabs)

    def chunks(self, size: int) -> int:
        if self.connections <= 1:
            return 1
        return max(1, math.ceil(size / max(1, self.chunk_bytes))) if size > 0 else 0

    def makespan(self, total_b: int, requests: int, slabs: int = 0) -> float:
        """Compute tier time from sufficient statistics for a prefix of the ROI order."""
        if total_b <= 0:
            return 0.0
        if slabs > 0:
            per_slab = total_b / float(slabs)
            requests = slabs * max(1, math.ceil(per_slab / max(1, self.chunk_bytes)))
        elif self.connections <= 1:
            return requests * self.alpha_s + total_b / max(1.0, self.agg_bps)
        waves = math.ceil(requests / max(1, self.connections))
        eff_bps = min(self.agg_bps, max(1, self.connections) * self.conn_bps)
        return waves * self.alpha_s + total_b / max(1.0, eff_bps)

    @classmethod
    def host_dram(cls, gbps: float = 24.0) -> "StorageTierProfile":
        return cls("dram", agg_bps=gbps * 1e9, conn_bps=gbps * 1e9, alpha_s=0.00002, connections=1)

    @classmethod
    def local_nvme(cls, gbps: float = 6.5) -> "StorageTierProfile":
        return cls("nvme", agg_bps=gbps * 1e9, conn_bps=gbps * 1e9, alpha_s=0.00012, connections=8)

    @classmethod
    def aws_s3_standard(cls, gbps: float = 3.2, connections: int = 32) -> "StorageTierProfile":
        return cls(
            "s3",
            agg_bps=gbps * 1e9,
            conn_bps=0.18e9,
            alpha_s=0.032,
            connections=connections,
            chunk_bytes=8 << 20,
        )

    @classmethod
    def aws_s3_express(cls, gbps: float = 10.5, connections: int = 64) -> "StorageTierProfile":
        return cls(
            "s3express",
            agg_bps=gbps * 1e9,
            conn_bps=0.45e9,
            alpha_s=0.0045,
            connections=connections,
            chunk_bytes=8 << 20,
        )


@dataclass(frozen=True)
class HardwareProfile:
    """Calibrated GPU + PCIe + Model KV geometry profile (pure Python, zero Torch)."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    elem_bytes: int = 2
    compression_ratio: float = 1.452  # e.g. bf16e8 lossless E8-ANS
    prefill_a1_ms_per_tok: float = 0.036  # linear GEMM term (ms / tok)
    prefill_a2_ms_per_tok2: float = 1.8e-6  # quadratic attention term (ms / tok^2)
    restore_decode_us_per_tok: float = 1.45  # paged ANS decode + scatter (us / tok)
    clore_decode_us_per_tok: float = 0.68  # flat 2-layer unpack (us / tok)
    per_doc_restore_overhead_s: float = 0.00035
    pcie_h2d_bps: float = 24e9
    available_kv_hbm_gb: float = 16.0

    @property
    def raw_kv_bytes_per_token(self) -> int:
        return int(self.num_layers * 2 * self.num_kv_heads * self.head_dim * self.elem_bytes)

    @property
    def stored_kv_bytes_per_token(self) -> int:
        return max(1, int(round(self.raw_kv_bytes_per_token / max(1.0, self.compression_ratio))))

    def prefill_seconds(self, tokens: int) -> float:
        n = max(0, int(tokens))
        return (self.prefill_a1_ms_per_tok * n + self.prefill_a2_ms_per_tok2 * (n * n)) * 1e-3

    def incremental_prefill_seconds(self, total_tokens: int, shared_tokens: int = 0) -> float:
        tot = max(0, int(total_tokens))
        sh = max(0, min(tot, int(shared_tokens)))
        return max(0.0, self.prefill_seconds(tot) - self.prefill_seconds(sh))

    def suffix_seconds(self, prefix_tokens: int, suffix_tokens: int) -> float:
        p = max(0, int(prefix_tokens))
        s = max(0, int(suffix_tokens))
        return max(0.0, self.prefill_seconds(p + s) - self.prefill_seconds(p))

    def paged_restore_gpu_seconds(self, tokens: int) -> float:
        n = max(0, int(tokens))
        if n == 0:
            return 0.0
        return n * (self.restore_decode_us_per_tok * 1e-6) + self.per_doc_restore_overhead_s

    def clore_restore_gpu_seconds(self, tokens: int) -> float:
        n = max(0, int(tokens))
        return n * (self.clore_decode_us_per_tok * 1e-6)

    @classmethod
    def h100_qwen3_8b_fp8(cls, available_kv_hbm_gb: float = 16.0) -> "HardwareProfile":
        return cls(
            name="H100-Qwen3-8B-FP8",
            num_layers=36,
            num_kv_heads=8,
            head_dim=128,
            elem_bytes=2,
            compression_ratio=1.452,
            prefill_a1_ms_per_tok=0.029,
            prefill_a2_ms_per_tok2=1.4e-6,
            restore_decode_us_per_tok=1.35,
            clore_decode_us_per_tok=0.62,
            per_doc_restore_overhead_s=0.00028,
            pcie_h2d_bps=52e9,
            available_kv_hbm_gb=available_kv_hbm_gb,
        )

    @classmethod
    def h100_qwen25_omni_7b(cls, available_kv_hbm_gb: float = 16.0) -> "HardwareProfile":
        return cls(
            name="H100-Qwen2.5-Omni-7B-BF16",
            num_layers=28,
            num_kv_heads=4,
            head_dim=128,
            elem_bytes=2,
            compression_ratio=1.452,
            prefill_a1_ms_per_tok=0.038,
            prefill_a2_ms_per_tok2=1.7e-6,
            restore_decode_us_per_tok=1.20,
            clore_decode_us_per_tok=0.55,
            per_doc_restore_overhead_s=0.00030,
            pcie_h2d_bps=52e9,
            available_kv_hbm_gb=available_kv_hbm_gb,
        )


@dataclass(frozen=True)
class DocumentCostSpec:
    """Engine-agnostic description of one document in a batch or table."""

    doc_id: str
    prefix_tokens: int
    encoder_s: float = 0.0  # Multimodal ViT / Audio encoder cost saved when KV is loaded
    stored_bytes: int | None = None  # None means not currently materialized in KV store
    tier: str = "nvme"
    parent_idx: int | None = None
    shared_tokens: int = 0


@dataclass(frozen=True)
class DocumentPlanDecision:
    """Explainable per-document load-or-recompute decision (`lore explain`)."""

    index: int
    doc_id: str
    action: Literal["load", "recompute"]
    tier: str
    prefix_tokens: int
    stored_bytes: int
    recompute_gpu_ms: float
    restore_gpu_ms: float
    net_gpu_saved_ms: float
    est_io_ms: float
    roi_ms_per_mb: float
    reason: str


@dataclass(frozen=True)
class MaterializationPlan:
    """Result of `LOREPlanner.plan_materialization`."""

    selected_indices: list[int]
    skipped_indices: list[int]
    estimated_total_bytes: int
    estimated_future_speedup: float
    used_tree_dp: bool


@dataclass(frozen=True)
class BatchExecutionPlan:
    """Explainable execution plan for a batch of `N` documents."""

    recommended_engine: EngineChoice
    early_exit_mode: Literal["off", "pilot_crc"]
    reuse_is_beneficial: bool
    load_indices: list[int]
    recompute_indices: list[int]
    t_recompute_all_s: float
    t_load_all_s: float
    t_lore_paged_s: float
    t_clore_2layer_s: float | None
    t_best_s: float
    corpus_raw_kv_gb: float
    available_kv_hbm_gb: float
    paged_waves_required: int
    clore_waves_required: int
    summary_reason: str
    decisions: list[DocumentPlanDecision] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JoinExecutionPlan:
    """Candidate-graph-aware join execution plan (`LOREPlanner.plan_join`)."""

    anchor_side: AnchorChoice
    reused_anchor_groups: list[tuple[int, list[int]]]  # (anchor_idx, [partner_idx, ...])
    bypass_recompute_pairs: list[tuple[int, int]]      # (left_idx, right_idx) degree-1 unstored pairs
    mean_left_degree: float
    mean_right_degree: float
    est_recompute_s: float
    est_planned_s: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _solve_tree_closure_pure(
    parent: Sequence[int | None],
    gains: Sequence[float],
    byte_costs: Sequence[int],
) -> list[tuple[float, tuple[int, ...], float, int]]:
    """Pure-Python Tree-DP Lagrangian bundle merger (`O(N log N)`, zero Torch import).

    Whenever a child node has higher ROI density `gain / bytes` than its unchosen parent,
    choosing the child requires choosing its ancestor chain, so the child merges upward into
    its parent's supernode until the tree satisfies downward-monotonic density!
    """
    n = len(parent)
    alive = [True] * n
    cur_parent = [p if (p is not None and 0 <= p < n) else None for p in parent]
    g = [float(x) for x in gains]
    b = [max(1, int(x)) for x in byte_costs]
    nodes: list[tuple[int, ...]] = [(i,) for i in range(n)]
    children: list[set[int]] = [set() for _ in range(n)]
    for i, p in enumerate(cur_parent):
        if p is not None:
            children[p].add(i)

    def _find_rep(u: int) -> int:
        while not alive[u] and cur_parent[u] is not None:
            u = cur_parent[u]  # type: ignore[assignment]
        return u

    heap: list[tuple[float, int, int]] = []
    ver = [0] * n
    for i in range(n):
        if cur_parent[i] is not None and g[i] > 0.0:
            heapq.heappush(heap, (-g[i] / b[i], ver[i], i))

    while heap:
        neg_d, v_i, u = heapq.heappop(heap)
        if not alive[u] or ver[u] != v_i:
            continue
        p_raw = cur_parent[u]
        if p_raw is None:
            continue
        p = _find_rep(p_raw)
        if p == u or not alive[p]:
            cur_parent[u] = None
            continue
        d_u = -neg_d
        d_p = g[p] / b[p]
        if d_u <= d_p + 1e-15:
            continue
        # Merge `u` into `p`
        alive[u] = False
        g[p] += g[u]
        b[p] += b[u]
        nodes[p] = nodes[p] + nodes[u]
        children[p].discard(u)
        for ch in children[u]:
            if alive[ch]:
                cur_parent[ch] = p
                children[p].add(ch)
        ver[p] += 1
        if cur_parent[p] is not None and g[p] > 0.0:
            heapq.heappush(heap, (-g[p] / b[p], ver[p], p))

    bundles = [
        (g[i] / b[i], nodes[i], g[i], b[i])
        for i in range(n)
        if alive[i] and g[i] > 0.0
    ]
    bundles.sort(key=lambda item: -item[0])
    return bundles


class LOREPlanner:
    """Engine-independent cost optimizer for LORE, CLORE, vLLM, SGLang, and LMCache."""

    def __init__(
        self,
        hardware: HardwareProfile,
        tiers: dict[str, StorageTierProfile] | None = None,
    ) -> None:
        self.hardware = hardware
        self.tiers = dict(
            tiers
            or {
                "dram": StorageTierProfile.host_dram(),
                "nvme": StorageTierProfile.local_nvme(),
                "s3": StorageTierProfile.aws_s3_standard(),
                "s3express": StorageTierProfile.aws_s3_express(),
            }
        )

    def _tier(self, name: str) -> StorageTierProfile:
        if name not in self.tiers:
            raise ValueError(f"No storage profile configured for {name!r}")
        return self.tiers[name]

    def plan_materialization(
        self,
        docs: Sequence[DocumentCostSpec],
        *,
        target_tier: str = "s3",
        contract_max_suffix_tokens: int = 256,
        enable_tree_dp: bool = True,
    ) -> MaterializationPlan:
        """Decide which documents in a corpus are worth materializing into KV storage."""
        n = len(docs)
        if n == 0:
            return MaterializationPlan([], [], 0, 1.0, False)

        hw = self.hardware
        tier = self._tier(target_tier)
        beta = hw.stored_kv_bytes_per_token

        p_costs = [
            hw.incremental_prefill_seconds(d.prefix_tokens, d.shared_tokens) + max(0.0, d.encoder_s)
            for d in docs
        ]
        g_costs = [hw.paged_restore_gpu_seconds(d.prefix_tokens) for d in docs]
        savings = [p_costs[i] - g_costs[i] for i in range(n)]
        est_bytes = [
            int(d.stored_bytes)
            if d.stored_bytes is not None
            else max(1, (max(0, d.prefix_tokens - d.shared_tokens)) * beta)
            for d in docs
        ]
        io_each = [est_bytes[i] / max(1.0, tier.agg_bps) for i in range(n)]
        q_contract = sum(hw.suffix_seconds(d.prefix_tokens, contract_max_suffix_tokens) for d in docs)

        t_recomp = sum(p_costs) + q_contract
        gpu_rem = t_recomp
        io_acc = 0.0
        chosen: set[int] = set()

        has_tree = enable_tree_dp and any(d.parent_idx is not None and d.shared_tokens > 0 for d in docs)
        if has_tree:
            bundles = _solve_tree_closure_pure(
                [d.parent_idx for d in docs], savings, est_bytes
            )
            for _, node_ids, b_gain, _ in bundles:
                if gpu_rem > io_acc:
                    chosen.update(node_ids)
                    gpu_rem -= b_gain
                    io_acc += sum(io_each[idx] for idx in node_ids)
        else:
            order = sorted(
                (i for i in range(n) if savings[i] > 0.0),
                key=lambda i: (-(savings[i] / max(1e-9, io_each[i])), -docs[i].prefix_tokens),
            )
            for i in order:
                if gpu_rem > io_acc:
                    chosen.add(i)
                    gpu_rem -= savings[i]
                    io_acc += io_each[i]

        selected = sorted(chosen)
        skipped = [i for i in range(n) if i not in chosen]
        tot_bytes = sum(est_bytes[i] for i in selected)
        est_makespan = max(gpu_rem, io_acc)
        speedup = t_recomp / max(1e-9, est_makespan) if t_recomp > 0 else 1.0
        return MaterializationPlan(
            selected_indices=selected,
            skipped_indices=skipped,
            estimated_total_bytes=tot_bytes,
            estimated_future_speedup=round(speedup, 3),
            used_tree_dp=has_tree,
        )

    def plan_batch(
        self,
        docs: Sequence[DocumentCostSpec],
        *,
        suffix_tokens: int = 32,
        output_decode_tokens: int = 1,
        has_qcol2: bool = False,
        layer_slab_gb: float = 2.0,
        allow_early_exit: bool = False,
    ) -> BatchExecutionPlan:
        """Solve Load-vs-Recompute `k*`, engine choice (`recompute` | `paged_lore` | `clore_2layer`),
        and per-document explanations (`lore explain`).
        """
        n = len(docs)
        hw = self.hardware
        if hw.available_kv_hbm_gb <= 0 or layer_slab_gb <= 0:
            raise ValueError("KV HBM and per-layer slab budgets must be positive")
        avail_hbm_b = int(hw.available_kv_hbm_gb * (1 << 30))

        if n == 0:
            return BatchExecutionPlan(
                recommended_engine="recompute",
                early_exit_mode="off",
                reuse_is_beneficial=False,
                load_indices=[],
                recompute_indices=[],
                t_recompute_all_s=0.0,
                t_load_all_s=0.0,
                t_lore_paged_s=0.0,
                t_clore_2layer_s=0.0 if has_qcol2 else None,
                t_best_s=0.0,
                corpus_raw_kv_gb=0.0,
                available_kv_hbm_gb=hw.available_kv_hbm_gb,
                paged_waves_required=0,
                clore_waves_required=0,
                summary_reason="empty_batch",
                decisions=[],
            )

        p_costs = [
            hw.incremental_prefill_seconds(d.prefix_tokens, d.shared_tokens) + max(0.0, d.encoder_s)
            for d in docs
        ]
        sfx_costs = [hw.suffix_seconds(d.prefix_tokens, suffix_tokens) for d in docs]
        g_paged = [hw.paged_restore_gpu_seconds(d.prefix_tokens) for d in docs]
        stored_mask = [d.stored_bytes is not None and d.stored_bytes > 0 for d in docs]
        sizes = [
            int(d.stored_bytes) if stored_mask[i] else d.prefix_tokens * hw.stored_kv_bytes_per_token
            for i, d in enumerate(docs)
        ]

        total_sfx_s = sum(sfx_costs)
        t_recompute_all = sum(p_costs) + total_sfx_s

        corpus_raw_b = sum(d.prefix_tokens * hw.raw_kv_bytes_per_token for d in docs)
        paged_waves = max(1, math.ceil(corpus_raw_b / max(1, int(avail_hbm_b * 0.88))))
        two_layer_raw_b = corpus_raw_b * (2.0 / max(2, hw.num_layers))
        slab_cap_b = max(1, min(avail_hbm_b, 2 * int(layer_slab_gb * (1 << 30))))
        clore_waves = max(1, math.ceil(two_layer_raw_b / slab_cap_b))

        # Load-all baseline (LMCache / unconditional fetch of all stored docs)
        sizes_by_tier_all: dict[str, list[int]] = {}
        for i, d in enumerate(docs):
            if stored_mask[i]:
                sizes_by_tier_all.setdefault(d.tier, []).append(sizes[i])
        io_load_all = max(
            (self._tier(t_name).batch_makespan_seconds(sz_list) for t_name, sz_list in sizes_by_tier_all.items()),
            default=0.0,
        )
        h2d_all = sum(sizes[i] for i in range(n) if stored_mask[i]) / max(1.0, hw.pcie_h2d_bps)
        # Multi-wave paged thrashing penalty when corpus KV > available HBM on high-latency tiers!
        wave_barrier_s = (
            (paged_waves - 1) * max((self._tier(t).alpha_s * 1.5 for t in sizes_by_tier_all), default=0.0)
            if paged_waves > 1
            else 0.0
        )
        gpu_load_all = (
            sum(g_paged[i] if stored_mask[i] else p_costs[i] for i in range(n))
            + total_sfx_s
            + 0.5 * h2d_all
        )
        t_load_all = max(io_load_all + wave_barrier_s, gpu_load_all)

        # Rank stored candidates by ROI density `(p_i - g_i) / io_i`
        elig: list[tuple[float, int]] = []
        for i, d in enumerate(docs):
            if not stored_mask[i]:
                continue
            net_save = p_costs[i] - g_paged[i]
            if net_save <= 0.0:
                continue
            t_io_i = max(1e-9, self._tier(d.tier).read_seconds(sizes[i]))
            elig.append((net_save / t_io_i, i))
        elig.sort(key=lambda pair: (-pair[0], -docs[pair[1]].prefix_tokens))

        # Exact prefix scan k = 0 .. len(elig) minimizing makespan
        best_k = 0
        best_lore_s = t_recompute_all
        cur_gpu = t_recompute_all
        # Each tier's elapsed time is monotone as documents are admitted.
        # Only the tier of the new document can increase the maximum.
        totals: dict[str, int] = {}
        requests: dict[str, int] = {}
        cur_h2d_bytes = loaded_raw_b = 0
        io_k = max_alpha = 0.0
        for step_k, (_, idx) in enumerate(elig, start=1):
            cur_gpu -= p_costs[idx] - g_paged[idx]
            cur_h2d_bytes += sizes[idx]
            name = docs[idx].tier
            tier = self._tier(name)
            totals[name] = totals.get(name, 0) + sizes[idx]
            requests[name] = requests.get(name, 0) + tier.chunks(sizes[idx])
            io_k = max(io_k, tier.makespan(totals[name], requests[name]))
            max_alpha = max(max_alpha, tier.alpha_s)
            loaded_raw_b += docs[idx].prefix_tokens * hw.raw_kv_bytes_per_token
            waves_k = max(1, math.ceil(loaded_raw_b / max(1, int(avail_hbm_b * 0.88))))
            barrier_k = (waves_k - 1) * (max_alpha * 1.5)
            cand_s = max(io_k + barrier_k, cur_gpu + 0.5 * (cur_h2d_bytes / max(1.0, hw.pcie_h2d_bps)))
            if cand_s < best_lore_s - 1e-6:
                best_lore_s = cand_s
                best_k = step_k

        chosen_set = {elig[m][1] for m in range(best_k)}
        load_indices = [elig[m][1] for m in range(best_k)]
        recompute_indices = [i for i in range(n) if i not in chosen_set]

        # Evaluate CLORE O(1) 2-layer `QCOL2` hybrid execution (`min_k max(T_gpu_col(k), T_io_col(k))`)
        t_clore_s: float | None = None
        best_clore_k = 0
        elig_clore: list[tuple[float, int]] = []
        if has_qcol2 and any(stored_mask):
            g_clore = [hw.clore_restore_gpu_seconds(d.prefix_tokens) for d in docs]
            for i, d in enumerate(docs):
                layer_bytes = d.prefix_tokens * 2 * hw.num_kv_heads * hw.head_dim * hw.elem_bytes
                if not stored_mask[i] or 2 * layer_bytes > slab_cap_b:
                    continue
                net_c = p_costs[i] - g_clore[i]
                if net_c <= 0.0:
                    continue
                # Coalesced QCOL2 Range-GETs amortize alpha_s across the whole layer slab
                t_io_c = max(1e-9, sizes[i] / max(1.0, self._tier(d.tier).agg_bps))
                elig_clore.append((net_c / t_io_c, i))
            elig_clore.sort(key=lambda pair: (-pair[0], -docs[pair[1]].prefix_tokens))

            best_clore_s = t_recompute_all
            cur_gpu_c = t_recompute_all
            totals.clear()
            io_c = 0.0
            for step_c, (_, idx) in enumerate(elig_clore, start=1):
                cur_gpu_c -= p_costs[idx] - g_clore[idx]
                name = docs[idx].tier
                totals[name] = totals.get(name, 0) + sizes[idx]
                io_c = max(io_c, self._tier(name).makespan(totals[name], 0, hw.num_layers))
                decode_pen = (
                    max(0, output_decode_tokens - 1) * 0.15 * io_c
                    if output_decode_tokens > 1
                    else 0.0
                )
                cand_c = max(io_c, cur_gpu_c) + decode_pen
                if cand_c < best_clore_s - 1e-6:
                    best_clore_s = cand_c
                    best_clore_k = step_c
            t_clore_s = best_clore_s

        # Choose recommended execution path honestly (accounting for remote tier startup floor)!
        active_tier_alphas = [
            self._tier(docs[elig[m][1]].tier).alpha_s for m in range(best_k)
        ]
        startup_floor_s = 0.85 * max(active_tier_alphas, default=0.0)
        eff_lore_s = best_lore_s + (startup_floor_s if best_k > 0 else 0.0)
        if t_clore_s is not None and best_clore_k > 0:
            clore_alphas = [
                self._tier(docs[elig_clore[m][1]].tier).alpha_s for m in range(best_clore_k)
            ]
            t_clore_s = t_clore_s + 0.85 * max(clore_alphas, default=0.0)
        best_lore_s = eff_lore_s

        t_best = t_recompute_all
        engine: EngineChoice = "recompute"
        reason = "Full GPU recompute is faster than or within startup overhead of KV I/O; skipping KV reads."

        if best_k > 0 and best_lore_s < t_recompute_all * 0.96:
            engine = "paged_lore"
            t_best = best_lore_s
            reason = (
                f"Hybrid LORE loads {best_k}/{n} high-ROI prefixes and overlaps GPU recompute "
                f"on {n - best_k} shorter/unstored records ({t_recompute_all / max(1e-9, best_lore_s):.2f}x vs recompute, "
                f"{t_load_all / max(1e-9, best_lore_s):.2f}x vs load-all)."
            )

        if (
            t_clore_s is not None
            and best_clore_k > 0
            and output_decode_tokens <= 4
            and t_clore_s < t_recompute_all * 0.96
            and (t_clore_s < t_best * 0.98 or (paged_waves >= 2 and t_clore_s <= t_best * 1.01))
        ):
            engine = "clore_2layer"
            t_best = t_clore_s
            load_indices = [elig_clore[m][1] for m in range(best_clore_k)]
            chosen_set = set(load_indices)
            recompute_indices = [i for i in range(n) if i not in chosen_set]
            reason = (
                f"CLORE 2-layer QCOL2 hybrid plan loads {best_clore_k}/{n} prefixes in {clore_waves} slab wave(s) "
                f"(cutting {paged_waves} paged HBM waves) via {hw.num_layers} coalesced layer Range-GETs "
                f"({t_recompute_all / max(1e-9, t_clore_s):.2f}x vs recompute, "
                f"{t_load_all / max(1e-9, t_clore_s):.2f}x vs paged load-all)."
            )

        if engine == "recompute":
            load_indices = []
            recompute_indices = list(range(n))
            chosen_set = set()

        ee_mode: Literal["off", "pilot_crc"] = "off"
        if allow_early_exit and engine == "clore_2layer" and n >= 48 and hw.num_layers >= 16:
            # Gate early-exit on I/O-heavy or multi-wave batches (avoid warm-RAM micro-batch overhead)
            if t_best >= 0.35 or clore_waves >= 2 or "s3" in sizes_by_tier_all:
                ee_mode = "pilot_crc"

        decisions: list[DocumentPlanDecision] = []
        for i, d in enumerate(docs):
            rec_ms = p_costs[i] * 1e3
            rest_ms = (
                hw.clore_restore_gpu_seconds(d.prefix_tokens)
                if engine == "clore_2layer"
                else g_paged[i]
            ) * 1e3
            saved_ms = rec_ms - rest_ms
            io_ms = self._tier(d.tier).read_seconds(sizes[i]) * 1e3 if stored_mask[i] else 0.0
            roi = saved_ms / max(1e-6, sizes[i] / (1 << 20)) if stored_mask[i] else 0.0
            act: Literal["load", "recompute"] = "load" if i in chosen_set else "recompute"
            if not stored_mask[i]:
                why = "not_materialized_in_store"
            elif saved_ms <= 0.0:
                why = "recompute_cheaper_than_decode_overhead"
            elif act == "load":
                why = "high_roi_above_io_gpu_crossover"
            else:
                why = "below_io_gpu_makespan_crossover_recomputed_concurrently"
            decisions.append(
                DocumentPlanDecision(
                    index=i,
                    doc_id=d.doc_id,
                    action=act,
                    tier=d.tier,
                    prefix_tokens=d.prefix_tokens,
                    stored_bytes=sizes[i] if stored_mask[i] else 0,
                    recompute_gpu_ms=round(rec_ms, 3),
                    restore_gpu_ms=round(rest_ms, 3),
                    net_gpu_saved_ms=round(saved_ms, 3),
                    est_io_ms=round(io_ms, 3),
                    roi_ms_per_mb=round(roi, 3),
                    reason=why,
                )
            )

        return BatchExecutionPlan(
            recommended_engine=engine,
            early_exit_mode=ee_mode,
            reuse_is_beneficial=(engine != "recompute"),
            load_indices=load_indices,
            recompute_indices=recompute_indices,
            t_recompute_all_s=round(t_recompute_all, 4),
            t_load_all_s=round(t_load_all, 4),
            t_lore_paged_s=round(best_lore_s, 4),
            t_clore_2layer_s=round(t_clore_s, 4) if t_clore_s is not None else None,
            t_best_s=round(t_best, 4),
            corpus_raw_kv_gb=round(corpus_raw_b / (1 << 30), 4),
            available_kv_hbm_gb=hw.available_kv_hbm_gb,
            paged_waves_required=paged_waves,
            clore_waves_required=clore_waves,
            summary_reason=reason,
            decisions=decisions,
        )

    def plan_join(
        self,
        left_docs: Sequence[DocumentCostSpec],
        right_docs: Sequence[DocumentCostSpec],
        candidate_pairs: Sequence[tuple[int, int]],
        *,
        suffix_tokens: int = 24,
        min_reuse_degree: int = 2,
    ) -> JoinExecutionPlan:
        """Candidate-graph-aware join planner: selects Anchor side & separates CacheLine reuse waves
        from degree-1 unstored singletons (`bypass_recompute_pairs`).
        """
        if not candidate_pairs or not left_docs or not right_docs:
            return JoinExecutionPlan("none", [], [], 0.0, 0.0, 0.0, 0.0, "empty_join_candidates")

        hw = self.hardware
        deg_l: dict[int, int] = {}
        deg_r: dict[int, int] = {}
        for li, rj in candidate_pairs:
            deg_l[li] = deg_l.get(li, 0) + 1
            deg_r[rj] = deg_r.get(rj, 0) + 1

        mean_deg_l = sum(deg_l.values()) / max(1, len(deg_l))
        mean_deg_r = sum(deg_r.values()) / max(1, len(deg_r))

        def _pair_recompute_cost(li: int, rj: int) -> float:
            dl = left_docs[li]
            dr = right_docs[rj]
            tot_tok = dl.prefix_tokens + dr.prefix_tokens + suffix_tokens
            return hw.prefill_seconds(tot_tok) + dl.encoder_s + dr.encoder_s

        est_recomp = sum(_pair_recompute_cost(li, rj) for li, rj in candidate_pairs)

        def _eval_side(side: Literal["left", "right"]) -> tuple[float, list[tuple[int, list[int]]], list[tuple[int, int]]]:
            anc_docs = left_docs if side == "left" else right_docs
            ptr_docs = right_docs if side == "left" else left_docs
            grouped: dict[int, list[int]] = {}
            for li, rj in candidate_pairs:
                if side == "left":
                    grouped.setdefault(li, []).append(rj)
                else:
                    grouped.setdefault(rj, []).append(li)

            reuse_groups: list[tuple[int, list[int]]] = []
            bypass_pairs: list[tuple[int, int]] = []
            tot_cost = 0.0
            for a_idx in sorted(grouped):
                partners = sorted(grouped[a_idx])
                da = anc_docs[a_idx]
                is_stored = da.stored_bytes is not None and da.stored_bytes > 0
                if len(partners) < min_reuse_degree and not is_stored:
                    for p_idx in partners:
                        pair = (a_idx, p_idx) if side == "left" else (p_idx, a_idx)
                        bypass_pairs.append(pair)
                        tot_cost += _pair_recompute_cost(pair[0], pair[1])
                else:
                    reuse_groups.append((a_idx, partners))
                    # Anchor prefix paid ONCE (restore if stored, else 1 prefill), shared across all partners!
                    if is_stored:
                        tot_cost += hw.clore_restore_gpu_seconds(da.prefix_tokens)
                    else:
                        tot_cost += hw.prefill_seconds(da.prefix_tokens) + da.encoder_s
                    for p_idx in partners:
                        dp = ptr_docs[p_idx]
                        tot_cost += (
                            hw.suffix_seconds(da.prefix_tokens, dp.prefix_tokens + suffix_tokens)
                            + dp.encoder_s
                        )
            return tot_cost, reuse_groups, bypass_pairs

        cost_l, grp_l, byp_l = _eval_side("left")
        cost_r, grp_r, byp_r = _eval_side("right")

        best_side: AnchorChoice
        if min(cost_l, cost_r) >= est_recomp * 0.99 and not grp_l and not grp_r:
            return JoinExecutionPlan(
                anchor_side="none",
                reused_anchor_groups=[],
                bypass_recompute_pairs=list(candidate_pairs),
                mean_left_degree=round(mean_deg_l, 2),
                mean_right_degree=round(mean_deg_r, 2),
                est_recompute_s=round(est_recomp, 4),
                est_planned_s=round(est_recomp, 4),
                reason="Candidate graph consists of degree-1 unstored singletons; direct recompute avoids KV overhead.",
            )

        if cost_r < cost_l:
            best_side, best_cost, best_grp, best_byp = "right", cost_r, grp_r, byp_r
        else:
            best_side, best_cost, best_grp, best_byp = "left", cost_l, grp_l, byp_l

        return JoinExecutionPlan(
            anchor_side=best_side,
            reused_anchor_groups=best_grp,
            bypass_recompute_pairs=best_byp,
            mean_left_degree=round(mean_deg_l, 2),
            mean_right_degree=round(mean_deg_r, 2),
            est_recompute_s=round(est_recomp, 4),
            est_planned_s=round(best_cost, 4),
            reason=(
                f"Selected '{best_side}' as Anchor ({len(best_grp)} CacheLine groups, "
                f"{len(best_byp)} degree-1 singleton bypasses; "
                f"mean deg L={mean_deg_l:.1f}, R={mean_deg_r:.1f}; "
                f"{est_recomp / max(1e-9, best_cost):.2f}x estimated speedup)."
            ),
        )
