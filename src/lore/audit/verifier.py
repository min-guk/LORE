"""`lore.audit.verifier`: Transparent Cost Explanation (`lore explain`) & Output Auditing (`lore verify`).

Provides first-class observability and correctness verification across Recompute, LMCache/Load-All,
LORE, CLORE 2-Layer, and Statistical Early-Exit runs:
  - `explain_plan(...)`: Renders counterfactual makespans (`T_recompute_all`, `T_load_all`,
    `T_lore_paged`, `T_clore_2layer`), wave geometry, byte volume, and per-document rationale
    — including explicit warnings when KV reuse would *lose* to recompute!
  - `verify_outputs(...)`: Audits candidate execution outputs against a reference (`recompute`)
    baseline on exact row IDs, missing/extra rows, exact label agreement, positive-class
    Precision / Recall / F1 (critical for sparse semantic filters & joins!), and flipped items.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from lore.planner.optimizer import BatchExecutionPlan, JoinExecutionPlan


@dataclass(frozen=True)
class FlippedDecision:
    """One row/pair whose prediction changed between reference and candidate execution."""

    row_id: str
    reference_value: Any
    candidate_value: Any


@dataclass(frozen=True)
class VerificationReport:
    """Comprehensive quality & set-equivalence audit between Reference and Candidate runs."""

    passed: bool
    total_reference_rows: int
    total_candidate_rows: int
    matched_row_ids: int
    missing_row_ids: list[str]
    extra_row_ids: list[str]
    agreement_rate: float
    positive_precision: float | None
    positive_recall: float | None
    positive_f1: float | None
    min_agreement_target: float
    min_f1_target: float
    flipped: list[FlippedDecision] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_text(self, max_flips_shown: int = 10) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"=== LORE Verification Report [{status}] ===",
            f"Rows       : ref={self.total_reference_rows}, cand={self.total_candidate_rows}, common_ids={self.matched_row_ids}",
            f"Row Diffs  : missing={len(self.missing_row_ids)}, extra={len(self.extra_row_ids)}, value_flips={len(self.flipped)}",
            f"Agreement  : {self.agreement_rate * 100:.2f}% (target >= {self.min_agreement_target * 100:.2f}%)",
        ]
        if self.positive_f1 is not None:
            lines.append(
                f"Positive F1: {self.positive_f1:.4f} "
                f"(P={self.positive_precision:.4f}, R={self.positive_recall:.4f}; "
                f"target >= {self.min_f1_target:.4f})"
            )
        if self.missing_row_ids:
            lines.append(f"Missing IDs: {self.missing_row_ids[:max_flips_shown]}")
        if self.extra_row_ids:
            lines.append(f"Extra IDs  : {self.extra_row_ids[:max_flips_shown]}")
        if self.flipped:
            lines.append("Sample Flipped Decisions:")
            for fl in self.flipped[:max_flips_shown]:
                lines.append(f"  - {fl.row_id}: ref={fl.reference_value!r} -> cand={fl.candidate_value!r}")
        return "\n".join(lines)


def _is_positive_label(val: Any, positive_labels: set[Any]) -> bool:
    if isinstance(val, bool):
        return val
    if val in positive_labels:
        return True
    if isinstance(val, str):
        return val.strip().upper() in {"TRUE", "YES", "1", "POS", "POSITIVE"}
    return False


def verify_outputs(
    reference: Mapping[str, Any] | Sequence[tuple[str, Any]],
    candidate: Mapping[str, Any] | Sequence[tuple[str, Any]],
    *,
    min_agreement: float = 0.98,
    min_positive_f1: float = 0.98,
    positive_labels: Sequence[Any] = (True, 1, "TRUE", "true", "YES"),
) -> VerificationReport:
    """Compare candidate `(row_id -> decision)` outputs against reference ground truth.

    Enforces BOTH overall agreement >= `min_agreement` AND positive-class F1 >= `min_positive_f1`
    (when boolean/binary decisions are detected) plus zero missing/extra row IDs unless decisions
    themselves represent surviving SQL filter/join row sets.
    """
    if not 0 <= min_agreement <= 1 or not 0 <= min_positive_f1 <= 1:
        raise ValueError("Agreement and positive F1 thresholds must be in [0, 1]")
    ref_map = dict(reference)
    cand_map = dict(candidate)
    if len(ref_map) != len(reference) or len(cand_map) != len(candidate):
        raise ValueError("Duplicate row IDs make output comparison ambiguous")

    ref_keys = list(ref_map.keys())
    cand_key_set = set(cand_map.keys())
    ref_key_set = set(ref_keys)

    missing = [k for k in ref_keys if k not in cand_key_set]
    extra = [k for k in cand_map.keys() if k not in ref_key_set]
    common = [k for k in ref_keys if k in cand_key_set]

    flips: list[FlippedDecision] = []
    exact_matches = 0
    pos_set = set(positive_labels)

    # Detect whether values are binary/boolean judgments for positive-pair F1 auditing
    all_vals = list(ref_map.values()) + list(cand_map.values())
    is_binary = bool(all_vals) and all(
        isinstance(v, bool)
        or v in (0, 1)
        or (isinstance(v, str) and v.strip().upper() in {"TRUE", "FALSE", "YES", "NO"})
        for v in all_vals
    )

    tp = fp = fn = 0
    for k in common:
        rv = ref_map[k]
        cv = cand_map[k]
        if rv == cv:
            exact_matches += 1
        else:
            flips.append(FlippedDecision(str(k), rv, cv))
        if is_binary:
            r_pos = _is_positive_label(rv, pos_set)
            c_pos = _is_positive_label(cv, pos_set)
            if r_pos and c_pos:
                tp += 1
            elif not r_pos and c_pos:
                fp += 1
            elif r_pos and not c_pos:
                fn += 1

    denom = max(1, len(ref_key_set | cand_key_set))
    agreement = exact_matches / float(denom) if (ref_key_set or cand_key_set) else 1.0

    prec: float | None = None
    rec: float | None = None
    f1: float | None = None
    f1_ok = True
    if is_binary:
        # Also penalize missing/extra rows in binary set comparison
        fn += sum(1 for k in missing if _is_positive_label(ref_map[k], pos_set))
        fp += sum(1 for k in extra if _is_positive_label(cand_map[k], pos_set))
        if tp + fp + fn == 0:
            prec = rec = f1 = 1.0
        else:
            prec = tp / float(max(1, tp + fp))
            rec = tp / float(max(1, tp + fn))
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_ok = f1 >= min_positive_f1

    passed = (
        not missing
        and not extra
        and agreement >= min_agreement
        and f1_ok
    )
    return VerificationReport(
        passed=passed,
        total_reference_rows=len(ref_map),
        total_candidate_rows=len(cand_map),
        matched_row_ids=len(common),
        missing_row_ids=list(map(str, missing)),
        extra_row_ids=list(map(str, extra)),
        agreement_rate=round(agreement, 6),
        positive_precision=round(prec, 6) if prec is not None else None,
        positive_recall=round(rec, 6) if rec is not None else None,
        positive_f1=round(f1, 6) if f1 is not None else None,
        min_agreement_target=min_agreement,
        min_f1_target=min_positive_f1,
        flipped=flips,
    )


def explain_batch_plan(
    plan: BatchExecutionPlan,
    *,
    actual_wall_s: float | None = None,
    max_docs_shown: int = 8,
) -> str:
    """Format a human-readable cost & execution explanation (`lore explain`) for a `BatchExecutionPlan`."""
    total_docs = len(plan.load_indices) + len(plan.recompute_indices)
    load_bytes = sum(
        d.stored_bytes for d in plan.decisions if d.action == "load"
    )
    recomp_toks = sum(
        d.prefix_tokens for d in plan.decisions if d.action == "recompute"
    )
    load_toks = sum(
        d.prefix_tokens for d in plan.decisions if d.action == "load"
    )

    lines = [
        "=== LORE Batch Execution Plan Explanation ===",
        f"Recommended Engine : {plan.recommended_engine} (early_exit={plan.early_exit_mode})",
        f"KV Reuse Beneficial: {'YES' if plan.reuse_is_beneficial else 'NO (Recompute wins!)'}",
        f"Batch Partition    : {len(plan.load_indices)}/{total_docs} load ({load_toks:,} tok, {load_bytes / (1 << 20):.2f} MiB) | "
        f"{len(plan.recompute_indices)}/{total_docs} recompute ({recomp_toks:,} tok)",
        f"KV Memory Geometry : corpus_raw_kv={plan.corpus_raw_kv_gb:.2f} GiB vs avail_hbm={plan.available_kv_hbm_gb:.2f} GiB "
        f"(paged_waves={plan.paged_waves_required}, clore_2layer_waves={plan.clore_waves_required})",
        "Counterfactual Cost Estimates:",
        f"  • Recompute-All          : {plan.t_recompute_all_s:8.4f} s",
        f"  • Load-All (LMCache/Naive): {plan.t_load_all_s:8.4f} s",
        f"  • LORE Hybrid (Paged)    : {plan.t_lore_paged_s:8.4f} s",
    ]
    if plan.t_clore_2layer_s is not None:
        lines.append(f"  • CLORE 2-Layer (QCOL2)  : {plan.t_clore_2layer_s:8.4f} s")
    lines.append(f"  -> Chosen Expected Time  : {plan.t_best_s:8.4f} s")
    if actual_wall_s is not None:
        rel_err = (actual_wall_s - plan.t_best_s) / max(1e-6, plan.t_best_s) * 100.0
        lines.append(f"  -> Actual Measured Time  : {actual_wall_s:8.4f} s (model error: {rel_err:+.1f}%)")
    lines.append(f"Rationale: {plan.summary_reason}")

    if plan.decisions and max_docs_shown > 0:
        lines.append(f"Sample Document Decisions (showing {min(max_docs_shown, len(plan.decisions))}/{len(plan.decisions)}):")
        for d in plan.decisions[:max_docs_shown]:
            lines.append(
                f"  [{d.action.upper():9s}] {d.doc_id:<14s} tok={d.prefix_tokens:5d} tier={d.tier:<5s} "
                f"recomp={d.recompute_gpu_ms:6.2f}ms restore={d.restore_gpu_ms:5.2f}ms "
                f"io={d.est_io_ms:6.2f}ms ({d.reason})"
            )
    return "\n".join(lines)


def explain_join_plan(plan: JoinExecutionPlan) -> str:
    """Format a human-readable candidate-graph explanation for a `JoinExecutionPlan`."""
    reused_pairs = sum(len(p) for _, p in plan.reused_anchor_groups)
    return "\n".join(
        [
            "=== LORE Candidate-Graph Join Plan Explanation ===",
            f"Chosen Anchor Side : {plan.anchor_side}",
            f"Degree Profile     : mean_left_deg={plan.mean_left_degree:.2f}, mean_right_deg={plan.mean_right_degree:.2f}",
            f"Pair Routing       : {reused_pairs} pairs in {len(plan.reused_anchor_groups)} CacheLine anchor groups | "
            f"{len(plan.bypass_recompute_pairs)} degree-1 singleton bypass pairs",
            f"Estimated Cost     : recompute={plan.est_recompute_s:.4f}s -> planned={plan.est_planned_s:.4f}s",
            f"Rationale          : {plan.reason}",
        ]
    )
