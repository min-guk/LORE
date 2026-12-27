"""`lore.audit`: Cost Explanation (`lore explain`) and Output Verification (`lore verify`)."""

from __future__ import annotations

from lore.audit.parity import compare_runs
from lore.audit.verifier import (
    FlippedDecision,
    VerificationReport,
    explain_batch_plan,
    explain_join_plan,
    verify_outputs,
)

__all__ = [
    "FlippedDecision",
    "VerificationReport",
    "compare_runs",
    "explain_batch_plan",
    "explain_join_plan",
    "verify_outputs",
]
