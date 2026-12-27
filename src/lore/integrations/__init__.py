"""`lore.integrations`: Ecosystem bridges across vLLM, SGLang, LMCache, DuckDB, and Quail."""

from __future__ import annotations

from lore.integrations.clore_backend import CLORESemanticBackend
from lore.integrations.router import (
    BatchAdmissionRouter,
    RoutedBatch,
    RoutedJoin,
    RoutedRequest,
)

__all__ = [
    "BatchAdmissionRouter",
    "CLORESemanticBackend",
    "RoutedBatch",
    "RoutedJoin",
    "RoutedRequest",
]
