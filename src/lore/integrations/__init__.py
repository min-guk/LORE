"""`lore.integrations`: Ecosystem bridges across vLLM, SGLang, LMCache, DuckDB, and Quail."""

from __future__ import annotations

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

def __getattr__(name):
    if name == "CLORESemanticBackend":
        from lore.integrations.clore_backend import CLORESemanticBackend
        return CLORESemanticBackend
    raise AttributeError(name)
