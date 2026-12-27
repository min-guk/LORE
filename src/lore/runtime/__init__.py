"""`lore.runtime`: Engine-decoupled DuckDB / PyArrow + 5-Operator Multimodal Semantic Query Runtime."""

from __future__ import annotations

from lore.runtime.multimodal import (
    ALIGN_PAD_TEXT,
    SYSTEM_PROMPT,
    BatchMetrics,
    ExecutionMode,
    LORESemanticRuntime,
    MediaItem,
    Modality,
    MultimodalBackendBase,
    MultimodalDocument,
    VLLMMultimodalBackend,
    convert_qkv_store_to_lmcache,
    qwen_omni_audio_tokens,
    qwen_omni_image_tokens,
)
from lore.runtime.sql import CallableMultimodalBackend, LORESQLSession

__all__ = [
    "ALIGN_PAD_TEXT",
    "SYSTEM_PROMPT",
    "BatchMetrics",
    "CallableMultimodalBackend",
    "ExecutionMode",
    "LORESQLSession",
    "LORESemanticRuntime",
    "MediaItem",
    "Modality",
    "MultimodalBackendBase",
    "MultimodalDocument",
    "VLLMMultimodalBackend",
    "convert_qkv_store_to_lmcache",
    "qwen_omni_audio_tokens",
    "qwen_omni_image_tokens",
]
