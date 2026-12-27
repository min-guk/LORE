"""`lore.vllm`: Zero-fork vLLM V1 integration for LORE and CLORE.

Usage modes (all with unmodified `pip install vllm`):
  1. Drop-in Paged KV Connector (`KVConnectorBase_V1`):
       `LLM(model=..., kv_transfer_config=build_lore_kv_transfer_config("lore"))`
  2. Layer-Streaming Connector (`wait_for_layer_load` + `save_kv_layer`):
       `LLM(model=..., kv_transfer_config=build_lore_kv_transfer_config("clore"))`
  3. O(1) 2-Layer Flat Slab + Split-Attention + Statistical Early-Exit Worker:
       `LLM(model=..., worker_cls="lore.vllm.CLOREWorker")`
"""

from __future__ import annotations

from lore.vllm.plugin import build_lore_kv_transfer_config, register_vllm_plugins

_CONNECTOR_EXPORTS = frozenset(
    {
        "CLOREKVConnectorV1",
        "LMCacheKVConnectorV1",
        "LOREConnectorMetadata",
        "LOREKVConnectorV1",
        "flush_vllm_kv_stats",
    }
)
_WORKER_EXPORTS = frozenset(
    {
        "CLOREBatchContext",
        "CLOREExecutionResult",
        "CLORELayerRunner",
        "CLORELayerSlabPool",
        "CLOREWorker",
        "EarlyExitCheckpointSpec",
        "clore_batch_context",
        "make_in_memory_columnar_provider",
    }
)


def __getattr__(name: str):
    if name in _CONNECTOR_EXPORTS:
        from lore.vllm import connector

        return getattr(connector, name)
    if name in _WORKER_EXPORTS:
        from lore.vllm import worker

        return getattr(worker, name)
    raise AttributeError(f"module 'lore.vllm' has no attribute {name!r}")


__all__ = [
    "CLOREBatchContext",
    "CLOREExecutionResult",
    "CLOREKVConnectorV1",
    "CLORELayerRunner",
    "CLORELayerSlabPool",
    "CLOREWorker",
    "EarlyExitCheckpointSpec",
    "LMCacheKVConnectorV1",
    "LOREConnectorMetadata",
    "LOREKVConnectorV1",
    "build_lore_kv_transfer_config",
    "clore_batch_context",
    "flush_vllm_kv_stats",
    "make_in_memory_columnar_provider",
    "register_vllm_plugins",
]
