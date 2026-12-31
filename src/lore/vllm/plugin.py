"""vLLM general plugin entry point and `KVTransferConfig` helpers for LORE & CLORE.

Registered under `[project.entry-points."vllm.general_plugins"]` in `pyproject.toml`,
so `vllm` automatically registers `LOREKVConnectorV1`, `CLOREKVConnectorV1`, and
`LMCacheKVConnectorV1` in every scheduler and worker process with zero vLLM modification.
"""

from __future__ import annotations

from typing import Any, Literal

_REGISTERED = False


def register_vllm_plugins() -> None:
    """Idempotently register LORE & CLORE KV connectors with vLLM's `KVConnectorFactory`."""
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    except Exception:
        return

    connectors = [
        ("LOREKVConnectorV1", "lore.vllm.connector", "LOREKVConnectorV1"),
        ("CakeConnectorV1", "lore.vllm.hybrid", "CakeConnectorV1"),
        ("CacheFlowConnectorV1", "lore.vllm.hybrid", "CacheFlowConnectorV1"),
        ("CLOREKVConnectorV1", "lore.vllm.connector", "CLOREKVConnectorV1"),
        ("LMCacheKVConnectorV1", "lore.vllm.connector", "LMCacheKVConnectorV1"),
    ]
    registry = getattr(KVConnectorFactory, "_registry", {})
    for name, mod_path, cls_name in connectors:
        if name not in registry:
            try:
                KVConnectorFactory.register_connector(name, mod_path, cls_name)
            except ValueError:
                pass
    _REGISTERED = True


def build_lore_kv_transfer_config(
    mode: Literal["lore", "clore", "lmcache", "lmcache_official", "cake", "cacheflow"] = "lore",
    *,
    kv_role: str = "kv_both",
    layerwise: bool | None = None,
    layerwise_save: bool | None = None,
    extra_config: dict[str, Any] | None = None,
    as_dict: bool = False,
) -> Any:
    """Build a ready-to-use vLLM V1 `KVTransferConfig` (or dict) for LORE / CLORE.

    `cake` and `cacheflow` also require worker_cls="lore.vllm.hybrid_worker.HybridWorker",
    enforce_eager=True, and FlashAttention. See benchmarks/run_hybrid.py.
    `lmcache` selects a local emulation. `lmcache_official` targets the LMCache MP server.
    Works both when `lore-kv` is installed as an entry-point plugin AND via explicit
    `kv_connector_module_path="lore.vllm.connector"`.
    """
    if mode == "lmcache_official":
        if layerwise is not None or layerwise_save is not None:
            raise ValueError("LORE layer callbacks do not apply to LMCache MP")
        from lore.vllm.official_lmcache import build_official_lmcache_kv_transfer_config
        return build_official_lmcache_kv_transfer_config(
            kv_role=kv_role, extra_overrides=extra_config, as_dict=as_dict,
        )
    hybrid = mode in ("cake", "cacheflow")
    if hybrid and (layerwise is not None or layerwise_save is not None):
        raise ValueError("The hybrid worker owns layer synchronization")
    connector_map = {
        "cake": "CakeConnectorV1",
        "cacheflow": "CacheFlowConnectorV1",
        "lore": "LOREKVConnectorV1",
        "clore": "CLOREKVConnectorV1",
        "lmcache": "LMCacheKVConnectorV1",
    }
    if mode not in connector_map:
        raise ValueError(f"Unsupported mode {mode!r}; choose from {[*connector_map, 'lmcache_official']}")

    extra: dict[str, Any] = dict(extra_config or {})
    if layerwise is not None:
        extra["layerwise"] = bool(layerwise)
    elif mode == "clore":
        extra.setdefault("layerwise", True)
    if layerwise_save is not None:
        extra["layerwise_save"] = bool(layerwise_save)

    payload: dict[str, Any] = {
        "kv_connector": connector_map[mode],
        "kv_role": kv_role,
        "kv_connector_module_path": "lore.vllm.hybrid" if hybrid else "lore.vllm.connector",
    }
    if extra:
        payload["kv_connector_extra_config"] = extra

    if as_dict:
        return payload

    from vllm.config import KVTransferConfig

    return KVTransferConfig(**payload)
