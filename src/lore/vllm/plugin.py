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
    mode: Literal["lore", "clore", "lmcache"] = "lore",
    *,
    kv_role: str = "kv_both",
    layerwise: bool | None = None,
    layerwise_save: bool | None = None,
    extra_config: dict[str, Any] | None = None,
    as_dict: bool = False,
) -> Any:
    """Build a ready-to-use vLLM V1 `KVTransferConfig` (or dict) for LORE / CLORE.

    Works both when `lore-kv` is installed as an entry-point plugin AND via explicit
    `kv_connector_module_path="lore.vllm.connector"`.
    """
    connector_map = {
        "lore": "LOREKVConnectorV1",
        "clore": "CLOREKVConnectorV1",
        "lmcache": "LMCacheKVConnectorV1",
    }
    if mode not in connector_map:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'lore', 'clore', or 'lmcache'")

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
        "kv_connector_module_path": "lore.vllm.connector",
    }
    if extra:
        payload["kv_connector_extra_config"] = extra

    if as_dict:
        return payload

    from vllm.config import KVTransferConfig

    return KVTransferConfig(**payload)
