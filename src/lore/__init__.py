"""LORE (`lore-kv`): Standalone Cost-Based & Columnar Transformer KV Cache Engine.

Unlike general-purpose key-value databases (RocksDB/Redis) or online-only chat block pipes
(LMCache/Mooncake), LORE optimizes and executes **batch, multi-query, and multimodal
Transformer intermediate KV states** across GPU HBM, Host DRAM, NVMe, and Cloud Object Storage:

  - `lore.config`       — Typed, thread/task-scoped `LOREConfig` (zero global env pollution).
  - `lore.planner`      — Zero-Torch cost optimizer (`LOREPlanner`: Contract/Tree-DP selective
                          materialization, multi-tier Load-vs-Recompute `k*`, Paged vs 2-Layer
                          CLORE routing, and candidate-graph Join Anchor/Singleton partitioning).
  - `lore.format`       — Open physical KV storage APIs (`QKV3Store` multi-dtype lossless TBP-ANS,
                          `QCOL2Dataset` 4KiB-aligned Row-Group layer-major columnar format).
  - `lore.clore`        — True standalone O(1) 2-layer `CLOREEngine` (`LayerPrefetcher` +
                          `FlatPingPongPool` + Layer-0 RoPE hoisting + CacheLine Split-Attention
                          + Wave-1 LOOCV `LTT`/`CRC` Statistical Early-Exit).
  - `lore.integrations` — `BatchAdmissionRouter` (schedules over vLLM, SGLang, or LMCache),
    `lore.vllm`           official zero-fork `LOREKVConnectorV1` / `CLOREKVConnectorV1`, and
    `lore.sglang`         SGLang `LOREHiCacheStorage`.
  - `lore.runtime`      — DuckDB + PyArrow vectorized 5-Operator Multimodal Semantic SQL Runtime.
  - `lore.audit`        — Counterfactual cost explanation (`lore explain`) & output quality
                          verification (`lore verify`).
"""

from __future__ import annotations

from lore.config import (
    CLOREConfig,
    EarlyExitConfig,
    LOREConfig,
    PlannerConfig,
    StorageConfig,
)

__version__ = "0.2.0"

__all__ = [
    "CLOREConfig",
    "EarlyExitConfig",
    "LOREConfig",
    "PlannerConfig",
    "StorageConfig",
    "__version__",
]
