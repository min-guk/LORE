"""LORE (`lore-kv`): Standalone Cost-Based & Columnar Transformer KV Cache Engine.

Unlike general-purpose key-value databases (RocksDB/Redis), LORE manages context-dependent
Transformer intermediate KV states across HBM, Host DRAM, NVMe, and Cloud Object Storage (S3),
deciding per batch whether to load, compress (`QKV3`/`bf16e8`/`QCOL2`), stream layer-by-layer
in an O(1) 2-layer flat slab (`CLORE`), short-circuit via distribution-free statistical
early-exit (`LTT`/`CRC`), or recompute from raw multimodal inputs.

3-Layer Architecture (zero fork of vLLM, SGLang, or Quail):
  1. `lore.core`    — Standalone storage, multi-dtype lossless TBP-ANS codecs, Tree-DP
                      planner, QCOL2 layer-columnar 2-layer execution, split-attention,
                      multi-GPU RG-LPT sharding, and LTT/CRC early-exit primitives.
  2. `lore.vllm`    — Drop-in `KVConnectorBase_V1` (`LOREKVConnectorV1`, `CLOREKVConnectorV1`)
     `lore.sglang`    + `CLOREWorker` (`worker_cls="lore.vllm.CLOREWorker"`) + `vllm.general_plugins`
                      entry point, and SGLang `HiCacheStorage` (`LOREHiCacheStorage`).
  3. `lore.runtime` — Engine-decoupled DuckDB / PyArrow 5-Operator Multimodal Semantic
                      Query Runtime (`SEM_FILTER`, `SEM_CLASSIFY`, `SEM_MAP`, `SEM_SCORE`,
                      `SEM_JOIN`) + optional `lore.quail` thin `ExternalKVPlugin` adapter.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
]
