"""`lore.core`: Engine-agnostic KV storage, lossless codecs, columnar execution, and early-exit.

This package contains the entire standalone LORE & CLORE IP (~33K lines) with zero dependency
on Quail, vLLM, or SGLang:
  - `kv_store`: Cost-based load-vs-recompute planner, S3/NVMe/Tiered sources, `Prefetcher`,
    `PinnedPool`, `DeviceUploadPool`, `.qkv` (`QKV1`/`QKV2`/`QKV3`), `.qkvpack`, `.lmc`, `KVStore`.
  - `kv_codec`: Generalized multi-dtype lossless bitplane + TBP-ANS/rANS codecs (`QKV3`, `QBS2`,
    `bf16e8`, `bf16`, `fp16`, `fp8_e4m3fn`, `fp8_e5m2`, `fp32`, `int8`, `ue8m0`, `nvfp4`).
  - `kv_branch_store`: 16-token sub-page branch prefix store + `solve_tree_lagrangian` Tree-DP.
  - `kv_columnar`: CLORE `QCOL2` 4KiB-aligned Row-Group layer-major layout, `LayerPrefetcher`,
    `FlatPingPongPool`, `HBMLayerSlabCache`, and transient O(1) 2-layer execution.
  - `kv_columnar_decode`: Split-geometry `T > 1` 2-layer flat arena decode engine.
  - `kv_qcol_paged`: Zero-intermediate `QCOL2-to-Paged` direct wave & rolling restore engine.
  - `kv_cpu_fast`: GIL-free multi-threaded C/OpenMP+SIMD CPU `bf16zc` Row-Group decoder.
  - `kv_scatter`: Fused Triton bitplane-recombine & flat/paged multi-dtype scatter kernels.
  - `kv_multigpu`: CLORE-MG `k*_G` RG-LPT multi-GPU sharding, `SharedHostSlabCache`, `CLORE-PP`.
  - `early_exit`: Distribution-free `LTT` & `CRC` latent probes + token-axis early stopping.
  - `attention`: Standalone CLORE split-attention, LSE merge, and CacheLine join kernels.
  - `types`: `KVArenaLite`, `lore_env`, `Settlement`, `Stop`, `get_graph_lock`.
"""

from __future__ import annotations

from lore.core import (
    attention,
    early_exit,
    kv_branch_store,
    kv_codec,
    kv_columnar,
    kv_columnar_decode,
    kv_cpu_fast,
    kv_multigpu,
    kv_policy,
    kv_qcol_paged,
    kv_scatter,
    kv_store,
    types,
)
from lore.core.types import KVArenaLite, Settlement, Stop, lore_env

__all__ = [
    "KVArenaLite",
    "Settlement",
    "Stop",
    "attention",
    "early_exit",
    "kv_branch_store",
    "kv_codec",
    "kv_columnar",
    "kv_columnar_decode",
    "kv_cpu_fast",
    "kv_multigpu",
    "kv_policy",
    "kv_qcol_paged",
    "kv_scatter",
    "kv_store",
    "lore_env",
    "types",
]
