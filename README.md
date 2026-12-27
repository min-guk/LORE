# LORE (`lore-kv`)

**LORE & CLORE: Standalone Cost-Based & Columnar Transformer KV Cache Engine for Semantic Analytics and Serving**

Unlike general-purpose key-value databases (RocksDB / Redis), `lore-kv` manages **context-dependent intermediate Transformer KV activations** across GPU HBM, Host DRAM, local NVMe (`O_DIRECT`), and Cloud Object Storage (Amazon S3 / S3 Express One Zone). Given a batch or SQL query over recurring text, image, or audio documents, LORE decides what to materialize, how to compress it losslessly (`QKV3` / `bf16e8` E8-ANS / multi-dtype TBP-ANS), when to stream it layer-by-layer into an **O(1) 2-layer flat GPU slab (`CLORE`)** with statistical early-exit (`LTT` / `CRC`), and when to recompute from raw inputs.

`lore-kv` runs with **0 lines of fork/modification** to vLLM, SGLang, or Quail.

---

## 3-Layer Standalone Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Declarative SQL & Multimodal Batch Frontend (`lore.runtime`)     │
│  • DuckDB + PyArrow vectorized UDFs (`LORESQLSession`)                    │
│  • 5 Semantic Operators: SEM_FILTER, SEM_CLASSIFY, SEM_MAP,               │
│    SEM_SCORE, SEM_JOIN (cost-based cross-modal anchor orientation)        │
│  • Optional ~100-line `ExternalKVPlugin` adapter for CMU Quail            │
├───────────────────────────────────┬───────────────────────────────────────┤
│ Layer 2a: vLLM Plugins            │ Layer 2b: SGLang Plugin               │
│ (`lore.vllm`, 0-line vLLM fork)   │ (`lore.sglang`, 0-line SGLang fork)   │
│  • `LOREKVConnectorV1` (Paged)    │  • `LOREHiCacheStorage`               │
│  • `CLOREKVConnectorV1`           │    (`--hicache-storage-backend        │
│    (`wait_for_layer_load` &       │     dynamic`)                         │
│     `save_kv_layer` streaming)    │  • V1 & V2 multi-pool transfers       │
│  • `worker_cls=`                  │    with lossless `QKV3` compression   │
│    `"lore.vllm.CLOREWorker"`      │                                       │
│    (O(1) 2-layer slab, CacheLine  │                                       │
│     split-attn, LTT/CRC exit)     │                                       │
├───────────────────────────────────┴───────────────────────────────────────┤
│ Layer 1: Standalone Core Engine (`lore.core`, ~33.6K LoC, 0 Quail deps)   │
│  • `kv_store` / `kv_branch_store`: Cost-based load-or-recompute & Tree-DP │
│  • `kv_codec`: Multi-dtype lossless TBP-ANS (`bf16e8`, `fp16`, `fp8`, ..) │
│  • `kv_columnar` / `kv_columnar_decode` / `kv_qcol_paged`: `QCOL2` engine │
│  • `attention`: Exact LSE Split-Attention & CacheLine multi-partner joins │
│  • `early_exit`: Distribution-free `LTT` & `CRC` probes + token stoppers  │
│  • `kv_multigpu`: `k*_G` RG-LPT sharding, `SharedHostSlabCache`, CLORE-PP │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## Quickstart

```bash
pip install -e .
lore info
lore demo
```

### 1. Stock vLLM (Drop-in `KVConnectorBase_V1`, 0-line vLLM change)

Once `lore-kv` is installed, `vllm.general_plugins` automatically registers `LOREKVConnectorV1` and `CLOREKVConnectorV1`:

```python
from vllm import LLM
from lore.vllm import build_lore_kv_transfer_config

# Standard LORE cost-based Paged restoration:
llm = LLM(
    model="Qwen/Qwen3-8B",
    enable_prefix_caching=True,
    kv_transfer_config=build_lore_kv_transfer_config("lore"),
)

# CLORE O(1) 2-Layer Flat Slab + Split-Attention + LTT/CRC Early-Exit Worker:
clore_llm = LLM(
    model="Qwen/Qwen3-8B",
    worker_cls="lore.vllm.CLOREWorker",
    kv_transfer_config=build_lore_kv_transfer_config("clore"),
)
```

### 2. Stock SGLang (`HiCacheStorage` Dynamic Backend)

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --enable-hierarchical-cache \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config '{"backend_name":"lore","module_path":"lore.sglang","class_name":"LOREHiCacheStorage","store_dir":"/tmp/lore_sglang","codec":"bf16e8"}'
```

### 3. DuckDB + 5-Operator Multimodal Semantic Runtime (`lore.runtime`)

```python
from lore.runtime import LORESQLSession, VLLMMultimodalBackend

backend = VLLMMultimodalBackend(
    model_name="Qwen/Qwen2.5-Omni-7B",
    mode="lore",
    store_dir="/mydata/kv_cache",
)
session = LORESQLSession(backend)
session.register_table("inspections", [
    {"id": 1, "notes": "Sleeve color mismatch compared to product spec"},
    {"id": 2, "notes": "All accessories present and color verified"},
])
result_arrow, metrics = session.sql("""
    SELECT id, sem_classify(notes, 'Defect severity?', 'HIGH,LOW') AS severity
    FROM inspections
    WHERE sem_filter(notes, 'Does the note report a color mismatch?')
""")
```

### 4. Upstream CMU Quail Thin Plugin (`integrations/quail_upstream_pr/`)

See [`integrations/quail_upstream_pr/README.md`](integrations/quail_upstream_pr/README.md) for the 100-line `ExternalKVPlugin` upstream PR patch against `fsdatalab/quail`, paired with `lore.quail.LOREQuailPlugin`.
