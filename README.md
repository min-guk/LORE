# LORE (`lore-kv` v0.2)

**LORE & CLORE: Standalone Batch/Multi-Query Transformer State Optimizer & Columnar KV Execution Engine**

Unlike general-purpose key-value stores (RocksDB / Redis) or online-only chat block-offload pipes (LMCache / Mooncake), `lore-kv` is built for **workloads that repeatedly query, filter, join, extract, or audit documents, images, and audio** across GPU HBM, Host DRAM, NVMe (`O_DIRECT`), and Cloud Object Storage (S3 / S3 Express).

> **Ecosystem Positioning**: If LMCache / Mooncake are `Redis` for single-request chat prefix offloading, **LORE is `DuckDB + Lance` for batch, multimodal, and multi-query Transformer KV states** — owning the **Cost Optimizer (`lore.planner`)**, **Open Columnar KV Formats (`QKV3` / `QCOL2`)**, and **O(1) 2-Layer Execution Engine (`CLOREEngine`)**, while coexisting cleanly with unmodified **vLLM**, **SGLang**, **LMCache**, and **DuckDB**.

---

## Architecture (`0` Fork of vLLM, SGLang, LMCache, or Quail)

```
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. Declarative SQL, Multimodal Runtime & Auditing (`lore.runtime`, `audit`)│
│    • DuckDB + PyArrow vectorized 5-Operator SQL (`LORESQLSession`)         │
│    • `lore explain`: counterfactual cost & reuse-loss audit                │
│    • `lore verify` : row-ID, agreement, and positive-pair F1 audit         │
├────────────────────────────────────────────────────────────────────────────┤
│ 2. Zero-Torch Batch & Join Cost Optimizer (`lore.planner`, <5 ms import)   │
│    • Contract & Tree-DP selective materialization (`plan_materialization`) │
│    • Multi-tier Load-vs-Recompute crossover `k*` (`plan_batch`)            │
│    • Candidate-graph Join Anchor & degree-1 singleton bypass (`plan_join`) │
│    • `BatchAdmissionRouter`: schedules waves above vLLM, SGLang, & LMCache │
├─────────────────────────────────────┬──────────────────────────────────────┤
│ 3a. Track 1: Official Engine        │ 3b. Track 2: Standalone Columnar     │
│     Connectors (0 internal hooks)   │     Engine (`lore.clore.CLOREEngine`)│
│  • vLLM V1 `LOREKVConnectorV1` &    │  • Uses vLLM/HF loader as a library  │
│    layerwise `CLOREKVConnectorV1`   │    (0 EngineCore / 0 ModelRunner)    │
│    (`vllm.general_plugins`)         │  • Real `QCOL2` `LayerPrefetcher` +  │
│  • SGLang `LOREHiCacheStorage`      │    O(1) 2-layer `FlatPingPongPool` + │
│    (`--hicache-storage-backend      │    L0 RoPE Hoist + CacheLine Joins + │
│     dynamic`)                       │    Wave-1 LOOCV `LTT`/`CRC` Exit     │
├─────────────────────────────────────┴──────────────────────────────────────┤
│ 4. Open Physical KV Formats & Scoped Config (`lore.format`, `lore.config`) │
│    • `QKV3Store`   : Multi-dtype lossless TBP-ANS (`bf16e8`, `fp8`, ...)   │
│    • `QCOL2Dataset`: 4KiB-aligned Row-Group layer-major columnar KV slabs  │
│    • `LOREConfig`  : Immutable thread/task-scoped config (0 env pollution) │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 10-Second Quickstart

```bash
pip install -e .
lore demo
lore explain --tier s3 --hbm-gb 2.0 --qcol2
lore codecs
```

### 1. Standalone `CLOREEngine` + `QCOL2Dataset` (Zero Quail, Zero vLLM Fork)

```python
from lore import LOREConfig
from lore.clore import CLOREEngine, StandaloneCLOREPipeline

pipeline = StandaloneCLOREPipeline.from_pretrained("Qwen/Qwen3-8B", loader="auto")
cfg = LOREConfig.create(codec="bf16zc", layer_slab_gb=2.0, early_exit_mode="pilot_crc")

engine = CLOREEngine(pipeline, config=cfg)
dataset = engine.materialize(corpus_token_ids, "/mydata/corpus.qcol2")
result = engine.execute(corpus_token_ids, query_suffixes_per_doc, candidate_token_ids=[1, 2])
```

### 2. Scheduling Over Stock vLLM, SGLang, or Existing LMCache (`BatchAdmissionRouter`)

```python
from lore.integrations import BatchAdmissionRouter
from lore.planner import DocumentCostSpec, HardwareProfile

router = BatchAdmissionRouter(HardwareProfile.h100_qwen3_8b_fp8(available_kv_hbm_gb=8.0))
routed = router.route_batch(docs, has_qcol2=True)
# High-ROI prefixes go to `routed.cache_load_wave`; low-ROI short records get
# `X-LMCache-Bypass: 1` / `bypass_l3_storage` in `routed.compute_bypass_wave`!
```

### 3. Stock vLLM (`KVConnectorBase_V1`) & Stock SGLang (`HiCacheStorage`)

```python
from vllm import LLM
from lore.vllm import build_lore_kv_transfer_config

llm = LLM(
    model="Qwen/Qwen3-8B",
    enable_prefix_caching=True,
    kv_transfer_config=build_lore_kv_transfer_config("lore"),  # or "clore" for layerwise streaming
)
```
