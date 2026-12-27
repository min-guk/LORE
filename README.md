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


---

## Reproducing All LORE & CLORE VLDB Paper Experiments (Zero Performance Degradation)

All fused GPU/CPU/S3 hot paths (`FlashAttention-2/3/4` with batch-invariant `num_splits=1` and FA2 unpaged LSE fix, fused Triton `qk_norm_rope` / `add_rms_norm_quant` / `silu_mul_quant` / `merge_attn_quant` / `kv_row_scatter` / `broadcast_rope_qkv`, Hopper/Blackwell `DeepGEMM` FP8, `nvCOMP 6.x` batched GPU ANS, zero-GIL C++/OpenMP/AVX2 `bf16zc` & `preadv`, and `awscrt` S3-Max Range-GET cancellation) are built directly into `lore-kv`:

```bash
# 1. CLORE Paper Q1-Q7 Unified Suite (E2E tiers, HBM cliff, CacheLine Join, 4-Quadrant QCOL2->Paged,
#    Stretto HBMLayerSlabCache, pilot_crc Early-Exit, T>1 Bit-Exact Col-AR/Self-Spec/Trie/Predicate,
#    Pass-1 Zero-ETL Write-Through, and Standalone Multi-GPU CLORE-MG & CLORE-PP):
/mydata/lore/.venv/bin/python benchmarks/bench_clore_paper_suite.py --smoke-cpu
/mydata/lore/.venv/bin/python benchmarks/bench_clore_paper_suite.py --model Qwen/Qwen3-8B --device cuda:0 --codec bf16z

# 2. LORE Paper Table 4 Unconflated Codec & Multi-Dtype TBP-ANS (QKV3) Suites:
/mydata/lore/.venv/bin/python benchmarks/bench_multidtype_kv_codec.py --out /tmp/qkv3_multidtype.json
/mydata/lore/.venv/bin/python benchmarks/bench_table4_missing_ablations.py --out /tmp/table4_ablations.json
/mydata/lore/.venv/bin/python benchmarks/verify_h100_live_models_multidtype.py

# 3. LORE & CLORE Multimodal SemBench (55 queries), Stretto & UDABench on Unmodified vLLM V1:
bash benchmarks/multimodal/run_h100_all4.sh

# 4. Optional Runtime Bridge for Native Quail (`QB-Quail`) Baseline Comparisons:
python -c "import lore.quail; lore.quail.install_into_quail()"
```
