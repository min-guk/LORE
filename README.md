# LORE KV

LORE plans reuse of transformer KV states across a batch. The standalone CLORE executor reads layer-major QCOL2 prefixes and combines them with suffix attention. The planner, tensor stores and text executor can be used without installing Quail, vLLM or SGLang.

**Validation status.** [The A5000 report](docs/a5000.ko.md) compares Quail and standalone QCOL2 inference on three QUAIL-B queries, including a separate check against labeled rows and Hugging Face recomputation. The H100 and A100 paper runs still need matched standalone measurements. See [the experiment matrix and reproduction guide](docs/paper-parity.ko.md) and [the archive inventory](docs/validation/inventory.json).

For the vLLM V1 comparison on QUAIL-B and SemBench, see the [Cake, CacheFlow and LORE experiment guide](docs/hybrid-baselines.ko.md).

LORE defaults to a calibrated planner on native Quail and vLLM. It sizes the upload buffer from document sizes and available HBM, estimates stalls under buffer pressure, and includes Load All in each plan. The [buffer and scheduling guide](docs/kv-overlap.ko.md) covers native Quail and vLLM, the Load All control, and verification of paired trials.

## Native defaults and migration

- Quail and vLLM use lossless BF16 KV with `bf16e8` compression by default. Active native stores and dumps reject non-BF16 data and lossy codecs. Standalone format tools can still inspect older payloads.
- Profile before a calibrated run. Reprofile when a container, CUDA allocator, memory fraction, model, storage, engine configuration or measured implementation changes. A missing or stale fit stops the run. An old `REQUIRE_PROFILE=0` setting cannot bypass that check on a native store.
- `LORE_KV_PLAN=all` explicitly loads available records and `none` disables reuse. Both controls disable live fallback. The retired `fraction` plan and `KV_LOAD_FRACTION` settings now raise errors. Existing callers using `cost` select the calibrated planner.
- New slab stores pack every record, including a dedicated slab for an oversized record. Publish with `lore.core.slab_store.publish`. Existing raw and mixed stores remain readable. The build directory retains its inputs. Streaming S3 writes always use slabs, even with the retired `LORE_KV_LAZY_SLABS=0` switch. Unpacking into a clean directory and repacking unchanged inputs preserve the recorded producer identity.
- The [conditional join runner](benchmarks/conditional_joins) defaults to `joint` for one join and `joint_resume` for multiple joins. Pass `--compare` to include controls.

## Getting started

```bash
python -m pip install -e '.[sql,hf]'
lore demo
lore explain --tier s3 --hbm-gb 2 --slab-gb 1 --qcol2
lore verify reference.json candidate.json --min-agreement 1 --min-f1 1
```

`lore explain` estimates costs using a hardware profile. `lore verify` compares row decisions. `lore compare` checks repeated measured SemBench runs, including operator time, query time and sampled device-wide peak memory. These commands answer different questions.

## QUAIL-B joins

The [QUAIL-B adapter](src/lore/integrations/quailb.py) selects the [conditional executor](src/lore/integrations/conditional_joins.py) for 12 verified ID-only queries. The five single joins use `joint`. The seven multiway joins use `joint_resume`, which finishes both branches for every surviving document. Other plans retain their relational operators. A plain prediction callback uses unit predicate costs. The Qwen3-14B runner uses measured costs to plan document order and layer cuts.

See the [node guide](docs/conditional-joins-handoff.ko.md) for inputs, installation and calibration. With those inputs staged, preview the live run or check the stored answers on CPU.

```bash
benchmarks/conditional_joins/node.sh plan /tmp/lore-joins smoke
benchmarks/conditional_joins/node.sh cpu /tmp/lore-joins smoke
```

Live inference runs one plan once. Use `--compare` for the CacheFlow controls, `--arms` for a subset, and `controlled` for branches driven by stored answers. The [CPU evidence](benchmarks/conditional_joins/results/executor.json) checks output equality and work counts. GPU latency requires paired measurements.

## Standalone text inference

The following example expects a local dense BF16 Qwen3 checkpoint. It queries two partners per document, then decodes up to eight tokens for the first partner.

```python
from tempfile import TemporaryDirectory

from lore import LOREConfig
from lore.clore import CLOREEngine, StandaloneCLOREPipeline

pipeline = StandaloneCLOREPipeline.from_pretrained("/models/qwen3", loader="hf")
engine = CLOREEngine(pipeline, config=LOREConfig.create(layer_slab_gb=1.0))
prefixes = [[10, 20, 30], [22, 23]]
suffixes = [[[41, 42], [43]], [[41, 42], [43]]]
with TemporaryDirectory() as root:
    engine.materialize(prefixes, root, codec="bf16zc")
    result = engine.execute(prefixes, suffixes, early_exit_mode="off")
    decoded = engine.decode(prefixes, [group[0] for group in suffixes], max_tokens=8)
    print(result.predictions, decoded.token_ids)
```

- `layer_slab_gb` is the GiB cap for **one** flat prefix slot. Two slots, model weights, generated tail KV, attention workspaces and staging buffers all contribute to memory use. A single oversized prefix fails explicitly. Each materialized document must fit during prefill.
- New datasets use fresh destinations. Supply a distinct `model_spec` per weight revision when the model has no stable name. Reuse requires consistent tokenization, rotary encoding and weights.
- `engine.execute(..., plan=plan)` honors a validated recompute or columnar admission plan. It returns indices into `candidate_token_ids` if supplied. The default execution loads available prefixes. Choosing a paged backend is a separate application decision.
- `CLORESemanticBackend` handles text. The vLLM multimodal backend uses the model's media processors. The QKV3 store accepts content-aware `mm_spans` on writes and reads. QCOL2 in the standalone runner is BF16.
- Statistical early exit is optional. Use full-depth execution for exact-decision comparisons.

## Serving and benchmark boundaries

`BatchAdmissionRouter.route_batch(...).dispatch(load=..., recompute=...)` submits each wave to a caller-provided backend and restores input order. Use a dedicated uncached backend for the recompute callback. Request hints only affect systems that read them.

- The vLLM connector uses V1 registration. The standard multimodal submission path calls `LLM.generate`. The experimental weight loader uses single-rank vLLM internals. Normal generation on `CLOREWorker` delegates to vLLM. The separate `execute_columnar_batch` RPC invokes its columnar runner. Paged restores use the layer wait hook only for callbacks and events explicitly supplied by the application.
- `build_lore_kv_transfer_config("lmcache_official")` selects the LMCache MP connector. The `"lmcache"` mode emulates a local cache for controlled comparisons. A measured MP run needs the actual server, a matching chunk configuration and cache population.
- The SGLang HiCache adapter, Quail hook proposal, and QUAIL-B workload adapter are separate. The workload adapter uses the optional `quail-b` benchmark package, including its official plans and reference scorer. It does not import the Quail execution engine.
- The test environment used Python 3.12 and installed the optional vLLM, SQL and Hugging Face dependencies. Run `python -m pytest tests` with these and the dev dependencies installed. The optional benchmark scripts live under [benchmarks](benchmarks/).

## Additional integration experiments

The [CLORE smoke test](benchmarks/bench_clore_paper_suite.py) uses a synthetic corpus, a simulated paged capacity and logical workers. It compares every generated token against full recomputation. Use explicit GPU indices for separate replicas. A checkpoint changes the weights but the corpus remains synthetic.

```bash
python benchmarks/bench_clore_paper_suite.py --smoke-cpu --out /tmp/clore-cpu.json
python benchmarks/bench_clore_paper_suite.py --model "$MODEL" --loader hf --devices cuda:0 cuda:1
```

The experimental vLLM weight loader installs single-rank group stubs in the current process. Run it separately from any distributed service. Use `--loader vllm` to request it for unquantized CUDA weights. The optional Quail bridge also changes process state. The archived multimodal shell scripts assume site-specific directories and cloud storage. Review their paths, cleanup operations and resource use before execution.
