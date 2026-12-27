"""Execute SemBench query plans on LORE or a separately installed reference runtime."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import time
from contextlib import closing, nullcontext
from pathlib import Path

from sembench_all55 import (
    DEFAULT_SEMBENCH_ROOT,
    SemBenchLoader,
    execute_sembench_query,
    list_all_55_queries,
)


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", default=DEFAULT_SEMBENCH_ROOT)
    parser.add_argument("--runtime", choices=["reference", "standalone"], default="standalone")
    parser.add_argument("--mode", required=True, choices=[
        "mock", "materialize", "recompute", "lmcache_official", "load_all", "lore",
    ])
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--store")
    parser.add_argument("--tier", choices=["s3", "nvme", "dram", "none"], default="none")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--join-flip", action="store_true")
    parser.add_argument("--legacy-waves", action="store_true",
                        help="Use archived internal vLLM request buffering on the standalone side")
    parser.add_argument("--revision", help="Immutable local model snapshot ID for measured runs")
    parser.add_argument("--scenario", choices=["movie", "mmqa", "wildlife", "cars", "ecomm"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("invalid repeat or warmup count")
    if args.mode in ("lore", "load_all", "materialize") and not args.store:
        parser.error("the selected mode needs --store")
    if args.mode in ("lore", "load_all"):
        if args.tier == "none" or (args.tier == "s3") != args.store.startswith("s3://"):
            parser.error("--store and --tier must agree")
        if not args.store.startswith("s3://") and not Path(args.store).is_dir():
            parser.error("missing KV store")
    if args.output.exists():
        parser.error("output exists, choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.revision and (Path(args.model).name != args.revision or not Path(args.model).is_dir()):
        parser.error("--revision must identify the selected local snapshot")
    module = "bench.multimodal.runtime" if args.runtime == "reference" else "lore.runtime.multimodal"
    runtime = importlib.import_module(module)
    loader = SemBenchLoader(root=args.root)
    queries = [qid for qid in list_all_55_queries()
               if not args.scenario or qid.lower().startswith(args.scenario + "-")]
    profile = json.loads(args.profile.read_text()) if args.profile else {}
    for k, v in profile.items():
        if k.startswith("QUAIL_KV_"):
            os.environ[k] = str(v)
    os.environ["QUAIL_LORE_JOIN_FLIP"] = str(int(args.join_flip))
    os.environ["QUAIL_KV_STATS"] = str(args.output.with_suffix(".kvstats.jsonl"))
    memory_reader = nullcontext()
    if args.mode == "mock":
        backend = runtime.MockDeterministicBackend()
        hardware = "cpu"
        versions = {}
    else:
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA required for a measured run")
        from lore.audit.memory import device_reader, sample_hbm

        device_uuid = str(torch.cuda.get_device_properties(0).uuid)
        memory_reader = device_reader(device_uuid)
        hardware = {"name": torch.cuda.get_device_name(0), "device_uuid": device_uuid,
                    "memory": torch.cuda.get_device_properties(0).total_memory,
                    "cuda": torch.version.cuda, "visible_devices": torch.cuda.device_count()}
        versions = {"torch": str(torch.__version__), "vllm": importlib.metadata.version("vllm")}
        if args.mode == "lmcache_official":
            versions["lmcache"] = importlib.metadata.version("lmcache")
        backend = runtime.VLLMMultimodalBackend(
            model_name=args.model, mode=args.mode, store_dir=args.store,
            direct_io=args.tier == "nvme", s3_client="crt" if args.tier == "s3" else None,
            gpu_memory_utilization=0.88,
            **({"legacy_wave_buffering": args.legacy_waves} if args.runtime == "standalone" else {}),
        )
    with closing(backend), memory_reader as read_memory:
        if args.mode == "materialize":
            result = backend.materialize_documents(
                loader.all_unique_documents(args.scenario), dump_lmcache_too=False,
            )
            args.output.write_text(json.dumps(result, indent=2))
            return
        session = runtime.LORESemanticRuntime(backend)
        revision = args.revision
        if args.mode != "mock" and not revision:
            model_config = getattr(backend.llm, "model_config", None)
            revision = getattr(getattr(model_config, "hf_config", None), "_commit_hash", None)
        conditions = {
            "model": backend.model_name, "hardware": hardware, "tier": args.tier,
            "mode": args.mode, "versions": versions, "join_flip": args.join_flip,
            "warmup": args.warmup, "profile": digest(profile), "timer": "operator_wall_s",
            "revision": revision, "store": digest(args.store),
            "cache_policy": "reset_prefix_before_run_os_cache_uncontrolled",
            "queries": queries, "query_code": hashlib.sha256(
                Path(__file__).with_name("sembench_all55.py").read_bytes()
            ).hexdigest(),
        }
        if read_memory is not None:
            conditions["hbm_sampler"] = {"scope": "nvml_device_0", "period_ms": 10}
        report = {
            "kind": "smoke" if args.mode == "mock" else "measured",
            "runtime": args.runtime, "conditions": conditions, "cases": [],
            "submission": ("mock" if args.mode == "mock" else
                           "legacy" if args.runtime == "reference" or args.legacy_waves else "public"),
        }
        with closing(session.con):
            for scenario in dict.fromkeys(q.split("-")[0] for q in queries):
                docs = loader.all_unique_documents(scenario)
                for doc in docs:
                    for item in doc.items:
                        if item.modality != "text" and not (
                            item.raw_bytes or (item.path and Path(item.path).is_file())
                        ):
                            raise FileNotFoundError(f"Missing {item.modality} for {doc.doc_id}")
                fingerprint = digest([
                    [doc.doc_id, [(it.modality, it.content_hash()) for it in doc.items]] for doc in docs
                ])
                for qid in (q for q in queries if q.startswith(scenario + "-")):
                    case = {"id": qid, "input_sha256": fingerprint, "runs": []}
                    for run in range(-args.warmup, args.repeat):
                        if args.mode != "mock":
                            if not backend.llm.reset_prefix_cache(reset_connector=True):
                                raise RuntimeError(f"{qid}: vLLM cache reset failed")
                        monitor = sample_hbm(read_memory) if read_memory else nullcontext({})
                        with monitor as memory:
                            start = time.perf_counter()
                            result = execute_sembench_query(session, loader, qid)
                            elapsed = time.perf_counter() - start
                        if run >= 0:
                            case["runs"].append({
                                "wall_s": sum(m.wall_s for m in session.history),
                                "query_s": elapsed, "output_sha256": digest(result["rows"]),
                                "outputs": len(result["rows"]), "calls": result["total_llm_calls"],
                                "kv_stats": result["kv_stats"], **memory,
                            })
                    report["cases"].append(case)
                    print(qid, len(result["rows"]), result["total_llm_calls"], flush=True)
                del docs
                loader._cache.clear()
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
