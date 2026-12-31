"""Single-worker Qwen3 driver. No module-level vLLM imports or CUDA probes."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from collections import Counter
from copy import copy
from importlib.metadata import version
from pathlib import Path

from benchmarks.conditional_joins.quail import aliases
from lore.core import kv_store
from lore.planner.workload.conditional import Profile

from .calibration import advise, calibrate, document_profile, read_profile, reset
from .executor import ARMS, Executor, batches
from .experiment import MODEL_SPEC, Labels, arms, digest, write

ENGINE = {
    "dtype": "bfloat16",
    "enable_prefix_caching": True,
    "block_size": 16,
    "enforce_eager": True,
    "attention_backend": "FLASH_ATTN",
    "max_model_len": 32768,
    "max_num_batched_tokens": 8192,
    "max_num_seqs": 32,
    "gpu_memory_utilization": 0.84,
    "tensor_parallel_size": 1,
    "seed": 0,
    "disable_log_stats": True,
}
COMPONENTS = {
    "config.json": "e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a",
    "model.safetensors.index.json": "62d7ad35757bae5e7baa452cb1483178b7daa50e869e923226b8da10871f7ebc",
}


def read(path):
    return json.loads(path.read_bytes())


def check(args, summary, *, require_weights):
    for file, sha in COMPONENTS.items():
        if hashlib.sha256((args.model / file).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected Qwen3-14B component {file}")
    shards = sorted(set(read(args.model / "model.safetensors.index.json")["weight_map"].values()))
    missing = [f for f in shards if not (args.model / f).is_file()]
    if not missing:
        from safetensors import safe_open

        index = read(args.model / "model.safetensors.index.json")["weight_map"]
        for file in shards:
            with safe_open(str(args.model / file), framework="np") as shard:
                if set(shard.keys()) != {k for k, v in index.items() if v == file}:
                    raise ValueError(f"Unexpected weight index in {file}")
    args.work.mkdir(parents=True, exist_ok=True)
    store = args.work / "kv"
    allocated = sum(f.stat().st_size for f in store.glob("*.qkv"))
    free = shutil.disk_usage(args.work).free
    needed = max(0, summary["bf16_bytes"] - allocated) + (2 << 30)
    packages = {
        k: version(k)
        for k in ("vllm", "torch", "numba", "quail-b", "numpy", "tokenizers", "transformers")
    }
    ready = not missing and free >= needed and packages["vllm"] == "0.29.0"
    print(
        json.dumps(
            {
                "space_needed": needed,
                "space_free": free,
                "missing_weights": missing,
                "packages": packages,
                "local_files_ready": ready,
                "cuda_checked": False,
            }
        ),
        flush=True,
    )
    if require_weights and not ready:
        raise RuntimeError("Check storage, model shards and vLLM 0.29.0 before GPU launch")
    return packages, shards


def check_allocator():
    """Reject incompatible CUDA page remapping before the connector-free fit."""
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        options = os.environ.get(name, "").replace(" ", "").lower().split(",")
        if "expandable_segments:true" in options:
            raise ValueError(
                f"Unset expandable_segments in {name} before calibrating. "
                "The vLLM KV connectors in this experiment require stable pages."
            )


def configure():
    check_allocator()
    # Ignore any inherited store, cache routing, telemetry and codec settings.
    for k in list(os.environ):
        if k.startswith(("LORE_", "QUAIL_KV_", "QUAIL_VLLM_")):
            del os.environ[k]
    os.environ.update(
        QUAIL_VLLM_MODEL_SPEC=MODEL_SPEC,
        QUAIL_KV_CODEC="bf16",
        LORE_KV_BF16_ONLY="1",
        QUAIL_KV_ASYNC_DUMP="0",
        QUAIL_KV_DIRECT="0",
        QUAIL_KV_PLAN="all",
        QUAIL_KV_SKIP_LMCACHE="1",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
    )


def engine_options(args):
    # Use the same engine shape for calibration, KV generation and every arm.
    return dict(ENGINE, cpu_offload_gb=args.cpu_offload_gb)


def runtime_identity():
    """Calibration must not cross boots, driver versions or CPU/weight-offload modes."""

    def text(path):
        p = Path(path)
        return p.read_text().strip() if p.is_file() else None

    flags = (
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
        "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY",
        "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA",
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_USE_V2_MODEL_RUNNER",
        "VLLM_BATCH_INVARIANT",
        "VLLM_ATTENTION_BACKEND",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    )
    return {
        "boot": text("/proc/sys/kernel/random/boot_id"),
        "pid_namespace": os.readlink("/proc/self/ns/pid")
        if Path("/proc/self/ns/pid").is_symlink()
        else None,
        "kernel": platform.release(),
        "driver": text("/proc/driver/nvidia/version"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "limits": {
            k: text("/sys/fs/cgroup/" + k)
            for k in ("cpu.max", "memory.max", "io.max", "cpuset.mems.effective")
        },
        "flags": {k: os.getenv(k) for k in flags},
    }


def engine(args, store=None, profile=None, stats=None):
    from vllm import LLM
    from vllm.config import KVTransferConfig

    options = engine_options(args)
    if store and profile is None:
        os.environ["QUAIL_KV_DUMP"] = str(store)
        options.update(
            kv_transfer_config=KVTransferConfig(
                kv_connector="LOREKVConnectorV1",
                kv_connector_module_path="lore.vllm.connector",
                kv_role="kv_both",
            )
        )
    if profile is not None:
        os.environ.update(
            QUAIL_KV_A1_MS=str(profile.linear / 1e12),
            QUAIL_KV_A2_MS=str(profile.quadratic / 1e12),
            QUAIL_KV_STORE=str(store),
            QUAIL_KV_STATS=str(stats),
            QUAIL_KV_SSD_PROFILE=str(store / ".rate.json"),
        )
        options.update(
            worker_cls="lore.vllm.conditional.worker.HybridWorker",
            kv_transfer_config=KVTransferConfig(
                kv_connector="CacheFlowConnectorV1",
                kv_connector_module_path="lore.vllm.conditional.connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "join_mode": True,
                    "join_bps": 163840e15 / profile.transfer,
                    "chunk_tokens": profile.chunk,
                },
            ),
        )
    return LLM(model=str(args.model.resolve()), **options)


def validate(store, prefixes):
    from lore.vllm.conditional.io import raw_layout

    files = sorted(store.glob("*.qkv"))
    if set(prefixes) != {p.stem for p in files}:
        raise RuntimeError("Store keys differ from selected queries")
    for path in files:
        meta = read(path.with_suffix(".meta"))
        with path.open("rb") as stream:
            n, shape = raw_layout(stream)
        if (
            shape != (40, 8, 128)
            or n != len(prefixes[path.stem])
            or path.stat().st_size != meta["bytes"]
            or meta["name"] != path.name
            or not meta.get("b16")
        ):
            raise ValueError(f"Corrupt or incompatible KV document {path}")
    return files


def build(args, store, prefixes):
    from vllm import SamplingParams

    store.mkdir(exist_ok=True)
    todo = [
        ids
        for key, ids in prefixes.items()
        if not ((store / (key + ".qkv")).is_file() and (store / (key + ".meta")).is_file())
    ]
    if todo:
        llm = engine(args, store)
        sampling = SamplingParams(temperature=0, max_tokens=1)
        for n, group in enumerate(batches(todo, 32)):
            prompts = [{"prompt_token_ids": ids + [198]} for ids in group]
            if len(llm.generate(prompts, sampling, use_tqdm=False)) != len(group):
                raise RuntimeError("Incomplete KV generation")
            if n % 10 == 0:
                print("Materializing", min(32 * (n + 1), len(todo)), "/", len(todo), flush=True)
        reset(llm)
    files = validate(store, prefixes)
    kv_store.write_store_manifest(str(store))
    for f in files:
        advise(f, sync=True)
    rate = read_profile(files)
    rate["one_document"] = document_profile(files)
    write(store / ".rate.json", rate)
    return rate


def metadata(keys, hints, phase, submitted, seen, resumed):
    """Subtract the submitted request group once, then retire its forecast."""
    for key in keys:
        anchor = key[0]
        hint = hints[anchor]
        due = max(0, hint["future_s"] - submitted[anchor]) if anchor not in seen else 0.0
        resume = phase == "resume" and anchor not in resumed
        if resume:
            resumed.add(anchor)
        seen.add(anchor)
        yield {
            "mode": hint["mode"],
            "cuts": hint["cuts"],
            "end": hint["end"],
            "pending_s": due,
            "resume": resume,
        }


class Inference:
    def __init__(self, llm, prompts, query, p, labels):
        self.llm, self.prompts, self.query, self.p, self.labels = llm, prompts, query, p, labels
        self.stats = Counter()
        self.current = None
        self.resumed = set()
        self.events = []
        self.dispatch = hashlib.sha256()

    def __call__(self, op, keys, hints, phase):
        if hints is not self.current:
            self.current = hints
            self.seen = set()
            self.resumed = set()
        self.dispatch.update(json.dumps([op.id, phase, keys]).encode())
        submitted = Counter()
        inputs = []
        for key in keys:
            text = [self.query.docs[a][i] or "" for a, i in zip(aliases(op), key, strict=True)]
            ids = self.prompts.request(op, *text)
            n = hints[key[0]]["end"]
            tail = len(ids["prompt_token_ids"]) - n
            submitted[key[0]] += self.p.suffix(n, tail, tail * tail) / self.p.units
            inputs.append(ids)
        base = self.prompts.params(op)
        params = []
        for hint in metadata(keys, hints, phase, submitted, self.seen, self.resumed):
            param = copy(base)
            param.extra_args = {"kv_transfer_params": {"lore_join": hint}}
            params.append(param)
        start = time.perf_counter()
        outputs = self.llm.generate(inputs, params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        actual = [self.prompts.decode(op, o.outputs[0], "") for o in outputs]
        if len(actual) != len(keys):
            raise RuntimeError("Incomplete inference")
        tokens = sum(len(x["prompt_token_ids"]) for x in inputs)
        self.stats.update(
            generate_s=elapsed,
            generations=len(keys),
            prompt_tokens=tokens,
            generate_batches=1,
            **{phase + "_s": elapsed},
        )
        self.events.append((op.id, phase, len(keys), tokens, elapsed))
        if self.labels is None:
            return actual
        fixed = self.labels(op, keys, hints, phase)
        self.stats["label_disagreements"] += sum(i != j for i, j in zip(actual, fixed, strict=True))
        return fixed


def telemetry(stats, offset):
    keys = (
        "external_tokens",
        "recomputed_layer_tokens",
        "loaded_layer_tokens",
        "verified_layer_tokens",
        "plan_s",
        "dma_bytes",
        "fetched_bytes",
        "read_union_s",
        "requests",
        "staircases",
        "pending_s",
        "resume_resident",
        "resume_checked",
    )
    totals = Counter()
    with stats.open("rb") as f:
        f.seek(offset)
        for line in f:
            item = json.loads(line)
            totals.update({k: item.get(k, 0) for k in keys})
            if "join_mode" in item:
                totals[item["join_mode"] + "_steps"] += 1
    if (
        not totals["external_tokens"]
        or totals["loaded_layer_tokens"] + totals["recomputed_layer_tokens"]
        != 40 * totals["external_tokens"]
    ):
        raise RuntimeError("Missing or inconsistent connector telemetry")
    return dict(totals)


def audit(llm, stats, prefixes):
    """Check the actual BF16 scatter on a small group and exercise mixed replay."""
    from vllm import SamplingParams

    group = sorted(prefixes.values(), key=len)
    group = [group[i] for i in sorted({0, len(group) // 2, len(group) - 1})]
    records = []
    for mode in ("read", "mixed", "cf"):
        reset(llm)
        offset = stats.stat().st_size
        llm.collective_rpc("set_hybrid_check", args=(True, mode == "read"))
        inputs = []
        params = []
        for ids in group:
            inputs.append({"prompt_token_ids": ids + [198]})
            cut = (len(ids) // 32) * 16
            hint = {"end": len(ids), "pending_s": 0, "mode": "cf", "cuts": None}
            if mode == "mixed":
                hint.update(mode="cuts", cuts=[len(ids)] * 12 + [cut] * 16 + [0] * 12)
            params.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=1,
                    extra_args={"kv_transfer_params": {"lore_join": hint}},
                )
            )
        responses = llm.generate(inputs, params, use_tqdm=False)
        if len(responses) != len(group):
            raise RuntimeError("Incomplete warmup")
        result = telemetry(stats, offset)
        if (
            result["verified_layer_tokens"] != result["loaded_layer_tokens"]
            or (mode == "read" and not result["loaded_layer_tokens"])
            or (
                mode == "mixed"
                and not min(result["recomputed_layer_tokens"], result["loaded_layer_tokens"])
            )
        ):
            raise RuntimeError("BF16 page check did not cover the requested paths")
        records.append(result)
    llm.collective_rpc("set_hybrid_check", args=(False, False))
    reset(llm)
    return records


def identity(args, packages, shards, summary):
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("One assigned CUDA GPU is required")
    props = torch.cuda.get_device_properties(0)
    root = Path(__file__).resolve().parents[2]
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "benchmarks"], cwd=root
    ):
        raise RuntimeError("Use a clean checkout for measured code")
    return {
        "inputs": summary,
        "commit": rev,
        "packages": packages,
        "engine": engine_options(args),
        "runtime": runtime_identity(),
        "weight_offload_diagnostic": args.cpu_offload_gb > 0,
        "gpu": props.name,
        "uuid": str(props.uuid),
        "device": os.stat(args.work).st_dev,
        "cuda": torch.version.cuda,
        "weight_files": [
            [k, (args.model / k).stat().st_size, (args.model / k).stat().st_mtime_ns]
            for k in shards
        ],
    }


def execute(args, prompts, queries, truth, prefixes, summary):
    configure()
    packages, shards = check(args, summary, require_weights=True)
    cpu = read(args.work / "cpu.json")
    if cpu["inputs"] != summary:
        raise RuntimeError("Replay the requested subset in a fresh work directory")
    env = identity(args, packages, shards, summary)
    run_id = digest(env)
    store = args.work / "kv"
    calibration = args.work / "calibration.json"
    build_file = args.work / "store.json"
    if args.action == "calibrate":
        if store.exists() or calibration.exists():
            raise RuntimeError("Use a fresh work directory for a new calibration")
        measurements = calibrate(engine(args))
        write(calibration, dict(environment=env, **measurements))
        return
    cal = read(calibration)
    if cal["environment"] != env:
        raise ValueError("Calibration environment changed")
    if args.action == "build":
        if build_file.exists():
            raise RuntimeError("Store already built")
        rate = build(args, store, prefixes)
        write(build_file, {"run_id": run_id, "rate": rate, "calibration": digest(cal)})
        return
    files = validate(store, prefixes)
    rate = read(store / ".rate.json")
    if read(build_file) != {"run_id": run_id, "rate": rate, "calibration": digest(cal)}:
        raise RuntimeError("Profile, code or store changed")
    bps = 1e9 * min(rate["GBps"], rate["one_document"]["GBps"])
    p = Profile(round(cal["a1_ms"] * 1e12), round(cal["a2_ms"] * 1e12), round(163840e15 / bps))
    from .report import ledger, summarize

    folder = args.work / args.mode / args.tag
    folder.mkdir(parents=True, exist_ok=True)
    groups = {q: arms(args, q) for q in queries}
    config = {
        "environment": env,
        "profile": vars(p),
        "mode": args.mode,
        "arms": groups,
        "trials": args.trials,
        "resume_us": args.resume_us,
        "reference": {q: cpu["queries"][q]["cf"]["support_sha256"] for q in queries},
    }
    manifest = folder / "config.json"
    if manifest.exists() and read(manifest) != config:
        raise RuntimeError("Configuration differs from recorded run, use a new tag")
    write(manifest, config)
    stats = folder / "worker.jsonl"
    stats.touch(exist_ok=True)
    llm = engine(args, store, p, stats)
    write(folder / "audit.json", audit(llm, stats, prefixes))
    for q, t, name, path in ledger(folder, config):
        if path.is_file():
            continue
        query = queries[q]
        labels = Labels(query.spec, truth) if truth is not None else None
        infer = Inference(llm, prompts, query, p, labels)
        reset(llm)
        for f in files:
            advise(f)
        offset = stats.stat().st_size
        start = time.perf_counter()
        ex = Executor(query, p, ARMS[name], infer, resume_us=args.resume_us)
        result = ex.run()
        seconds = time.perf_counter() - start - result["evidence_s"]
        worker = telemetry(stats, offset)
        if (
            worker["resume_checked"] != result["resumes"]
            or sum(result["calls"].values()) != infer.stats["generations"]
        ):
            raise RuntimeError("Incomplete resume or inference accounting")
        write(path.with_suffix(".trace.json"), {"waves": ex.plans, "generate": infer.events})
        write(
            path,
            dict(
                query=q,
                trial=t,
                arm=name,
                config_sha256=digest(config),
                seconds=seconds,
                dispatch_sha256=infer.dispatch.hexdigest(),
                inference=dict(infer.stats),
                worker=worker,
                **result,
            ),
        )
        print(q, t, name, seconds, result["pairs"], result["rows"], flush=True)
    summarize(folder)
