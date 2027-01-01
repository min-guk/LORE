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
from importlib.metadata import version
from pathlib import Path

from lore.core import kv_store
from lore.integrations.conditional_joins import ARMS, Executor, batches
from lore.planner.workload.conditional import Profile
from lore.vllm.conditional import ENGINE, join_engine_options
from lore.vllm.conditional.inference import Inference

from .calibration import advise, calibrate, document_profile, read_profile, reset
from .experiment import (
    MODEL_LAYERS,
    MODEL_SPEC,
    SMALL_SPEC,
    Labels,
    arms,
    audit_modes,
    digest,
    write,
)

COMPONENTS = {
    "config.json": "e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a",
    "model.safetensors.index.json": "62d7ad35757bae5e7baa452cb1483178b7daa50e869e923226b8da10871f7ebc",
}
SMALL_COMPONENTS = {
    "config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
    "model.safetensors.index.json": "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2",
}


def read(path):
    return json.loads(path.read_bytes())


def check(args, summary, *, require_weights):
    expected = {MODEL_SPEC: COMPONENTS, SMALL_SPEC: SMALL_COMPONENTS}[args.spec]
    for file, sha in expected.items():
        if hashlib.sha256((args.model / file).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected {args.spec} component {file}")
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


def configure(spec=MODEL_SPEC):
    check_allocator()
    # Ignore any inherited store, cache routing, telemetry and codec settings.
    for k in list(os.environ):
        if k.startswith(("LORE_", "QUAIL_KV_", "QUAIL_VLLM_")):
            del os.environ[k]
    os.environ.update(
        QUAIL_VLLM_MODEL_SPEC=spec,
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
            QUAIL_KV_STORE=str(store),
            QUAIL_KV_STATS=str(stats),
            QUAIL_KV_SSD_PROFILE=str(store / ".rate.json"),
        )
        options.update(join_engine_options(profile))
    return LLM(model=str(args.model.resolve()), **options)


def validate(store, prefixes, layers=40):
    from lore.vllm.conditional.io import raw_layout

    files = sorted(store.glob("*.qkv"))
    if set(prefixes) != {p.stem for p in files}:
        raise RuntimeError("Store keys differ from selected queries")
    for path in files:
        meta = read(path.with_suffix(".meta"))
        with path.open("rb") as stream:
            n, shape = raw_layout(stream)
        if (
            shape != (layers, 8, 128)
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
    files = validate(store, prefixes, MODEL_LAYERS[args.spec])
    kv_store.write_store_manifest(str(store))
    for f in files:
        advise(f, sync=True)
    rate = read_profile(files)
    rate["one_document"] = document_profile(files)
    write(store / ".rate.json", rate)
    return rate


def telemetry(stats, offset, layers=40):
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
        != layers * totals["external_tokens"]
    ):
        raise RuntimeError("Missing or inconsistent connector telemetry")
    return dict(totals)


def audit(llm, stats, prefixes, groups, layers=40):
    """Check the actual BF16 scatter on a small group and exercise mixed replay."""
    from vllm import SamplingParams

    group = sorted(prefixes.values(), key=len)
    group = [group[i] for i in sorted({0, len(group) // 2, len(group) - 1})]
    records = []
    for mode in audit_modes(groups):
        reset(llm)
        offset = stats.stat().st_size
        llm.collective_rpc("set_join_check", args=(True, mode == "read"))
        inputs = []
        params = []
        for ids in group:
            inputs.append({"prompt_token_ids": ids + [198]})
            cut = (len(ids) // 32) * 16
            hint = {"end": len(ids), "pending_s": 0, "mode": "cf", "cuts": None}
            if mode == "read":
                hint.update(mode="cuts", cuts=[0] * layers)
            elif mode == "mixed":
                hint.update(mode="cuts", cuts=[len(ids)] * 12 + [cut] * (layers - 24) + [0] * 12)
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
        result = telemetry(stats, offset, layers)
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
    llm.collective_rpc("set_join_check", args=(False, False))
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
    configure(args.spec)
    layers = MODEL_LAYERS[args.spec]
    packages, shards = check(args, summary, require_weights=True)
    reference = {}
    if args.action == "run" and args.mode == "controlled":
        cpu = read(args.work / "cpu.json")
        if cpu["inputs"] != summary or truth is None:
            raise RuntimeError("Replay the controlled subset before measuring it")
        reference = {q: cpu["queries"][q]["cf"]["support_sha256"] for q in queries}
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
    files = validate(store, prefixes, MODEL_LAYERS[args.spec])
    rate = read(store / ".rate.json")
    if read(build_file) != {"run_id": run_id, "rate": rate, "calibration": digest(cal)}:
        raise RuntimeError("Profile, code or store changed")
    bps = 1e9 * min(rate["GBps"], rate["one_document"]["GBps"])
    p = Profile(
        round(cal["a1_ms"] * 1e12),
        round(cal["a2_ms"] * 1e12),
        round(layers * 4096e15 / bps),
        layers=layers,
    )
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
        "reference": reference,
    }
    manifest = folder / "config.json"
    if manifest.exists() and read(manifest) != config:
        raise RuntimeError("Configuration differs from recorded run, use a new tag")
    write(manifest, config)
    stats = folder / "worker.jsonl"
    stats.touch(exist_ok=True)
    llm = engine(args, store, p, stats)
    write(folder / "audit.json", audit(llm, stats, prefixes, groups, layers))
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
        ex = Executor(query, p, infer, arm=ARMS[name], resume_us=args.resume_us)
        result = ex.run()
        seconds = time.perf_counter() - start - result["evidence_s"]
        worker = telemetry(stats, offset, layers)
        if not worker.get(ARMS[name].mode + "_steps") or any(
            worker.get(m + "_steps") for m in ("cf", "cuts", "stats") if m != ARMS[name].mode
        ):
            raise RuntimeError("Worker did not execute the selected restore policy")
        if (
            worker["resume_checked"] != result["resumes"]
            or sum(result["calls"].values()) != infer.stats["generations"]
        ):
            raise RuntimeError("Incomplete resume or inference accounting")
        # Keep the actual participating ID pairs outside the timed interval.
        # Equal row counts can conceal different answers in live inference.
        support = [sorted(pairs) for pairs in ex.factors.values()]
        if hashlib.sha256(json.dumps(support).encode()).hexdigest() != result["support_sha256"]:
            raise RuntimeError("The output ID factors changed during capture")
        write(
            path.with_suffix(".trace.json"),
            {"waves": ex.plans, "generate": infer.events, "support": support},
        )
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
