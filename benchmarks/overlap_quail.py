"""Profile and measure the native Quail StageExecutor on QUAIL-B RUNS-1.

Use a fresh output directory per launch and the integration patch in
integrations/quail_stage. Never substitute vLLM calibration for Quail.
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from benchmarks.hybrid_environment import digest, environment
from benchmarks.hybrid_quail import Filter, Prompts, documents, run_query
from benchmarks.run_hybrid import advise, data_for, read_bytes, read_profile, save
from lore.config import primary_policy_env
from lore.core import kv_overlap, kv_store


def configure(args):
    import _quail_native
    import quail

    args.suite = "quailb"
    args.mode = "lore"
    args.queries = ["RUNS-1"]
    args.groups = ["RUNS"]
    args.batch_size = args.preview
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(primary_policy_env())
    os.environ.update(
        QUAIL_KV_ARENA_GB=str(args.arena_gb),
        QUAIL_ATTN_BATCH_INVARIANT="1",
        QUAIL_KV_CALIBRATION=str(args.out / "calibration"),
        QUAIL_KV_COLUMNAR="0",
        QUAIL_KV_CODEC="bf16e8",
        QUAIL_FORCE_PAGED="1",
        QUAIL_KV_TRACE_PLAN="1",
        QUAIL_KV_ASYNC_DUMP="0",
        QUAIL_KV_STREAM_DUMP="1",
        QUAIL_KV_PINNED_GB=str((4 << 30) / 1e9),
    )
    for k in ("STORE", "DUMP", "A1_MS", "OVERLAP_PATH"):
        if kv_store._env("QUAIL_KV_" + k):
            raise RuntimeError("Remove inherited KV setting " + k)
    args.store.mkdir(parents=True, exist_ok=True)
    env = environment(args)
    env["engine"] = "quail.StageExecutor"
    env["codecs"] = ["bf16e8"]
    root = Path(quail.__file__).parent
    paths = [*root.rglob("*.py"), Path(__file__), *Path(_quail_native.__file__).parent.glob("*.so")]
    for p in paths:
        env["sources"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    env_id = digest(env)
    save(args.out / "environment.json", {"id": env_id, "environment": env})
    return env_id


class Native:
    def __init__(self, args, prompts):
        from quail.backends.base import GpuContext
        from quail.backends.quail.executor.model_loading import full_output_head
        from quail.backends.quail.worker import LoadedGpu
        from quail.specs import DEVICES, MODELS

        name = "qwen3-14b-bf16"
        ctx = GpuContext(
            model=MODELS[name],
            device=DEVICES["h100-pcie"],
            gpu_index=0,
            gpus=1,
            query_settings=None,
        )
        # Only the worker registration callback is unused in single-process mode.
        backend = SimpleNamespace(
            start=lambda _: SimpleNamespace(bind_loaded_model=lambda **kw: None)
        )
        self.gpu = LoadedGpu(backend, ctx, answer_token_ids=prompts.choices, model_path=args.model)
        self.gpu.pipeline.model_name = name
        self.head = full_output_head(self.gpu.model)
        self.prompts = prompts
        self.args = args
        self.files = []

    def reset(self, mode):
        for key in list(self.gpu.arena.resident_keys()):
            self.gpu.arena.free_key(key)
        self.gpu.arena.reset_stats()
        gc.collect()
        kv_store.release_upload_buffer()
        torch.cuda.empty_cache()
        for k in ("QUAIL_KV_STORE", "QUAIL_KV_DUMP"):
            os.environ.pop(k, None)
        if mode == "dump":
            os.environ["QUAIL_KV_DUMP"] = str(self.args.store)
        elif mode != "recompute":
            os.environ["QUAIL_KV_STORE"] = str(self.args.store)
            for p in self.files:
                advise(p)
        # Exercise the production default with no override on the automatic arm.
        if mode == "all":
            os.environ["LORE_KV_OVERLAP"] = "all"
        else:
            os.environ.pop("LORE_KV_OVERLAP", None)
        if mode in kv_overlap.MODES and kv_overlap.mode() != mode:
            raise RuntimeError("Unexpected Quail scheduling mode")
        torch.cuda.synchronize()

    @torch.inference_mode()
    def infer(self, prefixes, suffix):
        from quail.backends.quail.executor.readout import AsyncLabelLogprobs
        from quail.backends.quail.executor.stage_executor import StageExecutor
        from quail.backends.quail.executor.stages import Stage

        readout = AsyncLabelLogprobs(
            torch, F, self.head, self.prompts.choices, rows=1, normalize=False
        )
        stage = Stage(suffixes=[suffix], single=True, readout=readout, label="RUNS-1")
        stats = {}
        ex = StageExecutor(
            torch,
            self.gpu.arena,
            self.gpu.pipeline,
            [stage],
            prefixes,
            budget=self.args.chunk,
            paged=True,
            stats=stats,
            summary=False,
        )
        answers, _, _ = ex.run()
        torch.cuda.synchronize()
        scores = np.asarray([answers[0][i] for i in range(len(prefixes))])
        if not np.isfinite(scores).all():
            raise ValueError("Missing Quail logits")
        self.kv = stats["kv_store"]
        return [
            self.prompts.choices[int(x)] in self.prompts.true
            for x in scores.reshape(len(prefixes), -1).argmax(axis=1)
        ]


def main(args):
    env_id = configure(args)
    specs, tables, _, _ = data_for(args)
    spec = specs["RUNS-1"]
    docs = documents(spec, tables)
    prompts = Prompts(AutoTokenizer.from_pretrained(args.model))
    prefixes = []
    suffix = []

    def prepare(op, keys):
        if not isinstance(op, Filter) or prefixes:
            raise ValueError("Expected a single filter")
        for (key,) in keys:
            doc = docs[op.relation][str(key)]
            prefix = prompts.prefix(doc)
            tail = prompts.request(op, doc)["prompt_token_ids"][len(prefix) :]
            if not suffix:
                suffix.extend(tail)
            if suffix != tail:
                raise ValueError("Different filter suffixes")
            prefixes.append(prefix)
        return [False] * len(keys)

    run_query(spec, tables, None, prepare)
    print("Tokens", list(map(len, prefixes)), len(suffix), flush=True)
    native = Native(args, prompts)
    print("Loaded", flush=True)
    native.reset("recompute")
    native.infer([prefixes[0][:8192]], suffix)
    print("Warmed", flush=True)
    os.environ.update(QUAIL_KV_PROFILE="1", QUAIL_KV_PLAN="all")
    native.reset("dump")
    native.infer(prefixes, suffix)
    native.files = sorted(args.store.glob("*.qkv"))
    print("Dumped", len(native.files), flush=True)
    if len(native.files) != len(prefixes):
        raise RuntimeError("Incomplete native KV store")
    for path in native.files:
        info = json.loads(path.with_suffix(".meta").read_text())
        if path.stat().st_size != info["bytes"] or info["name"] != path.name:
            raise ValueError(f"Invalid KV record {path}")
        advise(path, sync=True)
    kv_store.write_store_manifest(str(args.store))
    if args.wait:
        print("Waiting for isolated NVMe access", flush=True)
        while not args.wait.exists():
            time.sleep(2)
    rate = read_profile(native.files)
    save(args.store / ".rate.json", rate)
    # Fit prefill and restore against the same immutable manifest and disk probe.
    os.environ.update(
        QUAIL_KV_PROFILE_STORE=str(args.store),
        QUAIL_KV_SSD_PROFILE=str(args.store / ".rate.json"),
    )
    # Short passes first, so CPU launch time is not polluted by a full GPU queue.
    native.reset("recompute")
    original_chunk = args.chunk
    args.chunk = min(320, original_chunk)
    try:
        native.infer([prefixes[0][:1536]], suffix)
    finally:
        args.chunk = original_chunk
    native.reset("recompute")
    native.infer([p[:n] for p, n in zip(prefixes, [2048, 4096, 8192, 16384, 20480, 24576])], suffix)
    config = json.loads((Path(args.model) / "config.json").read_text())
    hw = kv_store.profile_hardware_capabilities(
        torch,
        str(args.store),
        hidden_dim=config["hidden_size"],
        intermediate_dim=config["intermediate_size"],
    )
    print("Profiled prefill", hw, kv_store.measured(), flush=True)
    native.reset("all")
    native.infer(prefixes, suffix)
    print("Load calibration", native.kv["loaded_documents"], kv_store.measured(), flush=True)
    if native.kv["loaded_documents"] != len(prefixes):
        raise RuntimeError("Incomplete restore calibration")
    os.environ.update(
        QUAIL_KV_PROFILE="0", QUAIL_KV_REQUIRE_PROFILE="1", QUAIL_KV_PLAN="calibrated"
    )
    kv_store.require_profile()
    profile = {
        "environment": env_id,
        "fit": kv_store.measured(),
        "rate": rate,
        "hardware": hw,
        "prefix_tokens": list(map(len, prefixes)),
        "suffix_tokens": len(suffix),
        "payload_bytes": [p.stat().st_size for p in native.files],
        "calibration_load": native.kv,
    }
    save(args.out / "profile.json", profile)
    profile_id = digest(profile)
    print("Start measured series", flush=True)
    for i in range(args.rounds + 1):
        modes = kv_overlap.MODES
        offset = i % len(modes)
        for mode in (("recompute",) if not i else ()) + modes[offset:] + modes[:offset]:
            native.reset(mode)
            before = read_bytes(args.store)
            started = time.time()
            row = run_query(spec, tables, None, lambda op, keys: native.infer(prefixes, suffix))
            io = {k: v - before.get(k, 0) for k, v in read_bytes(args.store).items()}
            row.update(
                mode="quail",
                overlap_round=i,
                overlap_mode=mode,
                profile_sha256=profile_id,
                started=started,
                io=io,
                kv=native.kv,
            )
            save(args.out / "overlap" / str(i) / mode / "RUNS-1.json", row)
            print(
                i,
                mode,
                row["query_s"],
                native.kv["loaded_documents"],
                native.kv["uploaded_documents"],
                row["answers_sha256"],
                flush=True,
            )
            if mode == "all" and native.kv["loaded_documents"] != len(prefixes):
                raise RuntimeError("Load All was not executed fully")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    for name in ("data", "out", "store"):
        ap.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--preview", type=int, default=16)
    ap.add_argument("--arena-gb", type=int, default=35)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--wait", type=Path)
    main(ap.parse_args())
