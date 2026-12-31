"""Untimed EComm-Q13 attribution. Change co-batched requests, keeping the target fixed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import closing
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.hybrid_environment import FIELDS, digest, ensure
from benchmarks.run_hybrid import reset, save


def install_trace(worker):
    """Collect the real scheduler inputs, including chunked prefill, in the worker."""
    runner = worker.model_runner
    original = runner.execute_model
    worker.probe_steps = []

    def traced(scheduler_output, *args, **kwargs):
        row = {str(k): int(n) for k, n in scheduler_output.num_scheduled_tokens.items()}
        if row:
            worker.probe_steps.append(row)
        return original(scheduler_output, *args, **kwargs)

    runner.execute_model = traced


def drain_trace(worker):
    rows = worker.probe_steps
    worker.probe_steps = []
    return rows


class BatchTraceExtension:
    """Expose named worker RPCs without serializing Python callbacks over IPC."""

    def install_batch_trace(self):
        install_trace(self)

    def drain_batch_trace(self):
        return drain_trace(self)


def target_steps(rows, rid):
    out = []
    for step in rows:
        # The V1 scheduler can add a random suffix to each public request ID.
        keys = [k for k in step if k == rid or k.startswith(rid + "-")]
        if len(keys) > 1:
            raise ValueError("Ambiguous scheduler request ID")
        if keys:
            out.append(
                {"requests": len(step), "tokens": sum(step.values()), "target": step[keys[0]]}
            )
    return out


def targets(root):
    a, b = [json.loads((root / m / "EComm-Q13.json").read_text()) for m in ("recompute", "lore")]
    if a["profile_sha256"] != b["profile_sha256"] or a["corpus_sha256"] != b["corpus_sha256"]:
        raise ValueError("Incompatible measurements")
    different = sorted(set(a["filter_ids"]) ^ set(b["filter_ids"]))
    for mode in ("recompute", "lore"):
        replay = root / mode / "filter_replay.json"
        if replay.is_file():
            result = json.loads(replay.read_text())
            different.extend(sorted(set(result["rows"]) ^ set(a["filter_ids"])))
    scores = json.loads((root / "recompute" / "filter_replay.json").read_text())["scores"]
    nearest = sorted(
        scores,
        key=lambda pid: (
            abs(scores[pid]["true_minus_false"])
            if scores[pid]["true_minus_false"] is not None
            else float("inf")
        ),
    )
    return list(dict.fromkeys(different + nearest[:3])), scores


def probe(be, args, directory):
    from benchmarks.multimodal.sembench_all55 import SemBenchLoader, execute_sembench_query
    from lore.runtime.multimodal import LORESemanticRuntime

    loader = SemBenchLoader(str(args.data))
    corpus = loader.load_ecomm()
    rows = corpus["rows"]
    ids, reference = targets(args.out)
    by_id = {row["id"]: row for row in rows}
    assert len(by_id) == len(rows) and set(by_id) == set(reference)
    others = [row for row in rows if row["id"] not in ids]
    runtime = LORESemanticRuntime(be)
    llm = be.llm
    llm.collective_rpc("install_batch_trace")
    generate = llm.generate
    yes, no = (be.tokenizer.encode(t, add_special_tokens=False)[0] for t in ("TRUE", "FALSE"))
    records = []
    observations = {}

    def score(prompts, params, **kwargs):
        params.logprob_token_ids = [yes, no]
        res = generate(prompts, params, **kwargs)
        [steps] = llm.collective_rpc("drain_batch_trace")
        for row, item in zip(corpus["rows"], res, strict=True):
            pid = row["id"]
            if pid not in ids:
                continue
            seq = item.outputs[0]
            first = seq.logprobs[0]
            margin = first[yes].logprob - first[no].logprob
            h = hashlib.sha256(np.asarray(item.prompt_token_ids, dtype="<i4").tobytes()).hexdigest()
            if h != reference[pid]["prompt_sha256"]:
                raise ValueError(f"Prompt changed for {pid}")
            observations[pid] = {
                "answer": seq.text.strip(),
                "true_minus_false": margin if np.isfinite(margin) else None,
                "cached": item.num_cached_tokens,
                "prompt_tokens": len(item.prompt_token_ids),
                "prompt_sha256": h,
                "steps": target_steps(steps, str(item.request_id)),
            }
        return res

    llm.generate = score

    def run(batch, name, prime=()):
        corpus["rows"] = batch
        observations.clear()
        reset(be, True)
        if prime:
            from vllm import SamplingParams

            prefixes = [
                be._render_prompt_and_mm(corpus["both_docs"][r["id"]], "", materialize_only=True)
                for r in prime
            ]
            generate(prefixes, SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
            llm.collective_rpc("drain_batch_trace")
        result = execute_sembench_query(runtime, loader, "EComm-Q13", include_rows=True)
        record = {
            "case": name,
            "batch": len(batch),
            "submitted_ids": [row["id"] for row in batch],
            "loaded": result["kv_stats"].get("loaded_tokens"),
            "rows": result["output_rows"],
            "targets": dict(observations),
        }
        records.append(record)
        print(
            "PROBE",
            name,
            len(batch),
            [(p, x["answer"], x["true_minus_false"], x["cached"]) for p, x in observations.items()],
            flush=True,
        )
        save(
            directory / (args.mode + ("_pairs" if args.burst_pairs else "") + ".json"),
            {
                "kind": "untimed",
                "profile_sha256": args.profile_id,
                "query": "EComm-Q13",
                "mode": args.mode,
                "targets": ids,
                "cases": records,
            },
        )

    focus = [by_id[p] for p in ids]
    if args.burst_pairs:
        # Hold all product IDs and their order fixed. Alternate the arrival
        # pattern to avoid consistently measuring one pattern second.
        batch = others[: 32 - len(ids)] + focus
        if len(batch) != 32:
            raise ValueError("Too many target rows in controlled batch")
        for pair in range(args.burst_pairs):
            for burst in (False, True) if pair % 2 == 0 else (True, False):
                be.legacy_wave_buffering = burst
                run(batch, f"pair-{pair}-" + ("burst" if burst else "normal"))
        be.legacy_wave_buffering = False
        return
    for pid in ids:
        run([by_id[pid]], "single-" + pid)
    # Keep the same leading context for every target within a sweep.
    for n in sorted({len(ids), 4, 6, 8, 12, 16, 24, 32}):
        if n >= len(ids):
            run(focus + others[: n - len(ids)], f"leading-{n}")
    for n in (4, 8, 16, 32):
        if n >= len(ids):
            run(others[: n - len(ids)] + focus, f"trailing-{n}")
    run(rows, "full")
    if args.mode == "recompute":
        for pid in ids:
            row = by_id[pid]
            for n in (1, 2, 4, 8):
                run([row], f"apc-{pid}-{n}", others[: n - 1] + [row])
    for pid in ids:
        run([by_id[pid]], "repeat-" + pid)
    if args.mode == "lore":
        # Image preprocessing can let the GPU drain every request before
        # the next one arrives. Also release prepared requests together.
        # No wave hint is passed to the planner or to the engine.
        be.legacy_wave_buffering = True
        try:
            for n in (4, 8, 16, 32):
                if n >= len(ids):
                    run(others[: n - len(ids)] + focus, f"burst-{n}")
        finally:
            be.legacy_wave_buffering = False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["recompute", "lore", "load_all"], required=True)
    ap.add_argument("--model", required=True)
    for name in ("out", "data", "store"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--profile-root", type=Path)
    ap.add_argument("--burst-pairs", type=int, default=0)
    args = ap.parse_args()
    if args.burst_pairs < 0:
        ap.error("--burst-pairs must be nonnegative")
    args.suite = "sembench"
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_USE_FLASHINFER_SAMPLER="0")
    bundle = ensure(args)
    args.profile_id = digest(bundle)
    if args.profile_id != json.loads((args.out / "config.json").read_text())["profile_sha256"]:
        raise RuntimeError("Re-run the benchmark under the current environment")
    from lore.config import primary_policy_env
    from lore.runtime.multimodal import VLLMMultimodalBackend

    directory = args.out / "batch_probe"
    directory.mkdir(exist_ok=True)
    codec = "bf16" if args.mode == "recompute" else "bf16e8"
    store = args.store / args.profile_id / codec
    os.environ.update(
        QUAIL_KV_CODEC=codec,
        LORE_KV_CODEC=codec,
        LORE_KV_BF16_ONLY="1",
        QUAIL_KV_STATS=str(directory / (args.mode + ".jsonl")),
        QUAIL_KV_ASYNC_DUMP="0",
        QUAIL_KV_STREAM_DUMP="1",
        QUAIL_KV_DIRECT="0",
        QUAIL_KV_PLAN="all",
        QUAIL_LORE_JOIN_FLIP="0",
        QUAIL_JOIN_LONGER_FIRST="0",
    )
    if args.mode != "recompute":
        info = json.loads((args.out / "materialize_lore" / "store.json").read_text())
        if (
            info["codec"] != codec
            or info["profile_sha256"] != args.profile_id
            or json.loads((store / ".rate.json").read_text()) != info["rate"]
        ):
            raise RuntimeError("Incompatible compressed store")
        if "LORE_KV_SHARD_DIRS" in os.environ:
            os.environ["LORE_KV_SHARD_DIRS"] = os.pathsep.join(
                str(Path(d) / args.profile_id / codec)
                for d in os.environ["LORE_KV_SHARD_DIRS"].split(os.pathsep)
            )
        if args.mode == "lore":
            os.environ.update(primary_policy_env())
            os.environ.update(LORE_KV_PLAN="calibrated", QUAIL_KV_REQUIRE_PROFILE="1")
    for name in FIELDS:
        key = "QUAIL_KV_" + name
        os.environ[key] = os.environ["LORE_KV_" + name] = str(
            bundle["measurements"]["profiles"][codec][key]
        )
    import vllm

    # Install a worker extension only in this dedicated diagnostic process.
    factory = partial(
        vllm.LLM, worker_extension_cls="benchmarks.probe_sembench_batch.BatchTraceExtension"
    )
    with patch.object(vllm, "LLM", factory):
        backend = VLLMMultimodalBackend(
            model_name=args.model,
            mode=args.mode,
            benchmark_flash=True,
            gpu_memory_utilization=0.80,
            store_dir=str(store) if args.mode != "recompute" else None,
        )
    with closing(backend) as be:
        probe(be, args, directory)


if __name__ == "__main__":
    main()
