"""Run one isolated vLLM baseline process, with atomic per-query checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from lore.vllm.hybrid_variants import TILED, VARIANTS


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def reset(be, mm):
    if not be.llm.reset_prefix_cache(reset_connector=True):
        raise RuntimeError("vLLM could not clear the prefix cache")
    if mm:
        be.llm.reset_mm_cache()


def count_generations(llm):
    """Count actual vLLM input and output IDs, including expanded media placeholders."""
    generate = llm.generate
    totals = {}

    def counted(*args, **kwargs):
        outputs = generate(*args, **kwargs)
        for result in outputs:
            prompt = len(result.prompt_token_ids)
            generated = sum(len(seq.token_ids) for seq in result.outputs)
            cached = result.num_cached_tokens
            counts = {
                "requests": 1,
                "prompt": prompt,
                "generated": generated,
                "cached": cached if cached is not None and 0 <= cached <= prompt else 0,
                "unknown_cached": int(cached is None or not 0 <= cached <= prompt),
            }
            for key, n in counts.items():
                totals[key] = totals.get(key, 0) + n
        return outputs

    llm.generate = counted
    return totals


def calibrate(be):
    """Estimate full-model prefill milliseconds from uncached, packed inputs."""
    from vllm import SamplingParams

    samples = []
    params = SamplingParams(temperature=0, max_tokens=1)
    for n in (512, 256, 512, 1024, 2048, 4096, 8192, 16384):
        batch = min(16, max(1, 8192 // n))
        prompts = [{"prompt_token_ids": [500 + i] * n} for i in range(batch)]
        times = []
        for _ in range(3):
            reset(be, False)
            start = time.perf_counter()
            out = be.llm.generate(prompts, params, use_tqdm=False)
            times.append((time.perf_counter() - start) * 1000 / batch)
            if len(out) != batch or any(x.num_cached_tokens for x in out):
                raise RuntimeError("Unexpected prefix hit during calibration")
        samples.append({"length": n, "batch": batch, "ms": times})
    x = np.array([s["length"] for s in samples[1:]], dtype=float)
    y = np.array([statistics.median(s["ms"]) for s in samples[1:]])
    a1, a2 = np.linalg.lstsq(np.stack((x, x * x), axis=1), y, rcond=None)[0]
    if a2 < 0:
        a1, a2 = (x @ y) / (x @ x), 0.0
    if a1 <= 0:
        raise ValueError("Invalid calibration")
    return {"a1_ms": float(a1), "a2_ms": float(a2), "samples": samples}


def advise(path, sync=False):
    with path.open("rb", buffering=0) as f:
        if sync:
            os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def read_profile(files):
    """Probe only our own store. Logical buffered read rate, per host."""
    probes = []
    size = 0
    for path in files:
        n = min(path.stat().st_size, 32 << 20)
        probes.append((path, n))
        size += n
        if size >= 1 << 30:
            break

    def read(item):
        path, n = item
        with path.open("rb", buffering=0) as f:
            if len(f.read(n)) != n:
                raise OSError(f"Short probe read from {path}")

    seconds = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(3):
            list(pool.map(advise, [p for p, n in probes]))
            start = time.perf_counter()
            list(pool.map(read, probes))
            seconds.append(time.perf_counter() - start)
    return {"GBps": size / statistics.median(seconds) / 1e9, "bytes": size, "seconds": seconds}


def _device_rates(trace, devices):
    """Per-device throughput over the union of concurrent reads on that device."""
    from collections import defaultdict

    windows = defaultdict(list)
    for event in trace:
        start = event["start_s"]
        device = devices[event["queue_index"]]
        windows[device].append((start, start + event["duration_s"], event["bytes"]))
    result = {}
    for device, spans in windows.items():
        active = total = 0
        last = min(spans)[0]
        for start, end, size in sorted(spans):
            active += max(0.0, end - max(start, last))
            total += size
            last = max(last, end)
        if active > 0:
            result[device] = total / active
    return result


def _lore_probe_files(files):
    """Cover devices first, then span the remaining document sizes."""
    rows = sorted(((p, p.stat()) for p in files), key=lambda row: -row[1].st_size)
    first = {}
    for i, (_, info) in enumerate(rows):
        first.setdefault(info.st_dev, i)
    # Keep at least one complete file per drive within the 64-event trace.
    count = min(len(rows), 64, max(len(first), (24 << 30) // rows[0][1].st_size))
    chosen = set(list(first.values())[:count])
    remaining = [i for i in range(len(rows)) if i not in chosen]
    extra = count - len(chosen)
    for i in range(extra):
        chosen.add(remaining[(i + 1) * len(remaining) // extra - 1])
    return [rows[i][0] for i in sorted(chosen)]


def lore_read_profile(files):
    """Profile complete compressed documents through the production host reader.

    The planner adds DMA and buffer stalls separately. Drain every completed
    slot immediately, charging only the union of active reader intervals.
    """
    import torch

    from lore.core import kv_store
    from lore.core.types import scoped_lore_env

    sample = _lore_probe_files(files)
    count = len(sample)
    store = sample[0].parent
    plan = [(i, str(path)) for i, path in enumerate(sample)]
    total = sum(path.stat().st_size for path in sample)
    devices = [str(path.stat().st_dev) for path in sample]
    seconds, gaps, physical, rates = [], [], [], []
    with scoped_lore_env({"LORE_KV_UPLOAD_GB": "0"}):
        for _ in range(3):
            for path in sample:
                advise(path)
            before = read_bytes(store)["process_read_bytes"]
            with closing(kv_store.LocalSource(str(store))) as source, closing(
                kv_store.Prefetcher(torch, plan, source, planned=count, persistent=True)
            ) as reader:
                pending = set(range(count))
                while pending:
                    ready = reader.wait_ready(pending, block=True)
                    if not ready:
                        raise RuntimeError("LORE storage probe ended before all documents arrived")
                    for anchor in ready:
                        slot = reader.take(anchor)[-1]
                        reader.release(slot, None)
                        pending.remove(anchor)
                if reader.read_bytes != total or len(reader.read_intervals) != count:
                    raise RuntimeError("Incomplete LORE storage calibration")
                gap = reader.read_gap_seconds()
                start = min(a for a, _ in reader.read_intervals)
                end = max(b for _, b in reader.read_intervals)
                seconds.append(end - start - gap)
                gaps.append(gap)
                readers = reader.num_readers
                pinned = reader.pool.capacity
                rates.append(_device_rates(reader.read_trace, devices))
            physical.append(read_bytes(store)["process_read_bytes"] - before)
    return {
        "GBps": total / statistics.median(seconds) / 1e9,
        "bytes": total,
        "seconds": seconds,
        "gap_s": gaps,
        "physical_bytes": physical,
        "documents": count,
        "readers": readers,
        "pinned_bytes": pinned,
        "method": "lore_full_documents",
        "device_Bps": {
            dev: statistics.median(r[dev] for r in rates)
            for dev in sorted(set(devices)) if all(dev in r for r in rates)
        },
    }


def document_profile(files):
    """Measure a real partial-layer read on one drive with the connector's request layout."""
    import torch

    from lore.vllm.hybrid_io import Payload, raw_layout

    path = max(files, key=lambda p: p.stat().st_size)
    with path.open("rb", buffering=0) as f:
        tokens, geometry = raw_layout(f)
    end = tokens // 16 * 16
    if end == 0:
        raise ValueError("No restorable document in the store")
    payload = Payload(path, geometry, end)
    layers, h, d = geometry
    start = end // 64 * 16
    # Up to 8 layers per request, as in read_ranges(). Exclude allocation.
    cap = max(32768, 128 * layers) * 4 * h * d
    step = min(8, max(1, cap // ((end - start) * 4 * h * d)))
    jobs = [(i, min(i + step, layers)) for i in range(0, layers, step)]
    size = (end - start) * 4 * h * d * layers
    slots = torch.empty(
        (min(8, len(jobs)), step * (end - start) * 4 * h * d), dtype=torch.uint8, pin_memory=True
    )
    times = []
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(3):
                advise(path)
                t = time.perf_counter()
                for pos in range(0, len(jobs), len(slots)):
                    tasks = [
                        pool.submit(payload.read, slots[j], start, end, i, k)
                        for j, (i, k) in enumerate(jobs[pos : pos + len(slots)])
                    ]
                    for task in tasks:
                        task.result()
                times.append(time.perf_counter() - t)
    finally:
        payload.close()
    return {
        "GBps": size / statistics.median(times) / 1e9,
        "seconds": times,
        "bytes": size,
        "tokens": tokens,
        "begin": start,
        "end": end,
        "depth": step,
    }


def prepare_layouts(files):
    from lore.vllm.hybrid_io import cake_path, pack_cake

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        size = sum(pool.map(pack_cake, files))
    packed = [cake_path(p) for p in files]
    return {
        "layout": "CAKEBF01",
        "files": len(files),
        "fetch_tokens": 128,
        "bytes": size,
        "elapsed_s": time.perf_counter() - start,
        "rate": read_profile(packed),
    }


def build_store(args, be, docs, prompts):
    from vllm import SamplingParams

    from lore.core import kv_store

    t0 = time.perf_counter()
    expected = set()
    audit_originals = []
    if prompts is not None:
        sampling = SamplingParams(temperature=0, max_tokens=1)
        batch = []
        for text in docs:
            ids = prompts.prefix(text)
            prefix = ids[: len(ids) // 16 * 16]
            if not prefix:
                continue
            key = kv_store.key_of(prefix, os.environ["QUAIL_VLLM_MODEL_SPEC"])
            if len(audit_originals) < 6:
                audit_originals.append(key + ".qkv")
            if key in expected:
                continue
            expected.add(key)
            if (args.store / (key + ".meta")).exists() and (args.store / (key + ".qkv")).is_file():
                continue
            batch.append({"prompt_token_ids": ids + [198]})
            if len(batch) >= 64 or sum(len(p["prompt_token_ids"]) for p in batch) >= 32768:
                be.llm.generate(batch, sampling, use_tqdm=False)
                batch = []
                print("KV prefixes", len(expected), flush=True)
        if batch:
            be.llm.generate(batch, sampling, use_tqdm=False)
        be.reset_query_state()
    else:
        for i in range(0, len(docs), 128):
            be.materialize_documents(docs[i : i + 128], dump_lmcache_too=False)
            print("KV media candidates", min(i + 128, len(docs)), flush=True)
    reset(be, prompts is None)
    files = sorted(args.store.glob("*.qkv"))
    if not files or (expected and expected != {p.stem for p in files}):
        raise RuntimeError(
            f"Incomplete store: {len(files)} files, {len(expected)} expected prefixes"
        )
    size = 0
    digest = hashlib.sha256()
    for path in files:
        meta = json.loads(path.with_suffix(".meta").read_bytes())
        if path.stat().st_size != meta["bytes"] or meta["name"] != path.name:
            raise ValueError(f"Corrupt KV store: {path}")
        digest.update(path.name.encode())
        with path.open("rb") as f:
            header = kv_store.parse_header(f.read(kv_store.HEADER_BYTES))
        if header[0] != kv_store.MAGIC or header[5] != kv_store.CODECS[kv_store.codec()]:
            raise ValueError(f"Unexpected codec for {path}")
        size += meta["bytes"]
        advise(path, sync=True)
    kv_store.write_store_manifest(str(args.store))
    rate = lore_read_profile(files) if kv_store.codec() == "bf16e8" else read_profile(files)
    if kv_store.codec() == "bf16":
        rate["one_document"] = document_profile(files)
        if args.defer_cake:
            rate["audit_originals"] = audit_originals
        else:
            rate["cake"] = prepare_layouts(files)
    if os.environ.get("LORE_BUILD_TILES") == "1":
        from lore.vllm.hybrid_tiles import TILE, layout, tile_path

        indices = [layout(path) for path in files]
        tiled = [tile_path(path) for path in files]
        for path in tiled:
            advise(path, sync=True)
        rate["tiles"] = {
            "bytes": sum(item.size for item in indices),
            "index_bytes": sum(p.with_suffix(".tiles.json").stat().st_size for p in tiled),
            "pack_s": sum(item.pack_s for item in indices),
            "tokens_per_tile": TILE,
            "rate": read_profile(tiled),
        }
    save(args.store / ".rate.json", rate)
    return {
        "files": len(files),
        "bytes": size,
        "rate": rate,
        "keys_sha256": digest.hexdigest(),
        "elapsed_s": time.perf_counter() - t0,
    }


def telemetry(stats, offset, mode):
    if not stats.exists():
        return {}
    with stats.open() as f:
        f.seek(offset)
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        return {}
    if mode not in ("cake", "cacheflow"):
        return records[-1]
    if any(r["policy"] != mode for r in records):
        raise ValueError("Mixed experiments")
    return {
        k: sum(r[k] for r in records)
        for k in (
            "requests",
            "windows",
            "external_tokens",
            "loaded_layer_tokens",
            "verified_layer_tokens",
            "recomputed_layer_tokens",
            "discarded_layer_tokens",
            "read_payload_bytes",
            "plan_s",
            "staircases",
            "reads",
            "preadv_calls",
            "read_union_s",
            "fetched_bytes",
            "scatters",
            "dma_bytes",
            "compute_rounds",
            "encoded_media",
        )
    }


def read_bytes(store):
    """Kernel block reads for this process tree and node cgroup on the store device(s)."""
    import psutil

    current = psutil.Process()
    process_bytes = 0
    for proc in [current, *current.children(recursive=True)]:
        try:
            process_bytes += proc.io_counters().read_bytes
        except psutil.NoSuchProcess:
            continue
    result = {"process_read_bytes": process_bytes}
    stats = Path("/sys/fs/cgroup/io.stat")
    if store.is_dir() and stats.is_file():
        dirs = os.environ.get("LORE_KV_SHARD_DIRS", "").split(os.pathsep)
        devs = {os.stat(d or store).st_dev for d in dirs}
        keys = {f"{os.major(d)}:{os.minor(d)}" for d in devs}
        for line in stats.read_text().splitlines():
            name, *fields = line.split()
            if name in keys:
                result[name] = int(dict(f.split("=") for f in fields)["rbytes"])
    return result


def control_pairs(args, be, rt, loader, qids, stats, output):
    """Alternate DP and fixed all-read on a workload whose DP also selects all-read."""
    from benchmarks.multimodal.sembench_all55 import execute_sembench_query

    for pair in range(args.control_pairs):
        for fixed in (bool(pair % 2), not bool(pair % 2)):
            be.llm.collective_rpc("set_hybrid_check", args=(False, fixed))
            name = "fixed" if fixed else "dp"
            rows = []
            for qid in qids:
                reset(be, True)
                for path in args.store.glob("*.qkv"):
                    advise(path)
                offset = stats.stat().st_size if stats.exists() else 0
                reads = read_bytes(args.store)
                start = time.perf_counter()
                result = execute_sembench_query(rt, loader, qid)
                seconds = time.perf_counter() - start
                after = read_bytes(args.store)
                kv = telemetry(stats, offset, "cacheflow")
                if kv.get("recomputed_layer_tokens") != 0:
                    raise RuntimeError(f"DP did not choose all-read on {qid}")
                rows.append(
                    {
                        "id": qid,
                        "kv": kv,
                        "query_s": seconds,
                        "calls": result["total_llm_calls"],
                        "multiset_sha256": result["output_multiset_sha256"],
                        "io": {k: v - reads.get(k, 0) for k, v in after.items()},
                    }
                )
            save(output / "control" / f"{pair}-{name}.json", rows)
            print(
                "CONTROL",
                pair,
                name,
                sum(x["query_s"] for x in rows),
                sum(x["kv"]["plan_s"] for x in rows),
                flush=True,
            )


def audit(args, be, tables, specs, prompts, stats, output):
    """Replay a few real prompts and read back every restored BF16 word off the GPU."""
    be.llm.collective_rpc("set_hybrid_check", args=(True, False))
    reset(be, prompts is None)
    offset = stats.stat().st_size if stats.exists() else 0
    if prompts is None:
        from benchmarks.multimodal.sembench_all55 import execute_sembench_query
        from lore.runtime.multimodal import LORESemanticRuntime

        execute_sembench_query(LORESemanticRuntime(be), tables, next(iter(specs)))
    else:
        from benchmarks.hybrid_quail import aliases, documents

        spec = next(iter(specs.values()))
        op = next(op for op in spec.info.operators if hasattr(op, "prompt"))
        docs = documents(spec, tables)
        keys = list(zip(*(docs[a] for a in aliases(op))))[:6]
        prompts.generate(be.llm, docs, op, keys, args.batch_size)
        be.reset_query_state()
    kv = telemetry(stats, offset, args.mode)
    if not kv or kv["loaded_layer_tokens"] != kv["verified_layer_tokens"]:
        raise RuntimeError("Unverified GPU KV restoration during replay")
    save(output / "audit.json", {"kind": "untimed", "kv": kv})
    print("AUDIT", kv, flush=True)


def filter_replay(be, rt, tables, mode, output):
    """Untimed scores on the original Q13 inputs, including LORE destination checks."""
    from benchmarks.multimodal.sembench_all55 import execute_sembench_query

    reset(be, True)
    if mode == "lore" or mode in VARIANTS:
        be.llm.collective_rpc("set_lore_check", args=(True,))
    orig = be.llm.generate
    scores = []
    label_ids = [be.tokenizer.encode(x, add_special_tokens=False) for x in ("TRUE", "FALSE")]
    if any(len(ids) != 1 for ids in label_ids):
        raise ValueError("EComm replay expects two single-token labels")
    yes, no = (ids[0] for ids in label_ids)

    def score(prompts, params, **kwargs):
        params.logprob_token_ids = [yes, no]
        results = orig(prompts, params, **kwargs)
        for item in results:
            seq = item.outputs[0]
            first = seq.logprobs[0]
            difference = first[yes].logprob - first[no].logprob
            scores.append(
                {
                    "answer": seq.text.strip(),
                    "true_minus_false": difference if np.isfinite(difference) else None,
                    "prompt_sha256": hashlib.sha256(
                        np.asarray(item.prompt_token_ids, dtype="<i4").tobytes()
                    ).hexdigest(),
                    "cached": item.num_cached_tokens,
                }
            )
        return results

    be.llm.generate = score
    try:
        result = execute_sembench_query(rt, tables, "EComm-Q13", include_rows=True)
    finally:
        be.llm.generate = orig
    checked = None
    if mode == "lore" or mode in VARIANTS:
        [checked] = be.llm.collective_rpc("set_lore_check", args=(False,))
        stats = result["kv_stats"]
        partial = stats.get("partial", {})
        if (
            checked is None
            or checked != stats.get("loaded_tokens", 0) + partial.get("loaded_layer_tokens", 0)
            or partial.get("verified_layer_tokens", 0) != partial.get("loaded_layer_tokens", 0)
            or (not checked and mode == "lore")
        ):
            raise RuntimeError("Incomplete LORE BF16 page verification")
    ids = [r["id"] for r in tables.load_ecomm()["rows"]]
    save(
        output / "filter_replay.json",
        {
            "kind": "untimed",
            "query": "EComm-Q13",
            "rows": result["output_rows"],
            "checked_tokens": checked,
            "scores": dict(zip(ids, scores, strict=True)),
        },
    )
    print("FILTER REPLAY", mode, len(scores), checked, flush=True)


def data_for(args):
    if args.suite == "quailb":
        from quail_b import get_query

        from benchmarks.hybrid_quail import QUERIES, tables_for, truth_for

        specs = {
            qid: get_query(qid)
            for qid in QUERIES
            if qid.rsplit("-", 1)[0] in args.groups and (not args.queries or qid in args.queries)
        }
        tables = tables_for(specs.values(), args.data)
        if args.preview:
            # Validate the complete input before taking the deterministic preview.
            data = tables["issue_runs"]
            if not 0 < args.preview < len(data):
                raise ValueError("Expected a strict subset of the RUNS-1 input")
            tables["issue_runs"] = data.slice(0, args.preview)
        truth = (
            None
            if args.mode == "materialize" or args.preview
            else truth_for(specs.values(), args.labels)
        )
        return specs, tables, truth, None

    from benchmarks.multimodal.sembench_all55 import SemBenchLoader, list_all_55_queries

    loader = SemBenchLoader(str(args.data))
    docs = []
    specs = {}
    for group in args.groups:
        current = loader.all_unique_documents(group.lower())
        fingerprint = hashlib.sha256(
            "".join(it.content_hash() for d in current for it in d.items).encode()
        ).hexdigest()
        for q in list_all_55_queries():
            if q.split("-")[0] == group:
                specs[q] = fingerprint
        docs.extend(current)
    return specs, loader, None, docs


def run(args):
    from benchmarks.hybrid_environment import FIELDS, bind_lore_profile, digest, ensure
    from lore.config import primary_policy_env

    # Both compressors and the device-wide probes must finish before *any*
    # mode enters a timed run, including stock recomputation.
    for k in ("VLLM_USE_V2_MODEL_RUNNER", "VLLM_USE_FLASHINFER_SAMPLER"):
        os.environ[k] = "0"
    bundle = ensure(args)
    run_id = digest(bundle)
    print("CALIBRATION", bundle["fingerprint"], run_id, flush=True)
    tag = args.mode
    codec = "bf16e8" if tag in ("materialize_lore", "lore", *VARIANTS) else "bf16"
    os.environ.pop("LORE_HYBRID_VARIANT", None)
    os.environ.pop("LORE_BUILD_TILES", None)
    if tag == "materialize_lore":
        args.mode = "materialize"
        if args.tiles:
            os.environ["LORE_BUILD_TILES"] = "1"
    elif tag in VARIANTS:
        args.mode = "lore"
        os.environ.update(LORE_HYBRID_VARIANT=tag, LORE_GRID_CHUNK=str(args.chunk))
    elif tag == "cacheflow_read":
        args.mode = "cacheflow"
    elif tag == "lore_raw":
        args.mode = "lore"
    output = args.out / tag
    stats = output / "stats.jsonl"
    os.environ.update(
        QUAIL_KV_CODEC=codec,
        LORE_KV_CODEC=codec,
        LORE_KV_BF16_ONLY="1",
        QUAIL_KV_STATS=str(stats),
        QUAIL_KV_ASYNC_DUMP="0",
        QUAIL_KV_DIRECT="0",
        QUAIL_KV_PLAN="all",
        QUAIL_LORE_JOIN_FLIP="0",
        QUAIL_JOIN_LONGER_FIRST="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_USE_FLASHINFER_SAMPLER="0",
    )
    mm = args.suite == "sembench"
    heavy = mm and bool(args.queries) and "EComm-Q13" in args.queries
    if heavy and tag == "materialize_lore":
        os.environ["LORE_KV_VERIFY_ENCODE"] = "1"
    profile = args.out / "recompute" / "profile.json"
    metadata = {
        "suite": args.suite,
        "groups": args.groups,
        "model": args.model,
        "chunk": args.chunk,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "batch_size": args.batch_size,
        "preview": args.preview,
    }
    metadata.update(environment=bundle["fingerprint"], profile_sha256=run_id)
    if args.mode == "lore":
        os.environ.update(primary_policy_env())
        os.environ.update(
            LORE_KV_PLAN="calibrated",
            QUAIL_KV_CODEC=codec,
            LORE_KV_CODEC=codec,
            QUAIL_KV_REQUIRE_PROFILE="1",
        )
        if args.no_read_control:
            os.environ["LORE_KV_SELECTOR"] = "recompute_only"
    full = bundle["measurements"]["profiles"][codec]
    for name in FIELDS:
        key = "QUAIL_KV_" + name
        os.environ[key] = os.environ["LORE_KV_" + name] = str(full[key])
    args.store = args.store / run_id / codec
    if os.environ.get("LORE_KV_SHARD_DIRS"):
        os.environ["LORE_KV_SHARD_DIRS"] = os.pathsep.join(
            str(Path(d) / run_id / codec)
            for d in os.environ["LORE_KV_SHARD_DIRS"].split(os.pathsep)
        )
        for directory in os.environ["LORE_KV_SHARD_DIRS"].split(os.pathsep):
            Path(directory).mkdir(parents=True, exist_ok=True)
    args.store.mkdir(parents=True, exist_ok=True)
    import vllm

    from lore.runtime.multimodal import LORESemanticRuntime, VLLMMultimodalBackend

    specs, tables, truth, docs = data_for(args)
    if not specs or set(args.groups) != {q.rsplit("-", 1)[0] for q in specs}:
        raise ValueError(f"Unknown group in {args.groups}")
    qids = args.queries or list(specs)
    if set(qids) - specs.keys():
        raise ValueError("Query outside selected suite/groups")
    manifest = args.out / "config.json"
    config = dict(
        **metadata,
        vllm=vllm.__version__,
        queries=qids,
        eager=True,
        dtype="bfloat16",
        prefix_cache=True,
        attention="FLASH_ATTN",
        max_model_len=32768,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
    )
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        old = json.loads(manifest.read_text())
        if old.get("profile_sha256") != run_id and old.get("profile_sha256"):
            if tag != "recompute":
                raise SystemExit(75)
            history = args.out.parent / ".history"
            history.mkdir(exist_ok=True)
            args.out.rename(history / (args.out.name + "-" + str(time.time_ns())))
        else:
            raise ValueError("Use a fresh output directory for a new configuration")
    save(manifest, config)
    save(args.out / "profile.json", bundle)
    output.mkdir(parents=True, exist_ok=True)
    pending = [q for q in qids if not (output / f"{q}.json").exists()]
    need_audit = (
        tag in ("cake", "cacheflow")
        and os.environ.get("LORE_HYBRID_AUDIT", "1") == "1"
        and not (output / "audit.json").exists()
    )
    need_replay = (
        heavy
        and tag in ("lore", "recompute", *VARIANTS)
        and not (output / "filter_replay.json").exists()
    )
    if args.no_read_control and pending:
        raise ValueError("Run the primary comparison before the no-read control")
    if (
        args.mode != "materialize"
        and not pending
        and not need_audit
        and not need_replay
        and not args.control_pairs
        and not args.overlap_rounds
        and not args.trials
    ):
        return
    store_info = (
        args.out / ("materialize_lore" if codec == "bf16e8" else "materialize") / "store.json"
    )
    if args.mode not in ("recompute", "materialize") and (
        not store_info.exists() or not (args.store / ".rate.json").is_file()
    ):
        raise ValueError("Missing store or read profile")
    if args.mode not in ("materialize", "recompute"):
        record = json.loads(store_info.read_text())
        if (
            (tag in TILED and "tiles" not in record["rate"])
            or record.get("profile_sha256") != run_id
            or record.get("codec") != codec
            or record["rate"] != json.loads((args.store / ".rate.json").read_text())
        ):
            raise ValueError("Store was prepared for a different profiling environment")
    if args.mode == "lore":
        bind_lore_profile(args.out, args.store, run_id, record["rate"])
    if args.overlap_rounds:
        from lore.core.kv_overlap import MODES

        control = output / "overlap.json"
        save(control, {"mode": MODES[0]})
        os.environ["LORE_KV_OVERLAP_PATH"] = str(control.resolve())
    backend = VLLMMultimodalBackend(
        model_name=args.model,
        mode=args.mode,
        benchmark_flash=True,
        hybrid_chunk_tokens=args.chunk,
        store_dir=str(args.store) if args.mode != "recompute" else None,
        gpu_memory_utilization=0.80,
    )
    with closing(backend) as be:
        if mm:
            from benchmarks.multimodal.sembench_all55 import execute_sembench_query

            rt = LORESemanticRuntime(be)
            prompts = None
        else:
            from benchmarks.hybrid_quail import Prompts, anchors, documents, run_query

            prompts = Prompts(be.tokenizer)
        if args.mode == "materialize":
            if not mm:
                docs = anchors(specs.values(), tables)
            info = build_store(args, be, docs, prompts)
            info.update(profile_sha256=run_id, codec=codec)
            if heavy and tag == "materialize_lore":
                info["verify_encode"] = True
            save(store_info, info)
            print("STORE", info, flush=True)
            return

        if args.mode == "recompute" and not profile.exists():
            coeff = calibrate(be)
            save(profile, dict(config=metadata, **coeff))
            print("PROFILE", coeff["a1_ms"], coeff["a2_ms"], flush=True)
        # One short, non-corpus warmup. Clear APC and media state before timing.
        be.llm.generate(
            [{"prompt_token_ids": [500] * 128}],
            vllm.SamplingParams(temperature=0, max_tokens=1),
            use_tqdm=False,
        )
        if tag == "cacheflow_read":
            be.llm.collective_rpc("set_hybrid_check", args=(False, True))
        if heavy:
            # Untimed media warmup. Later resets evict these inputs from APC.
            corpus = tables.load_ecomm()
            samples = [
                be._render_prompt_and_mm(corpus["both_docs"][row["id"]], "", materialize_only=True)
                for row in corpus["rows"][:2]
            ]
            be.llm.generate(
                samples, vllm.SamplingParams(temperature=0, max_tokens=1), use_tqdm=False
            )
            reset(be, True)
        measured = output
        tokens = count_generations(be.llm)
        selector = os.environ.get("LORE_KV_SELECTOR", "native")
        repeats = [(output, q) for q in pending]
        for i in range(args.trials):
            base = measured / "trials" / selector / str(i)
            repeats.extend((base, q) for q in qids if not (base / (q + ".json")).exists())
        if args.overlap_rounds:
            repeats = []
            for epoch in range(args.overlap_rounds + 1):
                start = epoch % len(MODES)
                for arm in MODES[start:] + MODES[:start]:
                    base = measured / "overlap" / str(epoch) / arm
                    repeats.extend((base, q) for q in qids)
        for output, qid in repeats:
            if args.overlap_rounds:
                save(control, {"mode": output.name})
                print("OVERLAP", output.parent.name, output.name, flush=True)
            print("BEGIN", args.mode, qid, flush=True)
            reset(be, mm)
            if args.mode != "recompute":
                from lore.vllm.hybrid_io import cake_path

                for path in args.store.glob("*.qkv"):
                    advise(cake_path(path) if args.mode == "cake" else path)
                    if tag in TILED:
                        from lore.vllm.hybrid_tiles import tile_path

                        advise(tile_path(path))
            offset = stats.stat().st_size if stats.exists() else 0
            tokens.clear()
            spec = specs[qid]
            reads = read_bytes(args.store)
            started = time.time()
            if mm:
                start = time.perf_counter()
                keep_ids = qid in ("EComm-Q13", "EComm-Q2")
                result = execute_sembench_query(rt, tables, qid, include_rows=keep_ids)
                row = {
                    "query_s": time.perf_counter() - start,
                    "operator_s": result["total_operator_wall_s"],
                    "calls": result["total_llm_calls"],
                    "rows": result["output_count"],
                    "ordered_sha256": result["output_ordered_sha256"],
                    "multiset_sha256": result["output_multiset_sha256"],
                    "comparison": "rows",
                    "corpus_sha256": spec,
                }
                if keep_ids:
                    row["filter_ids"] = result["output_rows"]
            else:
                docs = documents(spec, tables)
                row = run_query(
                    spec,
                    tables,
                    truth,
                    lambda op, keys, docs=docs: prompts.generate(
                        be.llm, docs, op, keys, args.batch_size
                    ),
                )
                be.reset_query_state()
            row.update(
                profile_sha256=run_id,
                codec=codec if args.mode != "recompute" else None,
                tokens=dict(tokens),
            )
            after = read_bytes(args.store)
            row["io"] = {k: v - reads.get(k, 0) for k, v in after.items()}
            kv = telemetry(stats, offset, args.mode)
            if args.overlap_rounds:
                row.update(overlap_mode=output.name, overlap_round=int(output.parent.name))
                waves = kv.get("wave_plans", [])
                if not waves or any(w.get("overlap_mode") != output.name for w in waves):
                    raise RuntimeError("LORE scheduler did not apply the requested mode")
                if any("all" not in w.get("overlap", {}).get("scores_s", {}) for w in waves):
                    raise RuntimeError("Load All was not evaluated")
                if output.name == "all":
                    expected = sum(w["overlap"]["planned_reads"] for w in waves)
                    if kv.get("fallback_documents") or kv.get("loaded_documents") != expected:
                        raise RuntimeError("Incomplete Load All control")
            if tag in VARIANTS and not any(
                t.get("selector") == tag for t in kv.get("wave_plans", ())
            ):
                raise RuntimeError(f"No {tag} planner invocation recorded")
            if tag == "cacheflow_read" and kv.get("recomputed_layer_tokens", 0):
                raise RuntimeError("All-read control recomputed KV")
            save(
                output / f"{qid}.json",
                dict(
                    kind="preview" if args.preview else "measured",
                    id=qid,
                    mode=tag,
                    started=started,
                    kv=kv,
                    **row,
                ),
            )
            print(
                "DONE",
                args.mode,
                qid,
                round(row["query_s"], 2),
                row["calls"],
                row["rows"],
                kv.get("external_tokens"),
                flush=True,
            )
        output = measured
        if args.control_pairs:
            control_pairs(args, be, rt, tables, qids, stats, output)
        if need_audit:
            audit(args, be, tables, {qids[0]: specs[qids[0]]}, prompts, stats, output)
        if need_replay:
            filter_replay(be, rt, tables, tag, output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=("quailb", "sembench"), required=True)
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument(
        "--mode",
        choices=(
            "recompute",
            "materialize",
            "materialize_lore",
            "cake",
            "cacheflow",
            "cacheflow_read",
            "lore",
            "lore_raw",
            *VARIANTS,
        ),
        default="lore",
    )
    ap.add_argument("--model", required=True)
    for key in ("data", "store", "out", "labels"):
        ap.add_argument("--" + key, type=Path, required=key != "labels")
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument(
        "--defer-cake", action="store_true", help="Reserve layout conversion for the AGENT queue"
    )
    ap.add_argument(
        "--preview", type=int, default=0, help="First N RUNS-1 rows, no ground-truth score"
    )
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--queries", nargs="+")
    ap.add_argument("--control-pairs", type=int, default=0)
    ap.add_argument("--trials", type=int, default=0)
    ap.add_argument("--overlap-rounds", type=int, default=0,
                    help="Compare default LORE and forced Load All in alternating order after warmup")
    ap.add_argument("--profile-root", type=Path)
    ap.add_argument("--no-read-control", action="store_true")
    args = ap.parse_args()
    if args.defer_cake and (args.suite != "quailb" or args.groups != ["AGENT", "REL-AGENT"]):
        ap.error("Deferred conversion is restricted to the AGENT job")
    if args.preview and (args.queries != ["RUNS-1"] or args.suite != "quailb"):
        ap.error("Only the single-operator RUNS-1 filter supports previews")
    if args.overlap_rounds and (args.mode != "lore" or args.trials or args.overlap_rounds < 1):
        ap.error("Use positive --overlap-rounds with --mode lore alone")
    if args.trials and (args.mode.startswith("materialize") or args.trials < 0):
        ap.error("Trials require LORE or recompute")
    if args.no_read_control and (args.mode != "lore" or not args.trials):
        ap.error("Use --mode lore --trials with the connector ablation")
    if args.control_pairs and (
        args.mode != "cacheflow" or args.suite != "sembench" or args.control_pairs < 0
    ):
        ap.error("Control pairs require CacheFlow on SemBench")
    if args.suite == "quailb" and args.labels is None and args.mode != "materialize":
        ap.error("QUAIL-B needs --labels")
    args.out = args.out.absolute()
    args.store = args.store.absolute()
    run(args)


if __name__ == "__main__":
    main()
