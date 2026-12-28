"""Compare standalone QCOL2 with the paper's Quail macro-batch runner on CUDA.

Use separate processes. Both paths consume identical token IDs and immutable
QCOL2 files. Measure the loaded filter/join stage after tokenization, excluding
one-time construction. Inputs come from prepare_binary.py. No network access.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from lore.audit.memory import device_reader, sample_hbm


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tokenize(rows, tokenizer):
    """Keep the common document prefix while preserving boundary merges."""
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False)

    groups = []
    for row in rows:
        if row.get("prompt_format") == "quail-qwen3":
            # Quail's LoweredPrompt and the corpus encode these pieces
            # separately. Joining the strings can change boundary token IDs.
            doc = [i for part in row["prefix_parts"] for i in ids(part)]
            tails = [[i for part in parts for i in ids(part)] for parts in row["suffix_parts"]]
            if not doc or not tails or not all(tails):
                raise ValueError("Incomplete Quail prompt")
            groups.append((doc, tails))
            continue
        if row.get("prompt_format", "raw") != "raw":
            raise ValueError("Unknown prompt format")
        doc = ids(row["prefix"])
        prompts = [ids(row["prefix"] + tail) for tail in row["suffixes"]]
        if not prompts:
            raise ValueError("Missing suffix")
        n = len(doc)
        for prompt in prompts:
            n = min(n, len(prompt) - 1)
            n = next((i for i in range(n) if prompt[i] != doc[i]), n)
        if n <= 0:
            raise ValueError("Expected nonempty prefix and suffix")
        groups.append((doc[:n], [s[n:] for s in prompts]))
    return groups


def partition(groups, budget):
    """Use identical batches on both paths. Never silently truncate a document."""
    batches, docs, tails = [], [], []
    count = prefix = 0
    for doc, suffixes in groups:
        cost = sum(map(len, suffixes))
        if cost > budget:
            raise ValueError("One group exceeds suffix budget")
        if docs and (count + cost > budget or prefix + len(doc) > 131072):
            batches.append((docs, tails))
            count = prefix = 0
            docs, tails = [], []
        docs.append(doc)
        tails.append(suffixes)
        count += cost
        prefix += len(doc)
    if docs:
        batches.append((docs, tails))
    return batches


def make_pipeline(args, ids):
    if args.mode == "reference":
        from quail.backends.quail.executor import model_loading, models
        from quail.specs import qwen3_spec

        spec = qwen3_spec(args.revision, str(args.model), config=args.model / "config.json")
        model = model_loading.load_model(str(args.model), answer_token_ids=ids)
        return models.build_pipeline(spec, model, None), model.quail_answer_weights
    from lore.clore import StandaloneCLOREPipeline

    pipe = StandaloneCLOREPipeline.from_pretrained(
        str(args.model), loader=args.loader, device="cuda:0",
    )
    if "quail" in sys.modules:
        raise RuntimeError("Unexpected Quail dependency")
    return pipe, None


def reference_runner(pipe, weights, root, key):
    """Use the unmodified run_columnar_macro_batch and its original model pipeline."""
    from quail.backends.quail.executor import kv_columnar as col, kv_store
    from quail.backends.quail.executor.chunk import Suffixes

    src = kv_store.LocalSource(str(root))
    index = col.ColumnarIndex.load(src, str(root))
    device = torch.device("cuda:0")

    def run(docs, tails):
        specs = []
        for i, (doc, group) in enumerate(zip(docs, tails, strict=True)):
            row = index.doc_index(kv_store.key_of(doc, key))
            specs.append(col.ColumnarDocSpec(
                anchor=i, doc_idx=row, prefix_tokens=len(doc),
                frame_ids=np.empty(0, dtype=np.int64), suffixes=Suffixes.of(group),
                partner_start=0, partner_end=len(group),
            ))
        # The reference executor uses partition_prefix_groups and passes its
        # physical layout to pack_columnar_batch (kv_columnar.py:5636 at 9c11014).
        # A direct call on input order changes the shapes seen by FA2 and GEMM.
        group, = col.partition_prefix_groups(
            specs, max_prefix_tokens=(1 << 29) // (4 * index.heads * index.dim),
            max_suffix_tokens=16384, max_sub_batches=4, index=index,
        )
        sub, = group.sub_batches
        batch = col.pack_columnar_batch(
            torch, sub, 0, device,
            shared_prefix_layout=(group.doc_indices, group.doc_prefix_limits),
        )
        pool = col.FlatPingPongPool(torch, sum(batch.doc_prefix_limits), index.heads,
                                    index.dim, dtype=torch.bfloat16, device=device)
        stats = col.ColumnarRunStats()
        hidden = col.run_columnar_macro_batch(torch, pipe, batch, index, src, pool, stats=stats)
        logits = torch.nn.functional.linear(hidden, weights).float()
        order = [i for i, *_ in batch.groups]
        if order != list(range(len(docs))):
            by_doc = dict(zip(order, logits.split([len(tails[i]) for i in order]), strict=True))
            logits = torch.cat([by_doc[i] for i in range(len(docs))])
        # Keep the pool alive until all restore and compute streams finish.
        # The actual executor owns the pool across batches. This adapter makes
        # one per batch, so it must fence before releasing its CUDA allocations.
        torch.cuda.synchronize(device)
        return logits, stats.loaded_bytes

    return run


def standalone_runner(pipe, root, args, ids, groups):
    from lore import LOREConfig
    from lore.clore import CLOREEngine
    cfg = LOREConfig.create(model_spec=args.revision, layer_slab_gb=0.5)
    engine = CLOREEngine(pipe, config=cfg)
    if args.mode == "build":
        engine.materialize((d for d, _ in groups), root, codec=args.codec,
                           row_group_tokens=args.row_group, batch_max_tokens=8192)
        return None
    engine.bind_dataset(root)

    def run(docs, tails):
        out = engine.execute(docs, tails, candidate_token_ids=ids, early_exit_mode="off",
                             execution_mode="memory_efficient")
        if out.loaded_anchors != len(docs) or out.recomputed_anchors:
            raise RuntimeError("Incomplete restore")
        torch.cuda.synchronize(pipe.device)
        return out.logits, out.stats.loaded_bytes

    return run


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("build", "reference", "standalone"), required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--input", nargs="+", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--loader", choices=("hf", "vllm"), default="vllm")
    p.add_argument("--codec", choices=("bf16", "bf16zc"), default="bf16")
    p.add_argument("--row-group", type=int, default=4096)
    p.add_argument("--suffix-budget", type=int, default=12288)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    if a.out.exists() or a.warmup < 1 or a.repeat < 1 or not torch.cuda.is_available():
        p.error("Use a new report path, positive counts, and a CUDA device")
    if not 0 < a.suffix_budget <= 16384 or a.row_group < 1:
        p.error("Use 1..16384 suffix tokens and a positive row group size")
    a.model = a.model.resolve()
    a.store = a.store.resolve()
    if a.mode == "build":
        a.store.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    def variants(word):
        return {tok.encode(prefix+w, add_special_tokens=False)[0]
                for w in (word, word.title()) for prefix in ("", " ")}
    yes, no = variants("TRUE"), variants("FALSE")
    ids = sorted(yes | no)
    y, n = [[ids.index(i) for i in group] for group in (yes, no)]
    print("loading", a.mode, flush=True)
    pipe, weights = make_pipeline(a, ids)
    props = torch.cuda.get_device_properties(0)
    report = dict(kind="qcol2_stage", mode=a.mode, revision=a.revision,
                  hbm_period_ms=10, storage_device=a.store.stat().st_dev,
                  driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256((a.model / "config.json").read_bytes()).hexdigest(),
                  answer_ids=ids, positive_indices=sorted(y), suffix_budget=a.suffix_budget,
                  gpu=props.name, uuid=str(props.uuid), torch=torch.__version__,
                  vllm=importlib.metadata.version("vllm"), cuda=torch.version.cuda,
                  loader="vllm" if weights is not None else a.loader,
                  codec=a.codec, row_group=a.row_group, warmup=a.warmup, repeat=a.repeat,
                  batch_invariant=os.getenv("QUAIL_ATTN_BATCH_INVARIANT"), cases=[])
    for f in a.input:
        rows = json.loads(f.read_text())
        query, = {r["query"] for r in rows}
        prompt_format, = {r.get("prompt_format", "raw") for r in rows}
        if not query or Path(query).name != query or query in (".", ".."):
            raise ValueError("Invalid query directory")
        groups = tokenize(rows, tok)
        batches = partition(groups, a.suffix_budget)
        root = a.store / query
        if a.mode == "build" and root.exists():
            raise FileExistsError(f"Choose a new store for {query}")
        case = dict(query=query, prompt_format=prompt_format,
                    documents=len(groups), calls=sum(len(t) for _, t in groups),
                    prefix_tokens=sum(len(d) for d, _ in groups),
                    suffix_tokens=sum(len(t) for _, g in groups for t in g),
                    longest_prompt=max(len(d)+len(t) for d, g in groups for t in g),
                    batches=len(batches), input_sha256=digest(batches))
        print(case, flush=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if a.mode == "reference":
            run = reference_runner(pipe, weights, root, a.revision)
        else:
            run = standalone_runner(pipe, root, a, ids, groups)
        torch.cuda.synchronize()
        case["setup_s"] = time.perf_counter() - t0
        manifest = (root / "manifest.json").read_bytes()
        info = json.loads(manifest)
        if info["model"] != a.revision or info["codec"] != a.codec or info["format"] != "QCOL2":
            raise ValueError("Wrong model or codec in QCOL2 manifest")
        case["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        case["store_signature"] = digest(sorted(
            (s.name, s.stat().st_size, s.stat().st_mtime_ns) for s in root.iterdir() if s.is_file()
        ))
        case["store_bytes"] = sum(s.stat().st_size for s in root.iterdir() if s.is_file())
        if run:
            case["runs"] = []
            for i in range(-a.warmup, a.repeat):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                with device_reader(str(props.uuid)) as read, sample_hbm(read, 10) as memory:
                    tic = time.perf_counter()
                    mats, loaded = [], 0
                    for docs, tails in batches:
                        logits, num_bytes = run(docs, tails)
                        mats.append(logits)
                        loaded += num_bytes
                    matrix = torch.cat(mats)
                    choices = (matrix[:, y].amax(1) > matrix[:, n].amax(1)).tolist()
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - tic
                if len(choices) != case["calls"] or not loaded or not torch.isfinite(matrix).all():
                    raise RuntimeError(f"{query}: invalid output or empty read")
                if i >= 0:
                    obs = dict(wall_s=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(), **memory,
                               loaded_bytes=loaded, positive=sum(choices), output_sha256=digest(choices),
                               logits_sha256=digest(matrix.tolist()))
                    case["runs"].append(obs)
                    if i == 0:
                        case["decisions"] = choices
                    print(query, i, obs, flush=True)
                del matrix, mats, logits
            case["median_s"] = statistics.median(r["wall_s"] for r in case["runs"])
        report["cases"].append(case)
        print("finished", query, case["setup_s"], flush=True)
        tmp = a.out.with_suffix(a.out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(a.out)


if __name__ == "__main__":
    main()
