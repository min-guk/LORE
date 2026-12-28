"""Check whole-batch data parallelism against a single-GPU CUDA stage report.

Each GPU processes disjoint complete batches. Does not test pipeline/tensor
parallelism or count the split as a throughput measurement.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from benchmarks.bench_qcol_cuda import digest, partition, standalone_runner, tokenize
from lore.clore import StandaloneCLOREPipeline


def evaluate(pipe, root, revision, ids, assignments):
    with torch.cuda.device(pipe.device), torch.inference_mode():
        run = standalone_runner(pipe, root, SimpleNamespace(mode="standalone", revision=revision), ids, [])
        outputs = []
        for number, (docs, tails) in assignments:
            scores, nbytes = run(docs, tails)
            outputs.append((number, scores.cpu(), nbytes))
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or torch.cuda.device_count() != 2:
        parser.error("Expose exactly two CUDA devices and use a fresh output path")
    ref = json.loads(args.reference.read_text())
    if ref["kind"] != "qcol2_stage" or ref["mode"] != "reference":
        parser.error("Expected a reference QCOL2 stage report")
    model = str(args.model.resolve())
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    pipes = []
    for i in (0, 1):
        with torch.cuda.device(i):
            pipe = StandaloneCLOREPipeline.from_pretrained(
                model, loader=ref["loader"], device=f"cuda:{i}",
            )
            if pipe.device != torch.device(f"cuda:{i}") or "quail" in sys.modules:
                raise RuntimeError("Unexpected placement or Quail import")
            pipes.append(pipe)
    devices = [torch.cuda.get_device_properties(i) for i in range(2)]
    if devices[0].uuid == devices[1].uuid:
        raise RuntimeError("Expected two distinct devices")
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for source, case in zip(args.input, ref["cases"], strict=True):
            corpus = json.loads(source.read_text())
            batches = partition(tokenize(corpus, tokenizer), ref["suffix_budget"])
            if (len(batches) < 2 or digest(batches) != case["input_sha256"]
                    or {r["query"] for r in corpus} != {case["query"]}):
                raise ValueError("Mismatched inputs or too few batches to split")
            root = args.store.resolve() / case["query"]
            tasks = [
                pool.submit(evaluate, p, root, ref["revision"], ref["answer_ids"],
                            list(enumerate(batches))[i::2])
                for i, p in enumerate(pipes)
            ]
            parts = [task.result() for task in tasks]
            ordered = sorted(parts[0] + parts[1], key=lambda item: item[0])
            logits = torch.cat([x for _, x, _ in ordered])
            yes = ref["positive_indices"]
            no = sorted(set(range(logits.size(-1))) - set(yes))
            decisions = (logits[:, yes].amax(1) > logits[:, no].amax(1)).tolist()
            read = sum(nbytes for _, _, nbytes in ordered)
            scores = digest(logits.tolist())
            result = dict(
                query=case["query"], input_sha256=digest(batches), logits_sha256=scores,
                calls_per_gpu=[sum(x.size(0) for _, x, _ in part) for part in parts],
                decisions_equal=decisions == case["decisions"], loaded_bytes=read,
                logits_equal=all(r["logits_sha256"] == scores for r in case["runs"]),
                reads_equal=all(r["loaded_bytes"] == read for r in case["runs"]),
            )
            print(result, flush=True)
            results.append(result)
    passed = bool(results) and all(
        r["decisions_equal"] and r["logits_equal"] and r["reads_equal"] for r in results
    )
    with args.out.open("x") as f:
        json.dump(dict(kind="replica_check", revision=ref["revision"], passed=passed,
                       devices=[p.name for p in devices], cases=results), f, indent=2)
        f.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
