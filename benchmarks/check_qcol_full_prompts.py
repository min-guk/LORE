"""Compare binary QCOL2 decisions with independent BF16 HF full-prompt inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.bench_qcol_cuda import digest, partition, tokenize


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument("--standalone", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.standalone.read_text())
    if (args.out.exists() or report["kind"] != "qcol2_stage" or report["mode"] != "standalone"
            or len(report["cases"]) != len(args.input)
            or hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
            != report["config_sha256"]):
        parser.error("Need matching model, all inputs, standalone report and a new output path")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().to("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    yes = report["positive_indices"]
    no = sorted(set(range(len(report["answer_ids"]))) - set(yes))
    answer_ids = torch.as_tensor(report["answer_ids"], device="cuda:0")
    results = dict(kind="hf_full_prompt", revision=report["revision"],
                   model_dtype=str(model.dtype), gpu=torch.cuda.get_device_name(0),
                   torch=torch.__version__, cases=[])
    exact = True
    for path, case in zip(args.input, report["cases"], strict=True):
        rows = json.loads(path.read_text())
        groups = tokenize(rows, tok)
        if ({r["query"] for r in rows} != {case["query"]}
                or digest(partition(groups, report["suffix_budget"])) != case["input_sha256"]
                or any(r["output_sha256"] != digest(case["decisions"]) for r in case["runs"])):
            raise ValueError("Input or decisions mismatch")
        # No padding, KV reuse or template factoring. Check prompt token IDs independently.
        logits = []
        for row, (doc, tails) in zip(rows, groups, strict=True):
            for suffix, tail in zip(row["suffixes"], tails, strict=True):
                ids = tok.encode(row["prefix"] + suffix, add_special_tokens=False)
                if ids != doc + tail:
                    raise ValueError("Prefix/suffix tokenization changed the prompt")
                last = model(torch.tensor([ids], device="cuda:0"), use_cache=False,
                             logits_to_keep=1).logits[0, -1]
                logits.append(last.index_select(0, answer_ids).float())
        scores = torch.stack(logits)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite logits")
        margins = scores[:, yes].amax(1) - scores[:, no].amax(1)
        hf = (margins > 0).tolist()
        got = case["decisions"]
        flips = [i for i, (x, y) in enumerate(zip(hf, got, strict=True)) if x != y]
        exact &= not flips
        result = dict(query=case["query"], input_sha256=case["input_sha256"], calls=len(hf),
                      hf_output_sha256=digest(hf), standalone_output_sha256=digest(got),
                      hf_positive=sum(hf), standalone_positive=sum(got),
                      disagreement=len(flips), agreement=(len(hf)-len(flips))/len(hf),
                      max_abs_hf_margin_on_disagreement=(
                          margins[flips].abs().max().item() if flips else 0.0))
        print(result, flush=True)
        results["cases"].append(result)
    results["exact_decisions"] = exact
    with args.out.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
