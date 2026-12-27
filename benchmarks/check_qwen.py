"""Check QCOL2 against an independent, local Hugging Face Qwen3 model."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lore import LOREConfig
from lore.clore import CLOREEngine, StandaloneCLOREPipeline


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--codec", choices=("bf16", "bf16zc", "bf16z"), default="bf16zc")
    parser.add_argument("--slab-gb", default=1.0, type=float)
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--input", type=Path, help="JSON list of {prefix, suffixes} text objects")
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    pipe = StandaloneCLOREPipeline.from_model(model)
    batch = json.loads(args.input.read_text()) if args.input else [
        dict(prefix="The delivery was late. The package arrived damaged.",
             suffixes=[" The customer was", " The package arrived"]),
        dict(prefix="The support team resolved the issue in minutes.",
             suffixes=[" The customer was"]),
    ]
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Preserve the full prompt tokenizer boundary even if BPE merges the last
    # document token with the first byte of one of the query suffixes.
    docs, suffixes = [], []
    for row in batch:
        prefix = encode(row["prefix"])
        prompts = [encode(row["prefix"] + s) for s in row["suffixes"]]
        n = len(prefix)
        for ids in prompts:
            n = min(n, len(ids) - 1)
            n = next((i for i in range(n) if prefix[i] != ids[i]), n)
        docs.append(prefix[:n])
        suffixes.append([ids[n:] for ids in prompts])
    if not docs or not all(docs) or not all(suffixes):
        parser.error("Each record must have a nonempty prefix and suffixes")
    rows = []
    for doc, group in zip(docs, suffixes):
        for suffix in group:
            ids = torch.tensor([doc + suffix], device=args.device)
            rows.append(model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu())
    ref = torch.stack(rows)
    engine = CLOREEngine(pipe, config=LOREConfig.create(layer_slab_gb=args.slab_gb))
    with tempfile.TemporaryDirectory(dir=args.workdir) as root:
        start = time.perf_counter()
        ds = engine.materialize(docs, root, codec=args.codec)
        build_s = time.perf_counter() - start
        if pipe.device.type == "cuda":
            torch.cuda.synchronize(pipe.device)
            torch.cuda.reset_peak_memory_stats(pipe.device)
        candidate = engine.execute(docs, suffixes, early_exit_mode="off")
        got = candidate.logits.cpu()
        ok = (candidate.loaded_anchors == len(docs) and candidate.recomputed_anchors == 0
              and torch.isfinite(got).all().item() and torch.isfinite(ref).all().item()
              and torch.equal(got.argmax(-1), ref.argmax(-1)))
        report = dict(
            check="HF versus QCOL2 full-depth top-1", passed=ok, device=str(pipe.device),
            checkpoint=args.checkpoint.name, torch=torch.__version__, layers=len(pipe.layers),
            activations=str(pipe.dtype), projection=str(pipe.layers[0].self_attn.q_proj.weight.dtype),
            ref_top1=ref.argmax(-1).tolist(), qcol_top1=candidate.predictions,
            max_abs_logit_error=(ref - got).abs().max().item(),
            mean_abs_logit_error=(ref - got).abs().mean().item(),
            materialize_s=build_s, warm_os_cache_query_s=candidate.wall_s,
            query_peak_allocated_bytes=(torch.cuda.max_memory_allocated(pipe.device)
                                        if pipe.device.type == "cuda" else None),
            row_groups=ds.num_row_groups, **candidate.stats.as_dict(),
        )
        report["input_sha256"] = hashlib.sha256(json.dumps(batch, sort_keys=True).encode()).hexdigest()
        if all("query" in row for row in batch):
            def variants(words):
                return sorted({encode(w)[0] for w in words})
            yes = variants(["TRUE", " TRUE", "True", " True"])
            no = variants(["FALSE", " FALSE", "False", " False"])
            def decisions(logits):
                return (logits[:, yes].amax(-1) > logits[:, no].amax(-1)).tolist()
            report.update(queries=[row["query"] for row in batch for _ in row["suffixes"]],
                          ref_binary=decisions(ref), qcol_binary=decisions(got))
            ok = ok and report["ref_binary"] == report["qcol_binary"]
            report["passed"] = ok
        print(json.dumps(report, allow_nan=False))
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
