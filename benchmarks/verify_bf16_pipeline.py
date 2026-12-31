"""Validate BF16 QKV1 on real post-RoPE activations without timing an engine.

Uses the same Transformers model as a reference for a fixed suffix. The
contiguous arena and vLLM paged layout use the production scatter kernels.
These results are correctness diagnostics, not engine performance samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

import torch


def prompts(path):
    raw = json.loads(path.read_text())
    groups = [raw] if isinstance(raw, list) else list(raw.values())
    for group in groups:
        if not isinstance(group, list):
            continue
        for item in group:
            if isinstance(item, str):
                yield item
            elif isinstance(item, dict) and isinstance(item.get("prefix"), list):
                yield item["prefix"]
            elif isinstance(item, dict):
                for key in ("prompt", "text", "content", "context", "document"):
                    if isinstance(item.get(key), str):
                        yield item[key]
                        break


def restored(kv, *, codec="bf16e8", check_partial=False):
    from lore.core import kv_store, kv_scatter
    from lore.vllm.connector import _vllm_join_scatter_kernel

    if kv.dtype != torch.bfloat16 or not kv.is_cuda:
        raise TypeError("Expected BF16 KV on CUDA")
    layers, _, n, heads, dim = kv.shape
    if codec not in ("bf16e8", "bf16z"):
        raise ValueError("Expected a lossless BF16 GPU codec")
    e8 = codec == "bf16e8"
    payload, ext = kv_store.encode(torch, kv, codec)
    count = struct.unpack_from("<I", payload)[0]
    pieces = struct.unpack_from(f"<{count}Q", payload, 4)
    host = torch.frombuffer(bytearray(payload), dtype=torch.uint8).pin_memory()
    dev = kv.device
    blocks = math.ceil(n / 16) + 3
    block_ids = torch.arange(blocks - 2, 0, -1, device=dev)
    slots = (block_ids[:, None] * 16 + torch.arange(16, device=dev)).flatten()[:n]
    stream = torch.cuda.Stream(device=dev, priority=-1)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        raw = host.to(dev, non_blocking=True)
        lo, hi = kv_store.decode_planes(torch, raw, ext, pieces)
        dst = torch.full((layers, 2, blocks * 16, heads, dim), 7.0, device=dev, dtype=kv.dtype)
        kv_scatter.join_scatter(torch, lo, hi, slots, dst, n, e8=e8)
        arena = dst.index_select(2, slots)
        if not all(torch.all(view == 7.0).item() for view in (dst[:, :, :16], dst[:, :, -16:])):
            raise AssertionError("Arena guard overwritten")
        del dst, raw
        for order in ("NHD", "HND"):
            shape = (16, heads) if order == "NHD" else (heads, 16)
            pages = torch.full((layers, 2, blocks, *shape, dim), 7.0, device=dev, dtype=kv.dtype)
            if order == "HND":
                pages = pages.transpose(3, 4)
            pointers = torch.tensor(
                [page.data_ptr() for page in pages], device=dev, dtype=torch.int64
            )
            for start in ((16, 0) if check_partial and n > 16 else (0,)):
                _vllm_join_scatter_kernel[(layers * 2, n - start)](
                    lo,
                    hi,
                    slots[start:],
                    pointers,
                    n,
                    start,
                    *pages.stride()[1:5],
                    heads,
                    dim,
                    BLOCK_SIZE=16,
                    H_PAD=1 << (heads - 1).bit_length(),
                    D_PAD=1 << (dim - 1).bit_length(),
                    E8=e8,
                    num_warps=4,
                )
                paged = pages[:, :, slots // 16, slots % 16]
                if not torch.equal(paged[:, :, start:].view(torch.int16), kv[:, :, start:].view(torch.int16)):
                    raise AssertionError(f"{order} differs from source BF16 bits at offset {start}")
                if start and not torch.all(paged[:, :, :start] == 7.0).item():
                    raise AssertionError(f"{order} overwrote local prefix")
            if not all(torch.all(view == 7.0).item() for view in (pages[:, :, 0], pages[:, :, -1])):
                raise AssertionError(f"{order} guard overwritten")
            del pages, pointers
            if order == "NHD":
                del paged
        if not torch.equal(arena.view(torch.int16), kv.view(torch.int16)):
            raise AssertionError("Arena differs from source BF16 bits")
    torch.cuda.current_stream(dev).wait_stream(stream)
    return arena, paged, len(payload), count


@torch.inference_mode()
def run(args):
    os.environ["LORE_KV_BF16_ONLY"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from lore.config import primary_policy_manifest

    path = Path(args.model).resolve()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    docs = [s for s in prompts(args.prompts) if len(s) >= (24 if args.all_documents else 1501)]
    if not docs:
        raise ValueError("No benchmark prompts")
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **({"device_map": {"": 0}} if args.load_on_gpu else {}),
        )
        .eval()
        .to("cuda:0")
    )
    print("ready", path.name, len(docs), torch.cuda.get_device_name(), flush=True)
    os.makedirs(args.output.parent, exist_ok=True)
    if args.all_documents and (len(args.lengths) != 1 or args.start):
        raise ValueError("Specify one maximum length and start at document 0")
    lengths = args.lengths * len(docs) if args.all_documents else args.lengths
    failed = 0
    for i, length in enumerate(lengths, start=args.start):
        text = docs[i % len(docs)]
        if isinstance(text, list):
            ids = torch.tensor([text[: length + 8]], device="cuda", dtype=torch.long)
        else:
            ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][
                :, : length + 8
            ].cuda()
        if ids.size(1) < 24:
            raise ValueError("Prompt too short")
        suffix = ids[:, -8:]
        state = model(input_ids=ids[:, :-8], use_cache=True, logits_to_keep=1).past_key_values
        kv = torch.stack(
            [
                torch.stack((layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1)))
                for layer in state.layers
            ]
        ).contiguous()
        del state
        prefix = kv.shape[2]

        def logits(full):
            cache = DynamicCache(config=model.config)
            for j, pair in enumerate(full):
                cache.update(
                    pair[0].transpose(0, 1).unsqueeze(0).contiguous(),
                    pair[1].transpose(0, 1).unsqueeze(0).contiguous(),
                    j,
                )
            return model(
                input_ids=suffix, past_key_values=cache, use_cache=True, logits_to_keep=1
            ).logits.clone()

        reference = logits(kv)
        a, b, compressed, pieces = restored(kv)
        checks = {}
        warm_reference = None
        # Re-run the unmodified input to distinguish run-to-run variation.
        for label, value in (
            ("original_again", kv),
            ("arena", a),
            ("paged", b),
            ("original_last", kv),
        ):
            got = logits(value)
            if warm_reference is None:
                warm_reference = got
            checks[label] = dict(
                equal_to_repeated_original=torch.equal(warm_reference, got),
                exact=torch.equal(reference, got),
                finite=bool(torch.isfinite(got).all() and torch.isfinite(reference).all()),
                argmax_equal=torch.equal(reference.argmax(-1), got.argmax(-1)),
                changed=int((reference != got).sum().item()),
                max_error=float((reference.float() - got.float()).abs().max().item()),
            )
        equal = all(d["exact"] and d["finite"] for d in checks.values())
        if not equal:
            failed += 1
            print("logit mismatch", i, checks, flush=True)
        row = dict(
            timestamp=time.time(),
            source="fixed-suffix-diagnostic",
            gpu=torch.cuda.get_device_name(),
            model=path.parents[1].name,
            snapshot=path.name,
            iteration=i,
            tokens=prefix,
            requested_tokens=length,
            input_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
            bf16_bytes=kv.numel() * 2,
            encoded_bytes=compressed,
            pieces=pieces,
            layouts=["arena", "NHD", "HND"],
            codec="bf16e8",
            policy=primary_policy_manifest(),
            kv_bit_equal=True,
            guard_pages=True,
            suffix_logits_equal=equal,
            comparisons=checks,
        )
        with args.output.open("a") as out:
            out.write(json.dumps(row) + "\n")
        print("verified" if equal else "recorded", i, prefix, compressed, pieces, flush=True)
        del a, b, kv, reference, warm_reference, value, got
    if failed:
        raise AssertionError(
            f"Fixed-suffix logits differ on {failed} inputs. See comparisons in {args.output}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--load-on-gpu",
        action="store_true",
        help="Stream model weights directly to GPU 0 on low-memory hosts.",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--all-documents", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--lengths", default=[48, 255, 512, 1024, 2048, 4096], nargs="+", type=int)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
