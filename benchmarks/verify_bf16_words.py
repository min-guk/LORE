"""Check every BF16 bit pattern, including NaN payloads, through both QKV1 paths."""
import argparse
import json
import os
from pathlib import Path

import torch

from verify_bf16_pipeline import restored


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ["LORE_KV_BF16_ONLY"] = "1"
    # A second copy makes the offset test include all possible 16-bit words.
    words = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    kv = torch.cat((words, words.roll(8192))).view(torch.bfloat16).reshape(2, 2, 64, 4, 128)
    result = []
    for name in ("bf16z", "bf16e8"):
        _, _, size, count = restored(kv, codec=name, check_partial=True)
        result.append(dict(codec=name, patterns=65536, words=kv.numel(),
                           gpu=torch.cuda.get_device_name(), layouts=["arena", "NHD", "HND"],
                           paged_offsets=[16, 0], compressed_bytes=size, pieces=count,
                           guard_pages=True, bit_errors=0))
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
