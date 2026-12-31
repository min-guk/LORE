"""Exercise upload allocation under controlled HBM pressure on an idle CUDA device."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from lore.core import kv_store


def probe(sizes, free_gib, warm_gib):
    gib = 1 << 30
    torch.cuda.empty_cache()
    avail, total = torch.cuda.mem_get_info()
    if not (avail > (free_gib + 1) * gib and free_gib > warm_gib + 4):
        raise RuntimeError("Insufficient free memory for this allocation test")
    # Reserve real live memory, then return a separate allocation to the caching allocator.
    live = torch.empty(avail - free_gib * gib, dtype=torch.uint8, device="cuda")
    if warm_gib:
        scratch = torch.empty(warm_gib * gib, dtype=torch.uint8, device="cuda")
        del scratch
    torch.cuda.synchronize()
    owner = SimpleNamespace(hbm_budget={})
    pool = kv_store._ensure_upload_pool(torch, 0, owner=owner, sizes=sizes)
    capacity = pool.capacity if pool else 0
    try:
        expected = kv_store._staging_size(owner.hbm_budget["transfer_bytes"], sizes, True)
        if capacity != expected:
            raise RuntimeError(f"Expected {expected} bytes, allocated {capacity}")
        return {
            "total": total,
            "target_free_gib": free_gib,
            "scratch_gib": warm_gib,
            "live": live.numel(),
            "budget": owner.hbm_budget,
            "upload_bytes": capacity,
            "individually_fit": sum(size <= capacity for size in sizes),
        }
    finally:
        kv_store._release_upload_owner(owner)
        del pool, live
        kv_store.release_upload_buffer()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one idle GPU")
    props = torch.cuda.get_device_properties(0)
    os.environ["LORE_KV_OVERLAP"] = "auto"
    sizes = sorted(f.stat().st_size for f in args.store.glob("*.qkv"))
    if not sizes:
        raise ValueError("No measured payloads")
    results = [
        probe(sizes, free, warm) for free, warm in ((16, 0), (16, 9), (12, 0), (8, 0), (7, 0))
    ]
    record = {"gpu": str(props.uuid), "file_sizes": sizes, "results": results}
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    for row in results:
        print(
            *(
                row[k]
                for k in ("target_free_gib", "scratch_gib", "upload_bytes", "individually_fit")
            )
        )


if __name__ == "__main__":
    main()
