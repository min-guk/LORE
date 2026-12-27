"""Measure planner CPU time using prefix lengths sampled for the LORE paper."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from lore.planner import DocumentCostSpec, HardwareProfile, LOREPlanner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cdf", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--copies", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1 or args.copies < 1:
        parser.error("repeat and copies must be positive")

    curves = json.loads(args.cdf.read_text())["curves"]
    samples = [n for v in curves.values() if v["benchmark"] == "QUAIL-B"
               for n in v["sorted_samples"]] * args.copies
    hw = HardwareProfile.h100_qwen3_8b_fp8(available_kv_hbm_gb=2.0)
    docs = [DocumentCostSpec(str(i), n, stored_bytes=n * hw.stored_kv_bytes_per_token,
                             tier=("s3", "nvme", "dram")[i % 3]) for i, n in enumerate(samples)]
    planner = LOREPlanner(hw)
    latencies = []
    for i in range(args.repeat + 1):
        start = time.perf_counter()
        plan = planner.plan_batch(docs, has_qcol2=True, layer_slab_gb=1.0)
        if i:
            latencies.append(time.perf_counter() - start)
    digest = hashlib.sha256(json.dumps(plan.to_dict(), sort_keys=True).encode()).hexdigest()
    print(json.dumps(dict(documents=len(docs), samples_s=latencies,
                          median_s=statistics.median(latencies), plan_sha256=digest)))


if __name__ == "__main__":
    main()
