"""Run LORE's differential restoration calibration with the benchmark engine settings."""

import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--codec", choices=("bf16", "bf16e8"), required=True)
    args = ap.parse_args()
    os.environ.update(
        QUAIL_KV_CODEC=args.codec,
        LORE_KV_CODEC=args.codec,
        LORE_KV_BF16_ONLY="1",
        QUAIL_KV_STREAM_DUMP="1",
        QUAIL_KV_ASYNC_DUMP="0",
        LORE_REQUIRE_MEASURED_RESTORE="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    from benchmarks.multimodal.calibrate_and_run import calibrate_multimodal_profile

    args.scratch.mkdir(exist_ok=True, parents=True)
    print(
        calibrate_multimodal_profile(
            args.model,
            args.out,
            gpu_memory_utilization=0.8,
            enforce_eager=True,
            benchmark_flash=True,
            calibration_root=str(args.scratch),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
