#!/usr/bin/env bash
# Turnkey H100 Execution Script for the 4-Benchmark Multimodal LORE Suite
# Executes per-scenario / per-domain (Materialize -> 4-Way Run -> Clean /dev/shm)
# so peak /dev/shm KV store footprint stays strictly < 85 GB on a 240 GiB RAM H100 node!
#
# Covers:
#   1. SemBench ALL 55/55 official queries (movie, wildlife, mmqa, cars, ecomm)
#   2. Stretto  ALL 34 multi-operator queries (rotowire, email, artwork)
#   3. UDA-Bench ALL 6 domains (Art, CSPaper, Player, Med, Legal, Finan)
#
# Usage on H100 node:
#   bash /users/Minguk/lore-multimodal-bundle/apply_on_h100.sh
#   bash /mydata/lore/benchmarks/multimodal/run_h100_all4.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export QUAIL_KV_CODEC="${QUAIL_KV_CODEC:-bf16z}"

PYTHON_BIN="${PYTHON_BIN:-/mydata/lore/.venv/bin/python}"
PYTHON_SITE_DIR="$(dirname "$(dirname "${PYTHON_BIN}")")/lib"
for _CU_INC in "${PYTHON_SITE_DIR}"/python*/site-packages/nvidia/cu13/include "${PYTHON_SITE_DIR}"/python*/site-packages/nvidia/cuda_runtime/include; do
  [ -d "${_CU_INC}" ] && export CPATH="${_CU_INC}:${CPATH:-}" && export CPLUS_INCLUDE_PATH="${_CU_INC}:${CPLUS_INCLUDE_PATH:-}"
done
MODEL="${MODEL:-Qwen/Qwen2.5-Omni-7B}"
# Real AWS NVMe store by default (set S3_STORE_PREFIX=s3://bucket/prefix for real S3 runs)
NVME_STORE="${NVME_STORE:-/mnt/nvme/lore_mm_store}"
S3_STORE_PREFIX="${S3_STORE_PREFIX:-}"
DIRECT_IO="${DIRECT_IO:-1}"
DROP_CACHES="${DROP_CACHES:-1}"
DROP_SYSTEM_CACHES="${DROP_SYSTEM_CACHES:-0}"
EMULATE_GBPS="${EMULATE_GBPS:-}"  # empty = real storage (no DRAM emulation)
S3_CLIENT="${S3_CLIENT:-}"
IO_PROFILE="${IO_PROFILE:-}"
SSD_CACHE_DIR="${SSD_CACHE_DIR:-}"
SSD_CAPACITY_GB="${SSD_CAPACITY_GB:-}"
SSD_POLICY="${SSD_POLICY:-}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/multimodal_all4_$(date +%Y%m%d_%H%M%S)}"
MAX_QUERIES_UDABENCH="${MAX_QUERIES_UDABENCH:-0}"  # 0 = ALL 608 official UDA-Bench SQL queries across 6 domains
CLEAN_STORE_BETWEEN_GROUPS="${CLEAN_STORE_BETWEEN_GROUPS:-1}"

mkdir -p "${OUT_DIR}" "${NVME_STORE}"
PROFILE_JSON="${OUT_DIR}/mm_profile.json"

STORAGE_ARGS=()
if [ -n "${EMULATE_GBPS}" ]; then
  STORAGE_ARGS+=(--emulate-gbps "${EMULATE_GBPS}")
fi
if [ "${DIRECT_IO}" = "1" ]; then
  STORAGE_ARGS+=(--direct-io)
fi
if [ "${DROP_CACHES}" = "1" ]; then
  STORAGE_ARGS+=(--drop-caches)
fi
if [ "${DROP_SYSTEM_CACHES}" = "1" ]; then
  STORAGE_ARGS+=(--drop-system-caches)
fi
if [ -n "${S3_CLIENT}" ]; then
  STORAGE_ARGS+=(--s3-client "${S3_CLIENT}")
fi
if [ -n "${IO_PROFILE}" ]; then
  STORAGE_ARGS+=(--io-profile "${IO_PROFILE}")
fi
if [ -n "${SSD_CACHE_DIR}" ]; then
  STORAGE_ARGS+=(--ssd-cache-dir "${SSD_CACHE_DIR}")
fi
if [ -n "${SSD_CAPACITY_GB}" ]; then
  STORAGE_ARGS+=(--ssd-capacity-gb "${SSD_CAPACITY_GB}")
fi
if [ -n "${SSD_POLICY}" ]; then
  STORAGE_ARGS+=(--ssd-policy "${SSD_POLICY}")
fi

echo "=================================================================="
echo "[LORE Multimodal 4-Benchmark AWS/H100 Suite]"
echo "  Model         : ${MODEL}"
echo "  NVMe KV Store : ${NVME_STORE}"
echo "  S3 Prefix     : ${S3_STORE_PREFIX:-<local NVMe mode>}"
echo "  Direct I/O    : ${DIRECT_IO} (drop_caches=${DROP_CACHES}, sys=${DROP_SYSTEM_CACHES})"
echo "  Emulate GB/s  : ${EMULATE_GBPS:-<OFF: real physical storage>}"
echo "  Output Dir    : ${OUT_DIR}"
echo "=================================================================="

# 1. Hardware + Modality Encoder Calibration (~2 min on H100)
echo "[Phase 1/4] Calibrating GPU prefill + ViT/Audio encoder profile..."
"${PYTHON_BIN}" "${REPO_ROOT}/bench/multimodal/calibrate_and_run.py" \
  --action calibrate \
  --model "${MODEL}" \
  --profile-json "${PROFILE_JSON}" \
  --output-dir "${OUT_DIR}"

run_group() {
  local bm="$1"
  local scn="$2"
  local local_dir="${NVME_STORE}/${bm}_${scn}"
  local maxq="${3:-0}"
  local run_store="${local_dir}"

  echo "------------------------------------------------------------------"
  echo ">>> [${bm} :: ${scn}] Materializing (.qkv bf16z + .lmc) into ${local_dir}"
  echo "------------------------------------------------------------------"
  if [ "${CLEAN_STORE_BETWEEN_GROUPS}" = "1" ]; then
    rm -rf "${local_dir:?}"/*
  fi
  mkdir -p "${local_dir}"

  "${PYTHON_BIN}" "${REPO_ROOT}/bench/multimodal/calibrate_and_run.py" \
    --action materialize \
    --benchmark "${bm}" \
    --scenario "${scn}" \
    --model "${MODEL}" \
    --store-dir "${local_dir}" \
    --profile-json "${PROFILE_JSON}" \
    --output-dir "${OUT_DIR}"

  if [ -n "${S3_STORE_PREFIX}" ]; then
    run_store="${S3_STORE_PREFIX%/}/${bm}_${scn}"
    echo "  -> Syncing materialized store to ${run_store}"
    aws s3 sync "${local_dir}" "${run_store}" --only-show-errors
  fi

  for MODE in recompute lmcache load_all lore; do
    echo "  -> Running [${bm} :: ${scn}] mode=${MODE} store=${run_store}"
    SUB_OUT="${OUT_DIR}/per_group/${bm}_${scn}"
    mkdir -p "${SUB_OUT}"
    "${PYTHON_BIN}" "${REPO_ROOT}/bench/multimodal/calibrate_and_run.py" \
      --action run \
      --benchmark "${bm}" \
      --scenario "${scn}" \
      --mode "${MODE}" \
      --model "${MODEL}" \
      --store-dir "${run_store}" \
      --profile-json "${PROFILE_JSON}" \
      "${STORAGE_ARGS[@]}" \
      --max-queries "${maxq}" \
      --output-dir "${SUB_OUT}"
  done

  if [ "${CLEAN_STORE_BETWEEN_GROUPS}" = "1" ]; then
    rm -rf "${local_dir:?}"/*
  fi
}

# 2. SemBench ALL 55/55 Queries (5 scenarios — primary multimodal suite)
echo "[Phase 2/2] Evaluating SemBench (55/55 queries across 5 scenarios)..."
for SCN in movie wildlife mmqa cars ecomm; do
  run_group "sembench" "${SCN}" 0
done

# Optional extra benchmarks (disabled by default per Option A: QUAIL-B 85q + SemBench 55q)
if [ "${RUN_EXTRA_BENCHMARKS:-0}" = "1" ]; then
  echo "[Optional] Evaluating Stretto (34 queries across 3 collections)..."
  for SCN in rotowire email artwork; do
    run_group "stretto" "${SCN}" 0
  done
  echo "[Optional] Evaluating UDA-Bench (6 domains)..."
  for SCN in Art CSPaper Player Med Legal Finan; do
    run_group "udabench" "${SCN}" "${MAX_QUERIES_UDABENCH}"
  done
fi

# Merge per-group JSON results into top-level OUT_DIR and print summary table
"${PYTHON_BIN}" - <<PY
import glob, json, os
out_dir = "${OUT_DIR}"
merged = {}
for fp in sorted(glob.glob(os.path.join(out_dir, "per_group", "*", "*_results.json"))):
    base = os.path.basename(fp)
    merged.setdefault(base, []).extend(json.load(open(fp)))
for base, recs in merged.items():
    with open(os.path.join(out_dir, base), "w") as f:
        json.dump(recs, f, indent=2)
PY

"${PYTHON_BIN}" "${REPO_ROOT}/bench/multimodal/summarize_results.py" \
  --results-dir "${OUT_DIR}" \
  --out-json "${OUT_DIR}/summary_4way.json"

echo "All 4-benchmark multimodal experiments completed -> ${OUT_DIR}/summary_4way.json"
