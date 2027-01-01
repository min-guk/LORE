#!/usr/bin/env bash
# Run from a clean checkout. This script never chooses a GPU for you.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
export PYTHONPATH="$repo/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [[ $# -lt 3 ]]; then
    echo "Usage: node.sh check|cpu|gpu|controlled|live|report|plan WORKDIR smoke|single|multi|all|QUERY [options]" >&2
    exit 2
fi
stage=$1
work=$2
selection=$3
shift 3
case "$selection" in
    smoke|single|multi|all) group=(--suite "$selection") ;;
    *) group=(--queries "$selection") ;;
esac
case "$stage" in
    gpu|controlled|live)
        if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* || "$CUDA_VISIBLE_DEVICES" == -1 ]]; then
            echo "Assign a single available device via CUDA_VISIBLE_DEVICES before GPU work." >&2
            exit 2
        fi
        ;;
    check|cpu|report|plan) export CUDA_VISIBLE_DEVICES="" ;;
    *) echo "Unknown stage" >&2; exit 2 ;;
esac
command_base=(python -m benchmarks.conditional_joins.experiment)
extra=("$@")
compare_plan=false
if [[ "$stage" == plan ]]; then
    for option in "${extra[@]}"; do
        if [[ "$option" == --compare ]]; then compare_plan=true; fi
    done
fi
run_join_stage() {
    local command=("${command_base[@]}" "$@" --work "$work" "${group[@]}" "${extra[@]}")
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "$stage" != plan ]]; then
        "${command[@]}"
    fi
}
if [[ "$stage" != plan ]]; then
    mkdir -p "$work"
    exec 9>"$work/.join.lock"
    flock -n 9 || { echo "Work directory is busy" >&2; exit 1; }
fi
case "$stage" in
    check|plan) run_join_stage check ;;
    cpu) run_join_stage check; run_join_stage replay ;;
    report) run_join_stage report ;;
esac
if [[ "$compare_plan" == true ]]; then
    run_join_stage replay
fi
if [[ "$stage" == gpu || "$stage" == plan ]]; then
    if [[ "$stage" == plan || ! -s "$work/calibration.json" ]]; then
        run_join_stage calibrate
    fi
    if [[ "$stage" == plan || ! -s "$work/store.json" ]]; then
        run_join_stage build
    fi
fi
if [[ "$stage" == controlled && ! -s "$work/cpu.json" ]]; then
    echo "Run the CPU replay with the same selection before a controlled trial" >&2
    exit 2
fi
if [[ "$stage" == controlled || "$compare_plan" == true ]]; then
    run_join_stage run --mode controlled
fi
if [[ "$stage" == live || "$stage" == plan ]]; then
    run_join_stage run --mode live
fi
