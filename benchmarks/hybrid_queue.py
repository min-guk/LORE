"""Isolate models and policies in fresh processes. Keep only per-query reports."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from lore.vllm.hybrid_variants import VARIANTS

# Keep the two AGENT groups on the same store. Their input documents overlap.
JOBS = {
    "cuad": ("quailb", ["CUAD"]),
    "sales": ("quailb", ["SALES", "SUPPORT"]),
    "wrench": ("quailb", ["WRENCH"]),
    "runs": ("quailb", ["RUNS"]),
    "agent": ("quailb", ["AGENT", "REL-AGENT"]),
    "lep": ("quailb", ["LEP", "FEV"]),
    "bio": ("quailb", ["BIO"]),
    "imdb": ("quailb", ["IMDB"]),
    "movie": ("sembench", ["Movie"]),
    "wildlife": ("sembench", ["Wildlife", "Cars"]),
    "mmqa": ("sembench", ["MMQA"]),
    "ecomm": ("sembench", ["EComm"]),
}
PHASES = (("recompute", "materialize", "cake", "cacheflow"), ("materialize_lore", "lore"))
# Complete all four modes on the longest inputs with a four-token output
# budget before spending time on the joins. Keep the original full job too.
PREFILL = ("EComm-Q13", "EComm-Q2")
ECOMM_SUBSETS = {
    "ecomm_prefill": PREFILL,
    "ecomm_peak": ("EComm-Q9",),
    "ecomm_other": tuple(
        f"EComm-Q{i}" for i in range(1, 15) if f"EComm-Q{i}" not in (*PREFILL, "EComm-Q9")
    ),
    "ecomm_rest": tuple(f"EComm-Q{i}" for i in range(1, 15) if f"EComm-Q{i}" not in PREFILL),
}


CUAD_SUBSETS = {
    "cuad_focus": ("CUAD-1",),
    "cuad_peak": ("CUAD-9",),
    "cuad_other": tuple(f"CUAD-{i}" for i in range(1, 16) if i != 9),
    "cuad_more": tuple(f"CUAD-{i}" for i in range(2, 16)),
}


RUNS_SUBSETS = {
    "runs_preview": ("RUNS-1",),
    "runs_peak": ("RUNS-1",),
    "runs_classify": ("RUNS-2",),
    "runs_patch": ("RUNS-3",),
    "runs_messages": ("RUNS-4",),
}


def select_job(job):
    if job in RUNS_SUBSETS:
        return "quailb", ["RUNS"], RUNS_SUBSETS[job]
    if job in CUAD_SUBSETS:
        return "quailb", ["CUAD"], CUAD_SUBSETS[job]
    queries = ECOMM_SUBSETS.get(job, ())
    suite, groups = JOBS["ecomm" if queries else job]
    return suite, groups, queries


def done(output, mode, trials=0):
    if not (output / "config.json").is_file():
        return False
    qids = json.loads((output / "config.json").read_text())["queries"]
    roots = [output / mode]
    if mode in ("cake", "cacheflow", "recompute", "lore", *VARIANTS):
        roots += [output / mode / "trials" / "native" / str(i) for i in range(trials)]
    if (
        mode in ("cake", "cacheflow")
        and os.environ.get("LORE_HYBRID_AUDIT", "1") == "1"
        and not (output / mode / "audit.json").is_file()
    ):
        return False
    return bool(qids) and all((root / (q + ".json")).is_file() for q in qids for root in roots)


def run_phase(args, job, modes):
    suite, groups, queries = select_job(job)
    output = args.out / job
    model = args.qwen if suite == "quailb" else args.omni
    data = args.quail_data if suite == "quailb" else args.sem_data
    with ExitStack() as stack:
        # These are the only trees cleaned up after the experiment.
        roots = [
            stack.enter_context(TemporaryDirectory(prefix=f"{job}-", dir=p)) for p in args.scratch
        ]
        index = Path(roots[0]) / "index"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
        for name in ("QUAIL_KV_SHARD_DIRS", "LORE_KV_SHARD_DIRS"):
            env.pop(name, None)
        if len(roots) > 1:
            env["LORE_KV_SHARD_DIRS"] = os.pathsep.join(roots)
        ok = True
        for mode in modes:
            if mode.startswith("materialize") and all(
                done(output, m, args.trials) for m in modes if not m.startswith("materialize")
            ):
                continue
            if (
                mode != "recompute"
                and not mode.startswith("materialize")
                and done(output, mode, args.trials)
            ):
                continue
            command = [
                sys.executable,
                "-m",
                "benchmarks.run_hybrid",
                "--suite",
                suite,
                "--groups",
                *groups,
                "--mode",
                mode,
                "--model",
                model,
                "--data",
                str(data),
                "--labels",
                str(args.labels),
                "--out",
                str(output),
                "--store",
                str(index),
                "--chunk",
                str(args.chunk),
            ]
            if args.trials and mode in ("cake", "cacheflow", "recompute", "lore", *VARIANTS):
                command.extend(["--trials", str(args.trials)])
            if job == "agent":
                command.append("--defer-cake")
                if mode == "cake":
                    from benchmarks.hybrid_compact import rotate_scratch_store

                    if modes[-1] != "cake":
                        raise ValueError("Cake must be the last user of the temporary raw store")
                    rotate_scratch_store(roots, output)
            if job == "runs_preview":
                command.extend(["--preview", "16"])
            if args.planners:
                command.append("--tiles")
            if queries:
                command.extend(["--queries", *queries])
            for attempt in range(2):
                log = args.logs / f"{job}-{mode}-{time.time_ns()}.log"
                print("START", job, mode, time.strftime("%Y%m%d-%H%M%S"), log, flush=True)
                lock = args.exclusive_lock or (
                    args.restore_lock
                    if mode
                    in ("cake", "cacheflow", "lore", "lore_raw", "cacheflow_read", *VARIANTS)
                    else None
                )
                with log.open("xb") as f, lock.open("a") if lock else nullcontext() as guard:
                    if guard:
                        fcntl.flock(guard, fcntl.LOCK_EX)
                    rc = subprocess.run(
                        command, env=env, stdout=f, stderr=subprocess.STDOUT, check=False
                    ).returncode
                if rc == 75:
                    return 75
                if rc == 0 and (mode.startswith("materialize") or done(output, mode, args.trials)):
                    print("OK", job, mode, flush=True)
                    break
                print("FAIL", job, mode, attempt, rc, log, flush=True)
            else:
                ok = False
                if mode.startswith("materialize") or mode == "recompute":
                    break
        return 0 if ok else 1


def run_job(args, job):
    phases = PHASES
    if job == "ecomm_prefill":
        phases = (("recompute",), PHASES[1], PHASES[0][1:])
    if args.controls:
        # Read-only controls use the same BF16 store while it is still live.
        phases = (PHASES[0] + ("cacheflow_read", "lore_raw"), PHASES[1])
    if args.planners:
        raw = PHASES[0][1:] + (("cacheflow_read", "lore_raw") if args.controls else ())
        phases = (("recompute",), PHASES[1] + ("lore_split", "lore_cf_grid", "lore_cf_doc"), raw)
    if job == "agent":
        phases = tuple(
            (*[m for m in modes if m != "cake"], "cake") if "cake" in modes else modes
            for modes in phases
        )
    for _ in range(3):
        for modes in phases:
            result = run_phase(args, job, modes)
            if result == 75:
                print("Environment changed, restarting", job, flush=True)
                break
            if result:
                return False
        else:
            return True
    raise RuntimeError(f"Unstable environment during {job}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True)
    ap.add_argument(
        "--jobs",
        choices=(*JOBS, *ECOMM_SUBSETS, *CUAD_SUBSETS, *RUNS_SUBSETS),
        nargs="+",
        required=True,
    )
    ap.add_argument("--scratch", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--quail-data", type=Path, required=True)
    ap.add_argument("--sem-data", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--omni", required=True)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument(
        "--restore-lock",
        type=Path,
        help="Serialize CacheFlow and LORE processes across GPUs on low-RAM hosts.",
    )
    ap.add_argument(
        "--exclusive-lock",
        type=Path,
        help="Serialize complete benchmark processes, including preparation",
    )
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--planners", action="store_true", help="Also measure three LORE ablations")
    ap.add_argument(
        "--trials", type=int, default=0, help="Additional repetitions for the four timed modes"
    )
    args = ap.parse_args()
    if args.trials < 0 or ("cuad" in args.jobs and set(args.jobs).intersection(CUAD_SUBSETS)):
        ap.error("Check trial count and duplicate CUAD queries")
    if len(set(args.jobs)) != len(args.jobs) or (
        "ecomm" in args.jobs and set(args.jobs).intersection(ECOMM_SUBSETS)
    ):
        ap.error("Select each query only once. Use ecomm or its subsets.")
    subsets = [select_job(j)[2] for j in args.jobs]
    ids = [q for queries in subsets for q in queries]
    if len(ids) != len(set(ids)) or (
        "runs" in args.jobs and set(args.jobs).intersection(RUNS_SUBSETS)
    ):
        ap.error("Do not overlap query subsets")
    args.scratch = [p.resolve() for p in args.scratch]
    for root in [args.logs, *args.scratch]:
        root.mkdir(parents=True, exist_ok=True)
    failed = [job for job in args.jobs if not run_job(args, job)]
    if failed:
        raise SystemExit(f"Check logs for failed jobs: {failed}")
    print("FINISHED", args.gpu, flush=True)


if __name__ == "__main__":
    main()
