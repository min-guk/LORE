"""Fail-closed calibration shared by the four vLLM benchmark modes."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path

from lore.config import primary_policy_env

CODECS = ("bf16", "bf16e8")
FIELDS = (
    "H2D_BPS",
    "A1_MS",
    "A2_MS",
    "TDEC_US",
    "RESTORE_OVERHEAD_US",
    "WAVE_SETUP_MS",
    "DECODE_STEP_MS",
    "IMG_BASE_MS",
    "IMG_TOK_MS",
    "AUD_BASE_MS",
    "AUD_TOK_MS",
)
ENGINE = {
    "dtype": "bfloat16",
    "max_model_len": 32768,
    "max_num_batched_tokens": 8192,
    "max_num_seqs": 32,
    "block_size": 16,
    "gpu_memory_utilization": 0.8,
    "attention": "FLASH_ATTN",
    "eager": True,
    "prefix_caching": True,
    "seed": 0,
    "async_scheduling": False,
    "tp": 1,
    "reader_threads": 8,
    "fetch_tokens": 128,
    "execution_tokens": 8192,
    "policy_version": "batch-v2",
    "cake_layout": "CAKEBF01",
    "single_request_profile": True,
    "slot_count_cap": 16,
    "direct_io": False,
}
ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def text_file(path):
    p = Path(path)
    return p.read_text().strip() if p.is_file() else None


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def model_identity(model):
    root = Path(model).resolve(strict=True)
    files = {}
    for p in sorted(root.iterdir()):
        if p.suffix in (".json", ".txt", ".jinja", ".model", ".py"):
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.suffix in (".safetensors", ".bin"):
            st = p.stat()
            files[p.name] = [st.st_size, st.st_mtime_ns, st.st_ino, str(p.resolve())]
    if "config.json" not in files or not any(x.endswith((".safetensors", ".bin")) for x in files):
        raise ValueError("Profiling needs a complete local checkpoint")
    return {"path": str(root), "files": files}


def gpu_identity():
    # Probe in a child. Initializing CUDA in the parent interferes with vLLM workers.
    code = """import torch
assert torch.cuda.device_count()==1, 'Select exactly one GPU per run'
p=torch.cuda.get_device_properties(0)
print(str(p.uuid))"""
    uuid = subprocess.check_output([sys.executable, "-c", code], text=True).strip().splitlines()[-1]
    if not uuid.startswith(("GPU-", "MIG-")):
        uuid = "GPU-" + uuid
    info = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={uuid}",
            "--query-gpu=uuid,name,compute_cap,pci.bus_id,driver_version,memory.total,power.limit,"
            "pcie.link.gen.max,pcie.link.width.max,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    if not info or "not found" in info.lower():
        raise RuntimeError("Cannot identify the selected GPU")
    return info


def volumes(store):
    path = Path(store).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = os.environ.get("LORE_KV_SHARD_DIRS") or os.environ.get("QUAIL_KV_SHARD_DIRS")
    return (
        [Path(s).resolve(strict=True) for s in raw.split(os.pathsep)]
        if raw
        else [(path if path.is_dir() else path.parent).resolve(strict=True)]
    )


def storage_identity(path):
    dev = path.stat().st_dev
    key = f"{os.major(dev)}:{os.minor(dev)}"
    mount = subprocess.check_output(
        [
            "findmnt",
            "--noheadings",
            "--output",
            "SOURCE,TARGET,FSTYPE,OPTIONS",
            "--target",
            str(path),
        ],
        text=True,
    ).strip()
    sysfs = Path("/sys/dev/block") / key
    return {
        "device": key,
        "mount": digest(mount),
        "block_bytes": text_file(sysfs / "queue/logical_block_size"),
        "read_ahead": text_file(sysfs / "queue/read_ahead_kb"),
        "scheduler": text_file(sysfs / "queue/scheduler"),
    }


def environment(args):
    runtime = ROOT / "src/lore"
    files = [
        *runtime.rglob("*.py"),
        *(ROOT / "benchmarks").glob("*hybrid*.py"),
        ROOT / "benchmarks/multimodal/calibrate_and_run.py",
        ROOT / "benchmarks/multimodal/sembench_all55.py",
    ]
    sources = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.name != "summarize_hybrid.py"
    }
    keys = (
        "vllm",
        "torch",
        "torchvision",
        "triton",
        "transformers",
        "tokenizers",
        "quail-b",
        "flashinfer-python",
        "flash-attn",
        "nvidia-libnvcomp-cu13",
        "nvidia-nvcomp-cu13",
        "nvidia-cuda-runtime",
        "numpy",
        "numba",
        "llvmlite",
        "pyarrow",
        "duckdb",
        "pandas",
        "nvidia-cudnn-cu13",
    )
    env = {
        k: digest(v)
        for k, v in os.environ.items()
        if (
            k.startswith(
                (
                    "CUDA_",
                    "LORE_",
                    "QUAIL_",
                    "VLLM_",
                    "NCCL_",
                    "NUMBA_",
                    "TRITON_",
                    "PYTORCH_",
                    "OMP_",
                    "MKL_",
                    "RAYON_",
                    "OPENBLAS_",
                )
            )
            or k in ("TOKENIZERS_PARALLELISM", "PYTHONHASHSEED", "LD_LIBRARY_PATH")
        )
        and k not in ("LORE_KV_SHARD_DIRS", "QUAIL_KV_SHARD_DIRS")
    }
    cpu = next(
        (
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "unknown",
    )
    return {
        "schema": 1,
        "node": platform.node(),
        "boot": text_file("/proc/sys/kernel/random/boot_id"),
        # A container can restart on the same physical host with the same
        # kernel boot ID, GPU UUID and mounted volumes.
        "pid_namespace": os.readlink("/proc/self/ns/pid"),
        "init_start_ticks": Path("/proc/1/stat").read_text().rsplit(")", 1)[1].split()[19],
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu": cpu,
        "affinity": sorted(os.sched_getaffinity(0)),
        "gpu": gpu_identity(),
        "limits": {
            n: text_file("/sys/fs/cgroup/" + n)
            for n in ("cpu.max", "memory.max", "cpuset.cpus.effective", "io.max")
        },
        "storage": [storage_identity(p) for p in volumes(args.store)],
        "model": model_identity(args.model),
        "suite": args.suite,
        "engine": ENGINE,
        "chunk": args.chunk,
        "batch": args.batch_size,
        "seekable_bf16e8": getattr(args, "tiles", False),
        "deferred_cake": getattr(args, "defer_cake", False),
        "codecs": list(CODECS),
        "primary": primary_policy_env(),
        "sources": sources,
        "python": [sys.executable, sys.version],
        "packages": {k: version(k) for k in keys},
        "env": env,
    }


def probe_disks(roots):
    """Read back private, synced files on every configured volume."""
    with tempfile.TemporaryDirectory(dir=roots[0]) as first, ExitStack() as stack:
        dirs = [Path(first)] + [
            Path(stack.enter_context(tempfile.TemporaryDirectory(dir=p))) for p in roots[1:]
        ]
        data = os.urandom(1 << 20)
        jobs = []
        for d in dirs:
            for i in range(8):
                path = d / str(i)
                with path.open("wb") as f:
                    for _ in range(32):
                        f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                jobs.append(path)

        def read(path):
            with path.open("rb", buffering=0) as f:
                if len(f.read(32 << 20)) != 32 << 20:
                    raise OSError("Incomplete disk calibration")

        elapsed = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in range(3):
                for path in jobs:
                    with path.open("rb") as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                start = time.perf_counter()
                list(pool.map(read, jobs))
                elapsed.append(time.perf_counter() - start)
    return {
        "seconds": elapsed,
        "bytes": len(jobs) * (32 << 20),
        "GBps": len(jobs) * (32 << 20) / sorted(elapsed)[1] / 1e9,
    }


def valid_profile(profile, model):
    if profile.get("model") != model:
        return False
    for field in FIELDS:
        value = profile.get("QUAIL_KV_" + field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return False
        if field in ("H2D_BPS", "A1_MS", "TDEC_US", "DECODE_STEP_MS") and not value:
            return False
    return True


def probe_h2d():
    """Time pinned-to-device DMA without starting CUDA in the scheduler process."""
    script = """
import json, torch
assert torch.cuda.device_count() == 1
n = 128 << 20
x = torch.zeros(n, pin_memory=True, dtype=torch.uint8)
y = torch.empty_like(x, device="cuda")
y.copy_(x, non_blocking=True)
torch.cuda.synchronize()
samples = []
for _ in range(7):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    y.copy_(x, non_blocking=True)
    end.record()
    end.synchronize()
    samples.append(start.elapsed_time(end) * 1e-3)
print(json.dumps({"seconds":samples,"bytes":n,"Bps":n/sorted(samples)[3]}))
"""
    result = subprocess.check_output([sys.executable, "-c", script], text=True)
    return json.loads(result.strip().splitlines()[-1])


def calibrate(args, directory):
    roots = volumes(args.store)
    result = {"storage": probe_disks(roots), "h2d": probe_h2d(), "profiles": {}}
    for codec in CODECS:
        output = directory / f"{codec}.json"
        print("PROFILE", args.suite, codec, flush=True)
        env = os.environ.copy()
        for field in FIELDS:
            for family in ("LORE_KV_", "QUAIL_KV_"):
                env.pop(family + field, None)
        for family in ("LORE_KV_", "QUAIL_KV_"):
            for suffix in (
                "SELECTOR",
                "PLAN",
                "SHARD_DIRS",
                "STORE",
                "DUMP",
                "STATS",
                "IO_PROFILE",
            ):
                env.pop(family + suffix, None)
        with ExitStack() as stack:
            shards = [stack.enter_context(tempfile.TemporaryDirectory(dir=p)) for p in roots]
            if len(roots) > 1:
                env["LORE_KV_SHARD_DIRS"] = os.pathsep.join(shards)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.profile_hybrid",
                    "--model",
                    args.model,
                    "--out",
                    str(output),
                    "--scratch",
                    shards[0],
                    "--codec",
                    codec,
                ],
                env=env,
                check=True,
            )
        result["profiles"][codec] = json.loads(output.read_text())
        result["profiles"][codec]["QUAIL_KV_H2D_BPS"] = result["h2d"]["Bps"]
    return result


def validate(bundle, identity, model):
    if bundle.get("environment") != identity or bundle.get("fingerprint") != digest(identity):
        return False
    data = bundle.get("measurements", {})
    if digest(data) != bundle.get("measurements_sha256"):
        return False
    rate = data.get("storage", {}).get("GBps", 0)
    if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
        return False
    return all(valid_profile(data.get("profiles", {}).get(c, {}), model) for c in CODECS)


def ensure(args):
    """Only the current environment can reuse a full, committed measurement set."""
    slot = args.profile_root or args.out.parent / ".profiles"
    slot = slot / digest(os.environ.get("CUDA_VISIBLE_DEVICES", ""))[:12]
    slot.mkdir(parents=True, exist_ok=True)
    active = slot / "active.json"
    with (slot / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity = environment(args)
        old = {}
        if active.is_file():
            try:
                old = json.loads(active.read_text())
                if validate(old, identity, args.model):
                    return old
            except (ValueError, TypeError, AttributeError):
                pass
        # Invalidate before doing any work. A failed A -> B -> A transition
        # must never pick up measurements from the first A.
        write(active, {"status": "calibrating", "fingerprint": digest(identity)})
        directory = slot / str(time.time_ns())
        directory.mkdir()
        write(directory / "environment.json", identity)
        measurements = calibrate(args, directory)
        if environment(args) != identity:
            raise RuntimeError("Environment changed during calibration, retry required")
        bundle = {
            "environment": identity,
            "fingerprint": digest(identity),
            "measurements": measurements,
            "measurements_sha256": digest(measurements),
            "measured_at_ns": time.time_ns(),
        }
        if not validate(bundle, identity, args.model):
            raise ValueError("Invalid or incomplete profile")
        write(directory / "profile.json", bundle)
        write(active, bundle)
        return bundle
