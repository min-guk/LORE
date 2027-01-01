"""Identify the execution environment of a measured LORE cost profile."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from functools import lru_cache
from pathlib import Path

from lore.core.types import lore_env


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


@lru_cache(maxsize=128)
def _hash_file(path, stamp):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _hash_file(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=1)
def _runtime():
    versions = {}
    for package in ("torch", "triton", "vllm", "flash-attn", "flashinfer-python",
                    "transformers", "nvidia-nvcomp-cu12", "nvidia-nvcomp-cu13",
                    "quail-engine", "boto3", "botocore"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return digest([platform.node(), platform.release(), sys.version, sys.executable,
                   _text("/proc/sys/kernel/random/boot_id"), _text("/proc/driver/nvidia/version"),
                   _text("/proc/self/cgroup"), versions])


def _pid_namespace():
    # A container may be replaced on the same host and in the same cgroup.
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def _cuda_allocator():
    """Inspect an existing worker without importing torch or initializing CUDA."""
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_initialized():
        return None
    current = cuda.current_device()
    memory = cuda.memory
    fraction = getattr(memory, "get_per_process_memory_fraction", None)
    backend = getattr(memory, "get_allocator_backend", None)
    # A runtime may replace the allocator configuration after startup without
    # changing the environment or the per-process limit. Avoid a heap snapshot.
    settings = getattr(getattr(torch, "_C", None), "_accelerator_getAllocatorSettings", None)
    return [current, backend() if backend else None, fraction(current) if fraction else None,
            settings() if callable(settings) else None]


def _storage():
    store = lore_env("QUAIL_KV_STORE")
    if not store and lore_env("QUAIL_KV_PROFILE") == "1":
        store = lore_env("QUAIL_KV_PROFILE_STORE")
    inputs = [store]
    if store and "://" not in store:
        path = Path(store).resolve()
        inputs.append([str(path), path.stat().st_dev if path.exists() else None,
                       _file(path / "_manifest.json")])
    for name in ("IO_PROFILE", "SSD_PROFILE"):
        path = lore_env("QUAIL_KV_" + name)
        if path:
            inputs.append([path, _file(Path(path))])
    return digest(inputs)


def identify(key, engine, layout, codec):
    """Capture cost inputs at a query boundary without saving paths or credentials."""
    root = Path(__file__).resolve().parents[1]
    files = ("core/kv_policy.py", "core/kv_branch_store.py", "core/kv_store.py", "core/kv_codec.py", "core/kv_scatter.py",
             "core/profile_context.py", "core/kv_overlap.py", "core/hybrid_calibration.py",
             "quail/scheduling.py", "vllm/connector.py", "config.py")
    limits = ("cpu.max", "cpu.weight", "cpuset.cpus.effective", "cpuset.mems.effective",
              "memory.max", "memory.swap.max", "io.max")
    knobs = ("DIRECT", "READERS", "READ_SPLIT", "S3_REGION", "S3_CONNECTIONS", "SHARD_DIRS",
             "RESTORE_STREAM", "ARENA_GB", "PINNED_GB", "POOL_TOKENS", "UPLOAD_GB",
             "MODEL_REVISION", "RUN_FINGERPRINT", "REUSE_PARENTS", "SYNC_FREE", "BACKEND", "EMULATE_S3", "EMULATE_GBPS")
    env = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "VLLM_BATCH_INVARIANT",
           "VLLM_ATTENTION_BACKEND", "VLLM_ENABLE_V1_MULTIPROCESSING", "OMP_NUM_THREADS",
           "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "VLLM_USE_V2_MODEL_RUNNER",
           "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY",
           "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_REGION", "AWS_DEFAULT_REGION")
    return {
        "schema": 2, "engine": engine, "codec": codec,
        "device": digest([key, layout]), "runtime": digest([_runtime(), _pid_namespace(), _cuda_allocator()]),
        "source": digest({f: _file(root / f) for f in files}),
        "resources": digest([sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                             [_text("/sys/fs/cgroup/" + f) for f in limits]]),
        "settings": digest([[lore_env("QUAIL_KV_" + name) for name in knobs],
                            [os.environ.get(name) for name in env], lore_env("QUAIL_VLLM_GPU_MEM_UTIL")]),
        "storage": _storage(),
    }
