"""Sample device-wide usage, including memory owned by vLLM subprocesses."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import contextmanager


@contextmanager
def device_reader(device_uuid: str):
    """Resolve a CUDA device by UUID so CUDA_VISIBLE_DEVICES remapping is safe."""
    import pynvml as nvml

    nvml.nvmlInit()
    try:
        uuid = str(device_uuid)
        if not uuid.startswith(("GPU-", "MIG-")):
            uuid = "GPU-" + uuid
        handle = nvml.nvmlDeviceGetHandleByUUID(uuid)
        yield lambda: int(nvml.nvmlDeviceGetMemoryInfo(handle).used)
    finally:
        nvml.nvmlShutdown()


@contextmanager
def sample_hbm(read_bytes: Callable[[], int], period_ms: int = 10):
    """Take boundary and periodic samples. Propagate background read errors."""
    if type(period_ms) is not int or period_ms < 1:
        raise ValueError("Expected positive integer sampling period")
    stats = {"peak_device_bytes": 0, "device_samples": 0}
    stop = threading.Event()
    errors = []

    def sample():
        used = read_bytes()
        if type(used) is not int or used <= 0:
            raise ValueError("Invalid device memory measurement")
        stats["peak_device_bytes"] = max(stats["peak_device_bytes"], used)
        stats["device_samples"] += 1

    def poll():
        try:
            while not stop.wait(period_ms / 1000):
                sample()
        except Exception as exc:
            errors.append(exc)

    sample()
    worker = threading.Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield stats
    finally:
        stop.set()
        worker.join()
    if errors:
        raise RuntimeError("Device memory sampling failed") from errors[0]
    sample()
