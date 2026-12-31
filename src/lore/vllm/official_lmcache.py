"""Official LMCache (>=0.5.9) multi-process server & vLLM V1 connector helpers.

Provides a clean lifecycle wrapper around the official ``lmcache server``
(``LMCacheMPConnector`` + L2 adapters ``fs_native`` / ``s3``) so both QUAIL-B
(``lore/vllm/connector.py``) and SemBench (``lore/runtime/multimodal.py``)
can benchmark upstream LMCache over local NVMe (``O_DIRECT``), Amazon S3
Standard, and Amazon S3 Express One Zone using identical cold-cache semantics.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

L2Tier = Literal["nvme", "fs", "s3", "s3express"]


OFFICIAL_BUILD = "lmcache-0.5.9-mp-upstream-cuda"


def verify_upstream(verbose: bool = False) -> str:
    """Require unmodified installed files and a working native CUDA extension."""
    import base64
    import hashlib
    from importlib.metadata import distribution
    from importlib.util import find_spec

    # The paper runners can use a wheel built against their locked torch ABI.
    # Select it before importing LMCache, also for MP workers and the server.
    site = os.environ.get("LORE_LMCACHE_SITE")
    if not site and os.environ.get("LORE_RUN_ROOT"):
        site = os.path.join(os.environ["LORE_RUN_ROOT"], "lm-build", "clean")
    if site and os.path.isdir(site):
        if site not in sys.path:
            sys.path.insert(0, site)
        inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([site, *filter(None, inherited)]))
    for package, pinned in (("vllm", "0.29.0"), ("lmcache", "0.5.9")):
        dist = distribution(package)
        spec = find_spec(package)
        if (dist.version != pinned or not spec or not spec.origin
                or Path(spec.origin).resolve() != dist.locate_file(f"{package}/__init__.py").resolve()):
            raise RuntimeError(f"Expected upstream {package}=={pinned} with matching package metadata")
        files = [f for f in dist.files or () if str(f).startswith(package + "/")
                 and (f.suffix == ".py" or package == "lmcache" and f.suffix == ".so")]
        if not files:
            raise RuntimeError(f"Missing wheel RECORD for {package}")
        for f in files:
            if not f.hash or f.hash.mode != "sha256":
                raise RuntimeError(f"Missing SHA256 for {f}")
            with dist.locate_file(f).open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").digest()
            if base64.urlsafe_b64encode(digest).decode().rstrip("=") != f.hash.value:
                raise RuntimeError(f"Modified {f}. Use an unmodified upstream installation.")
        if verbose:
            print(f"[verify] {package}=={pinned} verified {len(files)} files at {spec.origin}")

    import torch  # noqa: F401
    import lmcache.cuda_ops  # noqa: F401
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector  # noqa: F401
    return OFFICIAL_BUILD


def cache_generation() -> str:
    """Use one public LMCache salt throughout population and evaluation."""
    salt = os.environ.get("LORE_LMCACHE_GENERATION", "").strip()
    if salt and (len(salt) > 48 or not salt.isascii() or
                 any(not (c.isalnum() or c in "-_") for c in salt)):
        raise ValueError("Invalid LORE_LMCACHE_GENERATION")
    if not salt and os.environ.get("LORE_LMCACHE_EXPECTED_COLD_CHUNKS"):
        raise ValueError("Cold population requires LORE_LMCACHE_GENERATION")
    return salt


def check_cold_population(metrics: dict[str, float], expected: int) -> bool:
    """Validate one cold seed on a new MP server before marking its store complete."""
    if expected <= 0:
        raise ValueError("Expected a positive number of unique LMCache chunks")

    def count(name):
        values = [v for k, v in metrics.items() if k.split("{")[0] == "lmcache_mp_l2_" + name]
        if any(v < 0 or not float(v).is_integer() for v in values):
            raise ValueError(f"Invalid LMCache count for {name}")
        return sum(values) if values else None

    lookups = count("prefetch_lookup_objects_chunks_total")
    loaded = count("prefetch_load_submitted_objects_chunks_total")
    submitted = count("store_submitted_objects_chunks_total")
    completed = count("store_completed_objects_chunks_total")
    if loaded:
        raise RuntimeError(f"Cold LMCache population read {loaded} L2 chunks")
    for n in (lookups, submitted, completed):
        if n is not None and n > expected:
            raise RuntimeError(f"Cold LMCache population exceeded {expected} chunks")
    # MP omits some zero-valued counters. A complete one-for-one population
    # still needs the exact lookup, submission and completion counts.
    return lookups == submitted == completed == expected


def find_free_port(host: str = "127.0.0.1") -> int:
    """Return an available TCP port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def build_l2_adapter_spec(
    tier: L2Tier,
    *,
    base_path: str = "",
    use_odirect: bool = True,
    num_workers: int = 8,
    s3_bucket: str = "",
    s3_region: str = "us-east-2",
    s3_az: str = "use2-az1",
    s3_num_io_threads: int = 64,
    s3_prefer_http2: bool = True,
    max_capacity_gb: float = 0.0,
) -> dict[str, Any]:
    """Build an official ``lmcache>=0.5.9`` ``--l2-adapter`` JSON spec.

    Matches ``FSNativeL2AdapterConfig``, ``FSL2AdapterConfig``, and
    ``S3L2AdapterConfig`` in ``lmcache.v1.distributed.l2_adapters``.
    """
    if tier == "nvme":
        if not base_path:
            raise ValueError("base_path is required for tier='nvme'")
        spec: dict[str, Any] = {
            "type": "fs_native",
            "base_path": base_path,
            "use_odirect": bool(use_odirect),
            "num_workers": int(num_workers),
        }
        if max_capacity_gb > 0:
            spec["max_capacity_gb"] = float(max_capacity_gb)
            spec["eviction"] = {
                "eviction_policy": "LRU",
                "trigger_watermark": 0.9,
                "eviction_ratio": 0.15,
            }
        return spec

    if tier == "fs":
        if not base_path:
            raise ValueError("base_path is required for tier='fs'")
        return {
            "type": "fs",
            "base_path": base_path,
            "use_odirect": bool(use_odirect),
        }

    if tier in ("s3", "s3express"):
        bucket = s3_bucket.strip()
        if bucket.startswith("s3://"):
            bucket = bucket[len("s3://") :].split("/", 1)[0]
        if not bucket:
            raise ValueError(f"s3_bucket is required for tier={tier!r}")
        if tier == "s3express":
            endpoint = f"s3://{bucket}.s3express-{s3_az}.{s3_region}.amazonaws.com"
            enable_s3x = True
        else:
            endpoint = f"s3://{bucket}.s3.{s3_region}.amazonaws.com"
            enable_s3x = False
        spec = {
            "type": "s3",
            "s3_endpoint": endpoint,
            "s3_region": s3_region,
            "s3_num_io_threads": int(s3_num_io_threads),
            "s3_prefer_http2": bool(s3_prefer_http2),
            "s3_enable_s3express": enable_s3x,
            "max_capacity_gb": float(max_capacity_gb),
        }
        return spec

    raise ValueError(f"Unsupported LMCache L2 tier: {tier!r}")


def build_official_lmcache_kv_transfer_config(
    *,
    host: str = "127.0.0.1",
    port: int = 5555,
    kv_role: str = "kv_both",
    chunk_size: int = 256,
    save_unfull_chunk: bool = False,
    eager_prefetch: bool = False,
    mq_timeout: float = 120.0,
    extra_overrides: dict[str, Any] | None = None,
    as_dict: bool = False,
) -> Any:
    """Return a vLLM V1 ``KVTransferConfig`` wired to official ``LMCacheMPConnector``."""
    host_url = host if "://" in host else f"grpc://{host}"
    extra: dict[str, Any] = {
        "lmcache.mp.host": host_url,
        "lmcache.mp.port": int(port),
        "lmcache.mp.chunk_size": int(chunk_size),
        "lmcache.mp.save_unfull_chunk": bool(save_unfull_chunk),
        "lmcache.mp.eager_prefetch": bool(eager_prefetch),
        "lmcache.mp.mq_timeout": float(max(mq_timeout, 300.0)),
        "lmcache.mp.heartbeat_interval": 120.0,
    }
    if extra_overrides:
        extra.update(extra_overrides)
    payload = dict(
        kv_connector="LMCacheMPConnector",
        kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
        kv_role=kv_role,
        kv_connector_extra_config=extra,
        kv_load_failure_policy="fail",
    )
    if as_dict:
        return payload
    from vllm.config import KVTransferConfig
    return KVTransferConfig(**payload)


@dataclass
class OfficialLMCacheServer:
    """Managed subprocess wrapper around the official ``lmcache server``."""

    l2_adapter: dict[str, Any] | None = None
    host: str = "127.0.0.1"
    port: int = 0
    http_port: int = 0
    chunk_size: int = 256
    l1_size_gb: float = 8.0
    eviction_policy: str = "LRU"
    max_workers: int = 4
    log_path: str | None = None
    startup_timeout_s: float = 90.0
    extra_args: list[str] = field(default_factory=list)
    _proc: subprocess.Popen[bytes] | None = field(default=None, init=False, repr=False)
    _log_fh: Any = field(default=None, init=False, repr=False)

    def command(self) -> list[str]:
        if self.port <= 0:
            self.port = find_free_port(self.host)
        if self.http_port <= 0:
            self.http_port = find_free_port(self.host)

        lmc_bin = shutil.which("lmcache")
        if lmc_bin and Path(lmc_bin).parent == Path(sys.executable).parent:
            cmd = [lmc_bin, "server"]
        else:
            cmd = [sys.executable, "-m", "lmcache.cli.main", "server"]

        cmd.extend(
            [
                "--transport",
                "grpc",
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--http-host",
                self.host,
                "--http-port",
                str(self.http_port),
                "--chunk-size",
                str(self.chunk_size),
                "--l1-size-gb",
                str(self.l1_size_gb),
                "--eviction-policy",
                self.eviction_policy,
                "--max-workers",
                str(self.max_workers),
            ]
        )
        if self.l2_adapter is not None:
            cmd.extend(["--l2-adapter", json.dumps(self.l2_adapter)])
        cmd.extend(self.extra_args)
        return cmd

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = self.read_log_tail()
                raise RuntimeError(
                    f"Official lmcache server exited early (rc={self._proc.returncode}).\n"
                    f"Command: {' '.join(self._last_cmd)}\n"
                    f"Log tail:\n{tail}"
                )
            try:
                with socket.create_connection((self.host, self.port), timeout=0.5):
                    if self.http_port <= 0:
                        return
                    with socket.create_connection((self.host, self.http_port), timeout=0.5):
                        return
            except OSError:
                time.sleep(0.25)
        tail = self.read_log_tail()
        self.stop()
        raise TimeoutError(
            f"Official lmcache server did not listen on {self.host}:{self.port} (http {self.http_port}) "
            f"within {self.startup_timeout_s:.1f}s.\nLog tail:\n{tail}"
        )

    def read_log_tail(self, max_chars: int = 4000) -> str:
        if not self.log_path or not os.path.exists(self.log_path):
            return ""
        try:
            with open(self.log_path, "rb") as f:
                data = f.read()
            return data[-max_chars:].decode("utf-8", errors="replace")
        except OSError:
            return ""

    def start(self) -> "OfficialLMCacheServer":
        if self._proc is not None and self._proc.poll() is None:
            return self
        if self.l2_adapter and self.l2_adapter.get("type") in ("fs_native", "fs"):
            os.makedirs(self.l2_adapter["base_path"], exist_ok=True)
        cmd = self.command()
        self._last_cmd = cmd
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTHONFAULTHANDLER", "1")
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            self._log_fh = open(self.log_path, "wb")
            stdout_dst = self._log_fh
        else:
            stdout_dst = subprocess.DEVNULL
        self._proc = subprocess.Popen(
            cmd,
            stdout=stdout_dst,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        self._wait_ready()
        return self

    def clear_l1(self) -> bool:
        """Clear L1 DRAM cache via HTTP endpoint (leaves L2 NVMe/S3 intact)."""
        import urllib.request

        url = f"http://{self.host}:{self.http_port}/cache/clear"
        for method in ("POST", "GET"):
            try:
                req = urllib.request.Request(url, method=method)
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except Exception:
                continue
        return False

    def cache_metrics(self) -> dict[str, float]:
        """Return cache and I/O counters from the live MP process."""
        counters = {}
        for line in self.fetch_metrics().splitlines():
            if not line or line.startswith("#"):
                continue
            key, _, value = line.rpartition(" ")
            if any(word in key.lower() for word in ("l2", "hit", "retrieve", "store", "prefetch", "lookup")):
                try:
                    counters[key] = float(value)
                except ValueError:
                    continue
        return counters

    def drain_stores(self, timeout_s: float = 600.0, *, require_writes=False) -> dict[str, float]:
        """Do not mark a population complete while MP still has L2 writes pending."""
        start = time.monotonic()
        expected = os.environ.get("LORE_LMCACHE_EXPECTED_COLD_CHUNKS")
        if expected:
            cache_generation()
        while time.monotonic() - start < timeout_s:
            metrics = self.cache_metrics()
            if expected:
                if check_cold_population(metrics, int(expected)):
                    return metrics
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError("LMCache MP exited during cold population")
                time.sleep(0.5)
                continue
            submitted = sum(v for k, v in metrics.items() if "l2_store_submitted_objects" in k)
            completed = sum(v for k, v in metrics.items() if "l2_store_completed_objects" in k)
            if submitted > 0 and completed >= submitted:
                return metrics
            if submitted == 0 and metrics and not require_writes and time.monotonic() - start >= 2:
                return metrics
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError("LMCache MP exited while draining stores")
            time.sleep(0.5)
        raise TimeoutError("LMCache L2 writes did not complete or metrics were unavailable")

    def fetch_metrics(self) -> str:
        """Return Prometheus metrics text from the server's HTTP endpoint."""
        import urllib.request

        url = f"http://{self.host}:{self.http_port}/metrics"
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            return ""

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5.0)
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

    def __enter__(self) -> "OfficialLMCacheServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def server_from_env() -> OfficialLMCacheServer | None:
    """Build an ``OfficialLMCacheServer`` when ``LMCACHE_L2_TIER`` is set in env.

    Returns ``None`` if the caller already launched an external ``lmcache server``
    and only configured ``LMCACHE_MP_HOST`` / ``LMCACHE_MP_PORT``.
    """
    tier = os.environ.get("LMCACHE_L2_TIER", "").strip().lower()
    if not tier:
        return None
    if tier not in ("nvme", "fs", "s3", "s3express"):
        raise ValueError(f"Unsupported LMCACHE_L2_TIER={tier!r}")
    l2 = build_l2_adapter_spec(
        tier,  # type: ignore[arg-type]
        base_path=os.environ.get("LMCACHE_L2_PATH", ""),
        use_odirect=os.environ.get("LMCACHE_ODIRECT", "1") != "0",
        num_workers=int(os.environ.get("LMCACHE_FS_WORKERS", "8")),
        s3_bucket=os.environ.get("LMCACHE_S3_BUCKET", ""),
        s3_region=os.environ.get("LMCACHE_S3_REGION", "us-east-2"),
        s3_az=os.environ.get("LMCACHE_S3_AZ", "use2-az1"),
        s3_num_io_threads=int(os.environ.get("LMCACHE_S3_IO_THREADS", "64")),
        s3_prefer_http2=os.environ.get("LMCACHE_S3_HTTP2", "1") != "0",
        max_capacity_gb=float(os.environ.get("LMCACHE_L2_MAX_GB", "0")),
    )
    host = os.environ.get("LMCACHE_MP_HOST", "127.0.0.1")
    port = int(os.environ.get("LMCACHE_MP_PORT", "0"))
    http_port = int(os.environ.get("LMCACHE_MP_HTTP_PORT", "0"))
    return OfficialLMCacheServer(
        l2_adapter=l2,
        host=host,
        port=port,
        http_port=http_port,
        chunk_size=int(os.environ.get("LMCACHE_CHUNK_SIZE", "256")),
        l1_size_gb=float(os.environ.get("LMCACHE_L1_SIZE_GB", "8.0")),
        max_workers=int(os.environ.get("LMCACHE_MAX_WORKERS", "4")),
        log_path=os.environ.get("LMCACHE_SERVER_LOG") or None,
    )
