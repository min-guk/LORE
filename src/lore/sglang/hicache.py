"""`lore.sglang.hicache`: Zero-fork SGLang `HiCacheStorage` L3 backend powered by `lore.core`.

Plugs directly into unmodified SGLang via `--hicache-storage-backend dynamic`:

```bash
python -m sglang.launch_server \\
  --model-path Qwen/Qwen3-8B \\
  --enable-hierarchical-cache \\
  --hicache-storage-backend dynamic \\
  --hicache-storage-backend-extra-config '{"backend_name":"lore","module_path":"lore.sglang","class_name":"LOREHiCacheStorage","store_dir":"/mydata/lore_sglang_cache","codec":"bf16e8"}'
```

Supports both SGLang's V1 (`exists`, `get`, `set`, `batch_exists`, `batch_get`, `batch_set`)
and V2 (`register_mem_pool_host`, `batch_exists_v2`, `batch_get_v2`, `batch_set_v2`)
data-plane contracts, compressing KV pages losslessly via `lore.core.kv_codec` (`QKV3` /
`bf16e8` E8-ANS / multi-dtype TBP-ANS across `bf16`, `fp16`, `fp8_e4m3fn`, `fp8_e5m2`,
`fp32`, `int8`) and serving reads across local NVMe, Tiered SSD+S3, and S3 via `lore.core.kv_store`.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from abc import ABC
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from lore.core import kv_codec, kv_store
from lore.core.types import lore_env


def _resolve_hicache_base() -> type:
    try:
        from sglang.srt.mem_cache.hicache_storage import HiCacheStorage  # type: ignore

        return HiCacheStorage
    except Exception:
        return ABC


_HiCacheBase = _resolve_hicache_base()


def _normalize_key(key: str) -> str:
    """Map an arbitrary SGLang block/page hash string to a safe 64-char hex filename stem."""
    clean = key.strip()
    if len(clean) in (32, 64) and all(c in "0123456789abcdefABCDEF" for c in clean):
        return clean.lower()
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


class LOREHiCacheStorage(_HiCacheBase):  # type: ignore[misc]
    """Lossless multi-dtype LORE L3 storage backend for SGLang HiCache."""

    def __init__(
        self,
        storage_config: Any = None,
        mem_pool_host: Any = None,
        **kwargs: Any,
    ) -> None:
        try:
            super().__init__()
        except TypeError:
            pass

        extra: dict[str, Any] = {}
        if isinstance(storage_config, dict):
            extra.update(storage_config)
        elif storage_config is not None:
            raw_extra = getattr(storage_config, "extra_config", None)
            if isinstance(raw_extra, str) and raw_extra.strip():
                extra.update(json.loads(raw_extra))
            elif isinstance(raw_extra, dict):
                extra.update(raw_extra)
        extra.update(kwargs)

        self.storage_config = storage_config
        self.mem_pool_host: Any = None
        if mem_pool_host is not None:
            self.register_mem_pool_host(mem_pool_host)

        default_dir = (
            lore_env("LORE_SGLANG_STORE")
            or lore_env("LORE_KV_STORE")
            or lore_env("LORE_KV_DUMP")
            or "/tmp/lore_sglang_hicache"
        )
        self.store_dir: str = str(extra.get("store_dir") or default_dir)
        self.codec_name: str = str(
            extra.get("codec") or lore_env("LORE_KV_CODEC") or "bf16e8"
        ).lower()
        self.is_s3: bool = self.store_dir.startswith("s3://")
        if not self.is_s3:
            Path(self.store_dir).mkdir(parents=True, exist_ok=True)
        self._source = kv_store.open_source(self.store_dir) if self.is_s3 else None
        self._lock = threading.RLock()

        # Stats counters
        self.gets: int = 0
        self.hits: int = 0
        self.sets: int = 0
        self.bytes_written: int = 0
        self.bytes_read: int = 0
        self.raw_bytes_saved: int = 0
        self.encode_s: float = 0.0
        self.decode_s: float = 0.0

    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        """Bind SGLang's L2 `HostKVCache` (or `HostPoolGroup`) for direct index transfers."""
        self.mem_pool_host = mem_pool_host

    def _file_name(self, key: str) -> str:
        return f"{_normalize_key(key)}.qkv"

    def _local_path(self, key: str) -> Path:
        return Path(self.store_dir) / self._file_name(key)

    def _encode_tensor(self, tensor: torch.Tensor) -> bytes:
        """Losslessly encode an arbitrary SGLang KV page/chunk tensor into a `QKV3` frame."""
        t0 = time.perf_counter()
        cpu_t = tensor.detach().contiguous().cpu()
        orig_shape = list(cpu_t.shape)
        if cpu_t.ndim == 5 and cpu_t.shape[1] == 2:
            canon = cpu_t
        elif cpu_t.ndim == 4 and cpu_t.shape[0] == 2:
            canon = cpu_t.unsqueeze(0)  # [1, 2, P, H, D]
        else:
            canon = cpu_t.reshape(1, 2 if cpu_t.numel() % 2 == 0 else 1, 1, 1, -1)

        p_tok = int(canon.shape[2])
        heads = int(canon.shape[3])
        dim = int(canon.shape[4])
        raw_only = self.codec_name in ("raw", "bf16")
        grp = kv_codec.PlaneGroupInput(
            kind=kv_codec.GroupKind.FULL_KV,
            tensor=canon,
            n_tokens=p_tok,
            heads=heads,
            dim=dim,
        )
        hdr, payload = kv_codec.encode_qkv3_groups(
            torch,
            [grp],
            p_tok,
            raw_only=raw_only,
            total_layers=int(canon.shape[0]),
        )
        shape_tag = ",".join(str(x) for x in orig_shape).encode("ascii")
        meta_prefix = b"SGL1" + len(shape_tag).to_bytes(2, "little") + shape_tag
        self.encode_s += time.perf_counter() - t0
        return meta_prefix + hdr + payload

    def _decode_tensor(
        self,
        blob: bytes,
        target_location: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode a `QKV3` (or legacy `QKV1`) blob and optionally copy into `target_location`."""
        t0 = time.perf_counter()
        orig_shape: list[int] | None = None
        mv = memoryview(blob)
        if len(mv) > 6 and bytes(mv[:4]) == b"SGL1":
            slen = int.from_bytes(mv[4:6], "little")
            orig_shape = [int(x) for x in bytes(mv[6 : 6 + slen]).decode("ascii").split(",") if x]
            mv = mv[6 + slen :]

        decoded = kv_store.decode_qkv_file_bytes(torch, mv, device="cpu")  # type: ignore[assignment]
        if isinstance(decoded, list):
            decoded = decoded[0][1]
        if orig_shape is not None:
            decoded = decoded.reshape(orig_shape)

        self.decode_s += time.perf_counter() - t0
        if target_location is not None and isinstance(target_location, torch.Tensor):
            target_location.copy_(decoded.reshape(target_location.shape))
            return target_location
        return decoded

    # ---- V1 single-key & batch interface ----------------------------------
    def exists(self, key: str) -> bool:
        fname = self._file_name(key)
        if self._source is not None:
            return bool(self._source.exists(fname))
        return self._local_path(key).is_file()

    def batch_exists(self, keys: Sequence[str], extra_info: Any = None) -> int:
        """Return count of consecutive prefix hits from index 0 (SGLang HiCache V1 contract)."""
        del extra_info
        hit_prefix = 0
        for k in keys:
            if self.exists(k):
                hit_prefix += 1
            else:
                break
        return hit_prefix

    def batch_exists_v2(self, keys: Sequence[str], extra_info: Any = None) -> list[bool]:
        """Return per-key existence mask across `keys` (SGLang HiCache V2 contract)."""
        del extra_info
        return [self.exists(k) for k in keys]

    def _resolve_pool_slice(self, location: Any) -> torch.Tensor | None:
        if isinstance(location, torch.Tensor):
            return location
        if self.mem_pool_host is not None:
            buf = getattr(self.mem_pool_host, "kv_buffer", None)
            if isinstance(buf, torch.Tensor) and isinstance(location, (int, slice, list, torch.Tensor)):
                return buf[:, location] if buf.ndim >= 2 else buf[location]
        return None

    def set(
        self,
        key: str,
        value: Any = None,
        target_location: Any = None,
        target_sizes: Any = None,
    ) -> bool:
        del target_sizes
        tensor = value if isinstance(value, torch.Tensor) else self._resolve_pool_slice(target_location)
        if tensor is None:
            return False
        raw_nbytes = int(tensor.numel() * tensor.element_size())
        blob = self._encode_tensor(tensor)

        if self._source is not None:
            return False  # S3 writes use local dir or write-through uploader
        dst = self._local_path(key)
        tmp = dst.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, dst)

        with self._lock:
            self.sets += 1
            self.bytes_written += len(blob)
            self.raw_bytes_saved += max(0, raw_nbytes - len(blob))
        return True

    def get(
        self,
        key: str,
        target_location: Any = None,
        target_sizes: Any = None,
    ) -> torch.Tensor | None:
        del target_sizes
        with self._lock:
            self.gets += 1
        fname = self._file_name(key)
        blob: bytes | None = None
        if self._source is not None:
            if not self._source.exists(fname):
                return None
            sz = int(self._source.size(fname))
            buf = bytearray(sz)
            self._source.read_into(fname, memoryview(buf))
            blob = bytes(buf)
        else:
            path = self._local_path(key)
            if not path.is_file():
                return None
            blob = path.read_bytes()

        target_t = self._resolve_pool_slice(target_location)
        out = self._decode_tensor(blob, target_location=target_t)
        with self._lock:
            self.hits += 1
            self.bytes_read += len(blob)
        return out

    def batch_get(
        self,
        keys: Sequence[str],
        target_locations: Any = None,
        target_sizes: Any = None,
    ) -> list[torch.Tensor | None] | bool:
        del target_sizes
        if isinstance(target_locations, torch.Tensor) and target_locations.ndim >= 2 and len(keys) == target_locations.shape[0]:
            ok = True
            for i, k in enumerate(keys):
                if self.get(k, target_location=target_locations[i]) is None:
                    ok = False
            return ok
        locs = list(target_locations) if isinstance(target_locations, (list, tuple)) else [None] * len(keys)
        return [self.get(k, target_location=locs[i]) for i, k in enumerate(keys)]

    def batch_set(
        self,
        keys: Sequence[str],
        values: Any = None,
        target_locations: Any = None,
        target_sizes: Any = None,
    ) -> bool:
        del target_sizes
        ok = True
        if isinstance(values, torch.Tensor) and values.ndim >= 2 and len(keys) == values.shape[0]:
            for i, k in enumerate(keys):
                ok = self.set(k, value=values[i]) and ok
            return ok
        vals = list(values) if isinstance(values, (list, tuple)) else [None] * len(keys)
        locs = list(target_locations) if isinstance(target_locations, (list, tuple)) else [None] * len(keys)
        for i, k in enumerate(keys):
            ok = self.set(k, value=vals[i], target_location=locs[i]) and ok
        return ok

    # ---- V2 multi-pool transfer interface ---------------------------------
    def batch_get_v2(self, transfers: Sequence[Any], extra_info: Any = None) -> list[bool]:
        del extra_info
        results: list[bool] = []
        for tr in transfers:
            key = getattr(tr, "key", None) or tr["key"]
            dst = getattr(tr, "target_location", getattr(tr, "dst", None))
            if dst is None and isinstance(tr, dict):
                dst = tr.get("target_location", tr.get("dst"))
            results.append(self.get(str(key), target_location=dst) is not None)
        return results

    def batch_set_v2(self, transfers: Sequence[Any], extra_info: Any = None) -> list[bool]:
        del extra_info
        results: list[bool] = []
        for tr in transfers:
            key = getattr(tr, "key", None) or tr["key"]
            val = getattr(tr, "value", None)
            loc = getattr(tr, "target_location", getattr(tr, "src", None))
            if isinstance(tr, dict):
                val = tr.get("value", val)
                loc = tr.get("target_location", tr.get("src", loc))
            results.append(self.set(str(key), value=val, target_location=loc))
        return results

    def clear(self) -> None:
        if not self.is_s3 and os.path.isdir(self.store_dir):
            for entry in Path(self.store_dir).glob("*.qkv"):
                try:
                    entry.unlink()
                except OSError:
                    pass

    def stats(self) -> dict[str, Any]:
        return {
            "store_dir": self.store_dir,
            "codec": self.codec_name,
            "gets": self.gets,
            "hits": self.hits,
            "sets": self.sets,
            "bytes_written": self.bytes_written,
            "bytes_read": self.bytes_read,
            "raw_bytes_saved": self.raw_bytes_saved,
            "encode_s": round(self.encode_s, 6),
            "decode_s": round(self.decode_s, 6),
        }


def build_sglang_hicache_args(
    store_dir: str,
    *,
    codec: str = "bf16e8",
    backend_name: str = "lore",
) -> list[str]:
    """Return CLI arguments to launch `sglang.launch_server` with `LOREHiCacheStorage`."""
    cfg = json.dumps(
        {
            "backend_name": backend_name,
            "module_path": "lore.sglang",
            "class_name": "LOREHiCacheStorage",
            "store_dir": store_dir,
            "codec": codec,
        }
    )
    return [
        "--enable-hierarchical-cache",
        "--hicache-storage-backend",
        "dynamic",
        "--hicache-storage-backend-extra-config",
        cfg,
    ]
