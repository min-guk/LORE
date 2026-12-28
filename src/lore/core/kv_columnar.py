"""Columnar (layer-major) KV cache layout and zero-stall transient 2-layer execution engine.

Instead of storing and loading all L layers of a document together into a
persistent L-layer paged HBM arena (row-major, built for autoregressive chat),
semantic query operators are predominantly single-pass ("one-shot", rounds=0)
and LORE's cost-based planner selects a length-monotonic prefix of the
collection. Storing KV in 4KiB-aligned length-sorted Row-Group layer columns
("QCOL2") lets the engine:

  1. Fetch the planned load set for layer l in one contiguous 4KiB-aligned
     byte-range read (supporting multi-threaded O_DIRECT, S3 CRT/Range-GETs,
     and Tiered SSD+S3 caching), eliminating thousands of small GETs.
  2. Stream one layer at a time into a 2-layer ping-pong flat GPU buffer via
     decoupled H2D DMA + Decode + Compute streams with zero host synchronization,
     cutting KV HBM footprint by up to L/2 (18-32x) with zero paged scatter.
  3. Pack Row-Group-aligned macro-batches (0% RG boundary read amplification)
     and stream inner activation sub-batches against resident layer KV when
     suffixes are huge (e.g. multi-partner Joins), reading KV once.
  4. Hoist Layer-0 pre-RoPE computation across both identical suffix templates
     and deduplicated token vocabularies (covering Filters, Scores, Classifies,
     and Multi-Partner Joins) via indexed `broadcast_rope_qkv`.
  5. Cross-borrow shared prefixes for unstored/incremental PrefixTree children
     directly against their columnar parent's streamed layer KV (0 arena pages).
  6. Offload Row-Group decompression onto GIL-free multi-threaded C/OpenMP+SIMD
     CPU workers (`bf16zc` / adaptive hybrid decode) when GPU SMs are saturated,
     and time-budget hybrid recompute interleaving via profiled hardware models.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import io
import json
import math
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lore.core import kv_store

MANIFEST_FILE = "manifest.json"
OFFSETS_FILE = "offsets.npy"
FORMAT_TAG = "QCOL2"
SUPPORTED_FORMATS = ("QCOL1", "QCOL2")
_ALIGN16 = 16
_ALIGN4K = 4096
# 1 MiB pieces for CPU zstd (`bf16zc`) so 16-24 CPU cores parallelize within even 1 RG
CPU_ZSTD_PIECE_BYTES = 1 << 20


def _env(name: str) -> str | None:
    from lore.core.types import lore_env
    return lore_env(name)


def columnar_enabled() -> bool:
    """Whether QUAIL_KV_COLUMNAR is enabled (1 or auto)."""
    v = _env("QUAIL_KV_COLUMNAR")
    return v in ("1", "true", "auto", "force")


def columnar_required() -> bool:
    return _env("QUAIL_KV_COLUMNAR") == "force"


def columnar_layer_gb() -> float:
    """Default per-slot HBM cap (4.0 GB when unset; cost model further adapts to free VRAM)."""
    raw = _env("QUAIL_KV_COL_LAYER_GB")
    if raw is not None:
        return float(raw)
    return 4.0


def columnar_max_suffix_tokens() -> int:
    raw = _env("QUAIL_KV_COL_MAX_SUFFIX_TOKENS")
    return int(raw) if raw is not None else 0


def columnar_rg_tokens() -> int:
    """Target tokens per Parquet-style row group inside each layer slab (default 16384)."""
    return max(1, int(_env("QUAIL_KV_COL_RG_TOKENS") or 16384))


def columnar_interleave_tokens(budget_s: float | None = None) -> int:
    """Cost-model-derived fresh tokens per interleaved recompute pass (no fixed 16K heuristic).

    If `QUAIL_KV_COL_INTERLEAVE_TOKENS` is explicitly set, honors it. Otherwise derives
    $[N_{recomp}^{min}, N_{recomp}^{max}]$ from the hardware's profiled prefill rate,
    GEMM roofline knee, and available wait window `budget_s`.
    """
    explicit = _env("QUAIL_KV_COL_INTERLEAVE_TOKENS")
    if explicit is not None:
        return max(1024, int(explicit))
    return kv_store.optimal_interleave_tokens(budget_s)


def columnar_prefetch_layers(
    is_s3: bool = False,
    max_layer_bytes: int = 0,
    has_interleave: bool = False,
    pinned_budget_bytes: int = 0,
) -> int:
    v = _env("QUAIL_KV_COL_PREFETCH_LAYERS")
    if v is not None:
        return max(2, int(v))
    return kv_store.optimal_prefetch_depth(
        is_s3=is_s3,
        max_layer_bytes=max_layer_bytes,
        has_interleave=has_interleave,
        pinned_budget_bytes=pinned_budget_bytes,
    )


def columnar_hoist_l0() -> bool:
    return _env("QUAIL_KV_COL_HOIST_L0") != "0"


def columnar_interleave() -> bool:
    return _env("QUAIL_KV_COL_INTERLEAVE") != "0"


def columnar_coalesce_gap_bytes(is_s3: bool = False, rate_bps: float | None = None,
                                alpha_s: float | None = None,
                                per_conn_bps: float | None = None) -> int:
    """Concurrency-aware cost-based gap coalescing threshold.

    With concurrent multi-span `read_ranges_into()`, issuing an extra sparse Range-GET
    overlaps its TTFB across connections and therefore costs `alpha_s * per_conn_bps`
    (NOT `alpha_s * aggregate_rate_bps`). Merging a gap larger than that wastes
    precious aggregate bandwidth reading unselected documents.
    """
    raw = _env("QUAIL_KV_COL_COALESCE_GAP_MB")
    if raw is not None:
        return int(float(raw) * (1 << 20))
    if alpha_s is not None and alpha_s > 0:
        eff_bps = per_conn_bps
        if eff_bps is None or eff_bps <= 0:
            if rate_bps is not None and rate_bps > 0:
                eff_bps = (rate_bps / 16.0) if is_s3 else rate_bps
        if eff_bps is not None and eff_bps > 0:
            return max(_ALIGN4K, min(16 << 20, int(alpha_s * eff_bps)))
    # Local NVMe/tmpfs pread() setup is ~5-30 us (~50-300 KiB at 10 GB/s): 128 KiB merges
    # contiguous blocks + 4 KiB alignment padding on Full Scan without accidentally
    # coalescing across real unselected 256-512 token documents (~0.7-1.5 MiB/layer).
    return (4 << 20) if is_s3 else (128 << 10)


def _pad16(n: int) -> int:
    return (n + 15) // 16 * 16


def _pad4k(n: int) -> int:
    return (n + _ALIGN4K - 1) // _ALIGN4K * _ALIGN4K


def _layer_filename(layer: int) -> str:
    return f"layer_{layer:02d}.qcol"


def _pack_row_groups(tokens: list[int], target_tokens: int) -> tuple[list[int], list[int]]:
    """Partition length-sorted documents into Parquet-style row groups."""
    rg_doc_offsets = [0]
    rg_tokens_list: list[int] = []
    cur_toks = 0
    for d, p in enumerate(tokens):
        if cur_toks > 0 and cur_toks + p > target_tokens:
            rg_doc_offsets.append(d)
            rg_tokens_list.append(cur_toks)
            cur_toks = 0
        cur_toks += int(p)
    if cur_toks > 0 or not tokens:
        rg_doc_offsets.append(len(tokens))
        if tokens:
            rg_tokens_list.append(cur_toks)
    return rg_doc_offsets, rg_tokens_list


_BG_NVCOMP_ENCODE_LOCK = threading.Lock()
_BG_NVCOMP_ENCODE_STREAM: Any = None


def _encode_layer_rg(torch, layer_kv: Any, codec_name: str,
                     piece_bytes: int) -> tuple[bytes, tuple[int, int]]:
    """Encode one [1, 2, rg_P, H, D] layer Row Group; supports CPU/GPU `bf16z` and `bf16zc`."""
    global _BG_NVCOMP_ENCODE_STREAM
    if codec_name == "bf16z" and not getattr(layer_kv, "is_cuda", False):
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            import struct

            pairs = layer_kv.contiguous().view(torch.uint8).view(-1, 2)
            hi_cpu = pairs[:, 1].contiguous()
            low = pairs[:, 0].contiguous().numpy().tobytes()
            blobs: list[bytes] = []
            with _BG_NVCOMP_ENCODE_LOCK:
                with torch.cuda.device(0):
                    if _BG_NVCOMP_ENCODE_STREAM is None:
                        _BG_NVCOMP_ENCODE_STREAM = torch.cuda.Stream(device=0)
                    with torch.cuda.stream(_BG_NVCOMP_ENCODE_STREAM):
                        nv, c = kv_store._nvcomp_codec(torch)
                        for o in range(0, hi_cpu.numel(), piece_bytes):
                            hi_gpu = hi_cpu[o : o + piece_bytes].to(
                                device="cuda:0", non_blocking=False
                            )
                            arr = c.encode(nv.as_array(hi_gpu))
                            n = int(arr.buffer_size)
                            comp_t = torch.from_dlpack(arr).view(torch.uint8)[:n].cpu()
                            _BG_NVCOMP_ENCODE_STREAM.synchronize()
                            blobs.append(comp_t.numpy().tobytes())
                            del hi_gpu, arr, comp_t
            table = struct.pack(f"<I{len(blobs)}Q", len(blobs), *(len(b) for b in blobs))
            high = b"".join(x.ljust(_pad16(len(x)), b"\0") for x in [table] + blobs)
            return high + low, (len(high), len(low))
    if codec_name == "bf16zc" and piece_bytes != kv_store.PIECE_BYTES:
        import struct

        from lore.core.kv_cpu_fast import get_zstandard_compat
        zstandard = get_zstandard_compat()

        pairs = layer_kv.contiguous().view(torch.uint8).view(-1, 2)
        hi = pairs[:, 1].contiguous().cpu().numpy()
        lo = pairs[:, 0].contiguous().cpu().numpy()
        z = zstandard.ZstdCompressor(level=1)
        blobs = [
            z.compress(memoryview(hi)[o : o + piece_bytes])
            for o in range(0, hi.size, piece_bytes)
        ]
        table = struct.pack(f"<I{len(blobs)}Q", len(blobs), *(len(b) for b in blobs))
        high = b"".join(x.ljust(_pad16(len(x)), b"\0") for x in [table] + blobs)
        low = lo.tobytes()
        return high + low, (len(high), len(low))
    return kv_store.encode(torch, layer_kv, codec_name)


# ---------------------------------------------------------------- index & format
_INDEX_CACHE: dict[tuple[str, int], ColumnarIndex] = {}


class ColumnarIndex:
    """Metadata index for a 4KiB-aligned length-sorted layer-columnar (QCOL1/QCOL2) KV store."""

    def __init__(self, manifest: dict[str, Any], offsets: np.ndarray,
                 source: Any, root: str):
        fmt = manifest.get("format")
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(f"unsupported columnar KV format: {fmt!r}")
        self.format = fmt
        self.manifest = manifest
        self.source = source
        self.root = root
        self.model = manifest.get("model")
        self.codec = manifest["codec"]
        self.codec_id = kv_store.CODECS[self.codec]
        self.piece_bytes = int(manifest.get("piece_bytes") or kv_store.PIECE_BYTES)
        self.align_bytes = int(manifest.get("align_bytes") or _ALIGN16)
        self.layers = int(manifest["layers"])
        self.heads = int(manifest["heads"])
        self.dim = int(manifest["dim"])
        self.dtype = manifest.get("dtype", "bfloat16")
        self.keys: list[str] = list(manifest["keys"])
        self.tokens = np.asarray(manifest["tokens"], dtype=np.int64)
        self.layer_files: list[str] = list(manifest["layer_files"])
        self.offsets = np.asarray(offsets, dtype=np.uint64)  # [L, G, 4]
        n_docs = len(self.keys)
        if fmt == "QCOL2" and "rg_doc_offsets" in manifest:
            self.rg_doc_offsets = np.asarray(manifest["rg_doc_offsets"], dtype=np.int64)
            self.rg_tokens = np.asarray(manifest["rg_tokens"], dtype=np.int64)
            n_rgs = len(self.rg_tokens)
        else:
            self.rg_doc_offsets = np.arange(n_docs + 1, dtype=np.int64)
            self.rg_tokens = self.tokens.copy()
            n_rgs = n_docs
        expected_shape = (self.layers, n_rgs, 4)
        if self.offsets.shape != expected_shape:
            raise ValueError(
                f"offsets shape {self.offsets.shape} != expected {expected_shape}")
        self.num_rgs = n_rgs
        self.doc_rg = np.empty(n_docs, dtype=np.int64)
        self.doc_in_rg_tok = np.empty(n_docs, dtype=np.int64)
        self.rg_total_bytes = self.offsets[:, :, 1].sum(axis=0).astype(np.int64)
        self.doc_bytes = np.empty(n_docs, dtype=np.int64)
        for g in range(n_rgs):
            d0 = int(self.rg_doc_offsets[g])
            d1 = int(self.rg_doc_offsets[g + 1])
            rg_p = max(1, int(self.rg_tokens[g]))
            rg_b = int(self.rg_total_bytes[g])
            cur = 0
            for d in range(d0, d1):
                p = int(self.tokens[d])
                self.doc_rg[d] = g
                self.doc_in_rg_tok[d] = cur
                self.doc_bytes[d] = max(1, (rg_b * p) // rg_p)
                cur += p
        self.key_to_doc: dict[str, int] = {k: i for i, k in enumerate(self.keys)}
        self.layer_paths = [source.file_path(fn) for fn in self.layer_files]
        # Small LRU cache of decoded Row Groups on CPU so multi-doc fallback
        # (e.g. MapDecoder / AI.EXTRACT) never re-reads & re-decodes the same RG 25x.
        self._rg_fallback_cache: OrderedDict[tuple[int, str], Any] = OrderedDict()
        self._rg_cache_lock = threading.Lock()

    @classmethod
    def exists(cls, source: Any) -> bool:
        if source is None or not hasattr(source, "file_path"):
            return False
        m_path = source.file_path(MANIFEST_FILE)
        o_path = source.file_path(OFFSETS_FILE)
        return source.exists(m_path) and source.exists(o_path)

    @classmethod
    def load(cls, source: Any, root: str) -> ColumnarIndex:
        m_path = source.file_path(MANIFEST_FILE)
        o_path = source.file_path(OFFSETS_FILE)
        mtime = 0
        if not root.startswith("s3://"):
            try:
                mtime = os.stat(m_path).st_mtime_ns
            except OSError:
                mtime = 0
        cache_key = (root, mtime)
        cached = _INDEX_CACHE.get(cache_key)
        if cached is not None:
            return cls(cached.manifest, cached.offsets, source, root)
        manifest = json.loads(source.read_bytes(m_path).decode("utf-8"))
        offsets = np.load(io.BytesIO(source.read_bytes(o_path)), allow_pickle=False)
        idx = cls(manifest, offsets, source, root)
        _INDEX_CACHE[cache_key] = idx
        return idx

    def has_key(self, key_hex: str) -> bool:
        return key_hex in self.key_to_doc

    def doc_index(self, key_hex: str) -> int:
        return self.key_to_doc[key_hex]

    def total_bytes(self, key_hex: str) -> int:
        return int(self.doc_bytes[self.key_to_doc[key_hex]])

    def doc_tokens(self, key_hex: str) -> int:
        return int(self.tokens[self.key_to_doc[key_hex]])

    def can_rolling_doc_restore(self) -> bool:
        """Whether individual documents can be restored 1-by-1 without RG amplification.

        True for uncompressed `bf16` at ANY Row-Group granularity (via exact K/V byte
        slicing inside the RG) and for compressed `bf16z`/`bf16zc` when each document
        has its own Row Group (`num_rgs == len(keys)`, i.e. `QCOL2-Doc`).
        """
        if self.codec == "bf16":
            return True
        if self.codec in ("bf16z", "bf16zc") and self.num_rgs == len(self.keys):
            return True
        return False

    def _decode_rg_all_layers(self, torch, g_id: int, device="cpu"):
        """Decode all L layers of Row Group `g_id` once and memoize recent RGs."""
        dev_str = str(device)
        ck = (g_id, dev_str)
        with self._rg_cache_lock:
            hit = self._rg_fallback_cache.get(ck)
            if hit is not None:
                self._rg_fallback_cache.move_to_end(ck)
                return hit

        rg_p = int(self.rg_tokens[g_id])
        layers = []
        for layer in range(self.layers):
            off, size, hi_b, lo_b = (int(x) for x in self.offsets[layer, g_id])
            buf = torch.empty(_pad4k(size), dtype=torch.uint8)
            self.source.read_range_into(
                self.layer_paths[layer], off, size, memoryview(buf.numpy())[:size])
            raw = buf[:size]
            pieces = None
            if self.codec_id in (kv_store.CODECS["bf16z"], kv_store.CODECS["bf16zc"]):
                pieces = kv_store.piece_table(
                    raw[: min(size, 4 + 8 * 4096)].numpy().tobytes())
            if self.codec_id == kv_store.CODECS["bf16zc"]:
                from lore.core.kv_cpu_fast import (
                    cpu_decode_bf16zc_layer,
                )
                rg_entry = RowGroupEntry(g_id, 0, size, hi_b, lo_b, rg_p)
                sl_entry = TokenSliceEntry(0, 0, 0, rg_p, rg_p)
                kv_cpu = torch.empty((2, rg_p, self.heads, self.dim), dtype=torch.bfloat16)
                cpu_decode_bf16zc_layer(
                    raw, [rg_entry], [sl_entry], [pieces], self.piece_bytes,
                    self.heads * self.dim, kv_cpu[0], kv_cpu[1],
                    n_threads=kv_store.optimal_cpu_decode_threads())
                layers.append(kv_cpu.to(device) if dev_str != "cpu" else kv_cpu)
            else:
                g = raw.to(device) if dev_str != "cpu" else raw
                kv_l = kv_store.decode(
                    torch, g, self.codec_id, 1, self.heads, self.dim, rg_p,
                    (hi_b, lo_b), pieces, piece_bytes=self.piece_bytes)
                layers.append(kv_l[0])
        full_rg = torch.stack(layers, dim=0)  # [L, 2, rg_p, H, D]
        with self._rg_cache_lock:
            self._rg_fallback_cache[ck] = full_rg
            # Cap fallback RG cache to 2 Row Groups (~100 MB)
            while len(self._rg_fallback_cache) > 2:
                self._rg_fallback_cache.popitem(last=False)
        return full_rg

    def read_single_doc_kv(self, torch, key_hex: str, device="cpu"):
        """Reconstruct full [L, 2, P, H, D] bf16 KV for one document with RG memoization."""
        d = self.key_to_doc[key_hex]
        g_id = int(self.doc_rg[d])
        tok0 = int(self.doc_in_rg_tok[d])
        P = int(self.tokens[d])
        rg_kv = self._decode_rg_all_layers(torch, g_id, device=device)
        return rg_kv[:, :, tok0 : tok0 + P].contiguous()


# ---------------------------------------------------------------- builder & converter
class ColumnarStoreBuilder:
    """Write a 4KiB-aligned length-sorted layer-columnar Row-Group (QCOL2) KV store."""

    def __init__(self, dst_dir: str, *, model: str | None, codec: str,
                 layers: int, heads: int, dim: int, dtype: str = "bfloat16",
                 rg_tokens: int | None = None, align_bytes: int = _ALIGN4K):
        if codec not in kv_store.CODECS:
            raise ValueError(f"unknown codec {codec!r}")
        self.dst_dir = dst_dir
        self.model = model
        self.codec = codec
        self.layers = int(layers)
        self.heads = int(heads)
        self.dim = int(dim)
        self.dtype = dtype
        self.rg_tokens = columnar_rg_tokens() if rg_tokens is None else max(1, int(rg_tokens))
        self.align_bytes = _ALIGN4K if align_bytes >= _ALIGN4K else _ALIGN16
        self.piece_bytes = (
            CPU_ZSTD_PIECE_BYTES
            if codec == "bf16zc"
            else (128 << 20 if codec == "bf16z" else kv_store.PIECE_BYTES)
        )
        os.makedirs(dst_dir, exist_ok=True)

    def _pad(self, n: int) -> int:
        a = self.align_bytes
        return (n + a - 1) // a * a

    def write_documents(self, torch, items: list[tuple[str, Any]]) -> dict[str, Any]:
        """Write [(key_hex, kv [L, 2, P, H, D] bf16), ...] sorted by decreasing P."""
        ordered = sorted(items, key=lambda kv: (-int(kv[1].shape[2]), kv[0]))
        keys = [k for k, _ in ordered]
        tokens = [int(t.shape[2]) for _, t in ordered]
        rg_doc_offsets, rg_tokens_list = _pack_row_groups(tokens, self.rg_tokens)
        n_rgs = len(rg_tokens_list)
        offsets = np.zeros((self.layers, n_rgs, 4), dtype=np.uint64)
        layer_files = [_layer_filename(l) for l in range(self.layers)]

        handles = []
        cursors = [0] * self.layers
        try:
            for l in range(self.layers):
                p = os.path.join(self.dst_dir, layer_files[l] + ".tmp")
                handles.append(open(p, "wb"))
            for g in range(n_rgs):
                d0, d1 = rg_doc_offsets[g], rg_doc_offsets[g + 1]
                group_kvs = []
                for k, kv in ordered[d0:d1]:
                    if tuple(kv.shape[:2]) != (self.layers, 2) or (
                            kv.shape[3], kv.shape[4]) != (self.heads, self.dim):
                        raise ValueError(
                            f"doc {k}: shape {tuple(kv.shape)} does not match "
                            f"({self.layers}, 2, P, {self.heads}, {self.dim})")
                    group_kvs.append(kv)
                for l in range(self.layers):
                    if len(group_kvs) == 1:
                        layer_kv = group_kvs[0][l : l + 1].contiguous()
                    else:
                        layer_kv = torch.cat(
                            [kv[l : l + 1] for kv in group_kvs], dim=2).contiguous()
                    payload, (hi_b, lo_b) = _encode_layer_rg(
                        torch, layer_kv, self.codec, self.piece_bytes)
                    off = cursors[l]
                    size = len(payload)
                    padded = self._pad(size)
                    handles[l].write(payload)
                    if padded > size:
                        handles[l].write(b"\0" * (padded - size))
                    offsets[l, g] = (off, size, hi_b, lo_b)
                    cursors[l] = off + padded
            for fh in handles:
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            for fh in handles:
                fh.close()

        for fn in layer_files:
            os.replace(os.path.join(self.dst_dir, fn + ".tmp"),
                       os.path.join(self.dst_dir, fn))

        return self._write_metadata(
            keys, tokens, offsets, layer_files, rg_doc_offsets, rg_tokens_list)

    def _write_metadata(self, keys: list[str], tokens: list[int],
                        offsets: np.ndarray, layer_files: list[str],
                        rg_doc_offsets: list[int],
                        rg_tokens_list: list[int]) -> dict[str, Any]:
        off_tmp = os.path.join(self.dst_dir, OFFSETS_FILE + ".tmp")
        with open(off_tmp, "wb") as f:
            np.save(f, offsets, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(off_tmp, os.path.join(self.dst_dir, OFFSETS_FILE))

        manifest = {
            "version": 3,
            "format": FORMAT_TAG,
            "model": self.model,
            "codec": self.codec,
            "piece_bytes": self.piece_bytes,
            "align_bytes": self.align_bytes,
            "layers": self.layers,
            "heads": self.heads,
            "dim": self.dim,
            "dtype": self.dtype,
            "keys": keys,
            "tokens": tokens,
            "rg_doc_offsets": rg_doc_offsets,
            "rg_tokens": rg_tokens_list,
            "layer_files": layer_files,
        }
        m_tmp = os.path.join(self.dst_dir, MANIFEST_FILE + ".tmp")
        with open(m_tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(m_tmp, os.path.join(self.dst_dir, MANIFEST_FILE))
        return manifest


def convert_qkv_dir_to_columnar(
    torch,
    src_dir: str,
    dst_dir: str,
    *,
    codec: str | None = None,
    model: str | None = None,
    device: str = "cpu",
    limit_docs: int | None = None,
    progress: bool = False,
    delete_src: bool = False,
    rg_tokens: int | None = None,
    align_bytes: int = _ALIGN4K,
    contract_bw_gbps: float | None = None,
    encoder_s_by_key: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Stream-convert an existing per-document .qkv store into a 4KiB-aligned QCOL2 store.

    When `contract_bw_gbps` (or `QUAIL_KV_DUMP_CONTRACT_BW_GBPS`) is set, applies
    CLORE's columnar contract-selective tail pruning (`c_doc = 0`, accounting for
    multimodal `encoder_s_by_key`) before packing Row-Groups.
    """
    entries = []
    for e in os.scandir(src_dir):
        if not e.is_file() or not e.name.endswith(".qkv"):
            continue
        key_hex = e.name[:-4]
        with open(e.path, "rb") as f:
            raw_hdr = f.read(kv_store.HEADER_BYTES)
        if len(raw_hdr) < kv_store.HEADER_BYTES:
            continue
        magic, P, L, H, D, cid, ext = kv_store.parse_header(raw_hdr)
        if magic != kv_store.MAGIC:
            raise ValueError(f"{e.path}: expected QKV1 file, got {magic!r}")
        entries.append((P, key_hex, e.path, L, H, D, cid, ext))

    if not entries:
        raise ValueError(f"no .qkv files found in {src_dir}")

    entries.sort(key=lambda x: (-x[0], x[1]))
    if limit_docs is not None:
        entries = entries[:limit_docs]

    eff_cbw_bps = (
        float(contract_bw_gbps) * 1e9
        if (contract_bw_gbps is not None and contract_bw_gbps > 0)
        else kv_store.dump_contract_bw_bps()
    )
    if eff_cbw_bps is not None and kv_store.calibrated():
        _, _, _, Lc, Hc, Dc, cidc, _ = entries[0]
        id_map_c = {v: k for k, v in kv_store.CODECS.items()}
        t_codec_c = codec or id_map_c[cidc]
        raw_b_tok = 2 * Lc * 2 * Hc * Dc
        ratio_c = 1.62 if t_codec_c == "bf16zc" else (1.44 if t_codec_c == "bf16z" else 1.0)
        lengths_c = [int(e[0]) for e in entries]
        enc_c = (
            [float(encoder_s_by_key.get(e[1], 0.0)) for e in entries]
            if encoder_s_by_key
            else None
        )
        keep_set = kv_store.plan_contract_materialization(
            lengths_c,
            hw_bandwidth_cap_bps=eff_cbw_bps,
            contract_max_suffix_tokens=kv_store.contract_max_suffix_tokens(),
            beta_bytes_per_tok=raw_b_tok / ratio_c,
            encoder_s=enc_c,
            layout="columnar",
        )
        if keep_set:
            entries = [entries[i] for i in sorted(keep_set)]

    _, _, _, L0, H0, D0, cid0, _ = entries[0]
    id_to_codec = {v: k for k, v in kv_store.CODECS.items()}
    target_codec = codec or id_to_codec[cid0]
    os.makedirs(dst_dir, exist_ok=True)
    builder = ColumnarStoreBuilder(
        dst_dir, model=model, codec=target_codec, layers=L0, heads=H0, dim=D0,
        rg_tokens=rg_tokens, align_bytes=align_bytes)

    n_docs = len(entries)
    keys = [e[1] for e in entries]
    tokens = [int(e[0]) for e in entries]
    rg_doc_offsets, rg_tokens_list = _pack_row_groups(tokens, builder.rg_tokens)
    n_rgs = len(rg_tokens_list)
    offsets = np.zeros((L0, n_rgs, 4), dtype=np.uint64)
    layer_files = [_layer_filename(l) for l in range(L0)]

    handles = []
    cursors = [0] * L0
    t0 = time.perf_counter()
    docs_done = 0
    try:
        for l in range(L0):
            handles.append(
                open(os.path.join(dst_dir, layer_files[l] + ".tmp"), "wb"))
        for g in range(n_rgs):
            d0, d1 = rg_doc_offsets[g], rg_doc_offsets[g + 1]
            rg_p = rg_tokens_list[g]
            rg_kv = torch.empty((L0, 2, rg_p, H0, D0), dtype=torch.bfloat16, device=device)
            tok_cur = 0
            rg_paths = []
            for P, key_hex, path, L, H, D, cid, ext in entries[d0:d1]:
                if (L, H, D) != (L0, H0, D0):
                    raise ValueError(
                        f"{path}: geometry {(L, H, D)} != expected {(L0, H0, D0)}")
                with open(path, "rb") as f:
                    f.seek(kv_store.HEADER_BYTES)
                    raw = f.read()
                g_buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                pieces = None
                if cid in (kv_store.CODECS["bf16z"], kv_store.CODECS["bf16zc"]):
                    pieces = kv_store.piece_table(raw[: 4 + 8 * 4096])
                if device != "cpu":
                    g_buf = g_buf.to(device)
                elif (
                    cid == kv_store.CODECS["bf16z"]
                    and hasattr(torch, "cuda")
                    and torch.cuda.is_available()
                ):
                    g_buf = g_buf.to("cuda:0")
                kv = kv_store.decode(torch, g_buf, cid, L, H, D, P, ext, pieces)
                rg_kv[:, :, tok_cur : tok_cur + P].copy_(kv)
                tok_cur += P
                del kv, g_buf
                rg_paths.append(path)
            for l in range(L0):
                layer_kv = rg_kv[l : l + 1].contiguous()
                payload, (hi_b, lo_b) = _encode_layer_rg(
                    torch, layer_kv, target_codec, builder.piece_bytes)
                off = cursors[l]
                size = len(payload)
                padded = builder._pad(size)
                handles[l].write(payload)
                if padded > size:
                    handles[l].write(b"\0" * (padded - size))
                offsets[l, g] = (off, size, hi_b, lo_b)
                cursors[l] = off + padded
            del rg_kv
            if delete_src:
                for p in rg_paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            docs_done = d1
            if progress and (g == n_rgs - 1 or (g + 1) % max(1, min(10, n_rgs)) == 0):
                dt = time.perf_counter() - t0
                print(
                    f"[convert_columnar] rg {g + 1}/{n_rgs} ({docs_done}/{n_docs} docs, {dt:.1f}s)",
                    flush=True,
                )
        for fh in handles:
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        for fh in handles:
            fh.close()

    for fn in layer_files:
        os.replace(os.path.join(dst_dir, fn + ".tmp"),
                   os.path.join(dst_dir, fn))

    return builder._write_metadata(
        keys, tokens, offsets, layer_files, rg_doc_offsets, rg_tokens_list)


# ---------------------------------------------------------------- HBM slab cache & range coalescing
_HBM_SLAB_CACHE_LOCK = threading.Lock()
_HBM_SLAB_CACHES: dict[tuple[str, int, str], HBMLayerSlabCache] = {}


class HBMLayerSlabCache:
    """Opportunistic GPU HBM (or CPU fast-mode) cache of compressed QCOL2 Row-Group slabs.

    Eliminates duplicate storage Range-GETs and PCIe H2D DMA transfers across:
      - Multi-stage pipelines (`Stage 0: AI.FILTER -> Stage 1..k: AI.FILTER/JOIN/MAP/EXTRACT`)
      - Two-phase `Columnar Filter -> Selective Paged Decode` survivor promotion
      - Repeated queries on the same `ColumnarIndex` within a worker session.

    Because slabs stay compressed (`bf16z` 1.44x, `bf16zc` 1.62x) in HBM, 40-50 GB of
    free HBM holds 60-80 GB of uncompressed KV! Strictly bounded by `budget_bytes`
    (0 bytes in `memory_efficient` mode) and cleared automatically before arena resize.
    """

    def __init__(
        self,
        torch,
        device: Any,
        budget_bytes: int,
        *,
        backing_slab: Any | None = None,
    ):
        self.torch = torch
        self.device = device
        self.is_cuda = str(device).startswith("cuda")
        raw_budget = max(0, int(budget_bytes))
        self._owns_slab = False
        if backing_slab is not None:
            self._backing_slab = backing_slab
            raw_budget = min(raw_budget, int(backing_slab.numel()))
        elif self.is_cuda and raw_budget >= (256 << 10):
            try:
                ctx = (
                    torch.inference_mode(False)
                    if hasattr(torch, "inference_mode")
                    else contextlib.nullcontext()
                )
                with ctx:
                    self._backing_slab = torch.empty(
                        raw_budget, dtype=torch.uint8, device=device
                    )
                self._owns_slab = True
            except Exception:
                self._backing_slab = None
        else:
            self._backing_slab = None
        self._slab_offset = 0
        self.budget_bytes = raw_budget
        self.used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.bytes_saved_io = 0
        self._entries: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._offsets: dict[tuple[int, int], int] = {}
        self._pieces: dict[tuple[int, int], tuple[int, ...] | None] = {}
        self._lock = threading.Lock()

    def set_budget(self, budget_bytes: int) -> None:
        with self._lock:
            self.budget_bytes = max(0, int(budget_bytes))
            self._evict_to_budget_locked(0)

    def _evict_to_budget_locked(self, needed: int) -> bool:
        if needed > self.budget_bytes:
            return False
        while self._entries and (self.used_bytes + needed > self.budget_bytes):
            k_old, old = self._entries.popitem(last=False)
            self._offsets.pop(k_old, None)
            self._pieces.pop(k_old, None)
            self.used_bytes = max(0, self.used_bytes - int(old.numel()))
        return (self.used_bytes + needed) <= self.budget_bytes

    def get_direct_slab_offsets(
        self, layer: int, rg_entries: list[Any]
    ) -> tuple[Any, list[int]] | None:
        """Zero-D2D-copy direct lookup when every RG in `rg_entries` lives in `_backing_slab`."""
        if self._backing_slab is None or not rg_entries:
            return None
        lyr = int(layer)
        with self._lock:
            offs: list[int] = []
            saved = 0
            for rg in rg_entries:
                if not rg.hbm_cached:
                    return None
                k = (lyr, int(rg.rg_id))
                off = self._offsets.get(k)
                if off is None:
                    return None
                offs.append(off)
                saved += int(rg.payload_bytes)
            self.hits += len(rg_entries)
            self.bytes_saved_io += saved
            return self._backing_slab, offs

    def try_direct_stage_or_hit(
        self, layer: int, rg_entries: list[Any], pieces_of: list[Any] | None = None
    ) -> tuple[Any, list[int], list[tuple[int, int, int]], int] | None:
        """Reserve uncached RGs directly inside `_backing_slab` for 0-D2D-copy H2D DMA + decode."""
        if self._backing_slab is None or self.budget_bytes <= 0 or not rg_entries:
            return None
        if any(rg.host_cached and not rg.hbm_cached for rg in rg_entries):
            return None
        lyr = int(layer)
        slab_cap = int(self._backing_slab.numel())
        with self._lock:
            sim_slab_off = self._slab_offset
            sim_used = self.used_bytes
            hits_inc = 0
            saved_inc = 0
            gpu_offs: list[int] = []
            dma_copies: list[tuple[int, int, int]] = []
            staged_entries: list[
                tuple[tuple[int, int], int, int, tuple[int, ...] | None]
            ] = []
            i = 0
            n_rgs = len(rg_entries)
            while i < n_rgs:
                rg = rg_entries[i]
                k = (lyr, int(rg.rg_id))
                existing_off = self._offsets.get(k)
                if existing_off is not None:
                    gpu_offs.append(existing_off)
                    if rg.hbm_cached:
                        hits_inc += 1
                        saved_inc += int(rg.payload_bytes)
                    i += 1
                    continue
                if rg.hbm_cached or rg.buf_offset < 0:
                    return None
                run_src_start = rg.buf_offset
                run_src_end = run_src_start + _pad16(rg.payload_bytes)
                slab_off = (sim_slab_off + 255) & ~255
                run_rgs = [(i, rg, 0)]
                gpu_offs.append(slab_off)
                run_payload_sum = int(rg.payload_bytes)
                i += 1
                while i < n_rgs:
                    nxt = rg_entries[i]
                    k_nxt = (lyr, int(nxt.rg_id))
                    if nxt.hbm_cached or nxt.host_cached or k_nxt in self._offsets:
                        break
                    if nxt.buf_offset >= 0 and nxt.buf_offset - run_src_end <= (64 << 10):
                        rel = nxt.buf_offset - run_src_start
                        gpu_offs.append(slab_off + rel)
                        run_rgs.append((i, nxt, rel))
                        run_src_end = max(
                            run_src_end, nxt.buf_offset + _pad16(nxt.payload_bytes)
                        )
                        run_payload_sum += int(nxt.payload_bytes)
                        i += 1
                    else:
                        break
                seg_len = run_src_end - run_src_start
                if (
                    slab_off + seg_len > slab_cap
                    or sim_used + run_payload_sum > self.budget_bytes
                ):
                    return None
                dma_copies.append((slab_off, run_src_start, run_src_end))
                for idx_r, r_item, rel_off in run_rgs:
                    p_tup = (
                        tuple(int(x) for x in pieces_of[idx_r])
                        if pieces_of is not None
                        else None
                    )
                    staged_entries.append(
                        (
                            (lyr, int(r_item.rg_id)),
                            slab_off + rel_off,
                            int(r_item.payload_bytes),
                            p_tup,
                        )
                    )
                sim_slab_off = slab_off + seg_len
                sim_used += run_payload_sum

            for key_c, off_c, nb_c, p_c in staged_entries:
                self._entries[key_c] = self._backing_slab[off_c : off_c + nb_c]
                self._offsets[key_c] = off_c
                if p_c is not None:
                    self._pieces[key_c] = p_c
            self._slab_offset = sim_slab_off
            self.used_bytes = sim_used
            self.hits += hits_inc
            self.bytes_saved_io += saved_inc
            return self._backing_slab, gpu_offs, dma_copies, hits_inc

    def has(self, layer: int, rg_id: int) -> bool:
        if self.budget_bytes <= 0:
            return False
        with self._lock:
            return (int(layer), int(rg_id)) in self._entries

    def get(self, layer: int, rg_id: int) -> Any | None:
        if self.budget_bytes <= 0:
            return None
        key = (int(layer), int(rg_id))
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                self.bytes_saved_io += int(hit.numel())
                return hit
            self.misses += 1
            return None

    def get_pieces(self, layer: int, rg_id: int) -> tuple[int, ...] | None:
        with self._lock:
            return self._pieces.get((int(layer), int(rg_id)))

    def put(
        self,
        layer: int,
        rg_id: int,
        payload_tensor: Any,
        *,
        pieces: tuple[int, ...] | None = None,
        allow_evict: bool = False,
    ) -> bool:
        """Cache `(layer, rg_id)` compressed payload in GPU HBM.

        Defaults to `allow_evict=False` (fill-until-budget pinning): in cyclic
        `L`-layer sweeps where `budget_bytes < L` layers, LRU eviction would
        cause 0%-hit cyclic thrashing and could invalidate pre-planned
        `hbm_cached=True` entries in downstream stages.
        """
        nbytes = int(payload_tensor.numel())
        if self.budget_bytes <= 0 or nbytes <= 0 or nbytes > self.budget_bytes:
            return False
        key = (int(layer), int(rg_id))
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                if pieces is not None and self._pieces.get(key) is None:
                    self._pieces[key] = pieces
                return True
            if not allow_evict:
                if self.used_bytes + nbytes > self.budget_bytes:
                    return False
            elif self._backing_slab is None and not self._evict_to_budget_locked(nbytes):
                return False
            try:
                ctx = (
                    self.torch.inference_mode(False)
                    if hasattr(self.torch, "inference_mode")
                    else contextlib.nullcontext()
                )
                with ctx:
                    if self._backing_slab is not None:
                        off = (self._slab_offset + 255) & ~255
                        if (
                            off + nbytes > int(self._backing_slab.numel())
                            or self.used_bytes + nbytes > self.budget_bytes
                        ):
                            return False
                        stored = self._backing_slab[off : off + nbytes]
                        stored.copy_(
                            payload_tensor[:nbytes], non_blocking=self.is_cuda
                        )
                        self._slab_offset = off + nbytes
                        self._offsets[key] = off
                    else:
                        stored = self.torch.empty(
                            nbytes, dtype=self.torch.uint8, device=self.device
                        )
                        stored.copy_(
                            payload_tensor[:nbytes], non_blocking=self.is_cuda
                        )
            except Exception:
                return False
            self._entries[key] = stored
            if pieces is not None:
                self._pieces[key] = pieces
            self.used_bytes += nbytes
            return True

    def retain_rgs(self, keep_rg_ids: set[int]) -> None:
        """Evict all cached `(layer, rg_id)` blocks not in `keep_rg_ids` (0-OOM in-place compaction)."""
        with self._lock:
            if self._backing_slab is not None:
                if not self._owns_slab:
                    return
                kept_items = sorted(
                    (
                        (self._offsets[k], k, t_val, self._pieces.get(k))
                        for k, t_val in self._entries.items()
                        if k[1] in keep_rg_ids and k in self._offsets
                    ),
                    key=lambda x: x[0],
                )
                if len(kept_items) == len(self._entries):
                    return
                if not kept_items:
                    self._entries.clear()
                    self._offsets.clear()
                    self._pieces.clear()
                    self.used_bytes = 0
                    self._slab_offset = 0
                    return
                ctx = (
                    self.torch.inference_mode(False)
                    if hasattr(self.torch, "inference_mode")
                    else contextlib.nullcontext()
                )
                with ctx:
                    new_entries: OrderedDict[tuple[int, int], Any] = OrderedDict()
                    new_offs: dict[tuple[int, int], int] = {}
                    new_pieces: dict[tuple[int, int], tuple[int, ...] | None] = {}
                    cur = 0
                    used = 0
                    for old_off, k, old_t, pcs in kept_items:
                        nb = int(old_t.numel())
                        off = (cur + 255) & ~255
                        dst_s = self._backing_slab[off : off + nb]
                        if off < old_off:
                            src_s = old_t.clone() if (off + nb > old_off) else old_t
                            dst_s.copy_(src_s, non_blocking=self.is_cuda)
                        new_entries[k] = dst_s
                        new_offs[k] = off
                        if pcs is not None:
                            new_pieces[k] = pcs
                        cur = off + nb
                        used += nb
                    self._entries = new_entries
                    self._offsets = new_offs
                    self._pieces = new_pieces
                    self._slab_offset = cur
                    self.used_bytes = used
                return
            for k in list(self._entries.keys()):
                if k[1] not in keep_rg_ids:
                    old = self._entries.pop(k)
                    self._offsets.pop(k, None)
                    self._pieces.pop(k, None)
                    self.used_bytes = max(0, self.used_bytes - int(old.numel()))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._offsets.clear()
            self._pieces.clear()
            self.used_bytes = 0
            self._slab_offset = 0


def _index_mtime_key(index: ColumnarIndex) -> int:
    if index.root.startswith("s3://"):
        return len(index.keys)
    try:
        return int(os.stat(os.path.join(index.root, MANIFEST_FILE)).st_mtime_ns)
    except OSError:
        return len(index.keys)


def _norm_dev_str(device: Any) -> str:
    s = str(device)
    return "cuda:0" if s == "cuda" else s


def lookup_hbm_slab_cache(
    index: ColumnarIndex | str | None, device: Any = None
) -> HBMLayerSlabCache | None:
    if index is None or kv_store.columnar_execution_mode() == "memory_efficient":
        return None
    if isinstance(index, str):
        root = index
        mkey = None
    else:
        root = index.root
        mkey = _index_mtime_key(index)
    dev_s = _norm_dev_str(device) if device is not None else None
    with _HBM_SLAB_CACHE_LOCK:
        if dev_s is not None and mkey is not None:
            return _HBM_SLAB_CACHES.get((root, mkey, dev_s))
        for (r, m, d), cache in _HBM_SLAB_CACHES.items():
            if (
                r == root
                and (mkey is None or m == mkey)
                and (dev_s is None or d == dev_s)
                and cache.used_bytes > 0
            ):
                return cache
    return None


def ensure_hbm_slab_cache(
    torch,
    index: ColumnarIndex,
    device: Any,
    budget_bytes: int,
    *,
    target_bytes: int = 0,
) -> HBMLayerSlabCache | None:
    if budget_bytes <= 0 or kv_store.columnar_execution_mode() == "memory_efficient":
        return None
    eff_budget = int(budget_bytes)
    if target_bytes > 0:
        eff_budget = min(eff_budget, max(64 << 20, int(target_bytes * 1.06) + (16 << 20)))
    ckey = (index.root, _index_mtime_key(index), _norm_dev_str(device))
    with _HBM_SLAB_CACHE_LOCK:
        cache = _HBM_SLAB_CACHES.get(ckey)
        if cache is None:
            cache = HBMLayerSlabCache(torch, device, eff_budget)
            _HBM_SLAB_CACHES[ckey] = cache
        elif eff_budget > cache.budget_bytes and cache._backing_slab is None:
            cache.set_budget(eff_budget)
        return cache


def clear_hbm_slab_cache() -> None:
    with _HBM_SLAB_CACHE_LOCK:
        for c in _HBM_SLAB_CACHES.values():
            c.clear()
        _HBM_SLAB_CACHES.clear()


_GLOBAL_HOST_CACHE_CHUNKS: list[Any] = []
_GLOBAL_HOST_CACHE_LOCK = threading.Lock()
_ACTIVE_QUERY_HOST_CACHE: HostLayerSlabCache | None = None


def set_active_query_host_cache(cache: HostLayerSlabCache | None) -> None:
    global _ACTIVE_QUERY_HOST_CACHE
    _ACTIVE_QUERY_HOST_CACHE = cache


def get_active_query_host_cache() -> HostLayerSlabCache | None:
    return _ACTIVE_QUERY_HOST_CACHE


def _alloc_host_cache_chunk(chunk_b: int, torch_mod: Any = None) -> Any:
    if torch_mod is None:
        try:
            import torch as torch_mod
        except Exception:
            torch_mod = None
    if torch_mod is not None and hasattr(torch_mod, "empty"):
        pin = bool(
            getattr(getattr(torch_mod, "cuda", None), "is_available", lambda: False)()
        )
        t_buf = torch_mod.empty(chunk_b, dtype=torch_mod.uint8, pin_memory=pin)
        t_buf.numpy()[::4096] = 0
        return t_buf
    arr = np.empty(chunk_b, dtype=np.uint8)
    arr[::4096] = 0
    return arr


def prewarm_host_slab_cache(target_bytes: int, torch_mod: Any = None) -> None:
    """Pre-allocate reusable 64 MiB pinned Host DRAM slabs once before timed runs."""
    chunk_b = 64 << 20
    n_need = max(0, -(-int(target_bytes) // chunk_b))
    with _GLOBAL_HOST_CACHE_LOCK:
        while len(_GLOBAL_HOST_CACHE_CHUNKS) < n_need:
            _GLOBAL_HOST_CACHE_CHUNKS.append(_alloc_host_cache_chunk(chunk_b, torch_mod))


class HostLayerSlabCache:
    """Ephemeral per-query Host DRAM cache of compressed QCOL2 Row Groups (0 GPU HBM!).

    Consumes ZERO GPU HBM (`0` bytes in `CLORE memory_efficient` and tight-HBM modes!)
    while eliminating duplicate storage/S3/NVMe re-reads AND Stage 1..K CPU copies:
    pinned Host DRAM slices transfer directly to GPU ping-pong buffers via `h2d_stream`
    PCIe DMA using `_ZeroIOPrefetcher` (`0` Stage 1..K worker threads!).
    """

    _CHUNK_BYTES = 64 << 20

    def __init__(self, budget_bytes: int, torch_mod: Any = None):
        self.budget_bytes = max(0, int(budget_bytes))
        self.torch_mod = torch_mod
        self.used_bytes = 0
        self.hits = 0
        self._entries: dict[tuple[int, int], tuple[Any, np.ndarray, int | None]] = {}
        self._pieces: dict[tuple[int, int], tuple[int, ...] | None] = {}
        self._borrowed_indices: list[int] = []
        self._free_chunks: list[int] = []
        self._chunk_active_refs: dict[int, int] = {}
        self._cur_cidx: int | None = None
        self._chunk_off = self._CHUNK_BYTES
        self._lock = threading.Lock()

    def has(self, layer: int, rg_id: int) -> bool:
        if self.budget_bytes <= 0:
            return False
        with self._lock:
            return (int(layer), int(rg_id)) in self._entries

    def get(self, layer: int, rg_id: int) -> np.ndarray | None:
        if self.budget_bytes <= 0:
            return None
        with self._lock:
            hit = self._entries.get((int(layer), int(rg_id)))
            if hit is not None:
                self.hits += 1
                return hit[1]
            return None

    def get_tensor(self, layer: int, rg_id: int) -> Any | None:
        if self.budget_bytes <= 0:
            return None
        with self._lock:
            hit = self._entries.get((int(layer), int(rg_id)))
            if hit is not None:
                self.hits += 1
                return hit[0]
            return None

    def get_pieces(self, layer: int, rg_id: int) -> tuple[int, ...] | None:
        with self._lock:
            return self._pieces.get((int(layer), int(rg_id)))

    def set_pieces(self, layer: int, rg_id: int, pieces: tuple[int, ...]) -> None:
        with self._lock:
            self._pieces[(int(layer), int(rg_id))] = pieces

    def _next_chunk_locked(self) -> int:
        if self._free_chunks:
            return self._free_chunks.pop()
        with _GLOBAL_HOST_CACHE_LOCK:
            next_idx = len(self._borrowed_indices)
            while len(_GLOBAL_HOST_CACHE_CHUNKS) <= next_idx:
                _GLOBAL_HOST_CACHE_CHUNKS.append(
                    _alloc_host_cache_chunk(self._CHUNK_BYTES, self.torch_mod)
                )
            self._borrowed_indices.append(next_idx)
            return next_idx

    def _alloc_slice_locked(self, nbytes: int) -> tuple[Any, np.ndarray, int | None]:
        if nbytes > self._CHUNK_BYTES:
            big = _alloc_host_cache_chunk(nbytes, self.torch_mod)
            big_np = big.numpy() if hasattr(big, "numpy") else big
            return big, big_np, None
        if self._cur_cidx is None or self._chunk_off + nbytes > self._CHUNK_BYTES:
            self._cur_cidx = self._next_chunk_locked()
            self._chunk_off = 0
        cidx = self._cur_cidx
        with _GLOBAL_HOST_CACHE_LOCK:
            base = _GLOBAL_HOST_CACHE_CHUNKS[cidx]
        sl = base[self._chunk_off : self._chunk_off + nbytes]
        sl_np = sl.numpy() if hasattr(sl, "numpy") else sl
        self._chunk_off += (nbytes + 63) & ~63
        self._chunk_active_refs[cidx] = self._chunk_active_refs.get(cidx, 0) + 1
        return sl, sl_np, cidx

    def put(self, layer: int, rg_id: int, src_np: np.ndarray) -> bool:
        nbytes = int(src_np.nbytes)
        if self.budget_bytes <= 0 or nbytes <= 0:
            return False
        key = (int(layer), int(rg_id))
        with self._lock:
            if key in self._entries:
                return True
            if self.used_bytes + nbytes > self.budget_bytes:
                return False
            self.used_bytes += nbytes
            dst_t, dst_np, cidx = self._alloc_slice_locked(nbytes)
        np.copyto(dst_np, src_np.reshape(-1))
        with self._lock:
            if key in self._entries:
                self.used_bytes = max(0, self.used_bytes - nbytes)
                if cidx is not None:
                    rem = self._chunk_active_refs.get(cidx, 1) - 1
                    self._chunk_active_refs[cidx] = rem
                return True
            self._entries[key] = (dst_t, dst_np, cidx)
        return True

    def evict_rgs(self, drop_rg_ids: set[int]) -> None:
        if not drop_rg_ids:
            return
        with self._lock:
            to_del = [k for k in self._entries if k[1] in drop_rg_ids]
            for k in to_del:
                _, arr_np, cidx = self._entries.pop(k)
                self._pieces.pop(k, None)
                self.used_bytes = max(0, self.used_bytes - int(arr_np.nbytes))
                if cidx is not None:
                    rem = self._chunk_active_refs.get(cidx, 1) - 1
                    if rem <= 0:
                        self._chunk_active_refs.pop(cidx, None)
                        if cidx != self._cur_cidx:
                            self._free_chunks.append(cidx)
                    else:
                        self._chunk_active_refs[cidx] = rem

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._pieces.clear()
            self._free_chunks = list(reversed(self._borrowed_indices))
            self._chunk_active_refs.clear()
            self._cur_cidx = None
            self._chunk_off = self._CHUNK_BYTES
            self.used_bytes = 0


@dataclass
class RowGroupEntry:
    """One Row Group's compressed payload location inside the layer read buffer."""

    rg_id: int
    buf_offset: int
    payload_bytes: int
    hi_bytes: int
    lo_bytes: int
    rg_tokens: int
    file_offset: int = 0
    hbm_cached: bool = False
    host_cached: bool = False


@dataclass
class TokenSliceEntry:
    """One contiguous slice of tokens copied from a decoded Row Group into flat (K, V)."""

    rg_plan_idx: int
    src_tok_off: int
    dst_tok_off: int
    tokens: int
    rg_tokens: int


@dataclass
class CoalescedSpan:
    """One contiguous byte-range read [file_offset, file_offset + length) in a layer slab."""

    file_offset: int
    length: int
    buf_offset: int
    rg_entries: list[RowGroupEntry]


@dataclass
class LayerReadPlan:
    """All coalesced range reads and Row-Group decode slices needed for one layer."""

    layer: int
    file_path: str
    spans: list[CoalescedSpan]
    rg_entries: list[RowGroupEntry]
    slices: list[TokenSliceEntry]
    total_read_bytes: int
    total_payload_bytes: int
    gap_bytes: int
    total_prefix_tokens: int
    max_slice_tokens: int
    step_id: int = -1  # global monotonic step across macro-batches (defaults to `layer`)
    decoded_cache: Any = None
    decoded_key: tuple | None = None
    decoded_hit: Any = None


class DecodedLayerCache:
    """Bounded, engine-local storage for CUDA queries using host Zstd decoding.

    Returning compressed GPU bytes to the CPU on a hit would repeat decoding
    and both DMA transfers. Keep the exact packed BF16 layout instead. Never
    treat a partial or reordered set of documents as the same layout.
    """

    def __init__(self, budget_bytes: int):
        self.budget_bytes = budget_bytes
        self.used_bytes = self.hits = 0
        self._items = {}
        self._lock = threading.Lock()

    def prepare(self, plan: LayerReadPlan, layout: tuple) -> None:
        key = (plan.layer, layout)
        with self._lock:
            plan.decoded_hit = self._items.get(key)
            if plan.decoded_hit is None:
                plan.decoded_cache, plan.decoded_key = self, key
                return
            self.hits += 1
        # Preserve step numbering in LayerPrefetcher, but schedule no I/O.
        plan.spans, plan.rg_entries, plan.slices = [], [], []
        plan.total_read_bytes = plan.total_payload_bytes = plan.gap_bytes = 0

    def stage(self, key, k_pin, v_pin, stream, torch):
        """Publish a pair only after recording both copies on the DMA stream."""
        size = 2 * k_pin.numel() * k_pin.element_size()
        with self._lock:
            if key in self._items or self.used_bytes + size > self.budget_bytes:
                return None
            try:
                owned = torch.empty((2, *k_pin.shape), device=stream.device, dtype=k_pin.dtype)
            except torch.cuda.OutOfMemoryError:
                return None
            k, v = owned.unbind(0)
            k.copy_(k_pin, non_blocking=True)
            v.copy_(v_pin, non_blocking=True)
            self._items[key] = (k, v, stream.record_event())
            self.used_bytes += size
            return k, v


def build_layer_read_plan(
    index: ColumnarIndex,
    layer: int,
    doc_indices: list[int],
    max_gap_bytes: int,
    *,
    doc_prefix_limits: list[int] | None = None,
    step_id: int | None = None,
    hbm_cache: HBMLayerSlabCache | None = None,
    host_rg_cache: HostLayerSlabCache | None = None,
    tiered_source: Any = None,
) -> LayerReadPlan:
    r"""Coalesce selected documents' Row Groups in `layer` into minimal 4KiB-aligned Range-GETs.

    - Any Row Group already resident in `hbm_cache` is omitted from storage `spans`
      (`hbm_cached=True`, `total_read_bytes += 0`), bypassing storage and PCIe H2D!
    - When `tiered_source` wraps an active `SSDCache`, spans never merge across an
      SSD-hit RG and an S3-miss RG so local NVMe cache hits stay 100% deterministic
      across arbitrary query subsets and run in parallel with S3 Range-GETs.
    """
    needed_rg_ids: list[int] = []
    seen_rgs: set[int] = set()
    raw_doc_slices: list[tuple[int, int, int, int]] = []
    running_tok = 0
    for idx_pos, d in enumerate(doc_indices):
        rg_id = int(index.doc_rg[d])
        src_tok = int(index.doc_in_rg_tok[d])
        full_p = int(index.tokens[d])
        P = (
            full_p
            if doc_prefix_limits is None
            else min(full_p, int(doc_prefix_limits[idx_pos]))
        )
        if P <= 0:
            continue
        if rg_id not in seen_rgs:
            seen_rgs.add(rg_id)
            needed_rg_ids.append(rg_id)
        raw_doc_slices.append((rg_id, src_tok, running_tok, P))
        running_tok += P

    rg_all = []
    for rg_id in needed_rg_ids:
        off, size, hi_b, lo_b = (int(x) for x in index.offsets[layer, rg_id])
        rg_p = int(index.rg_tokens[rg_id])
        in_hbm = bool(hbm_cache is not None and hbm_cache.has(layer, rg_id))
        in_host = bool(
            not in_hbm
            and host_rg_cache is not None
            and host_rg_cache.has(layer, rg_id)
        )
        rg_all.append((off, size, hi_b, lo_b, rg_p, rg_id, in_hbm, in_host))
    rg_all.sort(key=lambda x: x[0])

    src_for_tier = tiered_source if tiered_source is not None else index.source
    has_ssd_tier = bool(
        src_for_tier is not None
        and getattr(src_for_tier, "cache", None) is not None
        and hasattr(src_for_tier, "has_range")
    )
    file_path = index.layer_paths[layer]

    def _is_ssd_hit(off: int, size: int) -> bool:
        if not has_ssd_tier:
            return False
        rkey = src_for_tier.range_cache_key(file_path, off, size)
        return bool(
            src_for_tier.has_range(file_path, off, size)
            and getattr(src_for_tier, "prefer", {}).get(rkey, "ssd") == "ssd"
        )

    effective_gap = max(int(max_gap_bytes), index.align_bytes)
    spans: list[CoalescedSpan] = []
    rg_entries: list[RowGroupEntry] = []
    rg_id_to_plan_idx: dict[int, int] = {}
    buf_cursor = 0
    total_gap = 0

    # First register any HBM-cached or Host-cached RGs with `buf_offset = -1` (0 storage bytes!)
    rg_storage = []
    for off, size, hi_b, lo_b, rg_p, rg_id, in_hbm, in_host in rg_all:
        if in_hbm or in_host:
            entry = RowGroupEntry(
                rg_id=rg_id,
                buf_offset=-1,
                payload_bytes=size,
                hi_bytes=hi_b,
                lo_bytes=lo_b,
                rg_tokens=rg_p,
                file_offset=off,
                hbm_cached=in_hbm,
                host_cached=in_host,
            )
            rg_id_to_plan_idx[rg_id] = len(rg_entries)
            rg_entries.append(entry)
        else:
            rg_storage.append(
                (off, size, hi_b, lo_b, rg_p, rg_id, _is_ssd_hit(off, size))
            )

    def _emit_span(
        s_start: int, s_end: int, b_cur: int, items: list[tuple]
    ) -> CoalescedSpan:
        span_rgs = []
        for off, size, hi_b, lo_b, rg_p, rg_id, _ in items:
            entry = RowGroupEntry(
                rg_id=rg_id,
                buf_offset=b_cur + (off - s_start),
                payload_bytes=size,
                hi_bytes=hi_b,
                lo_bytes=lo_b,
                rg_tokens=rg_p,
                file_offset=off,
                hbm_cached=False,
            )
            rg_id_to_plan_idx[rg_id] = len(rg_entries)
            rg_entries.append(entry)
            span_rgs.append(entry)
        return CoalescedSpan(
            file_offset=s_start,
            length=s_end - s_start,
            buf_offset=b_cur,
            rg_entries=span_rgs,
        )

    if rg_storage:
        span_start = rg_storage[0][0]
        span_end = span_start + rg_storage[0][1]
        span_items = [rg_storage[0]]
        cur_ssd = rg_storage[0][6]
        for item in rg_storage[1:]:
            off, size, *_, item_ssd = item
            gap = off - span_end
            # Never merge across SSD-hit vs S3-miss RGs or combine multiple SSD RGs with dead gaps
            tier_compat = (item_ssd == cur_ssd) and (not cur_ssd or gap <= index.align_bytes)
            if tier_compat and gap <= effective_gap:
                if gap > index.align_bytes:
                    total_gap += gap
                span_end = max(span_end, off + size)
                span_items.append(item)
            else:
                spans.append(_emit_span(span_start, span_end, buf_cursor, span_items))
                buf_cursor += _pad4k(span_end - span_start)
                span_start = off
                span_end = off + size
                span_items = [item]
                cur_ssd = item_ssd
        spans.append(_emit_span(span_start, span_end, buf_cursor, span_items))
        buf_cursor += _pad4k(span_end - span_start)

    slices: list[TokenSliceEntry] = []
    for rg_id, src_tok, dst_tok, P in raw_doc_slices:
        p_idx = rg_id_to_plan_idx[rg_id]
        rg_p = rg_entries[p_idx].rg_tokens
        if (
            slices
            and slices[-1].rg_plan_idx == p_idx
            and slices[-1].src_tok_off + slices[-1].tokens == src_tok
            and slices[-1].dst_tok_off + slices[-1].tokens == dst_tok
        ):
            slices[-1].tokens += P
        else:
            slices.append(
                TokenSliceEntry(
                    rg_plan_idx=p_idx,
                    src_tok_off=src_tok,
                    dst_tok_off=dst_tok,
                    tokens=P,
                    rg_tokens=rg_p,
                )
            )

    total_payload = sum(item[1] for item in rg_all)
    total_read = sum(s.length for s in spans)
    max_slice = max((s.tokens for s in slices), default=0)
    return LayerReadPlan(
        layer=layer,
        file_path=file_path,
        spans=spans,
        rg_entries=rg_entries,
        slices=slices,
        total_read_bytes=total_read,
        total_payload_bytes=total_payload,
        gap_bytes=total_gap,
        total_prefix_tokens=running_tok,
        max_slice_tokens=max_slice,
        step_id=layer if step_id is None else step_id,
    )


# ---------------------------------------------------------------- unified pinned slab + async prefetcher
_COL_FALLBACK_PINNED: dict[str, Any] = {}
_COL_FALLBACK_LOCK = threading.Lock()
_EMULATE_RATE_LOCK = threading.Lock()
_EMULATE_BUCKET: float = 0.0


def _acquire_pinned_slab(torch, total_bytes: int, owner: Any = None):
    """Borrow from `kv_store._POOL['buffer']` when unowned; isolate concurrent prefetchers!

    When `shared_s0_prefetcher` holds `kv_store._POOL['owner']` across cohorts while a
    downstream Stage 1..K `LayerPrefetcher` runs concurrently, `owner` isolation prevents
    the downstream prefetcher from aliasing offset 0 or reallocating `_POOL['buffer']`
    under active H2D DMA / background reader threads.
    """
    total_bytes = -(-max(total_bytes, _ALIGN4K) // _ALIGN4K) * _ALIGN4K
    gb_raw = _env("QUAIL_KV_PINNED_GB")
    if gb_raw is not None:
        cap = int(float(gb_raw) * 1e9)
    else:
        cap = kv_store.host_pinned_ceiling()
    can_use_primary = total_bytes <= cap
    if can_use_primary and owner is not None:
        own_key = kv_store._pool_key("owner")
        with kv_store._POOL_LOCK:
            can_use_primary = kv_store._POOL.get(own_key) in (None, owner)
    if can_use_primary:
        shared = kv_store.pinned_buffer(torch, total_bytes, owner=owner)
        if shared.numel() >= total_bytes:
            return shared[:total_bytes]
    with _COL_FALLBACK_LOCK:
        cur_owner = _COL_FALLBACK_PINNED.get("owner")
        if owner is None or cur_owner in (None, owner):
            buf = _COL_FALLBACK_PINNED.get("buf")
            if buf is None or buf.numel() < total_bytes:
                _COL_FALLBACK_PINNED.pop("buf", None)
                buf = None
                alloc = -(-max(total_bytes, 256 << 20) // _ALIGN4K) * _ALIGN4K
                buf = torch.empty(alloc, dtype=torch.uint8, pin_memory=True)
                _COL_FALLBACK_PINNED["buf"] = buf
            if owner is not None:
                _COL_FALLBACK_PINNED["owner"] = owner
            return buf[:total_bytes]
    alloc = -(-max(total_bytes, _ALIGN4K) // _ALIGN4K) * _ALIGN4K
    return torch.empty(alloc, dtype=torch.uint8, pin_memory=True)


def _release_col_pinned_owner(owner: Any) -> None:
    kv_store._release_pool_owner(owner)
    with _COL_FALLBACK_LOCK:
        if _COL_FALLBACK_PINNED.get("owner") is owner:
            _COL_FALLBACK_PINNED["owner"] = None


class LayerPrefetcher:
    """Streams layer plans asynchronously across one or multiple macro-batches into a pinned ring.

    Key properties:
      - Zero CUDA calls (`ev.query()`) on background reader threads: only the main GPU thread
        queries CUDA events (`poll_reap` / `ready_layer` / `take_layer`), eliminating driver
        lock contention and keeping CUDA Graph capture safe.
      - Supports background GIL-free multi-threaded C/OpenMP+SIMD CPU decompression (`bf16zc`
        or `cpu_decode_share > 0`) straight into pinned `[P, H, D]` bf16 buffers so GPU
        `restore_stream` needs 0 SMs (pure DMA Copy Engine H2D!).
    """

    def __init__(
        self,
        torch,
        plans: list[LayerReadPlan],
        source: Any,
        *,
        depth: int | None = None,
        pinned: bool = True,
        is_s3: bool = False,
        has_interleave: bool = False,
        codec_id: int | None = None,
        piece_bytes: int = kv_store.PIECE_BYTES,
        heads: int = 0,
        dim: int = 0,
        cpu_decode: bool = False,
        cpu_decode_threads: int = 0,
        alpha_s: float = 0.0,
        pause_steps: set[int] | None = None,
        host_rg_cache: HostLayerSlabCache | None = None,
    ):
        self.torch = torch
        self.host_rg_cache = host_rg_cache
        self.plans = []
        for idx, p in enumerate(plans):
            if p.step_id < 0 or (len(plans) > 1 and idx > 0 and p.step_id == plans[0].step_id):
                p.step_id = idx
            elif len(plans) > 1 and p.step_id == p.layer and idx >= len(plans):
                p.step_id = idx
            self.plans.append(p)
        # Ensure unique step_ids across multi-batch lists while keeping `plan.layer` for 1-batch callers
        seen_steps: set[int] = set()
        unique_ok = True
        for p in self.plans:
            if p.step_id in seen_steps:
                unique_ok = False
                break
            seen_steps.add(p.step_id)
        if not unique_ok:
            for idx, p in enumerate(self.plans):
                p.step_id = idx

        self.source = source
        self.codec_id = codec_id
        self.piece_bytes = piece_bytes
        self.heads = heads
        self.dim = dim
        self.cpu_decode = bool(
            cpu_decode
            and heads > 0
            and dim > 0
            and codec_id == kv_store.CODECS["bf16zc"]
        )
        self.cpu_decode_threads = max(1, int(cpu_decode_threads or kv_store.optimal_cpu_decode_threads()))
        self.alpha_s = float(alpha_s)
        self.is_s3 = bool(is_s3)

        self.max_buf = max(
            (_pad4k(p.spans[-1].buf_offset + _pad4k(p.spans[-1].length)) if p.spans else _ALIGN4K
             for p in self.plans),
            default=_ALIGN4K,
        )
        self.max_tokens = max((p.total_prefix_tokens for p in self.plans), default=1)
        raw_kv_slot_bytes = (
            _pad4k(2 * max(1, self.max_tokens) * heads * dim * 2)
            if self.cpu_decode else 0
        )
        per_slot_bytes = self.max_buf + raw_kv_slot_bytes

        gb_raw = _env("QUAIL_KV_PINNED_GB")
        pinned_budget = int(float(gb_raw) * 1e9) if gb_raw else (12 << 30)
        req_depth = depth or columnar_prefetch_layers(
            is_s3=is_s3,
            max_layer_bytes=per_slot_bytes,
            has_interleave=has_interleave,
            pinned_budget_bytes=pinned_budget,
        )
        self.depth = min(max(2 if len(self.plans) > 1 else 1, req_depth), max(1, len(self.plans)))
        alloc = max(_ALIGN4K, _pad4k(self.max_buf))
        use_pin = pinned and bool(getattr(torch.cuda, "is_available", lambda: False)())

        total_pin_needed = (alloc + raw_kv_slot_bytes) * self.depth
        if use_pin:
            slab = _acquire_pinned_slab(torch, total_pin_needed, owner=self)
            self._pinned_slab = slab
            self.slots = [slab[i * alloc : (i + 1) * alloc] for i in range(self.depth)]
            kv_base = self.depth * alloc
        else:
            self._pinned_slab = None
            self.slots = [
                torch.empty(alloc, dtype=torch.uint8, pin_memory=False)
                for _ in range(self.depth)
            ]
            slab = None
            kv_base = 0

        self.cpu_kv_slots: list[tuple[Any, Any] | None] = [None] * self.depth
        if self.cpu_decode:
            half_b = max(1, self.max_tokens) * heads * dim * 2
            for i in range(self.depth):
                if use_pin and slab is not None:
                    off = kv_base + i * raw_kv_slot_bytes
                    k_s = slab[off : off + half_b].view(torch.bfloat16).view(
                        max(1, self.max_tokens), heads, dim)
                    v_s = slab[off + half_b : off + 2 * half_b].view(torch.bfloat16).view(
                        max(1, self.max_tokens), heads, dim)
                else:
                    k_s = torch.empty((max(1, self.max_tokens), heads, dim), dtype=torch.bfloat16)
                    v_s = torch.empty((max(1, self.max_tokens), heads, dim), dtype=torch.bfloat16)
                self.cpu_kv_slots[i] = (k_s, v_s)

        self.free_slots = list(range(self.depth))
        self.busy_slots: dict[int, Any] = {}  # slot -> CUDA event (reaped ONLY on GPU thread!)
        self.ready: dict[int, tuple[int, LayerReadPlan, bool]] = {}  # step_id -> (slot, plan, is_cpu_decoded)
        self.inflight_started: dict[int, tuple[float, int]] = {}  # step_id -> (start_t, total_read_bytes)
        self.cv = threading.Condition()
        self.closed = False
        self.error: Exception | None = None
        self.read_bytes = 0
        self.range_gets = 0
        self.gap_bytes = 0
        self.read_s = 0.0
        self.cpu_decode_s = 0.0
        self.slot_wait_s = 0.0
        self.started = time.perf_counter()
        self.first_read_started: float | None = None
        self.finished_at: float | None = None
        rate = _env("QUAIL_KV_EMULATE_GBPS")
        self.rate = None if rate is None else float(rate) * 1e9
        self.bucket = time.perf_counter()
        self._rate_lock = threading.Lock()
        self._cpu_dec_lock = threading.Lock()
        self._next_plan = 0
        self._skipped_steps: set[int] = set()
        self._pause_steps: set[int] = set(pause_steps or ())
        self._span_pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=16, thread_name_prefix="kv-col-s3-span"
            )
            if (is_s3 or getattr(source, "emulated", False))
            else None
        )
        self._cancelled_from_step: int | None = None
        self._slot_refs: dict[int, int] = {}
        self._slot_event_done: set[int] = set()
        self._pending_ssd_copies = 0

        num_workers = kv_store.optimal_layer_workers(
            is_s3=is_s3,
            depth=self.depth,
            max_layer_bytes=self.max_buf,
            cpu_decode=self.cpu_decode,
        )
        if self.host_rg_cache is not None and self.depth > num_workers:
            num_workers = min(self.depth, num_workers + 2)
        self.num_workers = num_workers
        self._active_counted = True
        with kv_store._ACTIVE_PREFETCH_LOCK:
            kv_store._ACTIVE_PREFETCHERS.add(self)
        self.threads = [
            threading.Thread(
                target=contextvars.copy_context().run, args=(self._run,), daemon=True, name=f"kv-col-prefetch-{i}"
            )
            for i in range(num_workers)
        ]
        for th in self.threads:
            th.start()

    def has_pending_io(self) -> bool:
        """Whether background reader threads still have uncompleted layer reads."""
        with self.cv:
            if self.closed:
                return False
            if self.inflight_started:
                return True
            if self._next_plan < len(self.plans):
                if (
                    self._cancelled_from_step is None
                    or self.plans[self._next_plan].step_id < self._cancelled_from_step
                ):
                    return True
            return False

    def is_paused_at_barrier(self) -> bool:
        """True when all reader threads are idle waiting on a checkpoint `_pause_steps` gate."""
        with self.cv:
            if self.closed or self.inflight_started:
                return False
            return (
                self._next_plan < len(self.plans)
                and self.plans[self._next_plan].step_id in self._pause_steps
            )

    def _retain_slot(self, slot: int) -> None:
        with self.cv:
            self._slot_refs[slot] = self._slot_refs.get(slot, 1) + 1
            self._pending_ssd_copies += 1

    def _release_slot_ref(self, slot: int) -> None:
        with self.cv:
            self._pending_ssd_copies = max(0, self._pending_ssd_copies - 1)
            rem = self._slot_refs.get(slot, 1) - 1
            if rem > 0:
                self._slot_refs[slot] = rem
                if self._pending_ssd_copies == 0:
                    self.cv.notify_all()
                return
            self._slot_refs.pop(slot, None)
            if slot in self._slot_event_done:
                self._slot_event_done.discard(slot)
                self.free_slots.append(slot)
            self.cv.notify_all()

    def _reap_on_gpu_thread_locked(self) -> None:
        """Query CUDA events ONLY from the main GPU thread; caller holds `self.cv`."""
        if not self.busy_slots:
            return
        done = [s for s, ev in self.busy_slots.items() if ev is None or ev.query()]
        freed_any = False
        for s in done:
            del self.busy_slots[s]
            rem = self._slot_refs.get(s, 1) - 1
            if rem > 0:
                self._slot_refs[s] = rem
                self._slot_event_done.add(s)
            else:
                self._slot_refs.pop(s, None)
                self.free_slots.append(s)
                freed_any = True
        if freed_any:
            self.cv.notify_all()

    def poll_reap(self) -> None:
        """Non-blocking slot reap called by the main GPU thread between layer launches."""
        if not self.busy_slots:
            return
        with self.cv:
            self._reap_on_gpu_thread_locked()

    def release_pause_step(self, step_id: int) -> None:
        """Unblock reader threads gated at `step_id` once checkpoint `step_id - 1` resolves."""
        with self.cv:
            if step_id in self._pause_steps:
                self._pause_steps.discard(step_id)
                self.cv.notify_all()

    def rewire_group_plans(
        self,
        min_step_id: int,
        max_step_id_excl: int,
        new_plans_by_step: dict[int, LayerReadPlan | None],
    ) -> tuple[set[int], set[int], int]:
        """Atomically rewire or cancel unstarted layer read plans `[min_step_id, max_step_id_excl)`."""
        rewired_steps: set[int] = set()
        cancelled_steps: set[int] = set()
        bytes_saved = 0
        with self.cv:
            self._reap_on_gpu_thread_locked()
            self._pause_steps.discard(min_step_id)
            self._pause_steps.discard(min_step_id + 1)
            if new_plans_by_step and all(v is None for v in new_plans_by_step.values()):
                for sid_p in list(self._pause_steps):
                    if min_step_id <= sid_p < max_step_id_excl:
                        self._pause_steps.discard(sid_p)
            for idx in range(self._next_plan, len(self.plans)):
                old_p = self.plans[idx]
                sid = old_p.step_id
                if min_step_id <= sid < max_step_id_excl and sid in new_plans_by_step:
                    replacement = new_plans_by_step[sid]
                    if replacement is None:
                        self._skipped_steps.add(sid)
                        cancelled_steps.add(sid)
                        bytes_saved += int(old_p.total_read_bytes)
                    else:
                        replacement.step_id = sid
                        self.plans[idx] = replacement
                        rewired_steps.add(sid)
                        bytes_saved += max(
                            0, int(old_p.total_read_bytes) - int(replacement.total_read_bytes)
                        )
            # If all remaining steps in range are cancelled (0 survivors), also release
            # any already-prefetched `ready` slots and tag in-flight reads for auto-recycle.
            if new_plans_by_step and all(v is None for v in new_plans_by_step.values()):
                for sid in list(self.ready.keys()):
                    if min_step_id <= sid < max_step_id_excl:
                        slot, _, _ = self.ready.pop(sid)
                        self._slot_refs.pop(slot, None)
                        self._slot_event_done.discard(slot)
                        self.free_slots.append(slot)
                        cancelled_steps.add(sid)
                for sid in list(self.inflight_started.keys()):
                    if min_step_id <= sid < max_step_id_excl:
                        self._skipped_steps.add(sid)
                        cancelled_steps.add(sid)
            self.cv.notify_all()
        return rewired_steps, cancelled_steps, bytes_saved

    def cancel_from_step(self, min_step_id: int) -> None:
        """Cancel all unstarted layer plans `>= min_step_id` (LIMIT / hysteresis demotion)."""
        with self.cv:
            if (
                self._cancelled_from_step is None
                or min_step_id < self._cancelled_from_step
            ):
                self._cancelled_from_step = int(min_step_id)
            to_drop = [sid for sid in self.ready if sid >= min_step_id]
            for sid in to_drop:
                slot, _, _ = self.ready.pop(sid)
                self._slot_refs.pop(slot, None)
                self._slot_event_done.discard(slot)
                self.free_slots.append(slot)
            self.cv.notify_all()

    def _take_plan_and_slot(self) -> tuple[LayerReadPlan, int] | None:
        w0 = time.perf_counter()
        with self.cv:
            while not self.closed:
                while (
                    self._next_plan < len(self.plans)
                    and (
                        self.plans[self._next_plan].step_id in self._skipped_steps
                        or (
                            self._cancelled_from_step is not None
                            and self.plans[self._next_plan].step_id >= self._cancelled_from_step
                        )
                    )
                ):
                    self._next_plan += 1
                if self._next_plan >= len(self.plans):
                    return None
                next_sid = self.plans[self._next_plan].step_id
                if next_sid in self._pause_steps:
                    # Checkpoint-Gated Prefetch Horizon: wait until GPU resolves checkpoint `next_sid - 1`
                    # so we never waste storage/S3 bandwidth reading uncompacted full slabs!
                    self.cv.wait(0.0003)
                    continue
                if self.free_slots:
                    plan = self.plans[self._next_plan]
                    self._next_plan += 1
                    slot = self.free_slots.pop(0)
                    self._slot_refs[slot] = 1
                    self._slot_event_done.discard(slot)
                    self.slot_wait_s += time.perf_counter() - w0
                    self.inflight_started[plan.step_id] = (
                        time.perf_counter(),
                        plan.total_read_bytes,
                    )
                    if self.first_read_started is None and plan.spans:
                        self.first_read_started = time.perf_counter()
                    return plan, slot
                self.cv.wait(0.0005)
            return None

    def _run(self) -> None:
        try:
            while True:
                item = self._take_plan_and_slot()
                if item is None:
                    return
                plan, slot = item
                t0 = time.perf_counter()
                host_tensor = self.slots[slot]
                view = memoryview(host_tensor.numpy())
                layer_bytes = 0
                span_reqs = 0
                storage_rgs = [
                    rg
                    for rg in plan.rg_entries
                    if not rg.hbm_cached and rg.buf_offset >= 0
                ]
                is_tiered = getattr(self.source, "cache", None) is not None and hasattr(
                    self.source, "read_ranges_into"
                )
                ret_cb = (lambda s=slot: self._retain_slot(s)) if is_tiered else None
                rel_cb = (
                    (lambda s=slot: self._release_slot_ref(s)) if is_tiered else None
                )
                if not plan.spans:
                    # 100% HBM-cached layer plan: 0 storage I/O!
                    layer_bytes = 0
                elif (
                    self.host_rg_cache is not None
                    and storage_rgs
                    and all(
                        self.host_rg_cache.has(plan.layer, rg.rg_id)
                        for rg in storage_rgs
                    )
                ):
                    # 100% intra-query Host DRAM slab hit: 0 NVMe/S3 storage I/O!
                    host_np = host_tensor.numpy()
                    for rg in storage_rgs:
                        c_np = self.host_rg_cache.get(plan.layer, rg.rg_id)
                        if c_np is not None:
                            host_np[
                                rg.buf_offset : rg.buf_offset + rg.payload_bytes
                            ] = c_np
                    layer_bytes = 0
                elif (len(plan.spans) > 1 or is_tiered) and hasattr(
                    self.source, "read_ranges_into"
                ):
                    with self.cv:
                        if self.closed or (
                            self._cancelled_from_step is not None
                            and plan.step_id >= self._cancelled_from_step
                        ):
                            self._slot_refs.pop(slot, None)
                            self.free_slots.append(slot)
                            self.inflight_started.pop(plan.step_id, None)
                            return
                    ranges = [
                        (sp.file_offset, sp.length, sp.buf_offset) for sp in plan.spans
                    ]
                    if is_tiered:
                        rg_items = [
                            (
                                rg.file_offset,
                                rg.payload_bytes,
                                rg.buf_offset,
                                rg.rg_tokens,
                            )
                            for rg in storage_rgs
                        ]
                        layer_bytes = self.source.read_ranges_into(
                            plan.file_path,
                            ranges,
                            view,
                            rg_items=rg_items,
                            retain_cb=ret_cb,
                            release_cb=rel_cb,
                        )
                    else:
                        layer_bytes = self.source.read_ranges_into(
                            plan.file_path, ranges, view
                        )
                    span_reqs = len(plan.spans)
                    if self.host_rg_cache is not None and storage_rgs:
                        host_np = host_tensor.numpy()
                        for rg in storage_rgs:
                            self.host_rg_cache.put(
                                plan.layer,
                                rg.rg_id,
                                host_np[
                                    rg.buf_offset : rg.buf_offset + rg.payload_bytes
                                ],
                            )
                elif self._span_pool is not None and len(plan.spans) > 1:
                    with self.cv:
                        if self.closed or (
                            self._cancelled_from_step is not None
                            and plan.step_id >= self._cancelled_from_step
                        ):
                            self._slot_refs.pop(slot, None)
                            self.free_slots.append(slot)
                            self.inflight_started.pop(plan.step_id, None)
                            return
                    futs = [
                        self._span_pool.submit(
                            self.source.read_range_into,
                            plan.file_path,
                            sp.file_offset,
                            sp.length,
                            view[sp.buf_offset : sp.buf_offset + sp.length],
                        )
                        for sp in plan.spans
                    ]
                    for fut in futs:
                        layer_bytes += int(fut.result())
                    span_reqs = len(plan.spans)
                    if self.host_rg_cache is not None and storage_rgs:
                        host_np = host_tensor.numpy()
                        for rg in storage_rgs:
                            self.host_rg_cache.put(
                                plan.layer,
                                rg.rg_id,
                                host_np[
                                    rg.buf_offset : rg.buf_offset + rg.payload_bytes
                                ],
                            )
                else:
                    for span in plan.spans:
                        with self.cv:
                            if self.closed or (
                                self._cancelled_from_step is not None
                                and plan.step_id >= self._cancelled_from_step
                            ):
                                self._slot_refs.pop(slot, None)
                                self.free_slots.append(slot)
                                self.inflight_started.pop(plan.step_id, None)
                                return
                        dst = view[span.buf_offset : span.buf_offset + span.length]
                        got = self.source.read_range_into(
                            plan.file_path, span.file_offset, span.length, dst
                        )
                        layer_bytes += got
                    span_reqs = len(plan.spans)
                    if self.host_rg_cache is not None and storage_rgs:
                        host_np = host_tensor.numpy()
                        for rg in storage_rgs:
                            self.host_rg_cache.put(
                                plan.layer,
                                rg.rg_id,
                                host_np[
                                    rg.buf_offset : rg.buf_offset + rg.payload_bytes
                                ],
                            )
                if self.rate is not None and layer_bytes > 0:
                    global _EMULATE_BUCKET
                    with _EMULATE_RATE_LOCK:
                        start = max(_EMULATE_BUCKET, t0)
                        _EMULATE_BUCKET = start + layer_bytes / self.rate
                        target = _EMULATE_BUCKET
                    delay = target - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                t_read_done = time.perf_counter()

                did_cpu_dec = False
                t_dec_dt = 0.0
                if (
                    self.cpu_decode
                    and plan.total_prefix_tokens > 0
                    and plan.rg_entries
                    and not any(rg.hbm_cached for rg in plan.rg_entries)
                ):
                    from lore.core.kv_cpu_fast import (
                        cpu_decode_bf16zc_layer,
                    )

                    t_d0 = time.perf_counter()
                    host_np = host_tensor.numpy()
                    pieces_of = [
                        kv_store.piece_table(
                            host_np[
                                rg.buf_offset : rg.buf_offset
                                + min(rg.payload_bytes, 4 + 8 * 4096)
                            ].tobytes()
                        )
                        for rg in plan.rg_entries
                    ]
                    k_pin, v_pin = self.cpu_kv_slots[slot]
                    p_tok = plan.total_prefix_tokens
                    # Pool all OpenMP decode cores onto one completed layer at a time (M/D/1 vs k*M/D/(1/k)):
                    # preserves full aggregate multi-core throughput while cutting Layer-0 TTFB by k-fold!
                    with self._cpu_dec_lock:
                        t_d0 = time.perf_counter()
                        cpu_decode_bf16zc_layer(
                            host_tensor, plan.rg_entries, plan.slices, pieces_of,
                            self.piece_bytes, self.heads * self.dim,
                            k_pin[:p_tok], v_pin[:p_tok],
                            n_threads=max(1, self.cpu_decode_threads),
                        )
                        t_dec_dt = time.perf_counter() - t_d0
                    did_cpu_dec = True

                dt = t_read_done - t0
                with self.cv:
                    self.inflight_started.pop(plan.step_id, None)
                    self.read_bytes += layer_bytes
                    self.range_gets += span_reqs
                    self.gap_bytes += plan.gap_bytes if span_reqs > 0 else 0
                    self.read_s += dt
                    self.cpu_decode_s += t_dec_dt
                    if plan.step_id in self._skipped_steps:
                        self.free_slots.append(slot)
                    else:
                        self.ready[plan.step_id] = (slot, plan, did_cpu_dec)
                    self.finished_at = time.perf_counter()
                    self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def observed_bps(self, fallback_bps: float) -> float:
        """Observed effective storage read rate (B/s) of this prefetcher."""
        if self.rate is not None:
            return self.rate
        with self.cv:
            if self.read_bytes >= (16 << 20) and self.first_read_started is not None:
                elapsed = max(1e-4, (self.finished_at or time.perf_counter()) - self.first_read_started)
                return max(1e6, self.read_bytes / elapsed)
        return max(1e6, fallback_bps)

    def eta_layer(self, step_id: int, planned_bps: float) -> float:
        """Predicted remaining wall-clock seconds until `step_id` is ready in pinned DRAM."""
        rate = self.observed_bps(planned_bps)
        now = time.perf_counter()
        min_floor = 0.018 if self.is_s3 else 0.004
        with self.cv:
            self._reap_on_gpu_thread_locked()
            if step_id in self.ready:
                return 0.0
            n_conc = max(1, len(self.inflight_started))
            if step_id in self.inflight_started:
                t_start, nbytes = self.inflight_started[step_id]
                # `n_conc` concurrent worker reads share aggregate storage bandwidth `rate`
                expected = self.alpha_s + (nbytes * n_conc) / rate
                rem = expected - (now - t_start)
                if rem <= min_floor:
                    # Read is taking longer than initial estimate; return conservative floor
                    # so GPU does useful work instead of idling in `take_layer_ex`!
                    return max(min_floor, 0.25 * expected)
                return rem
            # Sum queued plans ahead of and including `step_id` plus already-inflight bytes
            inflight_rem_bytes = sum(nb for _, nb in self.inflight_started.values())
            queued_bytes = inflight_rem_bytes
            for idx in range(self._next_plan, len(self.plans)):
                p = self.plans[idx]
                queued_bytes += p.total_read_bytes
                if p.step_id == step_id:
                    break
            return max(min_floor, self.alpha_s + queued_bytes / rate)

    def unfilled_slots(self) -> int:
        with self.cv:
            self._reap_on_gpu_thread_locked()
            return max(0, self.depth - len(self.ready))

    def free_pinned_bytes(self) -> int:
        with self.cv:
            self._reap_on_gpu_thread_locked()
            # Slots not yet filled in `self.ready` (either free or still reading in-flight)
            # represent remaining DRAM ring capacity before any reader thread backpressures.
            return max(0, self.depth - len(self.ready)) * self.max_buf

    def ready_layer(self, step_id: int) -> bool:
        """Non-blocking poll from main GPU thread: reaps finished H2D slots and checks `step_id`."""
        with self.cv:
            self._reap_on_gpu_thread_locked()
            if self.error is not None:
                raise self.error
            return step_id in self.ready

    def take_layer_ex(self, step_id: int) -> tuple[int, Any, LayerReadPlan, tuple[Any, Any] | None]:
        """Wait until `step_id` is ready; returns (slot, host_buf, plan, cpu_kv_or_None)."""
        with self.cv:
            while step_id not in self.ready:
                self._reap_on_gpu_thread_locked()
                if self.error is not None:
                    raise self.error
                self.cv.wait(0.0003)
            slot, plan, is_cpu_dec = self.ready.pop(step_id)
            cpu_kv = self.cpu_kv_slots[slot] if is_cpu_dec else None
            return slot, self.slots[slot], plan, cpu_kv

    def take_layer(self, step_id: int) -> tuple[int, Any, LayerReadPlan]:
        """Backwards-compatible 3-tuple accessor: (slot, host_uint8_tensor, plan)."""
        slot, buf, plan, _ = self.take_layer_ex(step_id)
        return slot, buf, plan

    def release_layer(self, slot: int, event: Any = None) -> None:
        """Release a pinned host buffer once its H2D copy event completes."""
        with self.cv:
            self._reap_on_gpu_thread_locked()
            if event is None:
                rem = self._slot_refs.get(slot, 1) - 1
                if rem > 0:
                    self._slot_refs[slot] = rem
                    self._slot_event_done.add(slot)
                else:
                    self._slot_refs.pop(slot, None)
                    self.free_slots.append(slot)
            else:
                self.busy_slots[slot] = event
            self.cv.notify_all()

    def close(self) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        for th in self.threads:
            th.join()
        if self._span_pool is not None:
            self._span_pool.shutdown(wait=True)
            self._span_pool = None
        with self.cv:
            while self._pending_ssd_copies > 0:
                self.cv.wait(0.002)
        if getattr(self, "_active_counted", False):
            self._active_counted = False
            with kv_store._ACTIVE_PREFETCH_LOCK:
                kv_store._ACTIVE_PREFETCHERS.discard(self)
        with self.cv:
            pending_evs = list(self.busy_slots.values())
            self.busy_slots.clear()
            self._slot_refs.clear()
            self._slot_event_done.clear()
        for ev in pending_evs:
            if ev is not None and hasattr(ev, "synchronize"):
                try:
                    ev.synchronize()
                except Exception:
                    pass
        _release_col_pinned_owner(self)


class _ZeroIOPrefetcher:
    """Zero-thread, zero-pinned-slab prefetcher for 100% HBM-cached layer plans."""

    def __init__(self, torch, plans: list[LayerReadPlan]):
        self.plans = []
        seen: set[int] = set()
        unique_ok = True
        for idx, p in enumerate(plans):
            if p.step_id < 0:
                p.step_id = idx
            if p.step_id in seen:
                unique_ok = False
            seen.add(p.step_id)
            self.plans.append(p)
        if not unique_ok:
            for idx, p in enumerate(self.plans):
                p.step_id = idx
        self._by_step = {p.step_id: p for p in self.plans}
        self._empty = torch.empty(0, dtype=torch.uint8)
        self.depth = max(2, len(self.plans))
        self.read_bytes = 0
        self.range_gets = 0
        self.gap_bytes = 0
        self.read_s = 0.0
        self.cpu_decode_s = 0.0
        self.slot_wait_s = 0.0
        self.rate = None
        self.first_read_started = None
        self.finished_at = None
        self.closed = False
        self.cv = threading.Condition()
        self._next_plan = len(self.plans)
        self.ready: dict[int, Any] = {}

    def has_pending_io(self) -> bool:
        return False

    def release_pause_step(self, step_id: int) -> None:
        return None

    def rewire_group_plans(self, min_step_id: int, max_step_id_excl: int, new_plans_by_step: dict) -> tuple[set[int], set[int], int]:
        cancelled = {sid for sid, pl in new_plans_by_step.items() if min_step_id <= sid < max_step_id_excl and pl is None}
        rewired = {sid for sid, pl in new_plans_by_step.items() if min_step_id <= sid < max_step_id_excl and pl is not None}
        for sid in rewired:
            pl = new_plans_by_step[sid]
            pl.step_id = sid
            self._by_step[sid] = pl
        return rewired, cancelled, 0

    def poll_reap(self) -> None:
        return

    def cancel_from_step(self, min_step_id: int) -> None:
        _ = min_step_id

    def ready_layer(self, step_id: int) -> bool:
        return step_id in self._by_step

    def eta_layer(self, step_id: int, planned_bps: float) -> float:
        _ = (step_id, planned_bps)
        return 0.0

    def observed_bps(self, fallback_bps: float) -> float:
        return max(1e6, fallback_bps)

    def unfilled_slots(self) -> int:
        return 0

    def free_pinned_bytes(self) -> int:
        return 0

    def is_paused_at_barrier(self) -> bool:
        return False

    def take_layer_ex(self, step_id: int):
        return None, self._empty, self._by_step[step_id], None

    def take_layer(self, step_id: int):
        return None, self._empty, self._by_step[step_id]

    def release_layer(self, slot: int | None, event: Any = None) -> None:
        _ = (slot, event)

    def close(self) -> None:
        self.closed = True


def make_layer_prefetcher(
    torch,
    plans: list[LayerReadPlan],
    source: Any,
    **kwargs: Any,
) -> LayerPrefetcher | _ZeroIOPrefetcher:
    """Return `_ZeroIOPrefetcher` when all plans are 100% HBM-cached (`0` I/O bytes)."""
    if not plans or all(p.total_read_bytes == 0 for p in plans):
        return _ZeroIOPrefetcher(torch, plans)
    return LayerPrefetcher(torch, plans, source, **kwargs)


_SHARED_STREAMS: dict[tuple[str, bool], tuple[Any, Any, Any]] = {}


def _shared_cuda_streams(torch, device: Any, high_priority: bool) -> tuple[Any, Any, Any]:
    """Process-singleton `(h2d, meta, restore)` CUDA streams per `(device, priority)`.

    Reusing a single `restore_stream` prevents `kv_store._NVCOMP[(algo, stream)]` from
    allocating a fresh ~0.5-1.3 GB nvCOMP GPU workspace on every query execution.
    """
    key = (str(device), bool(high_priority))
    cached = _SHARED_STREAMS.get(key)
    if cached is not None:
        return cached
    h2d = torch.cuda.Stream(device=device)
    meta = torch.cuda.Stream(device=device)
    restore = (
        torch.cuda.Stream(device=device, priority=-1) if high_priority
        else torch.cuda.Stream(device=device)
    )
    _SHARED_STREAMS[key] = (h2d, meta, restore)
    return h2d, meta, restore


# ---------------------------------------------------------------- zero-sync 3-stream 2-layer ping-pong pool
class FlatPingPongPool:
    """Elastic K-slot (`num_slots >= 2`) flat layer buffer pool with 3-stream overlap.

    - In `memory_efficient` mode (`num_slots = 2`): classic 2-layer ping-pong (`O(2)` HBM).
    - In `fast` / `auto` mode with free HBM (`num_slots = 4..12`): multi-layer lookahead
      ring + opportunistic `HBMLayerSlabCache` integration, eliminating compute-restore
      contention, inter-group pipeline bubbles, and cross-stage/cross-query re-reads!
    """

    def __init__(
        self,
        torch,
        max_prefix_tokens: int,
        heads: int,
        dim: int,
        dtype: Any,
        device: Any,
        *,
        arena_alias: Any = None,
        alias_full_arena: bool = False,
        arena_usable_bytes: int = 0,
        piece_bytes: int = kv_store.PIECE_BYTES,
        num_slots: int = 2,
        hbm_cache: HBMLayerSlabCache | None = None,
    ):
        self.torch = torch
        self.max_prefix_tokens = max(1, int(max_prefix_tokens))
        self.heads = int(heads)
        self.dim = int(dim)
        self.dtype = dtype
        self.device = device
        self.piece_bytes = piece_bytes
        self.num_slots = max(2, int(num_slots))
        self.hbm_cache = hbm_cache
        self.hbm_cache_hits = 0
        self.staging_aliased_bytes = 0
        self.unused_arena_u8: Any = None
        self.is_cuda = str(device).startswith("cuda")

        whole = (
            getattr(arena_alias, "kv_all", None) if arena_alias is not None else None
        )
        slot_elems = self.max_prefix_tokens * heads * dim
        total_elems_need = 2 * self.num_slots * slot_elems
        arena_rem_u8 = None
        target_dev = torch.device(device)
        if (
            whole is not None
            and whole.is_contiguous()
            and whole.numel() >= total_elems_need
            and whole.dtype == dtype
            and whole.device.type == target_dev.type
            and (target_dev.index is None or whole.device.index == target_dev.index)
        ):
            flat = whole.view(-1)
            base = flat.numel() - total_elems_need
            self.k_slots = [
                flat[base + (2 * s) * slot_elems : base + (2 * s + 1) * slot_elems].view(
                    self.max_prefix_tokens, heads, dim
                )
                for s in range(self.num_slots)
            ]
            self.v_slots = [
                flat[
                    base + (2 * s + 1) * slot_elems : base + (2 * s + 2) * slot_elems
                ].view(self.max_prefix_tokens, heads, dim)
                for s in range(self.num_slots)
            ]
            self.bytes_allocated = total_elems_need * whole.element_size()
            self._aliased = True
            if alias_full_arena and base > 0:
                rem_b = (base * whole.element_size()) & ~(_ALIGN4K - 1)
                if arena_usable_bytes > 0:
                    cap_rem = max(
                        0, (int(arena_usable_bytes) - self.bytes_allocated) & ~(_ALIGN4K - 1)
                    )
                    rem_b = min(rem_b, cap_rem)
                if rem_b >= (256 << 10):
                    arena_rem_u8 = whole.view(torch.uint8).view(-1)[:rem_b]
        else:
            self.k_slots = [
                torch.empty(
                    (self.max_prefix_tokens, heads, dim), dtype=dtype, device=device
                )
                for _ in range(self.num_slots)
            ]
            self.v_slots = [
                torch.empty(
                    (self.max_prefix_tokens, heads, dim), dtype=dtype, device=device
                )
                for _ in range(self.num_slots)
            ]
            self.bytes_allocated = sum(
                t.numel() * t.element_size() for t in self.k_slots + self.v_slots
            )
            self._aliased = False

        ns = self.num_slots
        if self.is_cuda:
            high = _env("QUAIL_KV_RESTORE_PRIORITY") != "0"
            self.h2d_stream, self.meta_stream, self.restore_stream = (
                _shared_cuda_streams(torch, device, high)
            )
            self.restore_done = [torch.cuda.Event() for _ in range(ns)]
            self.compute_done = [torch.cuda.Event() for _ in range(ns)]
            self.h2d_done = [torch.cuda.Event() for _ in range(ns)]
            self.meta_done = [torch.cuda.Event() for _ in range(ns)]
            self.stage_free = [torch.cuda.Event() for _ in range(ns)]
            self._stage_used = [False] * ns
            self._g_stage: list[Any] = [None] * ns
            self._hi_stage: list[Any] = [None] * ns
            self._table_pin: dict[int, Any] = {}
            self._table_dev: list[Any] = [None] * ns
            self._host_events: dict[int, Any] = {}
            self._dst_ba_cache: list[tuple[tuple[int, ...], Any] | None] = [None] * ns
            self._timed_decodes: list[tuple[int, Any, Any, float]] = []
        else:
            self.h2d_stream = None
            self.meta_stream = None
            self.restore_stream = None
            self.restore_done = [None] * ns
            self.compute_done = [None] * ns
            self.h2d_done = [None] * ns
            self.meta_done = [None] * ns
            self.stage_free = [None] * ns
            self._stage_used = [False] * ns
            self._g_stage = [None] * ns
            self._hi_stage = [None] * ns
            self._table_pin = {}
            self._table_dev = [None] * ns
            self._host_events = {}
            self._timed_decodes = []
        self.slot_used = [False] * ns
        # In-place carve `_g_stage` (compressed payload) and `_hi_stage` (nvCOMP hi-plane)
        # directly out of the front of `arena.kv_all`, bounding each slot to its true
        # single-layer ceiling so the remaining middle slab `self.unused_arena_u8` can
        # back `HBMLayerSlabCache` with ZERO extra `cudaMalloc` bytes!
        if arena_rem_u8 is not None:
            uncomp_layer_b = self.max_prefix_tokens * 2 * heads * dim * 2
            g_slack = max(64 << 10, min(16 << 20, uncomp_layer_b // 4))
            max_g_need = _pad4k(uncomp_layer_b + g_slack)
            max_hi_need = _pad4k(self.max_prefix_tokens * 2 * heads * dim + _ALIGN4K)
            max_slot_need = max_g_need + max_hi_need
            per_slot_u8 = min(
                (int(arena_rem_u8.numel()) // ns) & ~(_ALIGN4K - 1),
                max_slot_need,
            )
            staging_used = 0
            if per_slot_u8 >= (128 << 10):
                for s in range(ns):
                    s_off = s * per_slot_u8
                    hi_sz = min(
                        max_hi_need, (per_slot_u8 * 2 // 5) & ~(_ALIGN4K - 1)
                    )
                    g_sz = (per_slot_u8 - hi_sz) & ~(_ALIGN4K - 1)
                    if g_sz >= (64 << 10):
                        self._g_stage[s] = arena_rem_u8[s_off : s_off + g_sz]
                        self.staging_aliased_bytes += g_sz
                    if hi_sz >= (32 << 10):
                        self._hi_stage[s] = arena_rem_u8[
                            s_off + g_sz : s_off + g_sz + hi_sz
                        ]
                        self.staging_aliased_bytes += hi_sz
                staging_used = ns * per_slot_u8
            leftover = int(arena_rem_u8.numel()) - staging_used
            if leftover >= (64 << 10):
                self.unused_arena_u8 = arena_rem_u8[staging_used:]

    def _stage_buf(self, cache: list[Any], slot: int, nbytes: int):
        buf = cache[slot]
        if buf is None or buf.numel() < nbytes:
            if self.is_cuda and buf is not None and hasattr(buf, "record_stream"):
                if self.h2d_stream is not None:
                    buf.record_stream(self.h2d_stream)
                if self.restore_stream is not None:
                    buf.record_stream(self.restore_stream)
            floor_b = self.max_prefix_tokens * 2 * self.heads * self.dim
            alloc = max(nbytes + (nbytes >> 2), floor_b, 1 << 20)
            buf = self.torch.empty(alloc, dtype=self.torch.uint8, device=self.device)
            cache[slot] = buf
        return buf[:nbytes]

    def _get_host_event(self, host_slot: int | None, slot: int) -> Any:
        key = host_slot if host_slot is not None else (-1 - slot)
        ev = self._host_events.get(key)
        if ev is None:
            ev = self.torch.cuda.Event()
            self._host_events[key] = ev
        return ev

    def _upload_table_async(self, slot: int, host_slot: int | None, arr_2d: np.ndarray) -> Any:
        """Upload `[rows, E]` int64 table via per-host-slot/64-ring pinned buffer -> slot device buffer."""
        t = self.torch
        rows, cols = arr_2d.shape
        ring_ev = None
        if host_slot is not None:
            pkey = host_slot
        else:
            ridx = getattr(self, "_zero_io_cursor", 0) & 63
            self._zero_io_cursor = ridx + 1
            pkey = -100 - ridx
            ring_evs = getattr(self, "_zero_io_evs", None)
            if ring_evs is None:
                ring_evs = {}
                self._zero_io_evs = ring_evs
            ring_ev = ring_evs.get(ridx)
            if ring_ev is not None:
                if not ring_ev.query():
                    ring_ev.synchronize()
            elif self.is_cuda:
                ring_ev = t.cuda.Event()
                ring_evs[ridx] = ring_ev
        pin = self._table_pin.get(pkey)
        if pin is None or pin.shape[0] < rows or pin.shape[1] < cols:
            cap = max(cols * 2, 256)
            pin = t.empty((6, cap), dtype=t.int64, pin_memory=True)
            self._table_pin[pkey] = pin
        dev = self._table_dev[slot]
        if dev is None or dev.shape[0] < rows or dev.shape[1] < cols:
            if self.is_cuda and dev is not None and hasattr(dev, "record_stream"):
                if self.h2d_stream is not None:
                    dev.record_stream(self.h2d_stream)
                if self.restore_stream is not None:
                    dev.record_stream(self.restore_stream)
            cap = max(cols * 2, 256)
            dev = t.empty((6, cap), dtype=t.int64, device=self.device)
            self._table_dev[slot] = dev
        pin_view = pin[:rows, :cols]
        pin_view.numpy()[:] = arr_2d
        dev_view = dev[:rows, :cols]
        dev_view.copy_(pin_view, non_blocking=True)
        if ring_ev is not None and self.h2d_stream is not None:
            ring_ev.record(self.h2d_stream)
        return dev_view

    def _copy_payload_h2d(
        self,
        g: Any,
        host_buf: Any,
        plan: LayerReadPlan,
        pieces_of: list[Any] | None = None,
    ) -> list[int]:
        """Copy compressed payload to GPU `g`, pulling HBM-cached RGs device-to-device!"""
        has_hbm_cached = any(
            rg.hbm_cached or rg.host_cached for rg in plan.rg_entries
        )
        can_populate_cache = (
            self.hbm_cache is not None and self.hbm_cache.budget_bytes > 0
        )
        if (
            not has_hbm_cached
            and (plan.gap_bytes <= (256 << 10) or len(plan.rg_entries) <= 1)
        ):
            total_b = (
                plan.spans[-1].buf_offset + _pad16(plan.spans[-1].length)
                if plan.spans
                else 0
            )
            if total_b > 0:
                g[:total_b].copy_(host_buf[:total_b], non_blocking=True)
            offs = [rg.buf_offset for rg in plan.rg_entries]
            if can_populate_cache:
                for idx_r, rg in enumerate(plan.rg_entries):
                    p_tup = (
                        tuple(int(x) for x in pieces_of[idx_r])
                        if pieces_of is not None
                        else None
                    )
                    self.hbm_cache.put(
                        plan.layer,
                        rg.rg_id,
                        g[rg.buf_offset : rg.buf_offset + rg.payload_bytes],
                        pieces=p_tup,
                    )
            return offs

        gpu_offs: list[int] = []
        dst_cur = 0
        i = 0
        n_rgs = len(plan.rg_entries)
        while i < n_rgs:
            rg = plan.rg_entries[i]
            if rg.hbm_cached and self.hbm_cache is not None:
                cached_t = self.hbm_cache.get(plan.layer, rg.rg_id)
                if cached_t is not None:
                    self.hbm_cache_hits += 1
                    nb = rg.payload_bytes
                    g[dst_cur : dst_cur + nb].copy_(
                        cached_t[:nb], non_blocking=True
                    )
                    gpu_offs.append(dst_cur)
                    dst_cur += _pad16(nb)
                    i += 1
                    continue
            if rg.host_cached and getattr(self, "host_rg_cache", None) is not None:
                host_t = self.host_rg_cache.get_tensor(plan.layer, rg.rg_id)
                if host_t is not None:
                    nb = rg.payload_bytes
                    g[dst_cur : dst_cur + nb].copy_(
                        host_t[:nb], non_blocking=True
                    )
                    gpu_offs.append(dst_cur)
                    dst_cur += _pad16(nb)
                    i += 1
                    continue
            if rg.buf_offset < 0:
                raise RuntimeError(
                    f"Planned cached RG (layer={plan.layer}, rg={rg.rg_id}) missing from cache"
                )
            # Coalesce contiguous host-buffer RG runs
            run_src_start = rg.buf_offset
            run_src_end = run_src_start + _pad16(rg.payload_bytes)
            run_dst_start = dst_cur
            run_rgs = [(i, rg, dst_cur)]
            gpu_offs.append(dst_cur)
            i += 1
            while (
                i < n_rgs
                and not plan.rg_entries[i].hbm_cached
                and not plan.rg_entries[i].host_cached
            ):
                nxt = plan.rg_entries[i]
                if nxt.buf_offset - run_src_end <= (64 << 10):
                    off_in_dst = run_dst_start + (nxt.buf_offset - run_src_start)
                    gpu_offs.append(off_in_dst)
                    run_rgs.append((i, nxt, off_in_dst))
                    run_src_end = max(
                        run_src_end, nxt.buf_offset + _pad16(nxt.payload_bytes)
                    )
                    i += 1
                else:
                    break
            seg_len = run_src_end - run_src_start
            g[run_dst_start : run_dst_start + seg_len].copy_(
                host_buf[run_src_start:run_src_end], non_blocking=True
            )
            if can_populate_cache:
                for idx_r, r_item, g_off in run_rgs:
                    p_tup = (
                        tuple(int(x) for x in pieces_of[idx_r])
                        if pieces_of is not None
                        else None
                    )
                    self.hbm_cache.put(
                        plan.layer,
                        r_item.rg_id,
                        g[g_off : g_off + r_item.payload_bytes],
                        pieces=p_tup,
                    )
            dst_cur = run_dst_start + _pad16(seg_len)
        return gpu_offs

    def decode_layer_into(
        self,
        host_buf: Any,
        plan: LayerReadPlan,
        codec_id: int,
        slot: int,
        *,
        host_slot: int | None = None,
        cpu_decoded_kv: tuple[Any, Any] | None = None,
        record_profile: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Asynchronously H2D-copy and decode `plan` into ping-pong `slot` (0 host blocking!)."""
        t = self.torch
        if plan.decoded_hit is not None:
            k, v, ready = plan.decoded_hit
            stream = t.cuda.current_stream(self.device)
            stream.wait_event(ready)
            k.record_stream(stream)
            v.record_stream(stream)
            return k, v, None
        total_p = plan.total_prefix_tokens
        if total_p > self.max_prefix_tokens:
            new_max = max(total_p, self.max_prefix_tokens + (self.max_prefix_tokens >> 2))
            _, heads, dim = self.k_slots[0].shape
            dt, dv = self.k_slots[0].dtype, self.k_slots[0].device
            self.k_slots = [t.empty((new_max, heads, dim), dtype=dt, device=dv) for _ in range(self.num_slots)]
            self.v_slots = [t.empty((new_max, heads, dim), dtype=dt, device=dv) for _ in range(self.num_slots)]
            self.max_prefix_tokens = new_max
            self._aliased = False
        k_out = self.k_slots[slot][:total_p]
        v_out = self.v_slots[slot][:total_p]
        if total_p == 0 or not plan.rg_entries:
            return k_out, v_out, None

        t_host0 = time.perf_counter()

        # Fast path 0: Already CPU-decompressed in LayerPrefetcher (`bf16zc` / CPU offload)!
        # Pure DMA Copy Engine H2D on `h2d_stream` -> ZERO GPU SMs used!
        if self.is_cuda and cpu_decoded_kv is not None:
            k_pin, v_pin = cpu_decoded_kv
            host_ev = self._get_host_event(host_slot, slot)
            with t.cuda.stream(self.h2d_stream):
                if self.slot_used[slot]:
                    self.h2d_stream.wait_event(self.compute_done[slot])
                ev_began = t.cuda.Event(enable_timing=True) if record_profile else None
                if ev_began is not None:
                    ev_began.record(self.h2d_stream)
                staged = None
                if plan.decoded_cache is not None:
                    staged = plan.decoded_cache.stage(
                        plan.decoded_key, k_pin[:total_p], v_pin[:total_p], self.h2d_stream, t
                    )
                if staged is None:
                    k_out.copy_(k_pin[:total_p], non_blocking=True)
                    v_out.copy_(v_pin[:total_p], non_blocking=True)
                else:
                    k_out, v_out = staged
                host_ev.record(self.h2d_stream)
                if record_profile:
                    ev_end = t.cuda.Event(enable_timing=True)
                    ev_end.record(self.h2d_stream)
                    self._timed_decodes.append(
                        (total_p, ev_began, ev_end, time.perf_counter() - t_host0))
                self.restore_done[slot].record(self.h2d_stream)
                self.slot_used[slot] = True
            if staged is not None:
                k_out.record_stream(t.cuda.current_stream(self.device))
                v_out.record_stream(t.cuda.current_stream(self.device))
            return k_out, v_out, host_ev

        ctx = (t.cuda.stream(self.restore_stream)
               if self.restore_stream is not None else contextlib.nullcontext())
        with ctx:
            ev_began = (
                t.cuda.Event(enable_timing=True)
                if (self.is_cuda and record_profile) else None
            )
            host_ev = self._decode_body(
                host_buf, plan, codec_id, slot, host_slot, k_out, v_out, ev_began
            )
            if self.is_cuda:
                if host_ev is None:
                    host_ev = self._get_host_event(host_slot, slot)
                    host_ev.record(self.restore_stream)
                if ev_began is not None:
                    ev_end = t.cuda.Event(enable_timing=True)
                    ev_end.record(self.restore_stream)
                    self._timed_decodes.append(
                        (total_p, ev_began, ev_end, time.perf_counter() - t_host0))
                self.restore_done[slot].record(self.restore_stream)
            self.slot_used[slot] = True
        return k_out, v_out, host_ev

    def _decode_body(self, host_buf: Any, plan: LayerReadPlan, codec_id: int,
                     slot: int, host_slot: int | None, k_out: Any, v_out: Any,
                     ev_began: Any = None) -> Any:
        t = self.torch
        total_buf_bytes = (
            plan.spans[-1].buf_offset + _pad16(plan.spans[-1].length)
            if plan.spans else 0
        )

        # Fast path 1: CUDA + bf16z (double-buffered stage + ahead-of-compute H2D & nvCOMP!)
        if (self.is_cuda and codec_id == kv_store.CODECS["bf16z"]
                and kv_store.sync_free()):
            from lore.core.kv_scatter import join_flat_layer_kv

            host_np = host_buf[:total_buf_bytes].numpy() if total_buf_bytes > 0 else None
            pieces_of = []
            hi_at = 0
            rg_hi_offs = []
            has_hbm_cached = any(rg.hbm_cached for rg in plan.rg_entries)
            has_any_cached = has_hbm_cached or any(
                rg.host_cached for rg in plan.rg_entries
            )
            host_c = getattr(self, "host_rg_cache", None)
            for rg in plan.rg_entries:
                if rg.hbm_cached and self.hbm_cache is not None:
                    cached_p = self.hbm_cache.get_pieces(plan.layer, rg.rg_id)
                    if cached_p is not None:
                        pieces = cached_p
                    else:
                        cached_t = self.hbm_cache.get(plan.layer, rg.rg_id)
                        if cached_t is not None:
                            self.hbm_cache_hits -= 1
                            head_np = cached_t[
                                : min(rg.payload_bytes, 4 + 8 * 4096)
                            ].cpu().numpy()
                            if rg.lo_bytes <= self.piece_bytes:
                                m0 = int.from_bytes(head_np[4:12].data, "little")
                                pieces = (m0,)
                            else:
                                pieces = tuple(kv_store.piece_table(head_np.tobytes()))
                        else:
                            pieces = (0,)
                elif rg.host_cached and host_c is not None:
                    cached_p = host_c.get_pieces(plan.layer, rg.rg_id)
                    if cached_p is not None:
                        pieces = cached_p
                    else:
                        head_np = host_c.get(plan.layer, rg.rg_id)
                        if head_np is not None:
                            host_c.hits -= 1
                            if rg.lo_bytes <= self.piece_bytes:
                                m0 = int.from_bytes(head_np[4:12].data, "little")
                                pieces = (m0,)
                            else:
                                pieces = tuple(
                                    kv_store.piece_table(
                                        head_np[: min(rg.payload_bytes, 4 + 8 * 4096)].tobytes()
                                    )
                                )
                            host_c.set_pieces(plan.layer, rg.rg_id, pieces)
                        else:
                            pieces = (0,)
                elif rg.lo_bytes <= self.piece_bytes and host_np is not None:
                    m0 = int.from_bytes(
                        host_np[rg.buf_offset + 4 : rg.buf_offset + 12].data, "little"
                    )
                    pieces = (m0,)
                else:
                    head = host_np[
                        rg.buf_offset : rg.buf_offset
                        + min(rg.payload_bytes, 4 + 8 * 4096)
                    ].tobytes()
                    pieces = kv_store.piece_table(head)
                pieces_of.append(pieces)
                rg_hi_offs.append(hi_at)
                hi_at += _pad16(rg.lo_bytes)

            direct_stage = (
                self.hbm_cache.try_direct_stage_or_hit(
                    plan.layer, plan.rg_entries, pieces_of
                )
                if self.hbm_cache is not None
                else None
            )
            hi = self._stage_buf(self._hi_stage, slot, hi_at)
            host_ev = self._get_host_event(host_slot, slot)

            if direct_stage is not None:
                # Zero-D2D-copy direct H2D DMA + decode directly in `HBMLayerSlabCache._backing_slab`!
                g, gpu_rg_offs, dma_copies, hits_inc = direct_stage
                self.hbm_cache_hits += hits_inc
                with t.cuda.stream(self.h2d_stream):
                    if self._stage_used[slot]:
                        self.h2d_stream.wait_event(self.stage_free[slot])
                    for slab_off, src_s, src_e in dma_copies:
                        g[slab_off : slab_off + (src_e - src_s)].copy_(
                            host_buf[src_s:src_e], non_blocking=True
                        )
                    rg_lo_offs = [
                        g_off + rg.hi_bytes
                        for g_off, rg in zip(gpu_rg_offs, plan.rg_entries)
                    ]
                    n_sl = len(plan.slices)
                    tbl_np = np.empty((6, n_sl), dtype=np.int64)
                    for idx_s, s in enumerate(plan.slices):
                        p_i = s.rg_plan_idx
                        tbl_np[0, idx_s] = rg_lo_offs[p_i]
                        tbl_np[1, idx_s] = rg_hi_offs[p_i]
                        tbl_np[2, idx_s] = s.tokens
                        tbl_np[3, idx_s] = s.dst_tok_off
                        tbl_np[4, idx_s] = s.src_tok_off
                        tbl_np[5, idx_s] = s.rg_tokens
                    table_d = self._upload_table_async(slot, host_slot, tbl_np)
                    host_ev.record(self.h2d_stream)
                    self.h2d_done[slot].record(self.h2d_stream)
            else:
                need_g_bytes = (
                    sum(_pad16(rg.payload_bytes) + (64 << 10) for rg in plan.rg_entries)
                    + _ALIGN4K
                    if (
                        has_any_cached
                        or (plan.gap_bytes > (256 << 10) and len(plan.rg_entries) > 1)
                    )
                    else total_buf_bytes
                )
                g = self._stage_buf(self._g_stage, slot, need_g_bytes)

                # 1. PCIe DMA on dedicated `h2d_stream`: waits ONLY on `stage_free[slot]` (NEVER
                #    on `compute_done[slot]`!), freeing pinned `host_slot` immediately after DMA!
                with t.cuda.stream(self.h2d_stream):
                    if self._stage_used[slot]:
                        self.h2d_stream.wait_event(self.stage_free[slot])
                    gpu_rg_offs = self._copy_payload_h2d(g, host_buf, plan, pieces_of)
                    rg_lo_offs = [
                        g_off + rg.hi_bytes for g_off, rg in zip(gpu_rg_offs, plan.rg_entries)
                    ]
                    n_sl = len(plan.slices)
                    tbl_np = np.empty((6, n_sl), dtype=np.int64)
                    for idx_s, s in enumerate(plan.slices):
                        p_i = s.rg_plan_idx
                        tbl_np[0, idx_s] = rg_lo_offs[p_i]
                        tbl_np[1, idx_s] = rg_hi_offs[p_i]
                        tbl_np[2, idx_s] = s.tokens
                        tbl_np[3, idx_s] = s.dst_tok_off
                        tbl_np[4, idx_s] = s.src_tok_off
                        tbl_np[5, idx_s] = s.rg_tokens
                    table_d = self._upload_table_async(slot, host_slot, tbl_np)
                    host_ev.record(self.h2d_stream)
                    self.h2d_done[slot].record(self.h2d_stream)

            # 2. `nvCOMP` decodes `_g_stage[slot] -> _hi_stage[slot]` AHEAD of `compute_done[slot]`
            #    using zero-view sync-free BatchArray (`~900 GB/s` in ONE GPU kernel launch!).
            src_offs: list[int] = []
            src_sizes: list[int] = []
            dst_offs: list[int] = []
            uncomp_sizes: list[int] = []
            for rg, g_off, pieces, h_at in zip(
                plan.rg_entries, gpu_rg_offs, pieces_of, rg_hi_offs
            ):
                offset = g_off + _pad16(4 + 8 * len(pieces))
                done = 0
                for m in pieces:
                    size = min(self.piece_bytes, rg.lo_bytes - done)
                    src_offs.append(offset)
                    src_sizes.append(int(m))
                    dst_offs.append(h_at + done)
                    uncomp_sizes.append(int(size))
                    done += size
                    offset += _pad16(m)

            self.restore_stream.wait_event(self.h2d_done[slot])
            if ev_began is not None:
                ev_began.record(self.restore_stream)
            nv, c = kv_store._nvcomp_codec(t)
            bnv_env = _env("QUAIL_KV_COL_BATCH_NVCOMP")
            # `nv.as_arrays` copies pageable host vectors onto the CUDA stream,
            # causing synchronous host stalls (~4 ms/layer); zero-view `nv.as_array`
            # with cached `_decompress_config` is 100% sync-free (~8 us/piece).
            use_batched = (
                bnv_env == "always"
                and len(src_offs) >= 2
                and hasattr(nv, "as_arrays")
            )
            if use_batched:
                ms = self.meta_stream.cuda_stream
                src_ba = nv.as_arrays(g, src_offs, src_sizes, cuda_stream=ms)
                dst_ba = nv.as_arrays(hi, dst_offs, uncomp_sizes, cuda_stream=ms)
                self.meta_done[slot].record(self.meta_stream)
                self.restore_stream.wait_event(self.meta_done[slot])
                dcfg = kv_store._decompress_config_batch(c, uncomp_sizes)
                c.decode(src_ba, decompression_config=dcfg, out=dst_ba)
            else:
                for so, sm, do, sz in zip(src_offs, src_sizes, dst_offs, uncomp_sizes):
                    c.decode(
                        nv.as_array(g[so : so + sm]),
                        decompression_config=kv_store._decompress_config(c, sz),
                        out=hi[do : do + sz],
                    )

            # 3. Wait for `compute_done[slot]` ONLY right before writing `(k_out, v_out)`!
            if self.slot_used[slot]:
                self.restore_stream.wait_event(self.compute_done[slot])
            join_flat_layer_kv(t, g, hi, table_d, k_out, v_out, plan.max_slice_tokens)
            self.stage_free[slot].record(self.restore_stream)
            self._stage_used[slot] = True
            return host_ev

        # Fast path 2: CUDA + raw bf16 (double-buffered stage + ahead-of-compute H2D DMA!)
        if self.is_cuda and codec_id == kv_store.CODECS["bf16"]:
            from lore.core.kv_scatter import unpack_flat_layer_bf16

            has_hbm_cached = any(
                rg.hbm_cached or rg.host_cached for rg in plan.rg_entries
            )
            need_g_bytes = (
                sum(_pad16(rg.payload_bytes) + (64 << 10) for rg in plan.rg_entries)
                + _ALIGN4K
                if (
                    has_hbm_cached
                    or (plan.gap_bytes > (256 << 10) and len(plan.rg_entries) > 1)
                )
                else total_buf_bytes
            )
            g = self._stage_buf(self._g_stage, slot, need_g_bytes)
            host_ev = self._get_host_event(host_slot, slot)
            with t.cuda.stream(self.h2d_stream):
                if self._stage_used[slot]:
                    self.h2d_stream.wait_event(self.stage_free[slot])
                gpu_rg_offs = self._copy_payload_h2d(g, host_buf, plan, None)
                n_sl = len(plan.slices)
                tbl_np = np.empty((5, n_sl), dtype=np.int64)
                for idx_s, s in enumerate(plan.slices):
                    tbl_np[0, idx_s] = gpu_rg_offs[s.rg_plan_idx]
                    tbl_np[1, idx_s] = s.tokens
                    tbl_np[2, idx_s] = s.dst_tok_off
                    tbl_np[3, idx_s] = s.src_tok_off
                    tbl_np[4, idx_s] = s.rg_tokens
                table_d = self._upload_table_async(slot, host_slot, tbl_np)
                host_ev.record(self.h2d_stream)
                self.h2d_done[slot].record(self.h2d_stream)

            self.restore_stream.wait_event(self.h2d_done[slot])
            if ev_began is not None:
                ev_began.record(self.restore_stream)
            if self.slot_used[slot]:
                self.restore_stream.wait_event(self.compute_done[slot])
            unpack_flat_layer_bf16(t, g, table_d, k_out, v_out, plan.max_slice_tokens)
            self.stage_free[slot].record(self.restore_stream)
            self._stage_used[slot] = True
            return host_ev

        # Fallback CUDA path: ensure `compute_done[slot]` waited before writing `(k_out, v_out)`
        if self.is_cuda and self.slot_used[slot]:
            self.restore_stream.wait_event(self.compute_done[slot])

        # Fast path 3: `bf16zc` on CPU or direct call without prefetcher CPU decode
        if codec_id == kv_store.CODECS["bf16zc"] and not any(
            rg.hbm_cached or rg.host_cached for rg in plan.rg_entries
        ):
            from lore.core.kv_cpu_fast import (
                cpu_decode_bf16zc_layer,
            )

            if self.hbm_cache is not None and self.hbm_cache.budget_bytes > 0:
                for rg in plan.rg_entries:
                    self.hbm_cache.put(
                        plan.layer,
                        rg.rg_id,
                        host_buf[rg.buf_offset : rg.buf_offset + rg.payload_bytes],
                    )
            host_np = host_buf[:total_buf_bytes].numpy()
            pieces_of = [
                kv_store.piece_table(
                    host_np[rg.buf_offset : rg.buf_offset + min(
                        rg.payload_bytes, 4 + 8 * 4096)].tobytes()
                )
                for rg in plan.rg_entries
            ]
            if not self.is_cuda:
                cpu_decode_bf16zc_layer(
                    host_buf, plan.rg_entries, plan.slices, pieces_of,
                    self.piece_bytes, self.heads * self.dim,
                    k_out, v_out, n_threads=kv_store.optimal_cpu_decode_threads(),
                )
                return None
            k_tmp = t.empty(( k_out.shape[0], self.heads, self.dim), dtype=t.bfloat16, pin_memory=True)
            v_tmp = t.empty(( v_out.shape[0], self.heads, self.dim), dtype=t.bfloat16, pin_memory=True)
            cpu_decode_bf16zc_layer(
                host_buf, plan.rg_entries, plan.slices, pieces_of,
                self.piece_bytes, self.heads * self.dim,
                k_tmp, v_tmp, n_threads=kv_store.optimal_cpu_decode_threads(),
            )
            if ev_began is not None:
                ev_began.record(self.restore_stream)
            k_out.copy_(k_tmp, non_blocking=True)
            v_out.copy_(v_tmp, non_blocking=True)
            h2d_ev = t.cuda.Event()
            h2d_ev.record(self.restore_stream)
            return h2d_ev

        # General path (CPU tests, HBM-cached CPU slabs, fp8, int4, or sync_free=0).
        if ev_began is not None:
            ev_began.record(self.restore_stream)
        by_rg: dict[int, list[TokenSliceEntry]] = {}
        for s in plan.slices:
            by_rg.setdefault(s.rg_plan_idx, []).append(s)
        for rg_idx, rg in enumerate(plan.rg_entries):
            sl_list = by_rg.get(rg_idx)
            if not sl_list:
                continue
            cached_t = (
                self.hbm_cache.get(plan.layer, rg.rg_id)
                if (rg.hbm_cached and self.hbm_cache is not None)
                else None
            )
            host_cached_t = (
                self.host_rg_cache.get_tensor(plan.layer, rg.rg_id)
                if (
                    cached_t is None
                    and rg.host_cached
                    and getattr(self, "host_rg_cache", None) is not None
                )
                else None
            )
            if cached_t is not None:
                self.hbm_cache_hits += 1
                g = cached_t[: rg.payload_bytes]
                raw = g.cpu() if getattr(g, "is_cuda", False) else g
            elif host_cached_t is not None:
                raw = (
                    host_cached_t[: rg.payload_bytes]
                    if hasattr(host_cached_t, "view")
                    else t.from_numpy(host_cached_t[: rg.payload_bytes])
                )
                g = raw.to(self.device, non_blocking=True) if self.is_cuda else raw
            else:
                raw = host_buf[rg.buf_offset : rg.buf_offset + rg.payload_bytes]
                g = raw.to(self.device, non_blocking=True) if self.is_cuda else raw
                if self.hbm_cache is not None and self.hbm_cache.budget_bytes > 0:
                    self.hbm_cache.put(plan.layer, rg.rg_id, g)
            pieces = None
            if codec_id in (kv_store.CODECS["bf16z"], kv_store.CODECS["bf16zc"]):
                pieces = kv_store.piece_table(
                    raw[: min(rg.payload_bytes, 4 + 8 * 4096)].numpy().tobytes())
            kv = kv_store.decode(
                t, g, codec_id, 1, self.heads, self.dim, rg.rg_tokens,
                (rg.hi_bytes, rg.lo_bytes), pieces, piece_bytes=self.piece_bytes)
            for s in sl_list:
                k_out[s.dst_tok_off : s.dst_tok_off + s.tokens].copy_(
                    kv[0, 0, s.src_tok_off : s.src_tok_off + s.tokens])
                v_out[s.dst_tok_off : s.dst_tok_off + s.tokens].copy_(
                    kv[0, 1, s.src_tok_off : s.src_tok_off + s.tokens])
        return None

    def wait_restore(self, slot: int) -> None:
        if self.is_cuda:
            self.torch.cuda.current_stream(self.device).wait_event(self.restore_done[slot])

    def mark_compute_done(self, slot: int) -> None:
        if self.is_cuda:
            self.compute_done[slot].record(self.torch.cuda.current_stream(self.device))

    def drain_timed_decodes(self) -> list[tuple[int, float, float]]:
        """Collect `(tokens, gpu_s, host_launch_s)` after CUDA sync for `QUAIL_KV_PROFILE=1`."""
        items, self._timed_decodes = self._timed_decodes, []
        return [
            (toks, ev0.elapsed_time(ev1) * 1e-3, host_s)
            for toks, ev0, ev1, host_s in items
        ]


# ---------------------------------------------------------------- macro-batch & sub-batch packing
@dataclass
class ColumnarDocSpec:
    """One loaded (or cross-borrowing child) document's stage inputs in a columnar batch."""

    anchor: int
    doc_idx: int                # index in ColumnarIndex holding the prefix KV
    prefix_tokens: int          # loaded prefix tokens read from `doc_idx` (S_{p,c} for borrowers)
    frame_ids: np.ndarray       # int64 stage frame tokens (may be empty)
    suffixes: Any               # Suffixes object for this stage
    partner_start: int
    partner_end: int
    read_all_rows: bool = False
    read_rows: np.ndarray | None = None
    read_mask: np.ndarray | None = None
    extra_prefix_ids: np.ndarray | None = None  # incremental tokens [S_{p,c}..P_c) for tree borrower!
    carried: bool = False


@dataclass
class ColumnarMacroBatch:
    """Packed GPU/CPU tensors and flat split-attention metadata for one activation pass."""

    docs: list[ColumnarDocSpec]
    doc_indices: list[int]          # unique prefix slice doc_indices for `build_layer_read_plan`
    doc_prefix_limits: list[int]    # matching prefix token limits for `build_layer_read_plan`
    input_ids: Any                  # [N] int64
    positions: Any                  # [N] int64
    final_indices: Any              # [M_read] int64
    rows_per_answer: np.ndarray | None
    entries: list[tuple[int, int]]
    groups: list[tuple[int, int, int, int, bool]]
    num_tokens: int
    total_prefix_tokens: int
    col_meta: dict[str, Any]
    shared_template_ids: Any | None
    num_docs: int
    shared_row_to_base: Any | None = None  # [N] int32 for general L0 token hoisting
    stage_idx: int = 0
    doc_q_spans: list[tuple[int, int]] | None = None


@dataclass
class ColumnarPrefixGroup:
    """One RG-aligned storage load unit with 1..K activation sub-batches sharing `(k_pre, v_pre)`."""

    doc_indices: list[int]
    doc_prefix_limits: list[int]
    total_prefix_tokens: int
    sub_batches: list[list[ColumnarDocSpec]]


def partition_macro_batches(
    doc_specs: list[ColumnarDocSpec],
    *,
    max_prefix_tokens: int,
    max_suffix_tokens: int,
    index: ColumnarIndex | None = None,
) -> list[list[ColumnarDocSpec]]:
    """Backwards-compatible flat batch partitioner with Row-Group boundary snapping (`SnapRG`)."""
    groups = partition_prefix_groups(
        doc_specs,
        max_prefix_tokens=max_prefix_tokens,
        max_suffix_tokens=max_suffix_tokens,
        max_sub_batches=1,
        index=index,
    )
    return [sub for g in groups for sub in g.sub_batches]


def partition_prefix_groups(
    doc_specs: list[ColumnarDocSpec],
    *,
    max_prefix_tokens: int,
    max_suffix_tokens: int,
    max_sub_batches: int = 1,
    index: ColumnarIndex | None = None,
) -> list[ColumnarPrefixGroup]:
    """Partition specs into Row-Group-aligned Prefix Groups (`0%` RG boundary read amplification).

    Each `ColumnarPrefixGroup` fits `total_prefix_tokens <= max_prefix_tokens` in
    `FlatPingPongPool` and holds up to `max_sub_batches` activation sub-batches of at most
    `max_suffix_tokens` each. Consequently:
      - Multi-partner Joins or large-suffix queries whose prefixes fit in `FlatPingPongPool`
        stream all 36-64 layer files from storage ONCE instead of $K$ times!
      - When multiple Prefix Groups are needed, cuts snap cleanly to `index.doc_rg`
        Row-Group boundaries whenever possible so no Row Group is read or decoded twice.
    """
    if not doc_specs:
        return []

    ordered = sorted(
        doc_specs,
        key=lambda d: (d.doc_idx, -d.prefix_tokens, d.anchor, d.partner_start),
    )

    def _spec_sfx_tokens(s: ColumnarDocSpec) -> int:
        extra = len(s.extra_prefix_ids) if s.extra_prefix_ids is not None else 0
        return int(s.suffixes.lengths.sum()) + len(s.frame_ids) + extra

    # Group consecutive specs belonging to the same Row Group (or doc_idx when index is None)
    rg_units: list[list[ColumnarDocSpec]] = []
    cur_rg_id = None
    for s in ordered:
        rg_id = int(index.doc_rg[s.doc_idx]) if index is not None else s.doc_idx
        if cur_rg_id is None or rg_id != cur_rg_id:
            rg_units.append([s])
            cur_rg_id = rg_id
        else:
            rg_units[-1].append(s)

    max_total_sfx = max(1, int(max_suffix_tokens) * max(1, int(max_sub_batches)))

    def _unique_prefix_cost(specs_list: list[ColumnarDocSpec]) -> int:
        seen: dict[tuple[int, int], int] = {}
        for sp in specs_list:
            k = (sp.doc_idx, sp.prefix_tokens)
            if k not in seen:
                seen[k] = sp.prefix_tokens
        return sum(seen.values())

    raw_prefix_chunks: list[list[ColumnarDocSpec]] = []
    cur_specs: list[ColumnarDocSpec] = []
    cur_seen_p: set[tuple[int, int]] = set()
    cur_p = 0
    cur_s = 0

    for unit in rg_units:
        unit_p = _unique_prefix_cost(unit)
        unit_s = sum(_spec_sfx_tokens(sp) for sp in unit)

        # If adding the whole Row Group fits both prefix HBM and total sub-batch suffix cap,
        # keep the Row Group intact (0% RG boundary read amplification!).
        if cur_specs and (cur_p + unit_p > max_prefix_tokens or cur_s + unit_s > max_total_sfx):
            raw_prefix_chunks.append(cur_specs)
            cur_specs = []
            cur_seen_p = set()
            cur_p = 0
            cur_s = 0

        if unit_p <= max_prefix_tokens and unit_s <= max_total_sfx:
            for sp in unit:
                cur_specs.append(sp)
                pk = (sp.doc_idx, sp.prefix_tokens)
                if pk not in cur_seen_p:
                    cur_seen_p.add(pk)
                    cur_p += sp.prefix_tokens
                cur_s += _spec_sfx_tokens(sp)
        else:
            # Single RG exceeds limits: split specs inside this RG cleanly
            for sp in unit:
                pk = (sp.doc_idx, sp.prefix_tokens)
                add_p = 0 if pk in cur_seen_p else sp.prefix_tokens
                add_s = _spec_sfx_tokens(sp)
                if cur_specs and (
                    cur_p + add_p > max_prefix_tokens or cur_s + add_s > max_total_sfx
                ):
                    raw_prefix_chunks.append(cur_specs)
                    cur_specs = []
                    cur_seen_p = set()
                    cur_p = 0
                    cur_s = 0
                    add_p = sp.prefix_tokens
                cur_specs.append(sp)
                if pk not in cur_seen_p:
                    cur_seen_p.add(pk)
                    cur_p += sp.prefix_tokens
                cur_s += add_s

    if cur_specs:
        raw_prefix_chunks.append(cur_specs)

    # Build ColumnarPrefixGroups with deduplicated `(doc_idx, prefix_tokens)` flat KV layout
    # and sub-batches each within `max_suffix_tokens`.
    out_groups: list[ColumnarPrefixGroup] = []
    for p_specs in raw_prefix_chunks:
        u_doc_indices: list[int] = []
        u_doc_limits: list[int] = []
        seen_pairs: set[tuple[int, int]] = set()
        for sp in p_specs:
            pair = (sp.doc_idx, sp.prefix_tokens)
            if pair not in seen_pairs and sp.prefix_tokens > 0:
                seen_pairs.add(pair)
                u_doc_indices.append(sp.doc_idx)
                u_doc_limits.append(sp.prefix_tokens)

        sub_batches: list[list[ColumnarDocSpec]] = []
        cur_sub: list[ColumnarDocSpec] = []
        sub_s = 0
        for sp in p_specs:
            sp_s = _spec_sfx_tokens(sp)
            if cur_sub and sub_s + sp_s > max_suffix_tokens:
                sub_batches.append(cur_sub)
                cur_sub = []
                sub_s = 0
            cur_sub.append(sp)
            sub_s += sp_s
        if cur_sub:
            sub_batches.append(cur_sub)

        out_groups.append(
            ColumnarPrefixGroup(
                doc_indices=u_doc_indices,
                doc_prefix_limits=u_doc_limits,
                total_prefix_tokens=sum(u_doc_limits),
                sub_batches=sub_batches,
            )
        )
    return out_groups


_PACK_PINNED_CACHE: dict[tuple[str, int], Any] = {}
_PACK_PINNED_EVENTS: dict[tuple[str, int], Any] = {}
_PACK_RING_CURSORS: dict[str, int] = {}
_PACK_RING_LOCK = threading.Lock()
_PACK_RING_SIZE = 32


def _async_upload_packed_tensors(torch, arrays: list[tuple[np.ndarray, Any]], device: Any,
                                 slot: int = 0) -> list[Any]:
    """Pack all batch metadata & input arrays into a per-device 32-slot event-guarded
    pinned ring and issue non-blocking H2D copies (0 stream syncs, 0 cross-GPU event races!).
    """
    _ = slot
    if not str(device).startswith("cuda"):
        return [torch.as_tensor(arr, dtype=dt) for arr, dt in arrays]

    dev_obj = torch.device(device)
    if dev_obj.index is None and hasattr(getattr(torch, "cuda", None), "current_device"):
        dev_key = f"cuda:{torch.cuda.current_device()}"
    else:
        dev_key = str(dev_obj)

    # Compute 16-byte-aligned byte offsets for all arrays in a single pinned staging buffer
    byte_sizes = []
    total_b = 0
    for arr, _ in arrays:
        c_arr = np.ascontiguousarray(arr)
        nb = c_arr.nbytes
        byte_sizes.append((c_arr, total_b, nb))
        total_b += _pad16(max(nb, 16))

    with _PACK_RING_LOCK:
        cur = _PACK_RING_CURSORS.get(dev_key, 0)
        rslot = cur % _PACK_RING_SIZE
        _PACK_RING_CURSORS[dev_key] = cur + 1
        cache_key = (dev_key, rslot)
        prev_ev = _PACK_PINNED_EVENTS.get(cache_key)
        pin_buf = _PACK_PINNED_CACHE.get(cache_key)

    if prev_ev is not None and not prev_ev.query():
        prev_ev.synchronize()

    if pin_buf is None or pin_buf.numel() < max(total_b, 16):
        alloc = _pad4k(max(total_b * 2, 1 << 20))
        pin_buf = torch.empty(alloc, dtype=torch.uint8, pin_memory=True)
        with _PACK_RING_LOCK:
            _PACK_PINNED_CACHE[cache_key] = pin_buf

    dev_slab = torch.empty(max(total_b, 16), dtype=torch.uint8, device=device)
    pin_np = pin_buf.numpy()
    for c_arr, off, nb in byte_sizes:
        if nb > 0:
            pin_np[off : off + nb] = c_arr.view(np.uint8).reshape(-1)
    if total_b > 0:
        stream = torch.cuda.current_stream(device)
        dev_slab[:total_b].copy_(pin_buf[:total_b], non_blocking=True)
        if prev_ev is None and hasattr(getattr(torch, "cuda", None), "Event"):
            dev_ctx = getattr(torch.cuda, "device", None)
            if callable(dev_ctx):
                with dev_ctx(device):
                    prev_ev = torch.cuda.Event()
            else:
                prev_ev = torch.cuda.Event()
            with _PACK_RING_LOCK:
                _PACK_PINNED_EVENTS[cache_key] = prev_ev
        if prev_ev is not None:
            prev_ev.record(stream)

    out_tensors = []
    for (_, dt), (c_arr, off, nb) in zip(arrays, byte_sizes):
        if nb == 0:
            out_tensors.append(torch.empty((0,), dtype=dt, device=device))
        else:
            t_view = dev_slab[off : off + nb].view(dt).view(c_arr.shape)
            out_tensors.append(t_view)
    return out_tensors


def pack_columnar_batch(
    torch,
    docs: list[ColumnarDocSpec],
    stage_idx: int,
    device: Any,
    *,
    shared_prefix_layout: tuple[list[int], list[int]] | None = None,
    pack_slot: int = 0,
) -> ColumnarMacroBatch:
    """Pack B loaded/cross-borrowed specs into a flat columnar macro-batch (zero sync H2D!).

    Supports:
      - Single-suffix operators (Filter, Score, Classify)
      - Multi-suffix operators (Join with shared frame, multi-label Classify, split partner slices)
      - Prefix-Tree Cross-Borrowing (`extra_prefix_ids` + stacked query spans on shared parent KV!)
      - Universal Layer-0 Hoisting: exact S-token template hoisting AND vocabulary token
        deduplication hoisting (`shared_row_to_base`) for Multi-Partner Joins & mixed batches!
    """
    # Build flat `(doc_idx, prefix_tokens)` layout in `(k_pre, v_pre)`!
    # Notice: FlashAttention varlen `cu_seqlens_k` requires monotonically non-decreasing key
    # boundaries. When `shared_prefix_layout` holds unique `(doc_idx, P)` entries in sorted
    # order, consecutive specs sharing the same `(doc_idx, P)` stack onto ONE Call B entry,
    # and any unused prefix in `shared_prefix_layout` gets a 0-query-token Call B entry
    # (`cu_q[g] == cu_q[g+1]`), keeping `cu_k_pre` 100% monotonic across all sub-batches!
    if shared_prefix_layout is not None:
        u_doc_indices, u_doc_limits = shared_prefix_layout
    else:
        u_doc_indices = []
        u_doc_limits = []
        for sp in docs:
            if sp.prefix_tokens <= 0:
                continue
            if (u_doc_indices and u_doc_indices[-1] == sp.doc_idx
                    and u_doc_limits[-1] == sp.prefix_tokens):
                continue
            u_doc_indices.append(sp.doc_idx)
            u_doc_limits.append(sp.prefix_tokens)

    # Order `docs` so specs sharing each `(u_doc_idx, u_limit)` are contiguous in `q3`!
    if shared_prefix_layout is not None and u_doc_indices:
        pair_order = {
            (d_i, p_l): pos for pos, (d_i, p_l) in enumerate(zip(u_doc_indices, u_doc_limits))
        }
        docs = sorted(
            docs,
            key=lambda s: (
                pair_order.get((s.doc_idx, s.prefix_tokens), len(u_doc_indices)),
                s.anchor,
                s.partner_start,
            ),
        )

    id_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    finals_parts: list[np.ndarray] = []
    rows_per_answer_parts: list[np.ndarray] = []
    multi_row = False

    cu_sfx = [0]
    max_sfx = 0

    frame_q_rows: list[np.ndarray] = []
    frame_k_rows: list[np.ndarray] = []
    frame_cu_q = [0]
    frame_cu_k = [0]
    frame_max_q = 0
    frame_max_k = 0

    entries: list[tuple[int, int]] = []
    groups: list[tuple[int, int, int, int, bool]] = []

    row_cursor = 0
    first_doc_ids: np.ndarray | None = None
    hoist_enabled = columnar_hoist_l0()
    shared_template = len(docs) >= 2 and hoist_enabled

    # Track per-spec query row spans `(q_start, q_end, doc_idx, prefix_tokens)` for Call B
    spec_q_spans: list[tuple[int, int, int, int]] = []

    for spec in docs:
        P_pre = spec.prefix_tokens
        extra_pre = (
            np.asarray(spec.extra_prefix_ids, dtype=np.int64)
            if spec.extra_prefix_ids is not None and len(spec.extra_prefix_ids) > 0
            else None
        )
        E_len = len(extra_pre) if extra_pre is not None else 0
        P_full = P_pre + E_len
        frame = spec.frame_ids
        F = len(frame)
        sufs = spec.suffixes
        n_sufs = len(sufs)
        doc_row0 = row_cursor

        if n_sufs == 1:
            s_len = int(sufs.lengths[0])
            parts = []
            if E_len:
                parts.append(extra_pre)
            if F:
                parts.append(frame)
            parts.append(sufs.ids)
            seg_ids = np.concatenate(parts) if len(parts) > 1 else parts[0]
            seg_len = E_len + F + s_len
            id_parts.append(seg_ids)
            pos_parts.append(np.arange(P_pre, P_pre + seg_len, dtype=np.int64))
            cu_sfx.append(row_cursor + seg_len)
            max_sfx = max(max_sfx, seg_len)

            s_row0 = row_cursor + E_len + F
            if spec.read_mask is not None:
                reads = s_row0 + np.flatnonzero(spec.read_mask)
                finals_parts.append(reads)
                rows_per_answer_parts.append(np.array([len(reads)], dtype=np.int64))
                ans_rows = len(reads)
                multi_row = True
            elif spec.read_rows is not None:
                cnt = int(spec.read_rows[0])
                finals_parts.append(
                    np.arange(s_row0 + s_len - cnt, s_row0 + s_len, dtype=np.int64))
                rows_per_answer_parts.append(np.array([cnt], dtype=np.int64))
                ans_rows = cnt
                multi_row = True
            elif spec.read_all_rows:
                finals_parts.append(np.arange(s_row0, s_row0 + s_len, dtype=np.int64))
                rows_per_answer_parts.append(np.array([s_len], dtype=np.int64))
                ans_rows = s_len
                multi_row = True
            else:
                finals_parts.append(np.array([s_row0 + s_len - 1], dtype=np.int64))
                rows_per_answer_parts.append(np.array([1], dtype=np.int64))
                ans_rows = 1

            row_cursor += seg_len
            if shared_template:
                if E_len > 0:
                    shared_template = False
                elif first_doc_ids is None:
                    first_doc_ids = seg_ids
                elif len(seg_ids) != len(first_doc_ids) or not np.array_equal(
                    seg_ids, first_doc_ids
                ):
                    shared_template = False
        else:
            doc_id_chunks = []
            shared_local_len = E_len + F
            if shared_local_len > 0:
                local_parts = []
                if E_len:
                    local_parts.append(extra_pre)
                if F:
                    local_parts.append(frame)
                local_ids = (
                    np.concatenate(local_parts) if len(local_parts) > 1 else local_parts[0]
                )
                id_parts.append(local_ids)
                doc_id_chunks.append(local_ids)
                pos_parts.append(np.arange(P_pre, P_pre + shared_local_len, dtype=np.int64))
                frame_start = row_cursor
                row_cursor += shared_local_len
                cu_sfx.append(row_cursor)
                max_sfx = max(max_sfx, shared_local_len)
            else:
                frame_start = -1

            s_row0 = row_cursor
            id_parts.append(sufs.ids)
            doc_id_chunks.append(sufs.ids)
            lengths = sufs.lengths
            total_s = int(lengths.sum())
            ends = np.cumsum(lengths)
            begins = ends - lengths
            within = np.arange(total_s, dtype=np.int64) - np.repeat(begins, lengths)
            pos_parts.append((P_full + F) + within)

            for seg_end in (s_row0 + ends).tolist():
                cu_sfx.append(seg_end)
            if len(lengths):
                max_sfx = max(max_sfx, int(lengths.max()))

            if spec.read_rows is not None:
                counts = np.asarray(spec.read_rows, dtype=np.int64)
                f_idx = (
                    np.repeat(s_row0 + ends, counts)
                    - np.repeat(counts, counts)
                    + (np.arange(int(counts.sum()), dtype=np.int64)
                       - np.repeat(np.cumsum(counts) - counts, counts))
                )
                finals_parts.append(f_idx)
                rows_per_answer_parts.append(counts)
                ans_rows = int(counts.sum())
                multi_row = True
            elif spec.read_all_rows:
                finals_parts.append(np.arange(s_row0, s_row0 + total_s, dtype=np.int64))
                rows_per_answer_parts.append(lengths)
                ans_rows = total_s
                multi_row = True
            else:
                finals_parts.append(s_row0 + ends - 1)
                rows_per_answer_parts.append(np.ones(n_sufs, dtype=np.int64))
                ans_rows = n_sufs

            row_cursor += total_s

            if shared_local_len > 0 and total_s > 0:
                frame_q_rows.append(np.arange(s_row0, s_row0 + total_s, dtype=np.int64))
                frame_k_rows.append(
                    np.arange(frame_start, frame_start + shared_local_len, dtype=np.int64)
                )
                frame_cu_q.append(frame_cu_q[-1] + total_s)
                frame_cu_k.append(frame_cu_k[-1] + shared_local_len)
                frame_max_q = max(frame_max_q, total_s)
                frame_max_k = max(frame_max_k, shared_local_len)

            if shared_template:
                if E_len > 0:
                    shared_template = False
                else:
                    doc_ids = (
                        np.concatenate(doc_id_chunks)
                        if len(doc_id_chunks) > 1 else doc_id_chunks[0]
                    )
                    if first_doc_ids is None:
                        first_doc_ids = doc_ids
                    elif len(doc_ids) != len(first_doc_ids) or not np.array_equal(
                        doc_ids, first_doc_ids
                    ):
                        shared_template = False

        spec_q_spans.append((doc_row0, row_cursor, spec.doc_idx, P_pre))
        entries.append((stage_idx, ans_rows))
        groups.append(
            (spec.anchor, stage_idx, spec.partner_start, spec.partner_end, spec.carried)
        )

    # Construct monotonic `cu_q_doc` and `cu_k_pre` over `u_doc_indices` (stacking
    # multiple specs that share a parent prefix onto ONE SRAM KV read!).
    cu_q_doc = [0]
    cu_k_pre = [0]
    max_q_doc = 0
    max_k_pre = 0
    prefix_cursor = 0
    needs_partial_source = any(sp[3] == 0 for sp in spec_q_spans)

    if not needs_partial_source and u_doc_indices:
        span_cursor = 0
        q_at = 0
        for u_d, u_p in zip(u_doc_indices, u_doc_limits):
            q_start_group = q_at
            while (
                span_cursor < len(spec_q_spans)
                and spec_q_spans[span_cursor][2] == u_d
                and spec_q_spans[span_cursor][3] == u_p
            ):
                q_at = spec_q_spans[span_cursor][1]
                span_cursor += 1
            q_len = q_at - q_start_group
            cu_q_doc.append(q_at)
            max_q_doc = max(max_q_doc, q_len)
            prefix_cursor += u_p
            cu_k_pre.append(prefix_cursor)
            max_k_pre = max(max_k_pre, u_p)
    elif u_doc_indices:
        # Mixed batch where some specs have P_pre == 0 and others > 0
        span_cursor = 0
        for u_d, u_p in zip(u_doc_indices, u_doc_limits):
            while span_cursor < len(spec_q_spans) and spec_q_spans[span_cursor][3] == 0:
                span_cursor += 1
            q_start_g = cu_q_doc[-1]
            q_end_g = q_start_g
            while (
                span_cursor < len(spec_q_spans)
                and spec_q_spans[span_cursor][2] == u_d
                and spec_q_spans[span_cursor][3] == u_p
            ):
                s0, s1, _, _ = spec_q_spans[span_cursor]
                q_end_g += (s1 - s0)
                span_cursor += 1
            cu_q_doc.append(q_end_g)
            max_q_doc = max(max_q_doc, q_end_g - q_start_g)
            prefix_cursor += u_p
            cu_k_pre.append(prefix_cursor)
            max_k_pre = max(max_k_pre, u_p)

    all_ids = np.concatenate(id_parts) if id_parts else np.empty(0, dtype=np.int64)
    all_pos = np.concatenate(pos_parts) if pos_parts else np.empty(0, dtype=np.int64)
    all_finals = np.concatenate(finals_parts) if finals_parts else np.empty(0, dtype=np.int64)
    rpa = np.concatenate(rows_per_answer_parts) if multi_row else None

    # Generalized Layer-0 Hoisting:
    # 1) Exact S-token shared template (`row_to_base = None`)
    # 2) Universal token-ID deduplication (`row_to_base = inverse int32`) for Multi-Partner
    #    Joins (`SUPPORT-2`), split partner batches, and cross-borrowing batches!
    hoist_ids_np: np.ndarray | None = None
    hoist_idx_np: np.ndarray | None = None
    if shared_template and first_doc_ids is not None and len(first_doc_ids) > 0:
        hoist_ids_np = np.asarray(first_doc_ids, dtype=np.int64)
    elif hoist_enabled and len(all_ids) >= 64:
        uniq_ids, inv_idx = np.unique(all_ids, return_inverse=True)
        if 0 < len(uniq_ids) <= (len(all_ids) // 2):
            hoist_ids_np = np.asarray(uniq_ids, dtype=np.int64)
            hoist_idx_np = np.asarray(inv_idx, dtype=np.int32)

    upload_specs: list[tuple[np.ndarray, Any]] = [
        (all_ids, torch.int64),
        (all_pos, torch.int64),
        (all_finals, torch.int64),
        (np.asarray(cu_sfx, dtype=np.int32), torch.int32),
        (np.asarray(cu_q_doc, dtype=np.int32), torch.int32),
        (np.asarray(cu_k_pre, dtype=np.int32), torch.int32),
    ]
    has_frame = bool(frame_q_rows)
    if has_frame:
        fq = np.concatenate(frame_q_rows)
        fk = np.concatenate(frame_k_rows)
        upload_specs.extend([
            (fq, torch.int64),
            (fk, torch.int64),
            (np.asarray(frame_cu_q, dtype=np.int32), torch.int32),
            (np.asarray(frame_cu_k, dtype=np.int32), torch.int32),
        ])
    if hoist_ids_np is not None:
        upload_specs.append((hoist_ids_np, torch.int64))
    if hoist_idx_np is not None:
        upload_specs.append((hoist_idx_np, torch.int32))

    uploaded = _async_upload_packed_tensors(torch, upload_specs, device, slot=pack_slot)
    u_cur = 0
    input_ids_t = uploaded[u_cur]; u_cur += 1
    positions_t = uploaded[u_cur]; u_cur += 1
    final_indices_t = uploaded[u_cur]; u_cur += 1
    cu_sfx_t = uploaded[u_cur]; u_cur += 1
    cu_q_doc_t = uploaded[u_cur]; u_cur += 1
    cu_k_pre_t = uploaded[u_cur]; u_cur += 1

    frame_attn = None
    if has_frame:
        frame_attn = {
            "q_rows": uploaded[u_cur],
            "k_rows": uploaded[u_cur + 1],
            "cu_q": uploaded[u_cur + 2],
            "cu_k": uploaded[u_cur + 3],
            "max_q": int(frame_max_q),
            "max_k": int(frame_max_k),
        }
        u_cur += 4

    template_tensor = None
    if hoist_ids_np is not None:
        template_tensor = uploaded[u_cur]
        u_cur += 1

    row_to_base_tensor = None
    if hoist_idx_np is not None:
        row_to_base_tensor = uploaded[u_cur]
        u_cur += 1

    col_meta: dict[str, Any] = {
        "cu_sfx": cu_sfx_t,
        # Check once on the host, before FA2 would otherwise synchronize the
        # device twice per layer. Unused shared prefixes can have zero queries.
        "sfx_nonempty": all(a < b for a, b in zip(cu_sfx, cu_sfx[1:])),
        "doc_queries_nonempty": all(a < b for a, b in zip(cu_q_doc, cu_q_doc[1:])),
        "max_sfx": int(max_sfx),
        "cu_q_doc": cu_q_doc_t,
        "cu_k_pre": cu_k_pre_t,
        "max_q_doc": int(max_q_doc),
        "max_k_pre": int(max_k_pre),
        "source": None,  # IDENTITY_SOURCE=True in merge_attn_quant (0 HBM reads!)
        "frame_attn": frame_attn,
    }

    return ColumnarMacroBatch(
        docs=docs,
        doc_indices=u_doc_indices,
        doc_prefix_limits=u_doc_limits,
        input_ids=input_ids_t,
        positions=positions_t,
        final_indices=final_indices_t,
        rows_per_answer=rpa,
        entries=entries,
        groups=groups,
        num_tokens=row_cursor,
        total_prefix_tokens=prefix_cursor,
        col_meta=col_meta,
        shared_template_ids=template_tensor,
        num_docs=len(docs),
        shared_row_to_base=row_to_base_tensor,
        stage_idx=stage_idx,
        doc_q_spans=[(s0, s1) for s0, s1, _, _ in spec_q_spans],
    )


# ---------------------------------------------------------------- transient 2-layer execution
@dataclass
class ColumnarRunStats:
    """Telemetry collected by Columnar Layer-Major Execution."""

    macro_batches: int = 0
    sub_batches: int = 0
    loaded_documents: int = 0
    cross_borrowed_documents: int = 0
    cross_borrowed_tokens: int = 0
    loaded_tokens: int = 0
    loaded_bytes: int = 0
    gap_bytes: int = 0
    range_gets: int = 0
    l0_hoisted_batches: int = 0
    interleaved_passes: int = 0
    cpu_decoded_layers: int = 0
    cpu_decode_s: float = 0.0
    wait_layer_s: float = 0.0
    decode_layer_s: float = 0.0
    compute_s: float = 0.0
    pack_s: float = 0.0
    pingpong_bytes: int = 0
    staging_aliased_bytes: int = 0
    layer_read_s: float = 0.0
    slot_wait_s: float = 0.0
    col_mode: str = "auto"
    window_slots: int = 2
    hbm_cache_hits: int = 0
    hbm_cache_bytes: int = 0
    demoted_groups: int = 0
    demoted_documents: int = 0
    early_exit_requested_mode: str = "off"
    early_exit_mode: str = "off"
    early_exit_auto_decision: dict[str, Any] | None = None
    early_exit_pilot_docs: int = 0
    early_exited_docs: int = 0
    early_exit_by_layer: dict[int, int] = field(default_factory=dict)
    early_exit_thresholds: dict[int, float] = field(default_factory=dict)
    layers_skipped_completely: int = 0
    storage_bytes_saved_early_exit: int = 0
    gemm_token_layers_saved: int = 0

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "col_mode": self.col_mode,
            "window_slots": self.window_slots,
            "macro_batches": self.macro_batches,
            "sub_batches": self.sub_batches,
            "loaded_documents": self.loaded_documents,
            "cross_borrowed_documents": self.cross_borrowed_documents,
            "cross_borrowed_tokens": self.cross_borrowed_tokens,
            "loaded_tokens": self.loaded_tokens,
            "loaded_bytes": self.loaded_bytes,
            "gap_bytes": self.gap_bytes,
            "range_gets": self.range_gets,
            "l0_hoisted_batches": self.l0_hoisted_batches,
            "interleaved_passes": self.interleaved_passes,
            "cpu_decoded_layers": self.cpu_decoded_layers,
            "cpu_decode_s": round(self.cpu_decode_s, 4),
            "wait_layer_s": round(self.wait_layer_s, 4),
            "decode_layer_s": round(self.decode_layer_s, 4),
            "compute_s": round(self.compute_s, 4),
            "pack_s": round(self.pack_s, 4),
            "pingpong_MB": round(self.pingpong_bytes / (1 << 20), 2),
            "staging_aliased_MB": round(self.staging_aliased_bytes / (1 << 20), 2),
            "hbm_cache_hits": self.hbm_cache_hits,
            "hbm_cache_MB": round(self.hbm_cache_bytes / (1 << 20), 2),
            "demoted_groups": self.demoted_groups,
            "demoted_documents": self.demoted_documents,
            "layer_read_s": round(self.layer_read_s, 4),
            "slot_wait_s": round(self.slot_wait_s, 4),
        }
        if (
            self.early_exit_mode != "off"
            or self.early_exit_requested_mode != "off"
            or self.early_exited_docs > 0
            or self.early_exit_auto_decision is not None
        ):
            d.update({
                "early_exit_requested_mode": self.early_exit_requested_mode,
                "early_exit_mode": self.early_exit_mode,
                "early_exit_pilot_docs": self.early_exit_pilot_docs,
                "early_exited_docs": self.early_exited_docs,
                "early_exit_by_layer": dict(self.early_exit_by_layer),
                "early_exit_thresholds": {
                    k: (round(v, 4) if math.isfinite(v) else "inf")
                    for k, v in self.early_exit_thresholds.items()
                },
                "layers_skipped_completely": self.layers_skipped_completely,
                "storage_bytes_saved_early_exit": self.storage_bytes_saved_early_exit,
                "gemm_token_layers_saved": self.gemm_token_layers_saved,
            })
            if self.early_exit_auto_decision is not None:
                d["early_exit_auto_decision"] = dict(self.early_exit_auto_decision)
        return d


def _supports_indexed_l0_hoist(pipeline: Any) -> bool:
    fn = getattr(pipeline, "before_attention_l0_hoisted", None)
    if fn is None:
        return False
    code = getattr(fn, "__code__", None)
    return bool(code is not None and "row_to_base" in code.co_varnames)


def _unique_prefix_layout_of_specs(specs: list[ColumnarDocSpec]) -> tuple[list[int], list[int]]:
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    for sp in specs:
        if sp.prefix_tokens <= 0:
            continue
        key = (int(sp.doc_idx), int(sp.prefix_tokens))
        if key not in seen:
            seen.add(key)
            pairs.append(key)
    pairs.sort(key=lambda x: (x[0], x[1]))
    return [p[0] for p in pairs], [p[1] for p in pairs]


def execute_columnar_prefix_group(
    torch,
    pipeline: Any,
    sub_batches: list[ColumnarMacroBatch],
    index: ColumnarIndex,
    prefetcher: LayerPrefetcher,
    step_base: int,
    pool: FlatPingPongPool,
    *,
    stats: ColumnarRunStats | None = None,
    interleave_fn: Any = None,
    gpu_until_fn: Any = None,
    planned_bps: float = 1e9,
    record_profile: bool = False,
    early_exiter: Any = None,
    pilot_capture_layers: list[int] | None = None,
    pilot_capture_out: dict[int, list[np.ndarray]] | None = None,
    gap_bytes: int = 128 << 10,
    predecoded_steps: dict[int, tuple[Any, Any]] | None = None,
    next_group_step_limit: int = 0,
) -> list[Any]:
    """Execute 1..K sub-batches across all L layers with elastic K-slot lookahead!

    Crucial zero-stall ordering:
      1. Enqueue Layer 0 restore.
      2. In each layer `l`:
         a. `pool.wait_restore(slot)` (GPU stream event wait, 0 CPU wait!)
         b. FIRST launch ALL GPU compute kernels for Layer `l` across sub-batches
            `0..K-1`, then `pool.mark_compute_done(slot)` and `after_attention`!
         c. Optional Early-Exit Checkpoint (`early_exiter`): evaluates lightweight
            probe + LTT/CRC threshold, stream-compacts surviving hidden/residual rows,
            and atomically rewires unstarted `LayerPrefetcher` plans to read ONLY
            surviving document KV ranges (or breaks out immediately if 0 survivors!).
         d. WHILE the GPU executes Layer `l`'s GEMMs & FlashAttention, the host CPU
            polls `prefetcher.poll_reap()` and enqueues `_start_decode(l + 1)` (< 0.08ms)!
    With `pool.num_slots > 2` (in `fast`/`auto` mode when free HBM is available),
    keeps up to `pool.num_slots - 1` layers pre-decoded ahead of `compute_stream`
    AND pre-decodes the next Prefix Group's initial layers (`step_base + L ..`)
    during the current group's final layers, eliminating inter-group bubbles!
    """
    engine = pipeline.engine
    num_layers = len(pipeline.layers)
    ns = pool.num_slots
    decoded_steps: dict[int, tuple[Any, Any]] = (
        predecoded_steps if predecoded_steps is not None else {}
    )
    has_interleave = interleave_fn is not None and columnar_interleave()
    indexed_hoist_ok = _supports_indexed_l0_hoist(pipeline)
    capture_set = set(pilot_capture_layers or ())
    max_lookahead = ns - 1
    end_step_ThisGroup = step_base + num_layers
    max_prefetch_step = max(end_step_ThisGroup, int(next_group_step_limit))

    def _start_decode_step(step_id: int) -> None:
        if step_id in decoded_steps:
            return
        t_w0 = time.perf_counter()
        host_slot, host_buf, plan, cpu_kv = prefetcher.take_layer_ex(step_id)
        t_w1 = time.perf_counter()
        k_view, v_view, h2d_ev = pool.decode_layer_into(
            host_buf,
            plan,
            index.codec_id,
            step_id % ns,
            host_slot=host_slot,
            cpu_decoded_kv=cpu_kv,
            record_profile=record_profile,
        )
        t_w2 = time.perf_counter()
        prefetcher.release_layer(host_slot, h2d_ev)
        decoded_steps[step_id] = (k_view, v_view)
        if stats is not None:
            stats.wait_layer_s += t_w1 - t_w0
            stats.decode_layer_s += t_w2 - t_w1
            if cpu_kv is not None:
                stats.cpu_decoded_layers += 1

    def _maybe_interleave_step(step_id: int, is_first: bool = False) -> None:
        if not has_interleave or step_id in decoded_steps:
            return
        while not prefetcher.ready_layer(step_id):
            if prefetcher.is_paused_at_barrier():
                break
            eta_s = prefetcher.eta_layer(step_id, planned_bps)
            queued_gpu_s = (
                max(0.0, gpu_until_fn() - time.perf_counter())
                if gpu_until_fn
                else 0.0
            )
            rate = max(prefetcher.observed_bps(planned_bps), 1e6)
            pin_s = 0.65 * prefetcher.free_pinned_bytes() / rate
            unfilled = prefetcher.unfilled_slots()
            if is_first and unfilled >= 3:
                window_s = max(eta_s, min(0.55 if ns > 2 else 0.45, pin_s))
            elif unfilled >= 3 and queued_gpu_s <= 0.003:
                window_s = max(eta_s, min(0.22 if ns > 2 else 0.18, 0.5 * pin_s))
            else:
                window_s = min(eta_s, max(0.008, pin_s))
            budget_s = window_s - queued_gpu_s
            if gpu_until_fn is not None and budget_s < 0.003:
                break
            progressed = interleave_fn(budget_s)
            if not progressed:
                break
            if stats is not None:
                stats.interleaved_passes += 1

    # Ensure Layer 0 is decoded, and opportunistically pre-fill ready lookahead slots!
    if step_base not in decoded_steps:
        _maybe_interleave_step(step_base, is_first=True)
        _start_decode_step(step_base)
    for la in range(1, min(max_lookahead, num_layers)):
        la_step = step_base + la
        if la_step not in decoded_steps and prefetcher.ready_layer(la_step):
            _start_decode_step(la_step)

    K = len(sub_batches)
    hiddens: list[Any] = [None] * K
    residuals: list[Any] = [None] * K
    use_hoists: list[bool] = [False] * K

    for k_idx, sb in enumerate(sub_batches):
        can_hoist = (
            sb.shared_template_ids is not None
            and hasattr(pipeline, "before_attention_l0_hoisted")
            and (sb.shared_row_to_base is None or indexed_hoist_ok)
        )
        use_hoists[k_idx] = can_hoist
        if can_hoist and stats is not None:
            stats.l0_hoisted_batches += 1
        if not can_hoist:
            hiddens[k_idx] = pipeline.embed(sb.input_ids)

    # State tracking for active Early-Exit Stream Compaction
    ee_active = bool(
        early_exiter is not None
        and getattr(early_exiter, "is_calibrated", False)
        and getattr(early_exiter, "checkpoints", None)
    )
    ee_checkpoints = set(early_exiter.checkpoints) if ee_active else set()
    cur_sbs: list[ColumnarMacroBatch | None] = list(sub_batches)
    orig_total_tokens = sum(sb.num_tokens for sb in sub_batches)
    out_normed_full: list[Any | None] = [None] * K
    active_orig_final_spans: list[list[tuple[int, int]]] = []
    initial_layout = (
        list(sub_batches[0].doc_indices),
        list(sub_batches[0].doc_prefix_limits),
    )
    step_kv_layout: dict[int, tuple[list[int], list[int]]] = {
        step_base + l_i: initial_layout for l_i in range(num_layers)
    }
    sb_meta_cache: list[dict[tuple[tuple[int, ...], tuple[int, ...]], dict[str, Any]]] = [
        {(tuple(initial_layout[0]), tuple(initial_layout[1])): sb.col_meta}
        for sb in sub_batches
    ]
    if ee_active:
        for sb in sub_batches:
            f_cur = 0
            spans_k: list[tuple[int, int]] = []
            for _, ans_rows in sb.entries:
                spans_k.append((f_cur, f_cur + int(ans_rows)))
                f_cur += int(ans_rows)
            active_orig_final_spans.append(spans_k)

    t_comp_start = time.perf_counter()

    for l in range(num_layers):
        cur_step = step_base + l
        slot = cur_step % ns
        if cur_step not in decoded_steps:
            _maybe_interleave_step(cur_step)
            _start_decode_step(cur_step)
        pool.wait_restore(slot)
        k_pre, v_pre = decoded_steps.pop(cur_step)
        layer_mod = pipeline.layers[l]
        kv_layout_this_layer = step_kv_layout[cur_step]
        kv_layout_key = (tuple(kv_layout_this_layer[0]), tuple(kv_layout_this_layer[1]))

        if ee_active and stats is not None:
            cur_active_tokens = sum(
                sb.num_tokens for sb in cur_sbs if sb is not None
            )
            stats.gemm_token_layers_saved += max(0, orig_total_tokens - cur_active_tokens)

        # 1. Launch Layer `l` QKV + Attention across all active sub-batches FIRST!
        o_outs: list[tuple[int, Any, Any]] = []
        for k_idx, sb in enumerate(cur_sbs):
            if sb is None or sb.num_tokens == 0:
                continue
            if l == 0 and use_hoists[k_idx]:
                if sb.shared_row_to_base is not None:
                    q, k, v, residuals[k_idx] = pipeline.before_attention_l0_hoisted(
                        sb.shared_template_ids,
                        sb.positions,
                        sb.num_docs,
                        row_to_base=sb.shared_row_to_base,
                    )
                else:
                    q, k, v, residuals[k_idx] = pipeline.before_attention_l0_hoisted(
                        sb.shared_template_ids, sb.positions, sb.num_docs
                    )
            else:
                q, k, v, residuals[k_idx] = pipeline.before_attention(
                    hiddens[k_idx], residuals[k_idx], sb.positions, layer_mod
                )
            # The previous MLP output is dead once QKV and the residual exist.
            # Release the full token matrix before allocating attention scratch.
            hiddens[k_idx] = None

            meta_for_layer = sb_meta_cache[k_idx].get(kv_layout_key)
            if meta_for_layer is None:
                dev_sb = sb.positions.device
                repacked = pack_columnar_batch(
                    torch,
                    sb.docs,
                    sb.stage_idx,
                    dev_sb,
                    shared_prefix_layout=kv_layout_this_layer,
                    pack_slot=k_idx & 1,
                )
                meta_for_layer = repacked.col_meta
                sb_meta_cache[k_idx][kv_layout_key] = meta_for_layer

            o_in, o_scale = engine.attention_columnar(
                q, k, v, k_pre, v_pre, meta_for_layer
            )
            o_outs.append((k_idx, o_in, o_scale))
            del q, k, v
            prefetcher.poll_reap()

        # Record `compute_done[slot]` right after Attention (MLP does not read `k_pre, v_pre`!)
        pool.mark_compute_done(slot)

        # 2. Launch Layer `l` O-Proj + MLP onto GPU compute stream!
        for k_idx, o_in, o_scale in o_outs:
            hiddens[k_idx] = pipeline.after_attention(
                o_in, o_scale, residuals[k_idx], layer_mod
            )
            del o_in, o_scale
        del o_outs

        # 2b. Wave-1 Pilot Activation Capture (when calibrating on Group 0)
        if l in capture_set and pilot_capture_out is not None:
            for k_idx, sb in enumerate(cur_sbs):
                if sb is None or sb.final_indices.numel() == 0:
                    continue
                lh = hiddens[k_idx].index_select(0, sb.final_indices)
                lr = residuals[k_idx].index_select(0, sb.final_indices)
                cn, _ = engine.fused_add_rms_norm(lh, lr, pipeline.final_norm)
                pilot_capture_out.setdefault(l, []).append(
                    cn.detach().float().cpu().numpy()
                )

        # 2c. Early-Exit Checkpoint Evaluation + Stream Compaction + Selective Slab Rewire!
        if ee_active and l in ee_checkpoints and l + 1 < num_layers:
            any_exited_this_ckpt = False
            exited_count_this_ckpt = 0

            for k_idx, sb in enumerate(cur_sbs):
                if sb is None or sb.num_docs == 0:
                    continue
                lh = hiddens[k_idx].index_select(0, sb.final_indices)
                lr = residuals[k_idx].index_select(0, sb.final_indices)
                cand_normed, _ = engine.fused_add_rms_norm(lh, lr, pipeline.final_norm)
                rows_per_doc = [int(ans_r) for _, ans_r in sb.entries]
                doc_exit_mask, translated_normed = early_exiter.evaluate_checkpoint(
                    torch, l, cand_normed, rows_per_doc=rows_per_doc
                )
                n_ex = int(doc_exit_mask.sum())
                if n_ex <= 0:
                    continue

                any_exited_this_ckpt = True
                exited_count_this_ckpt += n_ex
                if out_normed_full[k_idx] is None:
                    total_f_k = int(sub_batches[k_idx].final_indices.numel())
                    out_normed_full[k_idx] = torch.empty(
                        (total_f_k, int(cand_normed.shape[-1])),
                        dtype=cand_normed.dtype,
                        device=cand_normed.device,
                    )

                # Write settled documents' translated final-space hidden vectors
                loc_f_cur = 0
                surv_docs: list[ColumnarDocSpec] = []
                surv_orig_f_spans: list[tuple[int, int]] = []
                keep_row_chunks: list[Any] = []
                q_spans = sb.doc_q_spans or []

                for d_loc, (ex_flag, cnt) in enumerate(zip(doc_exit_mask, rows_per_doc)):
                    orig_f0, orig_f1 = active_orig_final_spans[k_idx][d_loc]
                    if ex_flag:
                        if cnt > 0:
                            out_normed_full[k_idx][orig_f0:orig_f1].copy_(
                                translated_normed[loc_f_cur : loc_f_cur + cnt]
                            )
                    else:
                        surv_docs.append(sb.docs[d_loc])
                        surv_orig_f_spans.append((orig_f0, orig_f1))
                        q0, q1 = q_spans[d_loc]
                        if q1 > q0:
                            keep_row_chunks.append(
                                torch.arange(q0, q1, dtype=torch.int64, device=hiddens[k_idx].device)
                            )
                    loc_f_cur += cnt

                active_orig_final_spans[k_idx] = surv_orig_f_spans
                if not surv_docs:
                    cur_sbs[k_idx] = None
                    hiddens[k_idx] = None
                    residuals[k_idx] = None
                    sb_meta_cache[k_idx].clear()
                else:
                    keep_rows_t = (
                        torch.cat(keep_row_chunks, dim=0)
                        if len(keep_row_chunks) > 1
                        else keep_row_chunks[0]
                    )
                    hiddens[k_idx] = hiddens[k_idx].index_select(0, keep_rows_t)
                    residuals[k_idx] = residuals[k_idx].index_select(0, keep_rows_t)
                    dev_sb = hiddens[k_idx].device
                    surv_sb_layout = _unique_prefix_layout_of_specs(surv_docs)
                    compacted_sb = pack_columnar_batch(
                        torch,
                        surv_docs,
                        sb.stage_idx,
                        dev_sb,
                        shared_prefix_layout=surv_sb_layout,
                        pack_slot=k_idx & 1,
                    )
                    cur_sbs[k_idx] = compacted_sb
                    sb_meta_cache[k_idx] = {
                        (tuple(surv_sb_layout[0]), tuple(surv_sb_layout[1])): compacted_sb.col_meta
                    }

            if any_exited_this_ckpt:
                if stats is not None:
                    stats.early_exited_docs += exited_count_this_ckpt
                    stats.early_exit_by_layer[l] = (
                        stats.early_exit_by_layer.get(l, 0) + exited_count_this_ckpt
                    )

                all_surv_specs = [
                    sp for sb in cur_sbs if sb is not None for sp in sb.docs
                ]
                end_step_group = step_base + num_layers
                if not all_surv_specs:
                    # 100% of documents in this Prefix Group exited early -> cancel all
                    # remaining layers' storage reads and break out of layer loop immediately!
                    cancel_map = {
                        step_base + l_rem: None for l_rem in range(l + 1, num_layers)
                    }
                    _, _, b_saved = prefetcher.rewire_group_plans(
                        cur_step + 1, end_step_group, cancel_map
                    )
                    for sid_d in list(decoded_steps.keys()):
                        if cur_step < sid_d < end_step_group:
                            decoded_steps.pop(sid_d, None)
                    if stats is not None:
                        rem_layers = num_layers - (l + 1)
                        stats.layers_skipped_completely += rem_layers
                        stats.storage_bytes_saved_early_exit += b_saved
                        stats.gemm_token_layers_saved += rem_layers * orig_total_tokens
                    break
                else:
                    # Rewire all unstarted remaining layers in `LayerPrefetcher` to read ONLY
                    # the surviving documents' KV ranges!
                    group_surv_u_docs, group_surv_u_lims = _unique_prefix_layout_of_specs(
                        all_surv_specs
                    )
                    surv_layout = (group_surv_u_docs, group_surv_u_lims)
                    surv_layout_key = (tuple(group_surv_u_docs), tuple(group_surv_u_lims))
                    # Never coalesce across unselected/exited RGs during early-exit compaction (`0%` read amplification!)
                    compact_gap = 0
                    new_plans_map: dict[int, LayerReadPlan | None] = {}
                    for l_rem in range(l + 1, num_layers):
                        sid = step_base + l_rem
                        new_plans_map[sid] = build_layer_read_plan(
                            index,
                            l_rem,
                            group_surv_u_docs,
                            compact_gap,
                            doc_prefix_limits=group_surv_u_lims,
                            step_id=sid,
                        )
                    rewired_sids, _, b_saved = prefetcher.rewire_group_plans(
                        cur_step + 1, end_step_group, new_plans_map
                    )
                    if stats is not None:
                        stats.storage_bytes_saved_early_exit += b_saved
                    for sid in rewired_sids:
                        step_kv_layout[sid] = surv_layout
                    # Ensure sub-batches have `col_meta` cached for `surv_layout`
                    for k_idx, sb in enumerate(cur_sbs):
                        if sb is not None and surv_layout_key not in sb_meta_cache[k_idx]:
                            repacked = pack_columnar_batch(
                                torch,
                                sb.docs,
                                sb.stage_idx,
                                sb.positions.device,
                                shared_prefix_layout=surv_layout,
                                pack_slot=k_idx & 1,
                            )
                            sb_meta_cache[k_idx][surv_layout_key] = repacked.col_meta
            else:
                # 0 exits at this checkpoint -> immediately ungate `cur_step + 1` (and `+ 2` on S3)!
                prefetcher.release_pause_step(cur_step + 1)
                prefetcher.release_pause_step(cur_step + 2)

        # 3. WHILE GPU executes Layer `l` QKV + Attention + MLP, host reaps finished H2D
        #    events and enqueues Layer `l + 1` async H2D + Decode on `h2d_stream`/`restore_stream`!
        # 3. WHILE GPU executes Layer `l`: advance K-slot lookahead window
        #    (guaranteeing `l + 1`, plus opportunistically `l + 2 .. l + ns - 1`
        #    including cross-group Layer 0.. of Group `g_idx + 1`!).
        prefetcher.poll_reap()
        next_req = cur_step + 1
        if next_req < end_step_ThisGroup and next_req not in decoded_steps:
            if prefetcher.ready_layer(next_req):
                _start_decode_step(next_req)
            else:
                _maybe_interleave_step(next_req)
                _start_decode_step(next_req)
        for la in range(2, (1 if ee_active else max_lookahead) + 1):
            la_step = cur_step + la
            if la_step >= max_prefetch_step:
                break
            if la_step not in decoded_steps and prefetcher.ready_layer(la_step):
                _start_decode_step(la_step)

    normed_list = []
    for k_idx, orig_sb in enumerate(sub_batches):
        cur_sb = cur_sbs[k_idx]
        if out_normed_full[k_idx] is None:
            # Fast path: 0 documents in sub-batch `k_idx` exited early
            assert cur_sb is not None
            final = cur_sb.final_indices
            if final.numel() == 0:
                normed_list.append(hiddens[k_idx].new_empty((0, hiddens[k_idx].shape[-1])))
                continue
            last_hidden = hiddens[k_idx].index_select(0, final)
            last_residual = residuals[k_idx].index_select(0, final)
            normed, _ = engine.fused_add_rms_norm(
                last_hidden, last_residual, pipeline.final_norm
            )
            normed_list.append(normed)
        else:
            # Merge surviving documents' layer-L exact normed outputs into `out_normed_full`
            if cur_sb is not None and cur_sb.final_indices.numel() > 0:
                last_hidden = hiddens[k_idx].index_select(0, cur_sb.final_indices)
                last_residual = residuals[k_idx].index_select(0, cur_sb.final_indices)
                surv_normed, _ = engine.fused_add_rms_norm(
                    last_hidden, last_residual, pipeline.final_norm
                )
                s_cur = 0
                for (_, ans_r), (orig_f0, orig_f1) in zip(
                    cur_sb.entries, active_orig_final_spans[k_idx]
                ):
                    cnt = int(ans_r)
                    if cnt > 0:
                        out_normed_full[k_idx][orig_f0:orig_f1].copy_(
                            surv_normed[s_cur : s_cur + cnt]
                        )
                    s_cur += cnt
            normed_list.append(out_normed_full[k_idx])

    if stats is not None:
        stats.compute_s += time.perf_counter() - t_comp_start
        stats.macro_batches += 1
        stats.sub_batches += K
        stats.loaded_documents += sum(sb.num_docs for sb in sub_batches)
        stats.loaded_tokens += sub_batches[0].total_prefix_tokens
    return normed_list


def run_columnar_macro_batch(
    torch,
    pipeline: Any,
    batch: ColumnarMacroBatch,
    index: ColumnarIndex,
    source: Any,
    pool: FlatPingPongPool,
    *,
    stats: ColumnarRunStats | None = None,
    interleave_fn: Any = None,
    early_exiter: Any = None,
    pilot_capture_layers: list[int] | None = None,
    pilot_capture_out: dict[int, list[np.ndarray]] | None = None,
) -> Any:
    """Standalone single macro-batch runner (preserves exact API for unit tests & microbenches)."""
    is_s3 = (
        index.root.startswith("s3://")
        or _env("QUAIL_KV_EMULATE_S3") is not None
    )
    rm = kv_store.read_model(index.root)
    rate_bps = kv_store.planned_bps(rm)
    gap_bytes = columnar_coalesce_gap_bytes(
        is_s3=is_s3, rate_bps=rate_bps, alpha_s=rm.get("alpha_s", 0.0),
        per_conn_bps=rm.get("conn_Bps"),
    )
    limits = batch.doc_prefix_limits if batch.doc_prefix_limits else None
    plans = [
        build_layer_read_plan(
            index, l, batch.doc_indices, gap_bytes,
            doc_prefix_limits=limits, step_id=l,
        )
        for l in range(index.layers)
    ]
    has_interleave = interleave_fn is not None and columnar_interleave()
    use_cpu_dec = kv_store.should_cpu_decode_columnar(
        index.codec_id,
        max((p.total_read_bytes for p in plans), default=0),
        batch.total_prefix_tokens * 2 * index.heads * index.dim * 2,
        batch.num_tokens,
    )
    ee_pause_steps = (
        {int(ck) + 1 for ck in getattr(early_exiter, "checkpoints", ()) if int(ck) + 1 < index.layers}
        if (early_exiter is not None and getattr(early_exiter, "is_calibrated", False))
        else None
    )
    prefetcher = LayerPrefetcher(
        torch,
        plans,
        source,
        pinned=pool.is_cuda,
        is_s3=is_s3,
        has_interleave=has_interleave,
        codec_id=index.codec_id,
        piece_bytes=index.piece_bytes,
        heads=index.heads,
        dim=index.dim,
        cpu_decode=use_cpu_dec,
        alpha_s=rm.get("alpha_s", 0.0),
        pause_steps=ee_pause_steps,
    )

    def _wrap_interleave(budget_s: float) -> bool:
        if interleave_fn is None:
            return False
        try:
            return bool(interleave_fn(budget_s))
        except TypeError:
            return bool(interleave_fn())

    try:
        if early_exiter is not None and stats is not None and stats.early_exit_mode == "off":
            stats.early_exit_mode = getattr(early_exiter, "mode", "custom")
            stats.early_exit_thresholds = dict(getattr(early_exiter, "thresholds", {}))
        out = execute_columnar_prefix_group(
            torch,
            pipeline,
            [batch],
            index,
            prefetcher,
            0,
            pool,
            stats=stats,
            interleave_fn=_wrap_interleave if interleave_fn is not None else None,
            planned_bps=rate_bps,
            early_exiter=early_exiter,
            pilot_capture_layers=pilot_capture_layers,
            pilot_capture_out=pilot_capture_out,
            gap_bytes=gap_bytes,
        )
        if stats is not None:
            stats.loaded_bytes += prefetcher.read_bytes
            stats.gap_bytes += prefetcher.gap_bytes
            stats.range_gets += prefetcher.range_gets
            stats.layer_read_s += prefetcher.read_s
            stats.cpu_decode_s += prefetcher.cpu_decode_s
            stats.slot_wait_s += prefetcher.slot_wait_s
        return out[0]
    finally:
        prefetcher.close()


# ---------------------------------------------------------------- executor integration
def _stage_is_one_shot_columnar(stage: Any, stage_idx: int, answer_maps: dict) -> bool:
    if stage_idx in answer_maps:
        return False
    return not (
        stage.append
        or stage.paths is not None
        or stage.canvas is not None
        or stage.questions
        or stage.state_reads is not None
        or stage.own_suffixes
        or stage.prepare is not None
    )


def leading_columnar_stage_count(executor: Any) -> int:
    """Count leading one-shot (`rounds=0`) stages eligible for columnar streaming.

    Enables Two-Phase Split-Stage Execution on `AI.FILTER -> AI.MAP / AI.EXTRACT`:
    leading filter stages `0 .. k_col - 1` stream sequentially without paged scatter
    (caching compressed RGs in free HBM when `fast`/`auto` allows), and ONLY the
    surviving documents are materialized into `KVArena` for stage `k_col` decoding!
    """
    if not getattr(executor.pipeline, "supports_columnar", False):
        return 0
    if executor.whole_sequences or executor.canvas:
        return 0
    if getattr(executor.arena, "num_state_slots", 0):
        return 0
    if getattr(executor.arena, "sliding_layers", ()):
        return 0
    if getattr(executor.sched, "dependencies", None):
        return 0
    if _env("QUAIL_KV_COL_ALLOW_LIMIT") != "1":
        if getattr(executor.sched, "limit", None) is not None:
            return 0
        if getattr(executor.sched, "stop_groups", None) is not None:
            return 0
    answer_maps = getattr(executor, "answer_maps", None) or {}
    count = 0
    for j, st in enumerate(executor.stages):
        if not _stage_is_one_shot_columnar(st, j, answer_maps):
            break
        count += 1
    return count


def eligible_for_columnar(executor: Any) -> bool:
    """Whether ALL stages of `executor` can run through columnar streaming."""
    if executor.decoder is not None or executor.answer_maps:
        return False
    return leading_columnar_stage_count(executor) == len(executor.stages)


def _attention_pairs_of_batch(batch: ColumnarMacroBatch) -> int:
    """Exact attention token-pairs of `batch` for `QUAIL_KV_PROFILE=1` pass fitting."""
    cu_sfx = batch.col_meta["cu_sfx"].cpu().numpy() if hasattr(
        batch.col_meta["cu_sfx"], "cpu") else np.asarray(batch.col_meta["cu_sfx"])
    seg_lens = np.diff(cu_sfx).astype(np.int64)
    causal_pairs = int((seg_lens * (seg_lens + 1) // 2).sum())

    cu_q = batch.col_meta["cu_q_doc"].cpu().numpy() if hasattr(
        batch.col_meta["cu_q_doc"], "cpu") else np.asarray(batch.col_meta["cu_q_doc"])
    cu_k = batch.col_meta["cu_k_pre"].cpu().numpy() if hasattr(
        batch.col_meta["cu_k_pre"], "cpu") else np.asarray(batch.col_meta["cu_k_pre"])
    q_lens = np.diff(cu_q).astype(np.int64)
    k_lens = np.diff(cu_k).astype(np.int64)
    cross_pairs = int((q_lens * k_lens).sum())
    return causal_pairs + cross_pairs


def run_columnar_loaded_stages(
    executor: Any,
    index: ColumnarIndex,
    loaded_anchors: list[int],
    interleave_step: Any = None,
    cross_borrowers: dict[int, tuple[int, int]] | None = None,
    *,
    max_stages: int | None = None,
) -> ColumnarRunStats:
    """Run leading (or all) stages for `loaded_anchors` via Elastic K-Slot Columnar Streaming."""
    stats = ColumnarRunStats(col_mode=kv_store.columnar_execution_mode())
    if not loaded_anchors:
        return stats

    torch = executor.torch
    pipeline = executor.pipeline
    dev = executor.arena.k[0].device
    dtype = executor.arena.k[0].dtype
    is_cuda = str(dev).startswith("cuda")
    cross_borrowers = dict(cross_borrowers or {})
    stage_limit = (
        len(executor.stages)
        if max_stages is None
        else min(int(max_stages), len(executor.stages))
    )

    anchor_to_doc: dict[int, int] = {}
    anchor_loaded_p: dict[int, int] = {}
    anchor_extra_ids: dict[int, np.ndarray | None] = {}

    for a in loaded_anchors:
        if a in cross_borrowers:
            parent_a, shared_len = cross_borrowers[a]
            p_hex = executor.kv_store.key_hex(executor.prefixes[parent_a])
            anchor_to_doc[a] = index.doc_index(p_hex)
            anchor_loaded_p[a] = int(shared_len)
            full_ids = np.asarray(executor.prefixes[a], dtype=np.int64)
            anchor_extra_ids[a] = full_ids[shared_len:]
            stats.cross_borrowed_documents += 1
            stats.cross_borrowed_tokens += int(shared_len)
        else:
            key_hex = executor.kv_store.key_hex(executor.prefixes[a])
            anchor_to_doc[a] = index.doc_index(key_hex)
            anchor_loaded_p[a] = executor.prefix_lengths[a]
            anchor_extra_ids[a] = None

    has_recompute = bool(executor.sched.pending)
    arena = executor.arena
    bytes_per_tok_layer = 2 * index.heads * index.dim * 2
    free_vram = 0
    if is_cuda:
        try:
            free_vram, _ = torch.cuda.mem_get_info(dev)
        except Exception:
            free_vram = 0

    max_p_cap, max_sfx, max_sub_batches = kv_store.optimal_columnar_batch_bounds(
        executor=executor,
        index=index,
        loaded_anchors=loaded_anchors,
        anchor_loaded_p=anchor_loaded_p,
        has_recompute=has_recompute,
        free_vram_bytes=free_vram,
        layer_gb_cap=columnar_layer_gb(),
        max_sfx_cap=columnar_max_suffix_tokens(),
    )

    total_p_all = sum(anchor_loaded_p[a] for a in loaded_anchors)
    alloc_p = max(1, min(total_p_all, max_p_cap))

    whole = getattr(arena, "kv_all", None)
    arena_total_b = (
        whole.numel() * whole.element_size()
        if (whole is not None and whole.is_contiguous())
        else 0
    )
    arena_gb_raw = _env("QUAIL_KV_ARENA_GB")
    arena_cap_b = int(float(arena_gb_raw) * 1e9) if arena_gb_raw else 0
    num_slots = kv_store.optimal_columnar_window_slots(
        alloc_prefix_tokens=alloc_p,
        heads=index.heads,
        dim=index.dim,
        num_layers=index.layers,
        free_vram_bytes=free_vram,
        arena_total_bytes=arena_total_b,
        arena_cap_bytes=arena_cap_b,
        has_recompute=has_recompute,
    )
    stats.window_slots = num_slots

    arena_alias = None
    reserved_tail_pages = 0
    if whole is not None and whole.is_contiguous():
        arena_empty = getattr(arena, "free_pages", 0) == getattr(arena, "num_pages", -1)
        if not has_recompute and arena_empty:
            arena_alias = arena
        elif has_recompute and arena_empty and len(arena.k) >= 4:
            arena_layers = len(arena.k)
            page_bytes_all_layers = (
                arena_layers * 2 * arena.page_tokens * index.heads * index.dim * 2
            )
            pingpong_bytes_need = 2 * num_slots * alloc_p * index.heads * index.dim * 2
            pages_needed_alias = (
                -(-pingpong_bytes_need // max(page_bytes_all_layers, 1)) + 2
            )
            if pages_needed_alias <= arena.num_pages // 2:
                free_list = arena.accounting.free
                if len(free_list) > pages_needed_alias:
                    sorted_free = sorted(free_list)
                    keep_recomp = sorted_free[:-pages_needed_alias]
                    held_tail = sorted_free[-pages_needed_alias:]
                    free_list.clear()
                    free_list.extend(keep_recomp)
                    reserved_tail_pages = len(held_tail)
                    arena_alias = arena

    # Opportunistic HBM Layer Slab Cache (`fast` / `auto` on multi-stage, split-decode,
    # or persistent multi-query sessions; strictly 0 in `memory_efficient`!)
    col_mode = kv_store.columnar_execution_mode()
    explicit_cache_env = _env("QUAIL_KV_COL_HBM_CACHE_GB")
    hbm_cache = lookup_hbm_slab_cache(index, dev)
    if (
        hbm_cache is not None
        and hbm_cache._backing_slab is not None
        and not hbm_cache._owns_slab
    ):
        # `arena.kv_all` currently backs a live in-arena `HBMLayerSlabCache` from an
        # upstream operator in this query: keep `arena.kv_all` read-only!
        arena_alias = None
        reserved_tail_pages = 0
    want_hbm_cache = (
        col_mode != "memory_efficient"
        and explicit_cache_env != "0"
        and (
            stage_limit < len(executor.stages)
            or len(executor.stages) > 1
            or col_mode == "fast"
            or explicit_cache_env is not None
            or hbm_cache is not None
        )
    )
    sched = executor.sched
    has_early_stop = (
        getattr(sched, "limit", None) is not None
        or getattr(sched, "stop_groups", None) is not None
    )
    rg_to_anchors: dict[int, list[int]] = {}
    for a in loaded_anchors:
        rg_to_anchors.setdefault(int(index.doc_rg[anchor_to_doc[a]]), []).append(a)
    rg_comp_bytes: dict[int, int] = {
        rg_id: int(index.offsets[:, rg_id, 1].sum()) + index.layers * 256
        for rg_id in rg_to_anchors
    }
    total_loaded_comp_b = sum(rg_comp_bytes.values())
    max_rg_comp_b = max(rg_comp_bytes.values(), default=0)
    longest_rg_p = max(
        (sum(anchor_loaded_p[a] for a in ancs) for ancs in rg_to_anchors.values()),
        default=1,
    )
    avg_comp_per_tok = total_loaded_comp_b / max(1, total_p_all)

    usable_arena_b = (
        arena_cap_b
        if (0 < arena_cap_b < int(arena_total_b * 0.90))
        else arena_total_b
    )
    pure_col_multistage = stage_limit >= 2 and stage_limit == len(executor.stages)

    def _calc_ext_cache_budget() -> int:
        est_pp_b = 2 * num_slots * alloc_p * index.heads * index.dim * 2
        hidden_est = index.heads * index.dim * 4
        inter_est = hidden_est * 3
        try:
            hidden_est = int(pipeline.layers[0].input_layernorm.weight.shape[0])
            inter_est = int(pipeline.layers[0].mlp.down_proj.weight.shape[1])
        except Exception:
            pass
        est_stage_sfx = 0
        n_loaded = max(1, len(loaded_anchors))
        for st_c in executor.stages[:stage_limit]:
            frm_n = len(getattr(st_c, "frame", None) or ())
            st_sfxs = getattr(st_c, "suffixes", None)
            if isinstance(st_sfxs, (list, tuple)):
                per_doc_sfx = frm_n + sum(len(s) for s in st_sfxs)
            elif hasattr(st_sfxs, "lengths"):
                per_doc_sfx = frm_n + int(np.sum(st_sfxs.lengths))
            else:
                per_doc_sfx = frm_n + max(32, int(getattr(st_c, "suffix_tokens", 0) or 64))
            est_stage_sfx = max(est_stage_sfx, n_loaded * max(1, per_doc_sfx))
        eff_persist_toks = min(max(1, est_stage_sfx), max_sub_batches * max_sfx)
        eff_pass_toks = min(max(1, est_stage_sfx), max_sfx)
        act_res_b = (
            eff_persist_toks * hidden_est * 4
            + eff_pass_toks * (4 * hidden_est + 5 * inter_est) * 2
        )
        return kv_store.hbm_layer_cache_budget_bytes(
            torch,
            free_vram_bytes=free_vram,
            arena_cap_bytes=arena_cap_b,
            pingpong_bytes=0 if arena_alias is not None else est_pp_b,
            activation_reserve_bytes=act_res_b if is_cuda else 0,
        )

    def _est_pp_and_stage_b(p_toks: int) -> int:
        kv_b = 2 * num_slots * p_toks * index.heads * index.dim * 2
        uncomp_l = p_toks * bytes_per_tok_layer
        g_sl = max(64 << 10, min(16 << 20, uncomp_l // 4))
        g_b = _pad4k(uncomp_l + g_sl)
        hi_b = _pad4k(p_toks * 2 * index.heads * index.dim + _ALIGN4K)
        return kv_b + num_slots * (g_b + hi_b)

    is_s3 = (
        index.root.startswith("s3://")
        or _env("QUAIL_KV_EMULATE_S3") is not None
    )
    rm = kv_store.read_model(index.root)
    rate_bps = kv_store.planned_bps(rm)
    gap_bytes = columnar_coalesce_gap_bytes(
        is_s3=is_s3, rate_bps=rate_bps, alpha_s=rm.get("alpha_s", 0.0),
        per_conn_bps=rm.get("conn_Bps"),
    )

    ssd_hit_b = 0
    tsrc = getattr(executor.kv_store, "source", None)
    if getattr(tsrc, "cache", None) is not None and hasattr(tsrc, "has_range"):
        lp0 = index.layer_paths[0]
        for rg_id in rg_to_anchors:
            off0 = int(index.offsets[0, rg_id, 0])
            sz0 = int(index.offsets[0, rg_id, 1])
            if sz0 > 0 and tsrc.has_range(lp0, off0, sz0):
                ssd_hit_b += rg_comp_bytes[rg_id]
    already_hbm_b = (
        sum(
            int(index.offsets[l_i, rg_id, 1]) + 256
            for rg_id in rg_to_anchors
            for l_i in range(index.layers)
            if hbm_cache.has(l_i, rg_id)
        )
        if hbm_cache is not None
        else 0
    )
    cold_storage_b = max(0, total_loaded_comp_b - already_hbm_b)
    is_fast_mem_tier = (
        cold_storage_b <= 0
        or (cold_storage_b > 0 and ssd_hit_b >= int(cold_storage_b * 0.85))
        or (
            index.root.startswith("/dev/shm")
            and not is_s3
            and _env("QUAIL_KV_EMULATE_GBPS") is None
        )
    )
    eff_io_bps = (
        max(float(rate_bps), 30e9)
        if is_fast_mem_tier
        else max(float(rate_bps), 1e6)
    )
    est_s0_io_s = cold_storage_b / eff_io_bps
    cf_env = _env("QUAIL_KV_COL_COHORT_FUSION")
    pipeline_cohort_stream = (
        cf_env != "0"
        and stage_limit >= 2
        and not has_early_stop
        and not has_recompute
        and is_cuda
        and len(rg_to_anchors) >= 4
        and est_s0_io_s >= 0.65
    )
    n_pipe_cohorts = min(6, max(2, len(rg_to_anchors) // 2))
    if pipeline_cohort_stream:
        # Stream 6 cohorts so Cohorts 0..4 Stage 1..K-1 GPU compute overlaps 100%
        # behind Cohorts 1..5 Stage-0 NVMe/S3 reads via `shared_s0_prefetcher`!
        stream_cohort_p = max(
            longest_rg_p, int(-(-total_p_all // n_pipe_cohorts) * 1.06)
        )
        alloc_p = min(alloc_p, stream_cohort_p)

    def _cohort_tiling_profitable(cache_budget_b: int) -> bool:
        """Cost-based decision: tile into multi-stage HBM cohorts iff I/O saved > extra group launch cost."""
        if (
            stage_limit < 2
            or has_early_stop
            or has_recompute
            or cache_budget_b <= 0
            or len(rg_to_anchors) <= 1
        ):
            return False
        if cf_env == "0":
            return False
        if pipeline_cohort_stream:
            return True
        if total_loaded_comp_b <= int(cache_budget_b * 0.94):
            return False
        if cf_env == "1" or not is_cuda or total_loaded_comp_b < (64 << 20):
            return True
        uncached_b = max(0, total_loaded_comp_b - cache_budget_b)
        downstream_mult = 0.55 * (stage_limit - 1) + (
            0.20 if stage_limit < len(executor.stages) else 0.0
        )
        saved_io_b = uncached_b * downstream_mult
        n_cohorts = max(
            2, int(-(-total_loaded_comp_b // max(1, int(cache_budget_b * 0.90))))
        )
        base_groups = max(1, int(-(-total_p_all // max(1, alloc_p)))) * stage_limit
        extra_groups = max(0, n_cohorts * stage_limit - base_groups)
        s3_ttfb_saved_s = (
            float(rm.get("alpha_s", 0.0)) * index.layers * 0.5
            if (is_s3 and not is_fast_mem_tier)
            else 0.0
        )
        io_saved_s = saved_io_b / eff_io_bps + s3_ttfb_saved_s
        extra_launch_s = extra_groups * index.layers * 0.00125
        return io_saved_s > extra_launch_s

    ext_probe_b = _calc_ext_cache_budget() if (want_hbm_cache and hbm_cache is None) else 0
    in_arena_env = _env("QUAIL_KV_COL_IN_ARENA_CACHE") == "1"
    can_use_in_arena_cache = (
        want_hbm_cache
        and (pure_col_multistage or in_arena_env)
        and hbm_cache is None
        and explicit_cache_env is None
        and arena_alias is not None
        and reserved_tail_pages == 0
        and usable_arena_b >= _est_pp_and_stage_b(longest_rg_p) + max(64 << 10, max_rg_comp_b)
        and (
            not in_arena_env
            or (
                ext_probe_b < int(total_loaded_comp_b * 1.04)
                and max(0, usable_arena_b - _est_pp_and_stage_b(longest_rg_p))
                > ext_probe_b
            )
        )
    )
    if can_use_in_arena_cache:
        # Jointly size `alloc_p` + in-arena `HBMLayerSlabCache` inside `usable_arena_b`
        # when full corpus fits OR when Cohort-Tiled Multi-Stage Fusion is profitable!
        est_free_in_arena = max(0, usable_arena_b - _est_pp_and_stage_b(alloc_p))
        if (
            not has_early_stop
            and not has_recompute
            and _est_pp_and_stage_b(alloc_p) + int(total_loaded_comp_b * 1.04) > usable_arena_b
        ):
            per_tok_joint = (
                num_slots * (2.55 * bytes_per_tok_layer) + avg_comp_per_tok * 1.06
            )
            net_b = max(0, usable_arena_b - num_slots * (20 << 20))
            target_cohort_p = max(longest_rg_p, int(net_b // max(1.0, per_tok_joint)))
            est_cohort_cache_b = max(
                est_free_in_arena, usable_arena_b - _est_pp_and_stage_b(target_cohort_p)
            )
            if _cohort_tiling_profitable(est_cohort_cache_b):
                alloc_p = min(alloc_p, target_cohort_p)
    elif want_hbm_cache and hbm_cache is None:
        cache_budget = _calc_ext_cache_budget()
        if cache_budget > 0:
            tgt_b = 0 if explicit_cache_env is not None else total_loaded_comp_b
            hbm_cache = ensure_hbm_slab_cache(
                torch, index, dev, cache_budget, target_bytes=tgt_b
            )
        if (
            hbm_cache is not None
            and _cohort_tiling_profitable(hbm_cache.budget_bytes)
        ):
            cohort_cap_p = max(
                longest_rg_p,
                int((hbm_cache.budget_bytes / max(1.0, avg_comp_per_tok)) * 1.08),
            )
            alloc_p = min(alloc_p, cohort_cap_p)

    pool = FlatPingPongPool(
        torch,
        alloc_p,
        index.heads,
        index.dim,
        dtype=dtype,
        device=dev,
        arena_alias=arena_alias,
        alias_full_arena=bool(arena_alias is not None and reserved_tail_pages == 0),
        arena_usable_bytes=usable_arena_b if can_use_in_arena_cache else 0,
        piece_bytes=index.piece_bytes,
        num_slots=num_slots,
        hbm_cache=hbm_cache,
    )
    if can_use_in_arena_cache:
        if (
            pool.unused_arena_u8 is not None
            and int(pool.unused_arena_u8.numel()) >= max(64 << 10, max_rg_comp_b)
        ):
            hbm_cache = HBMLayerSlabCache(
                torch,
                dev,
                int(pool.unused_arena_u8.numel()),
                backing_slab=pool.unused_arena_u8,
            )
            pool.hbm_cache = hbm_cache
            if in_arena_env:
                ckey = (index.root, _index_mtime_key(index), _norm_dev_str(dev))
                with _HBM_SLAB_CACHE_LOCK:
                    _HBM_SLAB_CACHES[ckey] = hbm_cache
        else:
            cache_budget = _calc_ext_cache_budget()
            if cache_budget > 0:
                tgt_b = 0 if explicit_cache_env is not None else total_loaded_comp_b
                hbm_cache = ensure_hbm_slab_cache(
                    torch, index, dev, cache_budget, target_bytes=tgt_b
                )
                pool.hbm_cache = hbm_cache
    stats.pingpong_bytes = pool.bytes_allocated
    stats.staging_aliased_bytes = pool.staging_aliased_bytes

    loaded_set = set(loaded_anchors)
    skip_fn = getattr(sched, "skip", None)
    ordered_rg_items = sorted(rg_to_anchors.items())
    all_split_survivors: list[int] = []
    peak_hbm_cache_bytes = 0
    is_profiling = kv_store.profiling()
    hbm_capacity_tiling = (
        hbm_cache is not None
        and total_loaded_comp_b > int(hbm_cache.budget_bytes * 0.95)
        and _cohort_tiling_profitable(hbm_cache.budget_bytes)
    )

    # Ephemeral per-query Host DRAM slab cache (0 GPU HBM!) for multi-stage queries
    # where `hbm_cache` does not already hold 100% of `total_loaded_comp_b` (e.g.
    # `CLORE memory_efficient` or tight-HBM multi-stage runs on NVMe/S3): prevents
    # Stage 1..K and Two-Phase Paged Stage `stage_limit` from re-reading NVMe/S3!
    host_rg_cache: HostLayerSlabCache | None = (
        getattr(executor, "_ephemeral_host_rg_cache", None)
        or _ACTIVE_QUERY_HOST_CACHE
    )
    host_cache_env = _env("QUAIL_KV_COL_HOST_CACHE")
    need_host_cache = (
        (len(executor.stages) >= 2 or _ACTIVE_QUERY_HOST_CACHE is not None)
        and host_cache_env != "0"
        and (
            not is_fast_mem_tier
            or host_cache_env == "1"
            or _ACTIVE_QUERY_HOST_CACHE is not None
        )
        and (
            hbm_cache is None
            or (
                host_rg_cache is not None
                and host_rg_cache.used_bytes > 0
                and cold_storage_b > 0
            )
            or (
                (not hbm_capacity_tiling or explicit_cache_env is not None)
                and hbm_cache.budget_bytes < int(total_loaded_comp_b * 1.02)
            )
        )
    )
    if need_host_cache and host_rg_cache is None:
        _, host_avail_b = kv_store.host_memory_info()
        host_budget_b = min(
            int(total_loaded_comp_b * 1.05) + (16 << 20),
            int(host_avail_b * 0.30),
        )
        if host_budget_b >= max(64 << 10, max_rg_comp_b):
            host_rg_cache = HostLayerSlabCache(host_budget_b, torch_mod=torch)
            executor._ephemeral_host_rg_cache = host_rg_cache
    elif host_rg_cache is not None and need_host_cache:
        executor._ephemeral_host_rg_cache = host_rg_cache
    else:
        host_rg_cache = None
    pool.host_rg_cache = host_rg_cache

    use_cohort_tiling = (
        (hbm_cache is not None and _cohort_tiling_profitable(hbm_cache.budget_bytes))
        or (pipeline_cohort_stream and host_rg_cache is not None)
    )

    def _build_specs_for_stage(anchors_j: list[int], j: int) -> list[ColumnarDocSpec]:
        stage = executor.stages[j]
        frame_ids = executor.frame_ids[j]
        specs_out: list[ColumnarDocSpec] = []
        for a in anchors_j:
            if sched.limit_reached():
                break
            if sched._stage[a] == -2:
                continue
            n_partners = sched.num_partners(a, j)
            if n_partners == 0:
                continue
            indices = sched.partner_indices(a, j, 0, n_partners)
            sufs = executor._suffixes_of(j, a).take(indices)
            read_rows = executor.read_rows[j]
            rr = (
                np.asarray(read_rows)[np.asarray(list(indices))]
                if read_rows is not None else None
            )
            extra_ids = anchor_extra_ids[a]
            extra_len = len(extra_ids) if extra_ids is not None else 0
            doc_budget = max(1, max_sfx - len(frame_ids) - extra_len)

            if int(sufs.lengths.sum()) <= doc_budget:
                specs_out.append(ColumnarDocSpec(
                    anchor=a,
                    doc_idx=anchor_to_doc[a],
                    prefix_tokens=anchor_loaded_p[a],
                    frame_ids=frame_ids,
                    suffixes=sufs,
                    partner_start=0,
                    partner_end=n_partners,
                    read_all_rows=stage.read_all_rows,
                    read_rows=rr,
                    read_mask=executor.read_masks[j],
                    extra_prefix_ids=extra_ids,
                    carried=extra_len > 0,
                ))
            else:
                p_start = 0
                while p_start < n_partners:
                    acc = 0
                    p_end = p_start
                    while p_end < n_partners:
                        ln = int(sufs.lengths[p_end])
                        if p_end > p_start and acc + ln > doc_budget:
                            break
                        acc += ln
                        p_end += 1
                    sub_sufs = sufs.take(range(p_start, p_end))
                    sub_rr = rr[p_start:p_end] if rr is not None else None
                    specs_out.append(ColumnarDocSpec(
                        anchor=a,
                        doc_idx=anchor_to_doc[a],
                        prefix_tokens=anchor_loaded_p[a],
                        frame_ids=frame_ids,
                        suffixes=sub_sufs,
                        partner_start=p_start,
                        partner_end=p_end,
                        read_all_rows=stage.read_all_rows,
                        read_rows=sub_rr,
                        read_mask=executor.read_masks[j],
                        extra_prefix_ids=extra_ids,
                        carried=(extra_len > 0 and p_start == 0),
                    ))
                    p_start = p_end
        return specs_out

    # Pending async readout queue across columnar sub-batches:
    # `[(batch, handles), ...]` drained AFTER the next batch's GPU kernels are queued!
    col_pending_readouts: deque[tuple[ColumnarMacroBatch, Any]] = deque()

    def _drain_one_col_readout() -> None:
        done_batch, handles = col_pending_readouts.popleft()
        values = executor.readouts.results(handles)
        st_j = done_batch.entries[0][0] if done_batch.entries else 0
        key = executor.readouts.group_key[st_j]
        pos = 0
        transitions = []
        for a, st, start, end, _ in done_batch.groups:
            count = end - start
            rows = values[key][pos : pos + count]
            pos += count
            transitions.extend(executor._record(a, st, start, end, rows))
        executor._decide_waiting()
        executor.progress.update(
            executor.progress.done
            + sum(end - start for _, _, start, end, _ in done_batch.groups)
            if executor.counting_answers else executor.finished
        )
        if (transitions or executor.on_answers is not None) and executor.on_chunk is not None:
            executor.on_chunk(transitions)
        executor._release_skipped()

    # Enter all `loaded_anchors` up front via `JoinAdmission._enter` so Stage-0 partner
    # callbacks are initialized and (when `use_cohort_tiling` is active) ONE continuous
    # Cross-Cohort Stage-0 `LayerPrefetcher` overlaps Cohort `c+1` NVMe/S3 reads with
    # Cohort `c`'s Stage 0..K-1 GPU compute!
    entered_by_anchor: dict[int, int] = {}
    for a in loaded_anchors:
        if sched._stage[a] == -2:
            continue
        if skip_fn is not None and skip_fn(a):
            sched._skip_queued(a)
            continue
        start_j = int(sched._starts[a])
        if not sched._page_cost[a]:
            sched._zero_cost -= 1
        settled = sched._enter(a, start_j)
        if settled is not None:
            from lore.core.types import make_settlement as Settlement
            ev = Settlement(settled, a, bool(sched._true[a][-1]))
            sched._settle_group(ev.anchor, ev.survived)
            executor._event(ev)
            continue
        entered_by_anchor[a] = int(sched._stage[a])

    if not use_cohort_tiling:
        cohorts_list = [loaded_anchors]
    else:
        cohorts_list = []
        # Reserve headroom for retained survivors in Two-Phase split-decode (`0.68`)
        # vs `0.92` in pure columnar multi-stage; bound to 4 pipeline cohorts on NVMe/S3.
        if hbm_cache is not None:
            base_cap_b = int(
                hbm_cache.budget_bytes * (0.92 if pure_col_multistage else 0.68)
            )
        elif host_rg_cache is not None:
            base_cap_b = int(host_rg_cache.budget_bytes * 0.92)
        else:
            base_cap_b = total_loaded_comp_b
        if pipeline_cohort_stream:
            stream_cap_b = max(
                max_rg_comp_b,
                int(-(-total_loaded_comp_b // n_pipe_cohorts) * 1.08),
            )
            base_cap_b = min(base_cap_b, stream_cap_b)
        static_cohort_cap_b = max(max_rg_comp_b, base_cap_b)
        c_ancs: list[int] = []
        c_b = 0
        c_p = 0
        for rg_id, ancs in ordered_rg_items:
            rg_b = rg_comp_bytes[rg_id]
            rg_p = sum(anchor_loaded_p[a] for a in ancs)
            if c_ancs and (c_b + rg_b > static_cohort_cap_b or c_p + rg_p > alloc_p):
                cohorts_list.append(c_ancs)
                c_ancs = []
                c_b = 0
                c_p = 0
            c_ancs.extend(ancs)
            c_b += rg_b
            c_p += rg_p
        if c_ancs:
            cohorts_list.append(c_ancs)

    eff_sub_batches = 1 if has_early_stop else max_sub_batches
    shared_s0_prefetcher: LayerPrefetcher | _ZeroIOPrefetcher | None = None
    prebuilt_s0_by_cohort: dict[int, tuple[list[ColumnarDocSpec], list[Any], int]] = {}
    s0_planned_hbm_rgs_by_cohort: dict[int, set[int]] = {}
    if use_cohort_tiling and len(cohorts_list) > 1:
        s0_all_plans: list[LayerReadPlan] = []
        global_s0_group = 0
        s0_all_specs: list[ColumnarDocSpec] = []
        s0_all_groups: list[Any] = []
        for c_idx, c_ancs in enumerate(cohorts_list):
            s0_ancs = [a for a in c_ancs if entered_by_anchor.get(a) == 0]
            c_specs = _build_specs_for_stage(s0_ancs, 0)
            if not c_specs:
                continue
            c_pgs = partition_prefix_groups(
                c_specs,
                max_prefix_tokens=alloc_p,
                max_suffix_tokens=max_sfx,
                max_sub_batches=eff_sub_batches,
                index=index,
            )
            c_step_offset = global_s0_group * index.layers
            c_hbm_rgs: set[int] = set()
            for pg in c_pgs:
                step_b = global_s0_group * index.layers
                for l in range(index.layers):
                    pl_s0 = build_layer_read_plan(
                        index,
                        l,
                        pg.doc_indices,
                        gap_bytes,
                        doc_prefix_limits=pg.doc_prefix_limits,
                        step_id=step_b + l,
                        hbm_cache=hbm_cache,
                        host_rg_cache=host_rg_cache,
                        tiered_source=executor.kv_store.source,
                    )
                    for rg_e in pl_s0.rg_entries:
                        if rg_e.hbm_cached:
                            c_hbm_rgs.add(int(rg_e.rg_id))
                    s0_all_plans.append(pl_s0)
                global_s0_group += 1
            s0_planned_hbm_rgs_by_cohort[c_idx] = c_hbm_rgs
            prebuilt_s0_by_cohort[c_idx] = (c_specs, c_pgs, c_step_offset)
            s0_all_specs.extend(c_specs)
            s0_all_groups.extend(c_pgs)
        if s0_all_plans:
            s0_avg_sfx = sum(
                int(sp.suffixes.lengths.sum()) + len(sp.frame_ids)
                for sp in s0_all_specs
            ) // max(1, len(s0_all_groups))
            s0_cpu_dec = kv_store.should_cpu_decode_columnar(
                index.codec_id,
                max((p.total_read_bytes for p in s0_all_plans), default=0),
                max((pg.total_prefix_tokens for pg in s0_all_groups), default=0)
                * bytes_per_tok_layer,
                s0_avg_sfx,
            )
            shared_s0_prefetcher = make_layer_prefetcher(
                torch,
                s0_all_plans,
                executor.kv_store.source,
                pinned=is_cuda,
                is_s3=is_s3,
                has_interleave=False,
                codec_id=index.codec_id,
                piece_bytes=index.piece_bytes,
                heads=index.heads,
                dim=index.dim,
                cpu_decode=s0_cpu_dec,
                alpha_s=rm.get("alpha_s", 0.0),
                host_rg_cache=host_rg_cache,
            )
    shared_s0_predecoded: dict[int, tuple[Any, Any]] = {}

    try:
        for c_idx, cohort_anchors in enumerate(cohorts_list):
            cohort_set = set(cohort_anchors)
            active_by_stage: dict[int, list[int]] = {}
            for a in cohort_anchors:
                st_init = entered_by_anchor.get(a)
                if st_init is not None and sched._stage[a] != -2:
                    active_by_stage.setdefault(st_init, []).append(a)

            for j in range(stage_limit):
                anchors_j = active_by_stage.pop(j, [])
                if not anchors_j:
                    continue

                using_shared_s0 = (
                    j == 0
                    and shared_s0_prefetcher is not None
                    and c_idx in prebuilt_s0_by_cohort
                )
                stage_ee_ctrl = None
                n_pilot_groups = 0
                pilot_captures = {}
                ee_mode = "off"
                if using_shared_s0:
                    specs, prefix_groups, group_step_offset = prebuilt_s0_by_cohort[
                        c_idx
                    ]
                    all_stage_plans = []
                    stage_prefetcher = shared_s0_prefetcher
                else:
                    specs = _build_specs_for_stage(anchors_j, j)
                    if not specs:
                        continue
                    from lore.core import early_exit as ee_mod

                    req_ee_mode = ee_mod.early_exit_mode()
                    stats.early_exit_requested_mode = req_ee_mode
                    ee_mode = req_ee_mode
                    stage_ee_ctrl: ee_mod.ColumnarEarlyExitController | None = None
                    n_pilot_groups = 0
                    pilot_captures: dict[int, list[np.ndarray]] = {}

                    natural_groups = partition_prefix_groups(
                        specs,
                        max_prefix_tokens=alloc_p,
                        max_suffix_tokens=max_sfx,
                        max_sub_batches=eff_sub_batches,
                        index=index,
                    )
                    unique_anchors = list(dict.fromkeys(sp.anchor for sp in specs))
                    min_split_docs = max(16, int(1.5 * ee_mod.early_exit_pilot_docs()))
                    can_split_pilot = (
                        req_ee_mode in ("auto", "pilot_ltt", "pilot_crc")
                        and index.layers >= 3
                        and len(specs) >= min_split_docs
                        and len(unique_anchors) >= min_split_docs
                    )
                    pil_anchors: set[int] = set()
                    pilot_groups: list[ColumnarPrefixGroup] = []
                    wave2_groups: list[ColumnarPrefixGroup] = []

                    if can_split_pilot:
                        n_pil_target = min(
                            ee_mod.early_exit_pilot_docs(), max(8, len(unique_anchors) // 3)
                        )
                        rg_to_anchors: dict[int, list[int]] = {}
                        for sp in specs:
                            rg_id = int(index.doc_rg[sp.doc_idx])
                            lst = rg_to_anchors.setdefault(rg_id, [])
                            if sp.anchor not in lst:
                                lst.append(sp.anchor)
                        sorted_rgs = sorted(rg_to_anchors.keys())

                        def _select_pilot_rgs(target_docs: int) -> set[int]:
                            if len(sorted_rgs) >= 3:
                                avg_dpr = max(1.0, len(unique_anchors) / len(sorted_rgs))
                                n_rgs = max(
                                    1, min(len(sorted_rgs) - 1, int(round(target_docs / avg_dpr)))
                                )
                                pos = np.linspace(0, len(sorted_rgs) - 1, n_rgs, dtype=int).tolist()
                                return {a for p_i in pos for a in rg_to_anchors[sorted_rgs[p_i]]}
                            p_pos = set(
                                np.linspace(0, len(unique_anchors) - 1, target_docs, dtype=int).tolist()
                            )
                            return {unique_anchors[i] for i in p_pos}

                        pil_anchors = _select_pilot_rgs(n_pil_target)
                        pilot_specs = [sp for sp in specs if sp.anchor in pil_anchors]
                        wave2_specs = [sp for sp in specs if sp.anchor not in pil_anchors]
                        pilot_groups = partition_prefix_groups(
                            pilot_specs,
                            max_prefix_tokens=alloc_p,
                            max_suffix_tokens=max_sfx,
                            max_sub_batches=eff_sub_batches,
                            index=index,
                        )
                        wave2_groups = partition_prefix_groups(
                            wave2_specs,
                            max_prefix_tokens=alloc_p,
                            max_suffix_tokens=max_sfx,
                            max_sub_batches=eff_sub_batches,
                            index=index,
                        )
                        if (
                            len(natural_groups) >= 2
                            and len(pilot_groups) == 1
                            and len(pilot_groups) + len(wave2_groups) > len(natural_groups)
                            and len(sorted_rgs) >= 4
                        ):
                            widened_target = min(
                                len(unique_anchors) * 2 // 5,
                                max(n_pil_target + 4, len(unique_anchors) // len(natural_groups)),
                            )
                            if widened_target > n_pil_target:
                                cand_pil = _select_pilot_rgs(widened_target)
                                cand_p_groups = partition_prefix_groups(
                                    [sp for sp in specs if sp.anchor in cand_pil],
                                    max_prefix_tokens=alloc_p,
                                    max_suffix_tokens=max_sfx,
                                    max_sub_batches=eff_sub_batches,
                                    index=index,
                                )
                                cand_w2_groups = partition_prefix_groups(
                                    [sp for sp in specs if sp.anchor not in cand_pil],
                                    max_prefix_tokens=alloc_p,
                                    max_suffix_tokens=max_sfx,
                                    max_sub_batches=eff_sub_batches,
                                    index=index,
                                )
                                if (
                                    len(cand_p_groups) == 1
                                    and len(cand_p_groups) + len(cand_w2_groups) <= len(natural_groups)
                                ):
                                    pil_anchors = cand_pil
                                    pilot_groups = cand_p_groups
                                    wave2_groups = cand_w2_groups

                    if req_ee_mode == "auto":
                        touched_rg_set = {int(index.doc_rg[sp.doc_idx]) for sp in specs}
                        total_p_stage = sum(int(anchor_loaded_p[a]) for a in unique_anchors)
                        total_sfx_stage = sum(
                            int(sp.suffixes.lengths.sum())
                            + len(sp.frame_ids)
                            + (len(sp.extra_prefix_ids) if sp.extra_prefix_ids is not None else 0)
                            for sp in specs
                        )
                        split_waves_cnt = (
                            (len(pilot_groups) + len(wave2_groups))
                            if can_split_pilot
                            else (len(natural_groups) + 1)
                        )
                        auto_dec = kv_store.decide_columnar_early_exit(
                            index,
                            store_dir=getattr(executor.kv_store, "load_dir", None) or index.root,
                            num_docs=len(unique_anchors),
                            pilot_docs=len(pil_anchors) if pil_anchors else ee_mod.early_exit_pilot_docs(),
                            touched_rg_ids=touched_rg_set,
                            total_prefix_tokens=total_p_stage,
                            total_suffix_tokens=total_sfx_stage,
                            natural_waves=len(natural_groups),
                            split_waves=split_waves_cnt,
                            num_checkpoints=len(ee_mod.parse_checkpoint_layers(index.layers)),
                            io_model=rm,
                        )
                        stats.early_exit_auto_decision = auto_dec
                        ee_mode = auto_dec["chosen"]

                    if ee_mode != "off" and index.layers >= 3:
                        stage_ee_ctrl = ee_mod.ColumnarEarlyExitController(
                            index.layers,
                            mode=ee_mode,
                            alpha=ee_mod.early_exit_alpha(),
                            delta=ee_mod.early_exit_delta(),
                            tau_default=ee_mod.early_exit_min_margin(),
                            readout=executor.stages[j].readout,
                        )
                        stats.early_exit_mode = ee_mode

                    if (
                        stage_ee_ctrl is not None
                        and ee_mode in ("pilot_ltt", "pilot_crc")
                        and can_split_pilot
                        and pilot_groups
                        and wave2_groups
                    ):
                        n_pilot_groups = len(pilot_groups)
                        prefix_groups = pilot_groups + wave2_groups
                        stats.early_exit_pilot_docs += len(pil_anchors)
                    else:
                        if stage_ee_ctrl is not None and ee_mode in ("pilot_ltt", "pilot_crc"):
                            stage_ee_ctrl = None
                        prefix_groups = natural_groups

                    group_step_offset = 0
                    plan_gap = 0 if stage_ee_ctrl is not None else gap_bytes
                    all_stage_plans = []
                    for g_idx, pg in enumerate(prefix_groups):
                        step_base = g_idx * index.layers
                        for l in range(index.layers):
                            all_stage_plans.append(
                                build_layer_read_plan(
                                    index,
                                    l,
                                    pg.doc_indices,
                                    plan_gap,
                                    doc_prefix_limits=pg.doc_prefix_limits,
                                    step_id=step_base + l,
                                    hbm_cache=hbm_cache,
                                    host_rg_cache=host_rg_cache,
                                    tiered_source=executor.kv_store.source,
                                )
                            )
                    avg_sfx_toks = sum(
                        int(sp.suffixes.lengths.sum()) + len(sp.frame_ids)
                        for sp in specs
                    ) // max(1, len(prefix_groups))
                    use_cpu_dec = kv_store.should_cpu_decode_columnar(
                        index.codec_id,
                        max((p.total_read_bytes for p in all_stage_plans), default=0),
                        max((pg.total_prefix_tokens for pg in prefix_groups), default=0)
                        * bytes_per_tok_layer,
                        avg_sfx_toks,
                    )
                    stage_pause_steps: set[int] = set()
                    if stage_ee_ctrl is not None:
                        start_ee_grp = n_pilot_groups if ee_mode in ("pilot_ltt", "pilot_crc") else 0
                        pause_off = 2 if is_s3 else 1
                        for g_i in range(start_ee_grp, len(prefix_groups)):
                            sb_g = g_i * index.layers
                            for ck in stage_ee_ctrl.checkpoints:
                                if ck + pause_off < index.layers:
                                    stage_pause_steps.add(sb_g + ck + pause_off)
                    stage_prefetcher = make_layer_prefetcher(
                        torch,
                        all_stage_plans,
                        executor.kv_store.source,
                        pinned=is_cuda,
                        is_s3=is_s3,
                        has_interleave=(
                            interleave_step is not None and bool(sched.pending)
                        ),
                        codec_id=index.codec_id,
                        piece_bytes=index.piece_bytes,
                        heads=index.heads,
                        dim=index.dim,
                        cpu_decode=use_cpu_dec,
                        alpha_s=rm.get("alpha_s", 0.0),
                        host_rg_cache=host_rg_cache,
                        pause_steps=stage_pause_steps or None,
                    )

                try:
                    # Pre-pack Prefix Group 0 while Layer 0 starts prefetching in background!
                    packed_cache: dict[int, list[ColumnarMacroBatch]] = {}

                    def _pack_group(g_i: int) -> list[ColumnarMacroBatch]:
                        if g_i in packed_cache:
                            return packed_cache[g_i]
                        pg_i = prefix_groups[g_i]
                        t_p0 = time.perf_counter()
                        layout = (pg_i.doc_indices, pg_i.doc_prefix_limits)
                        sbs = [
                            pack_columnar_batch(
                                torch,
                                sub_docs,
                                j,
                                dev,
                                shared_prefix_layout=layout,
                                pack_slot=(g_i + s_i) & 1,
                            )
                            for s_i, sub_docs in enumerate(pg_i.sub_batches)
                        ]
                        p_dt = time.perf_counter() - t_p0
                        stats.pack_s += p_dt
                        executor.pack_s += p_dt
                        packed_cache[g_i] = sbs
                        return sbs

                    shared_predecoded: dict[int, tuple[Any, Any]] = (
                        shared_s0_predecoded if using_shared_s0 else {}
                    )
                    demoted_from_g = len(prefix_groups)
                    live_rebalance = kv_store.fallback_mode() >= 1 and kv_store.calibrated()

                    for g_idx, pg in enumerate(prefix_groups):
                        if g_idx >= demoted_from_g:
                            break
                        cur_step_base = group_step_offset + g_idx * index.layers
                        if has_early_stop:
                            while col_pending_readouts:
                                _drain_one_col_readout()
                            if sched.limit_reached():
                                stage_prefetcher.cancel_from_step(cur_step_base)
                                break

                        if executor._first_pass_at is None:
                            executor._first_pass_at = time.perf_counter()
                            if executor.kv_store is not None:
                                executor.kv_store.startup_s = (
                                    executor._first_pass_at - executor._created_at
                                )
                                executor.kv_store.startup_documents = len(
                                    executor.prefix_lengths
                                )

                        t_launch0 = time.perf_counter()
                        packed_sbs = _pack_group(g_idx)
                        packed_cache.pop(g_idx, None)

                        for sb in packed_sbs:
                            for a, st, _start, end, _ in sb.groups:
                                sched._launch(a, st, end)

                        e0 = e1 = None
                        if executor.gpu_timing and is_cuda:
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                        prof_began = prof_ended = None
                        if is_profiling and is_cuda:
                            prof_began = torch.cuda.Event(enable_timing=True)
                            prof_ended = torch.cuda.Event(enable_timing=True)
                            prof_began.record()

                        # Bound GPU pre-decode strictly to the current stage/cohort's
                        # prefix groups (`group_step_offset .. group_step_offset + demoted_from_g * L`)
                        # so Cohort `c+1` Stage-0 Layer 0 never overwrites `pool.k_slots[0]`
                        # ahead of Cohort `c` Stage 1..K-1, while `shared_s0_prefetcher`
                        # still prefetches Cohort `c+1` into pinned host RAM in background!
                        next_lim = (
                            group_step_offset
                            + min(demoted_from_g, g_idx + 2) * index.layers
                            if (not has_early_stop and g_idx + 1 < demoted_from_g)
                            else cur_step_base + index.layers
                        )
                        is_pilot_grp = (
                            stage_ee_ctrl is not None
                            and n_pilot_groups > 0
                            and g_idx < n_pilot_groups
                        )
                        cap_layers = (
                            list(stage_ee_ctrl.checkpoints) + [index.layers - 1]
                            if is_pilot_grp
                            else None
                        )
                        active_ee = (
                            stage_ee_ctrl
                            if (stage_ee_ctrl is not None and stage_ee_ctrl.is_calibrated and not is_pilot_grp)
                            else None
                        )
                        normed_list = execute_columnar_prefix_group(
                            torch,
                            pipeline,
                            packed_sbs,
                            index,
                            stage_prefetcher,
                            cur_step_base,
                            pool,
                            stats=stats,
                            interleave_fn=interleave_step,
                            gpu_until_fn=lambda: executor._gpu_until,
                            planned_bps=rate_bps,
                            record_profile=is_profiling,
                            early_exiter=active_ee,
                            pilot_capture_layers=cap_layers,
                            pilot_capture_out=pilot_captures if is_pilot_grp else None,
                            gap_bytes=gap_bytes,
                            predecoded_steps=shared_predecoded,
                            next_group_step_limit=cur_step_base + index.layers if stage_ee_ctrl is not None else next_lim,
                        )
                        if is_pilot_grp and (g_idx + 1 == n_pilot_groups) and stage_ee_ctrl is not None:
                            final_l = index.layers - 1
                            if final_l in pilot_captures:
                                h_final_all = np.concatenate(pilot_captures[final_l], axis=0)
                                ckpt_dict = {
                                    ck: np.concatenate(pilot_captures[ck], axis=0)
                                    for ck in stage_ee_ctrl.checkpoints
                                    if ck in pilot_captures
                                }
                                stage_ee_ctrl.calibrate_from_pilot(ckpt_dict, h_final_all)
                                stats.early_exit_thresholds = dict(stage_ee_ctrl.thresholds)
                                pilot_captures.clear()

                        group_tokens = sum(sb.num_tokens for sb in packed_sbs)
                        if is_cuda:
                            host_dt = time.perf_counter() - t_launch0
                            executor._pass_host.append(host_dt)
                            now = time.perf_counter()
                            executor._gpu_until = (
                                max(now, executor._gpu_until)
                                + group_tokens * executor._token_s
                            )
                        if prof_began is not None and prof_ended is not None:
                            prof_ended.record()
                            group_pairs = sum(
                                _attention_pairs_of_batch(sb) for sb in packed_sbs
                            )
                            executor._timed_passes.append(
                                (group_tokens, group_pairs, prof_began, prof_ended)
                            )
                            if hasattr(executor, "_timed_pass_clean"):
                                executor._timed_pass_clean.append(True)
                        if e0 is not None and e1 is not None:
                            e1.record()
                            executor.spans.append(({j: group_tokens}, group_tokens, e0, e1))

                        executor.tokens += group_tokens
                        executor.pass_rows.append(group_tokens)
                        executor.pass_started.append(t_launch0)
                        executor.pass_decode_alone.append(False)
                        executor.pass_queued.append(bool(sched.pending))
                        executor.pass_work["passes"] += 1
                        executor.pass_work["prefill_tokens"] += group_tokens

                        # Live intra-query Prefix-Group hysteresis demotion on storage slowdown:
                        # if observed goodput < 65% of planned and an unstarted trailing group's
                        # remaining I/O exceeds its GPU recompute time + deadband, demote it!
                        if (
                            live_rebalance
                            and j == 0
                            and not use_cohort_tiling
                            and g_idx + 1 < demoted_from_g
                            and stage_prefetcher.read_bytes >= (32 << 20)
                        ):
                            obs_bps = stage_prefetcher.observed_bps(rate_bps)
                            if obs_bps < 0.65 * max(rate_bps, 1.0):
                                tail_g = demoted_from_g - 1
                                tail_step0 = tail_g * index.layers
                                with stage_prefetcher.cv:
                                    tail_unstarted = (
                                        stage_prefetcher._next_plan <= tail_step0
                                        and tail_step0 not in stage_prefetcher.ready
                                        and tail_step0 not in shared_predecoded
                                    )
                                if tail_unstarted:
                                    tail_pg = prefix_groups[tail_g]
                                    tail_io_b = sum(
                                        p.total_read_bytes
                                        for p in all_stage_plans[
                                            tail_step0 : tail_step0 + index.layers
                                        ]
                                    )
                                    tail_io_s = tail_io_b / max(obs_bps, 1.0)
                                    tail_ancs = sorted(
                                        {
                                            sp.anchor
                                            for sb_specs in tail_pg.sub_batches
                                            for sp in sb_specs
                                        }
                                    )
                                    tail_pref_s = sum(
                                        kv_store.prefill_seconds(
                                            executor.prefix_lengths[a]
                                        )
                                        for a in tail_ancs
                                    )
                                    queued_s = max(
                                        0.0, executor._gpu_until - time.perf_counter()
                                    )
                                    if tail_io_s > queued_s + tail_pref_s * 1.15 + 0.05:
                                        demoted_from_g = tail_g
                                        stage_prefetcher.cancel_from_step(tail_step0)
                                        packed_cache.pop(tail_g, None)
                                        for a in tail_ancs:
                                            loaded_set.discard(a)
                                            cohort_set.discard(a)
                                            executor.from_store.discard(a)
                                            sched._stage[a] = -1
                                            sched._carried[a] = sched.prefix[a]
                                            if sched._page_cost[a] == 0:
                                                sched._page_cost[a] = arena.page_cost(
                                                    executor.prefix_lengths[a]
                                                    + int(executor.capacity_extra)
                                                )
                                                sched._zero_cost = max(
                                                    0, sched._zero_cost - 1
                                                )
                                            sched.pending.append(a)
                                        stats.demoted_groups += 1
                                        stats.demoted_documents += len(tail_ancs)
                                        executor.kv_store.early_fallback_documents += len(
                                            tail_ancs
                                        )

                        if g_idx + 1 < demoted_from_g and not has_early_stop:
                            _pack_group(g_idx + 1)

                        # 2) Drain PREVIOUS group's completed async readouts (`g_idx - 1`)
                        #    and any interleaved recompute readouts in launch order!
                        while executor.outstanding:
                            executor._report_next()
                        while col_pending_readouts:
                            _drain_one_col_readout()

                        # 3) Submit `g_idx`'s readouts asynchronously (do NOT block GPU here
                        #    when another group `g_idx + 1` is ready to run!)
                        for sb, normed in zip(packed_sbs, normed_list):
                            handles = executor.readouts.submit(
                                normed, sb.entries, sb.rows_per_answer
                            )
                            col_pending_readouts.append((sb, handles))

                    # Drain the final Prefix Group's readouts at the end of Stage `j`
                    while executor.outstanding:
                        executor._report_next()
                    while col_pending_readouts:
                        _drain_one_col_readout()

                    if not using_shared_s0:
                        stats.loaded_bytes += stage_prefetcher.read_bytes
                        stats.gap_bytes += stage_prefetcher.gap_bytes
                        stats.range_gets += stage_prefetcher.range_gets
                        stats.layer_read_s += stage_prefetcher.read_s
                        stats.cpu_decode_s += stage_prefetcher.cpu_decode_s
                        stats.slot_wait_s += stage_prefetcher.slot_wait_s

                        if (is_profiling and stage_prefetcher.rate is None
                                and not _env("QUAIL_KV_EMULATE_S3")
                                and stage_prefetcher.first_read_started is not None
                                and stage_prefetcher.finished_at is not None):
                            kv_store.record_reader_rate(
                                stage_prefetcher.read_bytes,
                                stage_prefetcher.finished_at - stage_prefetcher.first_read_started,
                            )
                finally:
                    if not using_shared_s0:
                        stage_prefetcher.close()

                if j + 1 < stage_limit:
                    kept_ready = deque()
                    while sched.ready:
                        a = sched.ready.popleft()
                        if a in cohort_set:
                            next_j = int(sched._stage[a])
                            if next_j >= 0:
                                active_by_stage.setdefault(next_j, []).append(a)
                        else:
                            kept_ready.append(a)
                    sched.ready = kept_ready
                elif stage_limit < len(executor.stages):
                    # Two-Phase Split-Stage Handoff: collect surviving loaded anchors that
                    # advanced to `stage >= stage_limit` (`MapDecoder` / downstream stages)
                    # so `StageExecutor` restores ONLY the surviving subset into `KVArena`!
                    kept_ready = deque()
                    while sched.ready:
                        a = sched.ready.popleft()
                        if a in cohort_set and int(sched._stage[a]) >= stage_limit:
                            all_split_survivors.append(a)
                        else:
                            kept_ready.append(a)
                    sched.ready = kept_ready

            if hbm_cache is not None:
                peak_hbm_cache_bytes = max(peak_hbm_cache_bytes, hbm_cache.used_bytes)
            if use_cohort_tiling and (c_idx + 1) < len(cohorts_list):
                future_planned_rgs: set[int] = set()
                for f_idx in range(c_idx + 1, len(cohorts_list)):
                    future_planned_rgs |= s0_planned_hbm_rgs_by_cohort.get(
                        f_idx, set()
                    )
                if (
                    hbm_cache is not None
                    and explicit_cache_env is None
                    and total_loaded_comp_b > int(hbm_cache.budget_bytes * 0.95)
                ):
                    if (
                        is_cuda
                        and pool.h2d_stream is not None
                        and pool.restore_stream is not None
                    ):
                        pool.h2d_stream.wait_stream(pool.restore_stream)
                    if pure_col_multistage:
                        hbm_cache.retain_rgs(future_planned_rgs)
                    else:
                        surv_rgs = {
                            int(index.doc_rg[anchor_to_doc[a]])
                            for a in all_split_survivors
                        }
                        hbm_cache.retain_rgs(surv_rgs | future_planned_rgs)
                elif (
                    host_rg_cache is not None
                    and host_rg_cache is not _ACTIVE_QUERY_HOST_CACHE
                ):
                    # Recycle finished cohort's non-surviving 64 MiB chunks back into
                    # `host_rg_cache._free_chunks` so active Host DRAM footprint stays ~1 cohort!
                    cohort_rgs = {
                        int(index.doc_rg[anchor_to_doc[a]]) for a in cohort_anchors
                    }
                    surv_rgs = {
                        int(index.doc_rg[anchor_to_doc[a]])
                        for a in all_split_survivors
                    }
                    host_rg_cache.evict_rgs(cohort_rgs - surv_rgs)

        if stage_limit < len(executor.stages):
            executor._split_decode_survivors = all_split_survivors
    finally:
        if shared_s0_prefetcher is not None:
            shared_s0_prefetcher.close()
            stats.loaded_bytes += shared_s0_prefetcher.read_bytes
            stats.gap_bytes += shared_s0_prefetcher.gap_bytes
            stats.range_gets += shared_s0_prefetcher.range_gets
            stats.layer_read_s += shared_s0_prefetcher.read_s
            stats.cpu_decode_s += shared_s0_prefetcher.cpu_decode_s
            stats.slot_wait_s += shared_s0_prefetcher.slot_wait_s
        stats.hbm_cache_hits = pool.hbm_cache_hits
        stats.hbm_cache_bytes = max(
            peak_hbm_cache_bytes,
            hbm_cache.used_bytes if hbm_cache is not None else 0,
        )
        # Return any reserved tail pages back to `KVArena` without `empty_cache()`!
        if reserved_tail_pages > 0:
            total_pages = arena.num_pages
            owned_set = set()
            for pages_list in arena.accounting.owned.values():
                owned_set.update(pages_list)
            current_free = set(arena.accounting.free)
            for p_id in range(total_pages - reserved_tail_pages, total_pages):
                if p_id not in owned_set and p_id not in current_free:
                    arena.accounting.free.append(p_id)

        if is_profiling and is_cuda and pool._timed_decodes:
            torch.cuda.synchronize(dev)
            kv_store.record_measurements([], pool.drain_timed_decodes())

    return stats


# =============================================================================
# Async Pass-1 Online `QCOL2` Write-Through & Concurrent O(L) S3 Uploader
# =============================================================================
_COL_WT_LOCK = threading.Lock()
_COL_WT_SPOOLERS: dict[str, ColumnarWriteThroughSpooler] = {}
_COL_WT_D2H_STREAMS: dict[tuple[str, int], Any] = {}


def columnar_dump_enabled(dump_to: str | None = None) -> bool:
    """Return True when Pass-1 Write-Through / `QUAIL_KV_DUMP` targets native `QCOL2`."""
    fmt = (_env("QUAIL_KV_DUMP_FORMAT") or "").strip().lower()
    if fmt in ("qcol", "qcol2", "columnar", "clore"):
        return True
    if _env("QUAIL_KV_WRITE_THROUGH_QCOL2") == "1" or _env("QUAIL_KV_COLUMNAR_DUMP") == "1":
        return True
    if dump_to:
        clean = dump_to.rstrip("/")
        if clean.endswith(".qcol") or clean.endswith(".qcol2"):
            return True
    return False


class ColumnarWriteThroughSpooler:
    """Zero-ETL Pass-1 Online `QCOL2` Write-Through Spooler & `O(L)` S3 Uploader.

    Adapts LORE's Pass-1 Write-Through (`a2990bb7`) natively to CLORE's columnar
    `QCOL2` layout:
      1. GPU compute thread performs only a sub-millisecond gather + stream-ordered
         async D2H DMA copy (`record_stream` + `d2h_event`) with zero synchronous
         compression or file-write stalls.
      2. Background host worker synchronizes `d2h_event`, packs completed Row-Groups
         on the fly into 4 KiB-aligned `layer_00..{L-1}.qcol` slabs, and immediately
         frees per-document host RAM (`O(rg_tokens)` bounded host memory).
      3. On `flush()`, atomically writes `offsets.npy` + `manifest.json` and uploads
         ONLY `L + 2` objects (`38` S3 PUTs on 36-layer 8B vs. `2N = 16,116` S3 PUTs
         in document-major `.qkv` Write-Through!) concurrently to S3.
    """

    def __init__(
        self,
        torch_mod: Any,
        *,
        target_id: str,
        local_dir: str | None,
        s3_url: str | None,
        model: str | None,
        codec: str,
        layers: int,
        heads: int,
        dim: int,
        rg_tokens: int | None = None,
        align_bytes: int = _ALIGN4K,
    ):
        import queue
        import shutil
        import tempfile

        self.torch = torch_mod
        self.target_id = target_id
        self.s3_url = s3_url
        self._owns_tmp_dir = local_dir is None
        self.dst_dir = (
            local_dir
            if local_dir is not None
            else tempfile.mkdtemp(prefix="clore_wt_qcol2_")
        )
        os.makedirs(self.dst_dir, exist_ok=True)
        self._shutil = shutil
        self.builder = ColumnarStoreBuilder(
            self.dst_dir,
            model=model,
            codec=codec,
            layers=layers,
            heads=heads,
            dim=dim,
            rg_tokens=rg_tokens,
            align_bytes=align_bytes,
        )
        self.layers = int(layers)
        self.heads = int(heads)
        self.dim = int(dim)
        self.codec = codec
        self.rg_tokens = self.builder.rg_tokens
        self.layer_files = [_layer_filename(l) for l in range(self.layers)]

        # Pre-load existing keys if resuming/skipping an already-materialized store
        self._existing_keys: set[str] = set()
        m_path = os.path.join(self.dst_dir, MANIFEST_FILE)
        if os.path.isfile(m_path):
            with contextlib.suppress(Exception), open(m_path, encoding="utf-8") as mf:
                m_obj = json.load(mf)
                if m_obj.get("format") in SUPPORTED_FORMATS:
                    self._existing_keys.update(m_obj.get("keys") or ())

        self._claim_lock = threading.Lock()
        self._claimed: set[str] = set(self._existing_keys)
        rg_raw_bytes = (
            int(self.rg_tokens) * self.layers * 2 * self.heads * self.dim * 2
        )
        self._max_inflight_bytes = max(
            64 << 20, 2 * rg_raw_bytes, kv_store.async_dump_max_bytes()
        )
        self._inflight_bytes = 0
        self._pressure_flush = False
        self._space_cv = threading.Condition(self._claim_lock)

        self._q: queue.Queue = queue.Queue()
        self._handles: list[Any] | None = None
        self._cursors = [0] * self.layers
        self._keys: list[str] = []
        self._tokens: list[int] = []
        self._rg_doc_offsets: list[int] = [0]
        self._rg_tokens_list: list[int] = []
        self._rg_offsets: list[np.ndarray] = []  # list of [L, 4] uint64 per RG
        self._pending: list[tuple[str, int, Any, int]] = []
        self._pending_tokens = 0
        self._error: BaseException | None = None

        # Streaming Pass-1 S3 Multipart / Chunk Upload state (overlaps S3 egress with GPU prefill!)
        self._s3_part_min_bytes = 5 << 20  # 5 MiB (AWS S3 Multipart Upload minimum part size)
        self._s3_layer_bufs: list[bytearray] = [bytearray() for _ in range(self.layers)]
        self._s3_mpu_ids: dict[int, str] = {}
        self._s3_mpu_parts: dict[int, list[dict[str, Any]]] = {
            l: [] for l in range(self.layers)
        }
        self._s3_next_part_num: list[int] = [1] * self.layers
        self._s3_streamed_layers: set[int] = set()
        self._s3_stream_futs: list[concurrent.futures.Future] = []
        self._s3_stream_lock = threading.Lock()
        self._s3_stream_pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=min(16, max(2, self.layers)),
                thread_name_prefix="clore-s3-mpu",
            )
            if self.s3_url
            else None
        )
        self._enc_pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=min(16, max(2, os.cpu_count() or 8)),
                thread_name_prefix="clore-rg-enc",
            )
            if codec in ("bf16zc", "bf16")
            else None
        )

        # Telemetry accumulated for `KVStore.flush_dumps()`
        self.dumped_documents = 0
        self.dumped_bytes = 0
        self.async_write_s = 0.0
        self.wait_s = 0.0
        self.s3_uploaded_documents = 0
        self.s3_uploaded_bytes = 0
        self.s3_upload_s = 0.0

        self._worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self._worker_loop,),
            name="clore-qcol2-wt",
            daemon=True,
        )
        self._worker.start()

    def _ensure_handles(self) -> list[Any]:
        if self._handles is None:
            self._handles = [
                open(os.path.join(self.dst_dir, fn + ".tmp"), "wb")
                for fn in self.layer_files
            ]
        return self._handles

    def try_claim(self, key_hex: str, est_bytes: int) -> float:
        """Atomically claim `key_hex` and apply deadlock-free backpressure; returns wait_s (-1 if dup)."""
        t_w0 = time.perf_counter()
        with self._space_cv:
            if key_hex in self._claimed:
                return -1.0
            while (
                self._inflight_bytes > 0
                and (self._inflight_bytes + est_bytes) > self._max_inflight_bytes
                and self._error is None
            ):
                self._pressure_flush = True
                self._space_cv.wait(timeout=0.02)
            self._claimed.add(key_hex)
            self._inflight_bytes += est_bytes
        return time.perf_counter() - t_w0

    def release_aborted_claim(self, key_hex: str, est_bytes: int) -> None:
        with self._space_cv:
            self._claimed.discard(key_hex)
            self._inflight_bytes = max(0, self._inflight_bytes - est_bytes)
            self._space_cv.notify_all()

    def enqueue(
        self,
        key_hex: str,
        num_tokens: int,
        host_kv: Any,
        d2h_event: Any,
        est_bytes: int,
    ) -> None:
        if self._error is not None:
            raise RuntimeError("ColumnarWriteThroughSpooler worker failed") from self._error
        self._q.put((key_hex, int(num_tokens), host_kv, d2h_event, int(est_bytes)))

    def _flush_pending_rgs(self, *, final: bool) -> None:
        if not self._pending:
            return
        t0 = time.perf_counter()
        # Sort pending window descending by token length so RGs stay length-ordered
        self._pending.sort(key=lambda x: (-x[1], x[0]))
        handles = self._ensure_handles()

        idx = 0
        n_pend = len(self._pending)
        released_bytes = 0
        while idx < n_pend:
            # Greedily pack one RG up to `self.rg_tokens` (always >= 1 doc)
            g_end = idx + 1
            g_toks = self._pending[idx][1]
            while g_end < n_pend and (g_toks + self._pending[g_end][1]) <= self.rg_tokens:
                g_toks += self._pending[g_end][1]
                g_end += 1
            if not final and g_toks < self.rg_tokens and g_end == n_pend:
                # Keep partial tail RG open until more documents arrive or `final=True`
                break

            group = self._pending[idx:g_end]
            rg_off_mat = np.zeros((self.layers, 4), dtype=np.uint64)
            rg_written_bytes = 0

            def _prep_and_encode_layer(l_idx: int) -> tuple[int, bytes, int, int]:
                if len(group) == 1:
                    lkv = group[0][2][l_idx : l_idx + 1].contiguous()
                else:
                    lkv = self.torch.cat(
                        [item[2][l_idx : l_idx + 1] for item in group], dim=2
                    ).contiguous()
                pl, (hb, lb) = _encode_layer_rg(
                    self.torch, lkv, self.codec, self.builder.piece_bytes
                )
                return l_idx, pl, hb, lb

            if self._enc_pool is not None:
                enc_results = list(
                    self._enc_pool.map(_prep_and_encode_layer, range(self.layers))
                )
            else:
                enc_results = [
                    _prep_and_encode_layer(l_idx) for l_idx in range(self.layers)
                ]

            for l, payload, hi_b, lo_b in enc_results:
                off = self._cursors[l]
                size = len(payload)
                padded = self.builder._pad(size)
                pad_bytes = b"\0" * (padded - size) if padded > size else b""
                handles[l].write(payload)
                if pad_bytes:
                    handles[l].write(pad_bytes)
                rg_off_mat[l] = (off, size, hi_b, lo_b)
                self._cursors[l] = off + padded
                rg_written_bytes += padded
                if self.s3_url and self._s3_stream_pool is not None:
                    buf_l = self._s3_layer_bufs[l]
                    buf_l.extend(payload)
                    if pad_bytes:
                        buf_l.extend(pad_bytes)
                    if len(buf_l) >= self._s3_part_min_bytes:
                        chunk_bytes = bytes(buf_l)
                        buf_l.clear()
                        p_num = self._s3_next_part_num[l]
                        self._s3_next_part_num[l] = p_num + 1
                        self._s3_streamed_layers.add(l)
                        self._s3_stream_futs.append(
                            self._s3_stream_pool.submit(
                                self._upload_layer_part, l, p_num, chunk_bytes
                            )
                        )

            for k_hex, p_len, _hkv, e_b in group:
                self._keys.append(k_hex)
                self._tokens.append(p_len)
                released_bytes += e_b
            self._rg_doc_offsets.append(len(self._keys))
            self._rg_tokens_list.append(g_toks)
            self._rg_offsets.append(rg_off_mat)
            self.dumped_documents += len(group)
            self.dumped_bytes += rg_written_bytes
            idx = g_end

        if idx > 0:
            del self._pending[:idx]
            self._pending_tokens = sum(x[1] for x in self._pending)
            with self._space_cv:
                self._inflight_bytes = max(0, self._inflight_bytes - released_bytes)
                self._space_cv.notify_all()
        self.async_write_s += time.perf_counter() - t0

    def _worker_loop(self) -> None:
        try:
            while True:
                try:
                    item = self._q.get(timeout=0.02)
                except queue.Empty:
                    if self._pressure_flush and self._pending:
                        with self._space_cv:
                            self._pressure_flush = False
                        self._flush_pending_rgs(final=True)
                    continue
                if item is None:
                    self._flush_pending_rgs(final=True)
                    return
                key_hex, p_len, host_kv, d2h_ev, est_b = item
                if d2h_ev is not None and hasattr(d2h_ev, "synchronize"):
                    d2h_ev.synchronize()
                self._pending.append((key_hex, p_len, host_kv, est_b))
                self._pending_tokens += p_len
                if self._pending_tokens >= self.rg_tokens or (
                    self._pressure_flush and self._q.empty()
                ):
                    with self._space_cv:
                        should_force = self._pressure_flush and self._q.empty()
                        if should_force:
                            self._pressure_flush = False
                    self._flush_pending_rgs(final=should_force)
        except BaseException as exc:
            self._error = exc
            with self._space_cv:
                self._space_cv.notify_all()

    def _s3_bucket_and_key(self, rel_fn: str) -> tuple[str, str]:
        assert self.s3_url is not None
        rest = self.s3_url[5:] if self.s3_url.startswith("s3://") else self.s3_url
        bkt, _, pfx = rest.partition("/")
        key = f"{pfx.rstrip('/')}/{rel_fn}" if pfx.strip("/") else rel_fn
        return bkt, key

    def _upload_layer_part(self, layer_idx: int, part_num: int, chunk: bytes) -> int:
        """Upload one >=8 MiB Row-Group part concurrently with Pass-1 GPU prefill."""
        assert self.s3_url is not None
        rel_fn = self.layer_files[layer_idx]
        up_fn = kv_store._upload_dump_object_to_s3
        # Support instrumented benchmark uploaders with `.upload_part`
        bound_self = getattr(up_fn, "__self__", None)
        if bound_self is not None and hasattr(bound_self, "upload_part"):
            return int(bound_self.upload_part(self.s3_url, rel_fn, part_num, chunk))
        # Real AWS S3 Multipart Upload via boto3
        import boto3

        bkt, key = self._s3_bucket_and_key(rel_fn)
        s3c = boto3.client(
            "s3", region_name=_env("QUAIL_KV_S3_REGION") or None
        )
        with self._s3_stream_lock:
            mpu_id = self._s3_mpu_ids.get(layer_idx)
            if mpu_id is None:
                resp = s3c.create_multipart_upload(Bucket=bkt, Key=key)
                mpu_id = resp["UploadId"]
                self._s3_mpu_ids[layer_idx] = mpu_id
        part_resp = s3c.upload_part(
            Bucket=bkt,
            Key=key,
            UploadId=mpu_id,
            PartNumber=part_num,
            Body=chunk,
        )
        with self._s3_stream_lock:
            self._s3_mpu_parts[layer_idx].append(
                {"PartNumber": part_num, "ETag": part_resp["ETag"]}
            )
        return len(chunk)

    def _complete_streamed_layer(self, layer_idx: int) -> int:
        """Flush final tail part (<8 MiB allowed on last part) and commit Multipart Upload."""
        assert self.s3_url is not None
        rel_fn = self.layer_files[layer_idx]
        tail = bytes(self._s3_layer_bufs[layer_idx])
        self._s3_layer_bufs[layer_idx].clear()
        added = 0
        if tail:
            p_num = self._s3_next_part_num[layer_idx]
            self._s3_next_part_num[layer_idx] = p_num + 1
            added += self._upload_layer_part(layer_idx, p_num, tail)
        up_fn = kv_store._upload_dump_object_to_s3
        bound_self = getattr(up_fn, "__self__", None)
        if bound_self is not None and hasattr(bound_self, "complete_multipart"):
            bound_self.complete_multipart(self.s3_url, rel_fn)
            return added
        mpu_id = self._s3_mpu_ids.get(layer_idx)
        if mpu_id is not None:
            import boto3

            bkt, key = self._s3_bucket_and_key(rel_fn)
            s3c = boto3.client(
                "s3", region_name=_env("QUAIL_KV_S3_REGION") or None
            )
            parts = sorted(
                self._s3_mpu_parts[layer_idx], key=lambda x: x["PartNumber"]
            )
            s3c.complete_multipart_upload(
                Bucket=bkt,
                Key=key,
                UploadId=mpu_id,
                MultipartUpload={"Parts": parts},
            )
        return added

    def abort(self) -> None:
        """Release writer resources without publishing a partial manifest."""
        self._q.put(None)
        self._worker.join()
        for pool in (self._enc_pool, self._s3_stream_pool):
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        for fh in self._handles or ():
            fh.close()
            with contextlib.suppress(FileNotFoundError):
                os.unlink(fh.name)
        if self._owns_tmp_dir:
            self._shutil.rmtree(self.dst_dir, ignore_errors=True)

    def finalize_and_upload(self) -> dict[str, Any]:
        """Drain background queue, atomically seal `QCOL2` files, and upload `O(L)` S3 objects."""
        t_wait0 = time.perf_counter()
        self._q.put(None)
        self._worker.join()
        if self._enc_pool is not None:
            self._enc_pool.shutdown(wait=True)
            self._enc_pool = None
        self.wait_s += time.perf_counter() - t_wait0
        if self._error is not None:
            if self._s3_stream_pool is not None:
                self._s3_stream_pool.shutdown(wait=False)
            if self._handles is not None:
                for fh in self._handles:
                    with contextlib.suppress(Exception):
                        fh.close()
            raise RuntimeError("ColumnarWriteThroughSpooler failed") from self._error

        written_docs = len(self._keys)
        if written_docs == 0 or self._handles is None:
            if self._s3_stream_pool is not None:
                self._s3_stream_pool.shutdown(wait=False)
            if self._owns_tmp_dir:
                self._shutil.rmtree(self.dst_dir, ignore_errors=True)
            return {
                "dumped_documents": 0,
                "dumped_bytes": 0,
                "async_write_s": self.async_write_s,
                "wait_s": self.wait_s,
                "s3_uploaded_documents": 0,
                "s3_uploaded_bytes": 0,
                "s3_upload_s": 0.0,
                "s3_put_requests": 0,
            }

        t_seal0 = time.perf_counter()
        in_ram = self.dst_dir.startswith("/dev/shm")
        try:
            for fh in self._handles:
                fh.flush()
                if not in_ram and _env("QUAIL_KV_DUMP_FSYNC") != "0":
                    os.fsync(fh.fileno())
        finally:
            for fh in self._handles:
                fh.close()
            self._handles = None

        for fn in self.layer_files:
            os.replace(
                os.path.join(self.dst_dir, fn + ".tmp"),
                os.path.join(self.dst_dir, fn),
            )

        n_rgs = len(self._rg_tokens_list)
        offsets = np.stack(self._rg_offsets, axis=1) if n_rgs > 0 else np.zeros((self.layers, 0, 4), dtype=np.uint64)
        self.builder._write_metadata(
            self._keys,
            self._tokens,
            offsets,
            self.layer_files,
            self._rg_doc_offsets,
            self._rg_tokens_list,
        )
        # Invalidate `_INDEX_CACHE` for `self.dst_dir` so Pass-2 immediately sees new QCOL2
        with contextlib.suppress(Exception):
            m_mtime = os.stat(os.path.join(self.dst_dir, MANIFEST_FILE)).st_mtime_ns
            for k_c in [k for k in _INDEX_CACHE if k[0] == self.dst_dir and k[1] != m_mtime]:
                _INDEX_CACHE.pop(k_c, None)
        self.async_write_s += time.perf_counter() - t_seal0

        s3_puts = 0
        if self.s3_url:
            t_s3 = time.perf_counter()
            uploaded_b = 0
            for fut_s in self._s3_stream_futs:
                uploaded_b += int(fut_s.result())
            assert self._s3_stream_pool is not None
            rem_futs: list[concurrent.futures.Future] = []
            for l_i, rel_fn in enumerate(self.layer_files):
                if l_i in self._s3_streamed_layers:
                    rem_futs.append(
                        self._s3_stream_pool.submit(self._complete_streamed_layer, l_i)
                    )
                else:
                    self._s3_layer_bufs[l_i].clear()
                    rem_futs.append(
                        self._s3_stream_pool.submit(
                            kv_store._upload_dump_object_to_s3,
                            self.s3_url,
                            rel_fn,
                            local_path=os.path.join(self.dst_dir, rel_fn),
                        )
                    )
            for meta_fn in (OFFSETS_FILE, MANIFEST_FILE):
                rem_futs.append(
                    self._s3_stream_pool.submit(
                        kv_store._upload_dump_object_to_s3,
                        self.s3_url,
                        meta_fn,
                        local_path=os.path.join(self.dst_dir, meta_fn),
                    )
                )
            uploaded_b += sum(int(f.result()) for f in rem_futs)
            self._s3_stream_pool.shutdown(wait=True)
            self._s3_stream_pool = None
            s3_puts = len(self.layer_files) + 2
            self.s3_uploaded_documents = written_docs
            self.s3_uploaded_bytes = uploaded_b
            self.s3_upload_s = time.perf_counter() - t_s3

        if self._owns_tmp_dir:
            self._shutil.rmtree(self.dst_dir, ignore_errors=True)

        return {
            "dumped_documents": self.dumped_documents,
            "dumped_bytes": self.dumped_bytes,
            "async_write_s": self.async_write_s,
            "wait_s": self.wait_s,
            "s3_uploaded_documents": self.s3_uploaded_documents,
            "s3_uploaded_bytes": self.s3_uploaded_bytes,
            "s3_upload_s": self.s3_upload_s,
            "s3_put_requests": s3_puts,
        }


def submit_columnar_write_through(
    kv_store_obj: Any,
    key: Any,
    prefix_ids: Any,
) -> tuple[int, int, float]:
    """Non-blocking Pass-1 `QCOL2` Write-Through hook called by `KVStore.dump()`.

    Returns `(submitted_doc_count, est_raw_bytes, wait_backpressure_s)`.
    """
    t = kv_store_obj.torch
    local_dir, s3_url, target_id = kv_store._resolve_dump_targets(kv_store_obj.dump_to)
    P = len(prefix_ids)
    L, H, D = kv_store_obj._geometry()
    stem = kv_store.key_of(prefix_ids, kv_store_obj.model)
    raw_bytes = int(L) * 2 * int(P) * int(H) * int(D) * 2

    with _COL_WT_LOCK:
        spooler = _COL_WT_SPOOLERS.get(target_id)
        if spooler is None:
            rg_env = _env("QUAIL_KV_COL_RG_TOKENS")
            rg_toks = int(rg_env) if rg_env else None
            spooler = ColumnarWriteThroughSpooler(
                t,
                target_id=target_id,
                local_dir=local_dir,
                s3_url=s3_url,
                model=kv_store_obj.model,
                codec=kv_store_obj.codec,
                layers=L,
                heads=H,
                dim=D,
                rg_tokens=rg_toks,
            )
            _COL_WT_SPOOLERS[target_id] = spooler

    wait_s = spooler.try_claim(stem, raw_bytes)
    if wait_s < 0.0:
        return 0, 0, 0.0

    try:
        k0 = kv_store_obj.arena.k[0]
        dev = k0.device
        ar_dtype = k0.dtype
        rows = kv_store_obj.arena.capacity_rows(key)[:P].to(dev)
        is_cuda = (
            str(dev).startswith("cuda")
            and hasattr(t, "cuda")
            and t.cuda.is_available()
        )
        if is_cuda and kv_store.async_dump_enabled():
            # 2-Layer Ping-Pong D2H Write-Through (`O(2)` GPU scratch instead of `O(L)`!):
            # requires only `2 * 2 * P * H * D * 2` bytes (e.g. 176 MiB vs 3.44 GiB on 40L 14B
            # or 6.22 GiB on 64L 32B), surviving 98%+ occupied GPU HBM without OOM while
            # reading all `arena.layer_kv(l)` rows on `compute_stream` before arena page reuse.
            dev_idx = int(getattr(dev, "index", None) or 0)
            s_key = ("d2h", dev_idx)
            with _COL_WT_LOCK:
                d2h_stream = _COL_WT_D2H_STREAMS.get(s_key)
                if d2h_stream is None:
                    with t.cuda.device(dev):
                        d2h_stream = t.cuda.Stream(device=dev)
                    _COL_WT_D2H_STREAMS[s_key] = d2h_stream
            n_slots = min(2, max(1, int(L)))
            with t.cuda.device(dev):
                compute_stream = t.cuda.current_stream(dev)
                stage_gpu = t.empty(
                    (n_slots, 2, P, H, D), dtype=ar_dtype, device=dev
                )
                host_kv = t.empty(
                    (L, 2, P, H, D), dtype=ar_dtype, device="cpu", pin_memory=True
                )
                gather_evs = [t.cuda.Event() for _ in range(n_slots)]
                copied_evs = [t.cuda.Event() for _ in range(n_slots)]
                for layer in range(L):
                    slot = layer % n_slots
                    if layer >= n_slots:
                        compute_stream.wait_event(copied_evs[slot])
                    k_l, v_l = kv_store_obj.arena.layer_kv(layer)
                    t.index_select(k_l, 0, rows, out=stage_gpu[slot, 0])
                    t.index_select(v_l, 0, rows, out=stage_gpu[slot, 1])
                    gather_evs[slot].record(compute_stream)
                    with t.cuda.stream(d2h_stream):
                        d2h_stream.wait_event(gather_evs[slot])
                        host_kv[layer].copy_(stage_gpu[slot], non_blocking=True)
                        copied_evs[slot].record(d2h_stream)
                d2h_ev = t.cuda.Event()
                d2h_ev.record(d2h_stream)
                if hasattr(stage_gpu, "record_stream"):
                    stage_gpu.record_stream(d2h_stream)
            del stage_gpu
        else:
            host_kv = t.empty((L, 2, P, H, D), dtype=ar_dtype, device="cpu")
            for layer in range(L):
                k_l, v_l = kv_store_obj.arena.layer_kv(layer)
                host_kv[layer, 0].copy_(k_l.index_select(0, rows).detach().cpu())
                host_kv[layer, 1].copy_(v_l.index_select(0, rows).detach().cpu())
            d2h_ev = None
        spooler.enqueue(stem, P, host_kv, d2h_ev, raw_bytes)
    except BaseException:
        spooler.release_aborted_claim(stem, raw_bytes)
        raise

    return 1, raw_bytes, wait_s


def flush_columnar_write_through(dump_to: str | None = None) -> dict[str, Any]:
    """Seal and flush active `ColumnarWriteThroughSpooler` instance(s)."""
    totals = {
        "dumped_documents": 0,
        "dumped_bytes": 0,
        "async_write_s": 0.0,
        "wait_s": 0.0,
        "s3_uploaded_documents": 0,
        "s3_uploaded_bytes": 0,
        "s3_upload_s": 0.0,
        "s3_put_requests": 0,
    }
    target_filter = None
    if dump_to is not None:
        _, _, target_filter = kv_store._resolve_dump_targets(dump_to)
    with _COL_WT_LOCK:
        if target_filter is not None:
            sp = _COL_WT_SPOOLERS.pop(target_filter, None)
            to_flush = [sp] if sp is not None else []
        else:
            to_flush = list(_COL_WT_SPOOLERS.values())
            _COL_WT_SPOOLERS.clear()
    for sp in to_flush:
        snap = sp.finalize_and_upload()
        for k, v in snap.items():
            totals[k] += v
    return totals


def open_columnar_index(root: str, source: Any = None) -> ColumnarIndex | None:
    """Open a `QCOL1`/`QCOL2` `ColumnarIndex` from a local directory or `s3://` URL, or return None."""
    if not root:
        return None
    src = source if source is not None else kv_store.open_source(root)
    if src is None or not ColumnarIndex.exists(src):
        return None
    return ColumnarIndex.load(src, root)
