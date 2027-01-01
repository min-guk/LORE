"""Offline-precomputed document-prefix KV, kept in a local directory or an object store.

Added for the kv-reuse-benchmark. Python only; Quail's planner, cost model,
admission and scheduling are unchanged.

Environment:
  QUAIL_KV_DUMP=<dir>      write each finished document's prefix KV to <dir>
                           (or s3://<bucket>/<prefix> for direct background S3 upload)
  QUAIL_KV_ASYNC_DUMP=0|1  offload host .qkv/.meta/.lmc file writes, SHA-256 block
                           digests and optional S3 uploads onto a background thread
                           pool (default 1; 0 forces synchronous writes on GPU thread)
  QUAIL_KV_ASYNC_DUMP_THREADS=n
                           background dump writer threads (default 2..4)
  QUAIL_KV_ASYNC_DUMP_MAX_MB=m
                           max in-flight queued host bytes before dump backpressure
                           throttles submission (default 2048 MiB)
  QUAIL_KV_WRITE_THROUGH_S3=s3://<bucket>/<prefix>
                           asynchronously upload dumped .qkv/.meta/.lmc objects to S3
                           in the background dump pool during Pass-1 Write-Through
  QUAIL_KV_WRITE_THROUGH_CONTRACT_BW_GBPS=b
                           during online Pass-1 Write-Through queries, answer all rows
                           normally while selectively dumping only contract-selected
                           prefixes under physical bandwidth ceiling b GB/s
  QUAIL_KV_STORE=<dir>     load a document's prefix KV from <dir> instead of
                           prefilling it
  QUAIL_KV_STORE=s3://<bucket>/<prefix>
                           the same from an S3-compatible object store
                           (endpoint S3EMU_ENDPOINT, else AWS; AWS credentials)
  QUAIL_KV_STATS=<file>    append one JSON line of statistics per executor run
  QUAIL_KV_DUMP_BUDGET_GB  stop dumping once the directory holds this many GB
  QUAIL_KV_CODEC           bf16 | bf16z (lossless, GPU decode) | bf16zc
                           (lossless, CPU decode) | fp8 | int4 (lossy)
  QUAIL_KV_ZALGO           nvCOMP algorithm of bf16z (default ANS)
  QUAIL_FORCE_PAGED=1      run the paged path without a store (the control)
  QUAIL_KV_PREFETCH=0|1    read loaded documents on background threads
                           (default 1 with QUAIL_KV_STORE)
  QUAIL_KV_READERS=n       documents read at once (default 2)
  QUAIL_KV_SLOTS=n         pinned host slots of QUAIL_KV_SLOT_GB each
  QUAIL_KV_PINNED_GB=x     the pinned buffer read files wait in, in which each takes
                           a byte range of its own size (default: SLOTS x SLOT_GB)
  QUAIL_KV_POOL=slots      fixed slots instead: one file per QUAIL_KV_SLOT_GB slot
  QUAIL_KV_DIRECT=1        read a local store with O_DIRECT (no page cache), in
                           16 MiB pieces
                           (defaults 8 x 3.7 GB)
  QUAIL_KV_PLAN            calibrated (default), all or none. Quail also has split and adaptive.
  LORE_KV_OVERLAP         auto (buffer-aware scheduling) or all (Load All control)
  QUAIL_KV_DECODE=gpu|cpu  where compressed KV is decoded (default gpu)
  QUAIL_KV_EMULATE_GBPS=b  cap the readers' total rate at b GB/s
  QUAIL_KV_EMULATE_S3=alpha_ms:conn_MBps:agg_GBps
                           emulate an object store over a local directory:
                           each range GET waits alpha, runs at conn_MBps per
                           connection and shares agg_GBps
  QUAIL_KV_EMULATE_STALL=start_s:length_s
                           with QUAIL_KV_EMULATE_S3: no request starts in this
                           window after the store opens (a stall); with
                           QUAIL_KV_EMULATE_GBPS: no read delivers a byte in this
                           window after the reads start
  QUAIL_KV_FALLBACK=0|1|2  1 (default): when the GPU would wait on withheld documents,
                           prefill one whose prefill seconds are below its
                           remaining read seconds (bytes still to read before
                           it over the observed rate; a store that finished no
                           chunk recently counts as stalled); 2: also early,
                           when a read would outlast the GPU's queued prefill
                           by more than the document's prefill seconds
  QUAIL_KV_FALLBACK_GATE=0|1
                           1: fall back only when the store reads below half
                           the planned rate (default under the calibrated
                           plan); 0: whenever the GPU would wait.
                           Load All and recompute-only disable fallback.
  QUAIL_KV_FALLBACK_CAP_S  prefill seconds one fallback adds at most
                           (default 1, and never more than the seconds of
                           reading the pinned slots hold); the next fallback
                           sees the reads that landed meanwhile
  QUAIL_KV_S3_CONNECTIONS  parallel range GETs per store (default 16)
  QUAIL_KV_S3_CHUNK_MB     bytes per range GET (default 16)
  QUAIL_KV_IO_PROFILE=<json>
                           object-store read model for the plan (alpha_s,
                           beta_conn_Bps, beta_agg_Bps) from profile_s3.py
  QUAIL_KV_A1_MS, QUAIL_KV_A2_MS, QUAIL_KV_TDEC_US
                           prefill and restore coefficients, set by hand; by
                           default they are measured on each GPU and model
                           (see "calibration" below) and nothing is decided
                           from them before they are
  QUAIL_KV_CALIBRATION=<dir>
                           where the measured coefficients are kept (default
                           QUAIL_CACHE_DIR or ~/.cache/quail, kv_calibration/)
  QUAIL_KV_S3_CLIENT       crt (default on AWS) | boto3 (default with S3EMU_ENDPOINT)
  QUAIL_KV_S3_REGION       bucket region (default: the AWS profile's)
  QUAIL_KV_S3_TARGET_GBPS  awscrt throughput target (default 10)
  QUAIL_KV_SSD_CACHE=<dir> keep object-store files read by the plan on a local SSD
  QUAIL_KV_SSD_CAPACITY_GB cache capacity (default 6)
  QUAIL_KV_SSD_POLICY      none | lru | cost (default cost; see SSDCache)
  QUAIL_KV_SSD_EPOCH       a new value starts an empty cache
  QUAIL_KV_SSD_PROFILE     {"GBps"} of the SSD for the plan (default 0.5, or the
                           emulated read rate)
  QUAIL_KV_EMULATE_SSD=read_GBps:write_GBps
                           pace the SSD cache's reads and writes to these device
                           rates (an NVMe stand-in for a cache kept in /dev/shm);
                           concurrent reads share the read rate, writes the write rate
  The SSD cache also works in front of a local store (QUAIL_KV_STORE=<dir>, usually
  with QUAIL_KV_EMULATE_S3), so the emulated object store gets the same tiers.
  QUAIL_KV_S3_RATE_FILE    keep an EWMA of measured object-store read rates here;
                           the plan uses it in place of the profile's rate
  QUAIL_KV_DECODE_S        answer decode seconds of the query, which the plan
                           counts as GPU time reads can overlap (default 0)

A file is keyed by sha256 of the model's name and the prefix token ids (int32), so
the KV is reused only by the same model for a token-identical prefix. Quail stores
K after QK-norm + RoPE at absolute positions 0..P-1, and the prefix always sits at
positions 0..P-1, so restored rows are used as they are.

File layout: a 64-byte header (magic, P, layers, kv heads, head dim, codec, then
two uint64 section lengths for bf16z/bf16zc), then
  bf16:   [layers, 2, P, H, D] bf16
  fp8:    [layers, 2, P, H, D] e4m3 + [layers, 2, P, H] bf16 scales
  int4:   [layers, 2, P, H, D/2] nibbles + [layers, 2, P, H, D/32] bf16 scales
  bf16z:  the bf16 high-byte plane compressed by nvCOMP, then the raw low bytes
  bf16zc: the same with the high-byte plane compressed by zstd (CPU decode)
The high byte of a bf16 holds the sign and seven exponent bits and compresses
well; the low byte holds the mantissa, is close to random, and stays raw.
"""

from __future__ import annotations

import atexit
import collections
import concurrent.futures
import contextlib
import hashlib
import io
import itertools
import json
import heapq
import math
import os
import struct
import threading
import time
from typing import Any, Iterable, NamedTuple

from lore.core.types import lore_env

from lore.core import kv_overlap, kv_policy

MAGIC = b"QKV1"
# chunked files: the prefix in token chunks, each its own payload, so a read of the
# file's first bytes holds the first chunks (_EXT holds chunk tokens and chunk count)
MAGIC2 = b"QKV2"
# rolling per-document columnar assembly: L self-describing bf16z/bf16zc high-plane
# blocks concatenated at [0 .. total_hi), followed by the contiguous [L, 2, P, H, D]
# low-byte plane at [total_hi .. total_hi + total_lo).
MAGIC_QCOL_DOC = b"QCLD"
# generalized multi-dtype & multi-plane container (TBP-ANS: bf16, fp16, fp8, fp32, int8, nvfp4, GDN/sliding)
MAGIC3 = b"QKV3"
_SEG = struct.Struct("<QQQQQQ")  # start token, end token, offset, bytes, hi, lo
_HDR = struct.Struct("<4sIIIII")  # magic, P, layers, heads, dim, codec
_EXT = struct.Struct("<QQ")  # high-plane bytes, low-plane bytes (bf16z, bf16zc, bf16e8)
HEADER_BYTES = 64
CODECS = {
    "bf16": 0,
    "fp8": 1,
    "int4": 2,
    "bf16z": 3,
    "bf16zc": 4,
    "bf16e8": 5,
    "rbp": 5,
    "rbp_ans": 5,
    "rbp-ans": 5,
    "tbp": 6,
    "exp_ans": 6,
    "auto": 6,
    "raw": 7,
    "fp16e5": 6,
    "fp16p8": 6,
    "fp8e4x2": 6,
    "fp8ans": 6,
    "fp32e8": 6,
    "int8zz": 6,
    "nvfp4ans": 6,
}
TBP_CODEC_NAMES = frozenset(
    ("tbp", "exp_ans", "auto", "raw", "fp16e5", "fp16p8", "fp8e4x2", "fp8ans", "fp32e8", "int8zz", "nvfp4ans")
)
GPU_ANS_CODECS = (CODECS["bf16z"], CODECS["bf16e8"])
PIECE_TABLE_CODECS = (CODECS["bf16z"], CODECS["bf16zc"], CODECS["bf16e8"])
INT4_GROUP = 32  # head-dim values sharing one bf16 scale


def _env(name: str) -> str | None:
    from lore.core.types import lore_env
    return lore_env(name)


_CONFIG = {"mtime": None}


def apply_config_file():
    """Load QUAIL_KV_* settings from QUAIL_KV_CONFIG_FILE into this process.

    A driver rewrites the JSON file ({"env": {name: value or null}}) between the
    queries of one session; the GPU worker does not see the driver's environment.
    """
    path = _env("QUAIL_KV_CONFIG_FILE")
    if path is None:
        return
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return
    if mtime == _CONFIG["mtime"]:
        return
    with open(path) as f:
        settings = json.load(f)["env"]
    for name in [
        n
        for n in os.environ
        if n.startswith("QUAIL_KV_") and n != "QUAIL_KV_CONFIG_FILE"
    ]:
        if name not in settings:
            del os.environ[name]
    os.environ.pop("QUAIL_FORCE_PAGED", None)
    for name, value in settings.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = str(value)
    _CONFIG["mtime"] = mtime


def store_dir():
    if _env("QUAIL_KV_PLAN") == "none" and backend_mode() == "lore":
        return None
    return _env("QUAIL_KV_STORE")


def dump_dir():
    return _env("QUAIL_KV_DUMP")


def write_through_s3_url() -> str | None:
    return _env("QUAIL_KV_WRITE_THROUGH_S3")


def async_dump_enabled() -> bool:
    return _env("QUAIL_KV_ASYNC_DUMP") != "0"


def async_dump_detach() -> bool:
    """When enabled (QUAIL_KV_ASYNC_DUMP_DETACH=1), return query answers without blocking
    on background write-through S3 drain; callers drain explicitly via flush_all_async_dumps()."""
    return _env("QUAIL_KV_ASYNC_DUMP_DETACH") == "1"


def dump_select_policy() -> str:
    """Selection order for contract materialization ('cost' | 'fifo' | 'random')."""
    val = (_env("QUAIL_KV_DUMP_SELECT_POLICY") or "cost").strip().lower()
    return val if val in ("cost", "fifo", "random") else "cost"


def async_dump_threads() -> int:
    val = _env("QUAIL_KV_ASYNC_DUMP_THREADS")
    if val is not None:
        return max(1, int(val))
    return min(4, max(2, (os.cpu_count() or 4) // 4))


def async_dump_max_bytes() -> int:
    val = _env("QUAIL_KV_ASYNC_DUMP_MAX_MB")
    mb = float(val) if val is not None else 2048.0
    return max(0, int(mb * (1 << 20)))


def enabled() -> bool:
    apply_config_file()
    return (
        store_dir() is not None
        or dump_dir() is not None
        or bool(_env("QUAIL_FORCE_PAGED"))
    )


LMCACHE_CHUNK = 256


def backend_mode() -> str:
    """External KV storage backend: 'lore' (default) or 'lmcache'."""
    return "lmcache" if _env("QUAIL_KV_BACKEND") == "lmcache" else "lore"


def bf16_only() -> bool:
    """Native stores default to BF16. Standalone format tools may inspect any dtype."""
    return bool(store_dir() or dump_dir() or _env("LORE_KV_BF16_ONLY") == "1")


def validate_bf16_kv(dtype, codec_name: str) -> None:
    """Require native BF16 cache bits in the paper protocol, including before QKV3 dispatch."""
    if not bf16_only():
        return
    if str(dtype).removeprefix("torch.").lower() not in ("bfloat16", "bf16"):
        raise ValueError(f"Expected BF16 KV, got {dtype!s}. Refusing implicit conversion.")
    if codec_name not in ("bf16", "bf16e8", "bf16z", "bf16zc", "raw"):
        raise ValueError(f"Expected a lossless BF16 KV codec, got {codec_name!r}")


def codec() -> str:
    if backend_mode() == "lmcache":
        return "bf16"
    raw_c = lore_env("QUAIL_KV_CODEC", "bf16e8") or "bf16e8"
    if raw_c.lower() in ("rbp", "rbp_ans", "rbp-ans"):
        return "bf16e8"
    return raw_c


def prefetch_enabled() -> bool:
    """Whether background readers read stored KV; on by default with a store."""
    if _env("QUAIL_KV_PLAN") == "none" and backend_mode() == "lore":
        return False
    value = _env("QUAIL_KV_PREFETCH")
    if value is None:
        return _env("QUAIL_KV_STORE") is not None
    return value != "0"


def adaptive_reads() -> bool:
    """QUAIL_KV_ADAPTIVE=1: the calibrated plan reads its prefills too.

    It loads a document it chose to prefill when that read lands before admission.
    Off by default, keeping the plan as made: which documents are prefilled then
    does not depend on when reads land, so the same query decides the same in every
    run.
    """
    return kv_policy.selector() == "native" and _env("QUAIL_KV_ADAPTIVE") == "1"


MIN_PASS_CAP = 16384  # tokens: the floor before 12/09 (loop T); see min_pass_cap()


def min_pass_cap(per_token_s=None, knee_rows=0) -> int:
    """Analytical lower floor of the pass cap; QUAIL_KV_MIN_PASS_CAP overrides.

    Derives the floor from the profiled GEMM roofline knee and twice the profiled
    host pass launch cost so capped prefill passes amortize weight streaming and
    host dispatch overhead.
    """
    override = _env("QUAIL_KV_MIN_PASS_CAP")
    if override is not None:
        return int(override)
    host = pass_host_s()
    eff_knee = max(int(knee_rows or 0), knee_tokens())
    amort = (int(math.ceil(2.0 * host / per_token_s))
             if host and per_token_s and per_token_s > 0 else 0)
    if amort or eff_knee:
        return max(eff_knee, amort, 256)
    return 4096


def analytical_pass_cap(buffer_s: float, per_token_s: float, knee_rows: int = 0) -> int:
    """Upper bound on pass tokens while reads run, derived from buffer fill time."""
    floor = min_pass_cap(per_token_s, knee_rows)
    if not math.isfinite(buffer_s) or per_token_s <= 0:
        return floor
    return max(floor, int(buffer_s / per_token_s))


def pass_cap_enabled() -> bool:
    """Cut passes to the pinned-and-staging fill seconds while reading."""
    return _env("QUAIL_KV_PASS_CAP") != "0"


def coalesce_tokens() -> int:
    """QUAIL_KV_COALESCE_TOKENS: explicit suffix-token threshold (0 when auto/off)."""
    value = _env("QUAIL_KV_COALESCE_TOKENS")
    return 0 if not value or value == "auto" else int(value)


def coalesce_auto() -> bool:
    """Hold arriving loaded documents until their suffix work pays for a pass launch.

    On by default whenever QUAIL_KV_COALESCE_TOKENS is unset (or 'auto'); set
    QUAIL_KV_COALESCE_TOKENS=0 to disable.
    """
    value = _env("QUAIL_KV_COALESCE_TOKENS")
    if value is None:
        return True
    return value == "auto"


def auto_coalesce_tokens(
    prefix_tokens,
    suffix_tokens,
    suffix_squares=None,
    knee_rows=0,
    remaining_tokens=None,
    pinned_bytes: int = 0,
    mean_file_bytes: float = 0.0,
    inflight_bytes: int = 0,
) -> int:
    """Analytical pass lower bound from launch cost, roofline knee, and pinned RAM.

    Caps coalesced waiting documents to half of freeable double-buffer staging
    capacity (`0.5 * (pinned_bytes - inflight_bytes)`) so staged documents never
    starve background storage readers.
    """
    host = pass_host_s()
    if not host or prefill_coefficients() is None or suffix_tokens <= 0:
        return 0
    per_token = document_suffix_seconds(
        prefix_tokens, suffix_tokens, suffix_squares
    ) / suffix_tokens
    if per_token <= 0:
        return 0
    amort = int(math.ceil(host / per_token))
    eff_knee = max(int(knee_rows or 0), knee_tokens())
    target = max(amort, eff_knee)
    if pinned_bytes and pinned_bytes > 0 and mean_file_bytes and mean_file_bytes > 0:
        usable_stage = max(
            mean_file_bytes,
            0.5 * max(mean_file_bytes, float(pinned_bytes) - float(inflight_bytes)),
        )
        max_staged_documents = max(1, int(usable_stage / mean_file_bytes))
        target = min(target, max_staged_documents * int(suffix_tokens))
    if remaining_tokens is not None and remaining_tokens > 0:
        target = min(target, int(remaining_tokens))
    return target


def suffix_coalescing(pf, mean_prefix, suffix, count, *, squares=None, knee=0):
    """Return the suffix-token target and whether an idle GPU should wait."""
    if not coalesce_auto():
        target = coalesce_tokens()
        return target, target > 0 and coalesce_when_idle()
    if not count or not suffix:
        return 0, False
    mean_bytes = pf._mean_file_bytes()
    reserved = int(pf.num_readers * max(mean_bytes, getattr(pf, "max_file_bytes", 0)))
    target = auto_coalesce_tokens(
        mean_prefix, suffix, squares, knee_rows=knee, remaining_tokens=count * suffix,
        pinned_bytes=pf.pool.capacity + pf.upload_capacity,
        mean_file_bytes=mean_bytes, inflight_bytes=reserved,
    )
    bps = pf.rate or planned_bps(pf.model)
    return target, target > 0 and should_coalesce_idle(mean_bytes, bps)


def suffix_wait_s(pf, *, gpu_rem_s=0.0, staged_gpu_s=0.0):
    """Cap coalescing by free staging space and unamortized launch time."""
    return coalesce_wait_s(
        pf.pool.free_bytes() + pf.upload_capacity, pf.rate or planned_bps(pf.model),
        gpu_rem_s=gpu_rem_s, total_pinned_bytes=pf.pool.capacity + pf.upload_capacity,
        staged_gpu_s=staged_gpu_s,
    )


def should_coalesce_idle(mean_file_bytes: float, store_bps: float) -> bool:
    """Whether holding a ready document on an idle GPU saves more launch than wait.

    Explicit QUAIL_KV_COALESCE_WHEN_IDLE=0|1 overrides; otherwise holds on an idle GPU
    only when the next document's expected arrival time is shorter than a pass launch.
    """
    override = _env("QUAIL_KV_COALESCE_WHEN_IDLE")
    if override is not None:
        return override == "1"
    host = pass_host_s()
    if not host or mean_file_bytes <= 0 or store_bps <= 0:
        return False
    return (mean_file_bytes / store_bps) < host


def pass_host_s():
    """Profiled host seconds to build and launch one forward pass."""
    entry = measured() or {}
    n = entry.get("pass_host_n", 0)
    return entry["pass_host_sum"] / n if n else None


def record_pass_host(seconds, gpu_seconds=None, pass_tokens=None) -> None:
    """Add a profiling run's clean host pass launch seconds to the profile.

    When `gpu_seconds` or `pass_tokens` is supplied, large or launch-queue-stalled
    prefill passes are excluded so `pass_host_s` captures pure CPU dispatch cost
    rather than CUDA launch-queue backpressure.
    """
    if (
        not profiling()
        or dump_dir() is not None
        or _HARDWARE["key"] is None
        or len(seconds) < 3
    ):
        return
    clean = list(seconds)
    if gpu_seconds is not None and len(gpu_seconds) == len(seconds):
        toks = (
            pass_tokens
            if pass_tokens is not None and len(pass_tokens) == len(seconds)
            else [0] * len(seconds)
        )
        small_unblocked = [
            h
            for h, g, tk in zip(seconds, gpu_seconds, toks)
            if g <= 0.05 and (tk == 0 or tk <= 8192) and h < 0.05
        ]
        if len(small_unblocked) >= 3:
            clean = small_unblocked
        else:
            # Skip large-pass runs where CUDA launch-queue backpressure inflates host
            # dispatch timing; wait for a small-pass run to measure true CPU dispatch.
            if (measured() or {}).get("pass_host_n", 0) >= 1:
                return
            unblocked = [
                h
                for h, g in zip(seconds, gpu_seconds)
                if not (h > 0.04 and g > 0.04 and h >= 0.20 * g)
            ]
            if len(unblocked) >= 3:
                clean = unblocked
            else:
                ordered = sorted(seconds)
                clean = [ordered[max(0, len(ordered) // 10)]]
    ordered = sorted(clean)
    median = ordered[len(ordered) // 2]
    entry = dict(measured() or {})
    entry["pass_host_sum"] = entry.get("pass_host_sum", 0.0) + median
    entry["pass_host_n"] = entry.get("pass_host_n", 0) + 1
    entry.update(key=_HARDWARE["key"], profiled=True)
    _write_fit(_HARDWARE["key"], entry)


def coalesce_wait_s(
    free_pinned_bytes=None,
    store_bps=None,
    gpu_rem_s: float = 0.0,
    total_pinned_bytes: int = 0,
    staged_gpu_s: float = 0.0,
) -> float:
    """Analytical break-even wait bound; QUAIL_KV_COALESCE_WAIT_MS overrides.

    While a prior GPU pass executes (`gpu_rem_s > 0`) and double-buffer pinned
    headroom remains, waiting up to `gpu_rem_s` incurs zero GPU idle time. On an
    idle GPU, waiting is strictly bounded by remaining unamortized launch overhead
    `max(0, pass_host_s - staged_gpu_s)` so coalescing never stalls an idle GPU
    once staged work already pays for a pass launch.
    """
    override = _env("QUAIL_KV_COALESCE_WAIT_MS")
    if override is not None:
        return float(override) / 1e3
    host = pass_host_s() or 0.02
    headroom_ok = (
        not total_pinned_bytes
        or free_pinned_bytes is None
        or float(free_pinned_bytes) >= 0.5 * float(total_pinned_bytes)
    )
    if gpu_rem_s and gpu_rem_s > 0 and headroom_ok:
        target = max(host, float(gpu_rem_s))
    else:
        target = max(0.0, host - max(0.0, float(staged_gpu_s or 0.0)))
    if target <= 0.0:
        return 0.0
    if free_pinned_bytes is not None and store_bps and store_bps > 0:
        fill_s = float(free_pinned_bytes) / float(store_bps)
        return max(0.0, min(target, fill_s))
    return target


def coalesce_when_idle() -> bool:
    """QUAIL_KV_COALESCE_WHEN_IDLE=1: hold read documents on an idle GPU too.

    Off by default: a held document then waits only while a launched pass still runs,
    since holding it on an idle GPU adds the wait to the query (SUPPORT-6 at 27.6
    GB/s: GPU idle 0.81 -> 1.40 s, 0.89x).
    """
    return _env("QUAIL_KV_COALESCE_WHEN_IDLE") == "1"


def fallback_enabled() -> bool:
    return fallback_mode() > 0


def fallback_mode() -> int:
    """0 off; 1 when the GPU would wait; 2 also early, before it runs dry.

    Default 1 for calibrated native plans and 0 for load-all and other selectors.

    Off until the prefill time is measured on this GPU and model: a fallback
    weighs a document's prefill seconds against its read.
    """
    if (backend_mode() == "lmcache" or kv_policy.selector() != "native"
            or kv_overlap.mode() == "all"):
        return 0
    if _requested_plan() in ("all", "none"):
        return 0
    return int(_env("QUAIL_KV_FALLBACK") or "1") if calibrated() else 0


def fallback_balance() -> bool:
    """QUAIL_KV_FALLBACK_BALANCE=1: fall back only while the reads outlast the GPU.

    A withheld document goes to the GPU only if the GPU's remaining work (queued
    passes, the withheld documents' own suffixes, and the prefills chosen so far)
    plus its prefill ends before the reads left without it. Each choice takes its
    own bytes off the reads left, and a document whose read has started is kept.
    """
    return _env("QUAIL_KV_FALLBACK_BALANCE") == "1"


def fallback_gated() -> bool:
    """Whether the GPU-idle fallback waits for reads slower than the plan assumed.

    Calibrated and adaptive plans wait for evidence of slow reads.
    """
    value = _env("QUAIL_KV_FALLBACK_GATE")
    return (
        plan_mode() in ("calibrated", "adaptive")
        if value is None
        else value != "0"
    )


def _requested_plan():
    # Accept the old spelling at the boundary. There is only one cost planner.
    if _env("QUAIL_KV_LOAD_FRACTION") is not None:
        raise ValueError("QUAIL_KV_LOAD_FRACTION was removed. Use calibrated, all or none.")
    plan = lore_env("LORE_KV_PLAN", "calibrated")
    if plan == "cost":
        return "calibrated"
    if plan not in ("calibrated", "all", "none", "adaptive", "split"):
        raise ValueError(f"Unknown LORE_KV_PLAN {plan!r}")
    return plan


def plan_mode():
    """Resolve policy independently of profile availability on both engines."""
    if backend_mode() == "lmcache":
        return "lmcache"
    plan = _requested_plan()
    if plan == "none":
        return plan
    if kv_policy.selector() != "native":
        if not calibrated():
            raise RuntimeError("KV selection needs a calibrated profile")
        return "calibrated"
    return plan


def chunk_tokens() -> int:
    """QUAIL_KV_CHUNK_TOKENS: dump prefixes in chunks of this many tokens (0: whole).

    A chunked file lets a document load its first chunks and prefill the rest
    (QUAIL_KV_PLAN=split): the split moves by chunks, not by whole documents.
    """
    return int(_env("QUAIL_KV_CHUNK_TOKENS") or 0)


def _align16(n):
    return (n + 15) // 16 * 16


def chunk_layout(P, C, payload_sizes):
    """(start, end, offset) per chunk of a P-token prefix in C-token chunks."""
    n = (P + C - 1) // C
    offset = _align16(HEADER_BYTES + n * _SEG.size)
    out = []
    for i, size in enumerate(payload_sizes):
        out.append((i * C, min(P, (i + 1) * C), offset))
        offset = _align16(offset + size)
    return out


def parse_index(raw, n):
    """The chunk table after a QKV2 header: [(start, end, offset, bytes, (hi, lo))]."""
    rows = []
    for i in range(n):
        at = HEADER_BYTES + i * _SEG.size
        start, end, offset, size, hi, lo = _SEG.unpack_from(raw, at)
        rows.append((start, end, offset, size, (hi, lo)))
    return rows


def front_bytes(index, k):
    """Bytes from the file's start that hold its first k tokens (k a chunk end)."""
    if k <= 0:
        return 0
    for start, end, offset, size, _ in index:
        if end == k:
            return offset + size
    raise ValueError(f"{k} is not a chunk end")


def split_plan(lengths, chunks, read_rate, prefill_s, restore_s):
    """Prefix tokens to load per document so the reads and the GPU finish together.

    Every document starts loaded whole; while the reads take longer than the GPU,
    the loaded chunk whose prefill costs the fewest GPU seconds per read second saved
    moves to the GPU. A document keeps a loaded prefix: its last loaded chunk is the
    only one it can give up, and it prefills from there to its end. Deterministic:
    the same lengths, files and profile give the same split.

    Args:
        lengths: Anchor -> prefix tokens.
        chunks: Anchor -> [(start, end, bytes)] in token order; one chunk for a
            whole-file document.
        read_rate: The planned read rate (bytes per second).
        prefill_s: Function from tokens to prefill seconds of a prefix that long.
        restore_s: Function from loaded tokens to GPU seconds of restoring them.

    Returns:
        Anchor -> loaded prefix tokens (0: prefilled whole).
    """
    import heapq
    loaded = {a: len(chunks[a]) for a in chunks}
    gpu = sum(restore_s(lengths[a]) for a in chunks)
    reads = sum(b for a in chunks for _, _, b in chunks[a]) / read_rate

    def move(a):
        """GPU seconds added and read seconds saved by prefilling a's last chunk."""
        start, end, nbytes = chunks[a][loaded[a] - 1]
        prefill = prefill_s(end) - prefill_s(start)
        restore = restore_s(end) - (restore_s(start) if start else 0.0)
        return prefill - restore, nbytes / read_rate

    heap = []
    for a in sorted(chunks):
        if loaded[a]:
            cost, saved = move(a)
            heapq.heappush(heap, (cost / max(saved, 1e-12), a))
    while heap and reads > gpu:
        _, a = heapq.heappop(heap)
        cost, saved = move(a)
        if max(gpu + cost, reads - saved) >= max(gpu, reads):
            break  # moving it lengthens the slower side
        gpu += cost
        reads -= saved
        loaded[a] -= 1
        if loaded[a]:
            cost, saved = move(a)
            heapq.heappush(heap, (cost / max(saved, 1e-12), a))
    return {a: (chunks[a][loaded[a] - 1][1] if loaded[a] else 0) for a in chunks}


def parse_header(raw):
    """Parse a 64-byte header: (magic, P, layers, heads, dim, codec id, (hi, lo))."""
    if len(raw) >= HEADER_BYTES and raw[:4] == MAGIC3:
        from lore.core import kv_codec

        qhdr = kv_codec.parse_qkv3_header(bytes(raw[:HEADER_BYTES]))
        if bf16_only() and qhdr.primary_dtype_id != kv_codec.DTypeId.BF16:
            raise ValueError(f"Expected BF16 KV in QKV3, got dtype id {qhdr.primary_dtype_id}")
        return (
            MAGIC3,
            qhdr.P,
            qhdr.total_layers,
            qhdr.primary_heads,
            qhdr.primary_dim,
            qhdr.cid,
            (qhdr.total_c_bytes, qhdr.total_r_bytes),
        )
    magic, P, L, H, D, cid = _HDR.unpack_from(raw)
    if (bf16_only() and magic in (MAGIC, MAGIC2)
            and cid not in (CODECS["bf16"], *PIECE_TABLE_CODECS)):
        raise ValueError(f"Expected a BF16 KV payload, got codec id {cid}")
    return magic, P, L, H, D, cid, _EXT.unpack_from(raw, _HDR.size)


def decode_qkv_file_bytes(t, raw_bytes: bytes | bytearray | memoryview, *, device="cpu"):
    """Decode any standalone `.qkv` blob (`QKV1` or multi-dtype `QKV3`) to its native tensor(s).

    For single-group KV records, returns the `[L, 2, P, H, D]` tensor in its native dtype.
    For multi-group `QKV3` records (e.g. sliding + full KV + GDN `fp32` state), returns
    `[(PlaneGroupMeta, tensor), ...]`.
    """
    mv = memoryview(raw_bytes)
    hdr_b = bytes(mv[:HEADER_BYTES])
    if hdr_b[:4] == MAGIC3:
        from lore.core import kv_codec

        qhdr = kv_codec.parse_qkv3_header(hdr_b)
        qmeta = kv_codec.parse_qkv3_meta(mv[HEADER_BYTES : HEADER_BYTES + qhdr.meta_bytes], qhdr)
        pay = t.frombuffer(bytearray(mv[HEADER_BYTES:]), dtype=t.uint8).to(device)
        decoded = kv_codec.decode_qkv3_groups(t, pay, qhdr, qmeta)
        if len(decoded) == 1:
            return decoded[0][1]
        return decoded
    _magic, p_hdr, layers, heads, dim, cid, ext = parse_header(hdr_b)
    pay = t.frombuffer(bytearray(mv[HEADER_BYTES:]), dtype=t.uint8).to(device)
    return decode(t, pay, cid, layers, heads, dim, p_hdr, ext)


# ---------------------------------------------------------------- read cost model
def _profile_required() -> bool:
    required = _env("QUAIL_KV_REQUIRE_PROFILE")
    if backend_mode() == "lmcache":
        return required == "1"
    # Offline tools can use manual coefficients. A live native store must
    # validate its actual fit even if the caller inherited an old opt-out.
    if store_dir() and _requested_plan() in ("calibrated", "adaptive", "split"):
        return True
    if required is not None:
        return required == "1"
    if not _env("QUAIL_KV_PLAN") and _env("QUAIL_KV_BF16_ONLY") != "1":
        return False
    return _requested_plan() in ("calibrated", "adaptive", "split")


def _bound_storage() -> bool:
    """An environment-bound run must never inherit another run's disk rate."""
    return bool(_profile_required() or _env("QUAIL_KV_RUN_FINGERPRINT")
                or _env("QUAIL_KV_PROFILE_STORE"))


def save_rate(store, loaded_tokens, loaded_bytes, reader_wall_s):
    """Remember a local store's measured read rate for the next query's plan.

    Only while profiling (QUAIL_KV_PROFILE=1): a query's own reads never move the rate
    the next query decides from.
    """
    if (
        not profiling()
        or _bound_storage()
        or loaded_tokens <= 0
        or reader_wall_s <= 0
        or _env("QUAIL_KV_EMULATE_GBPS")
        or _env("QUAIL_KV_EMULATE_S3")
        or store.startswith("s3://")
    ):
        return
    rec = {
        "us_per_token": reader_wall_s / loaded_tokens * 1e6,
        "GBps": loaded_bytes / reader_wall_s / 1e9,
        "time": time.time(),
    }
    try:
        with open(os.path.join(store, ".rate.json"), "w") as f:
            json.dump(rec, f)
    except OSError:
        pass


def save_s3_rate(nbytes, seconds, blocked_s: float = 0.0):
    """Fold one query's backpressure-excluded S3 Goodput into QUAIL_KV_S3_RATE_FILE.

    Excludes pinned-pool backpressure intervals (`blocked_s`) so GPU stalls never
    masquerade as S3 slowdowns.
    """
    path = _env("QUAIL_KV_S3_RATE_FILE")
    active_s = float(seconds) - max(0.0, float(blocked_s))
    # Require >= 256 MiB so TTFB/cold-ramp-dominated small waves (<256 MiB) never
    # corrupt steady-state aggregate S3 bandwidth EWMA for subsequent queries.
    if path is None or nbytes < (256 << 20) or active_s <= 1e-3:
        return
    rate = nbytes / active_s
    weight = float(lore_env("QUAIL_KV_S3_RATE_EWMA", "0.5"))
    try:
        with open(path) as f:
            old = json.load(f)
        ewma = weight * rate + (1 - weight) * old["ewma_Bps"]
        samples = old.get("samples", 0) + 1
    except (OSError, ValueError, KeyError):
        ewma, samples = rate, 1
    with open(path, "w") as f:
        json.dump(
            dict(ewma_Bps=ewma, last_Bps=rate, samples=samples, time=time.time()), f
        )


def _online_s3_rate(baseline_agg_bps: float | None = None):
    """Return online EWMA S3 rate, decaying back toward `baseline_agg_bps` after idle."""
    path = _env("QUAIL_KV_S3_RATE_FILE")
    if path is None:
        return None
    try:
        with open(path) as f:
            rec = json.load(f)
        ewma = float(rec["ewma_Bps"])
        age_s = max(0.0, time.time() - float(rec.get("time", time.time())))
        if baseline_agg_bps and age_s > 300.0:
            decay = math.exp(-(age_s - 300.0) / 300.0)
            ewma = decay * ewma + (1.0 - decay) * float(baseline_agg_bps)
        return ewma
    except (OSError, ValueError, KeyError):
        return None


def optimal_s3_connections(
    alpha_s: float,
    conn_bps: float,
    agg_bps: float,
    chunk_bytes: int,
    pinned_bytes: int | None = None,
) -> int:
    """Analytical S3 connection count from Little's Law under CPU and RAM bounds."""
    override = _env("QUAIL_KV_S3_CONNECTIONS")
    if override is not None:
        return max(1, int(override))
    chunk = max(1, int(chunk_bytes))
    req_s = max(0.0, float(alpha_s)) + chunk / max(float(conn_bps), 1.0)
    little = int(math.ceil(max(float(agg_bps), 1.0) * req_s / chunk))
    cpu_cap = max(16, 16 * cpu_core_budget())
    if pinned_bytes is not None and pinned_bytes > 0:
        mem_cap = max(4, int(pinned_bytes) // (2 * chunk))
    else:
        _, avail = host_memory_info()
        mem_cap = max(16, int(avail * 0.10) // (2 * chunk))
    return max(4, min(little, cpu_cap, mem_cap))


_SLAB_PREFIXES: set[str] = set()


def read_model(store):
    """The store's read model: dict(alpha_s, conn_Bps, agg_Bps, connections, chunk).

    One read of B bytes costs ceil(B / chunk) requests of alpha each plus B / conn_Bps
    on one connection; reads share `connections` connections and an aggregate cap of
    agg_Bps. A local store is one connection with no alpha.
    """
    chunk = int(float(lore_env("QUAIL_KV_S3_CHUNK_MB", "8")) * (1 << 20))
    emulate = _env("QUAIL_KV_EMULATE_S3")
    if emulate:
        alpha_ms, conn_mbps, agg_gbps = (float(x) for x in emulate.split(":"))
        alpha_s = alpha_ms * 1e-3
        conn_bps = conn_mbps * 1e6
        agg_bps = agg_gbps * 1e9
        connections = optimal_s3_connections(alpha_s, conn_bps, agg_bps, chunk)
        return dict(
            alpha_s=alpha_s,
            alpha_p95_s=alpha_s * 1.35,
            conn_Bps=conn_bps,
            agg_Bps=agg_bps,
            connections=connections,
            chunk=chunk,
            source="emulated_s3",
        )
    if store.startswith("s3://"):
        norm_store = store.rstrip("/")
        slab_active = (
            norm_store in _SLAB_PREFIXES
            and lore_env("QUAIL_KV_S3_SLABS", "1") != "0"
            and lore_env("QUAIL_KV_S3_COALESCE", "1") != "0"
        )
        profile = _env("QUAIL_KV_IO_PROFILE")
        if profile:
            with open(profile) as f:
                p = json.load(f)
            base_agg = float(p["beta_agg_Bps"])
            base_conn = float(p["beta_conn_Bps"])
            online = _online_s3_rate(baseline_agg_bps=base_agg)
            if online is not None and base_agg > 0:
                # Preserve conn/agg ratio via scale factor eta so Little's Law
                # connection count never collapses when aggregate BW updates.
                eta = max(0.05, min(4.0, online / base_agg))
                agg_bps = online
                conn_bps = base_conn * eta
            else:
                agg_bps = base_agg
                conn_bps = base_conn
            c_bytes = int(p.get("chunk", chunk))
            default_conns = optimal_s3_connections(
                p["alpha_s"], conn_bps, agg_bps, c_bytes
            )
            prof_conns = int(p.get("connections", default_conns))
            conns = max(prof_conns, default_conns)
            return dict(
                alpha_s=p["alpha_s"],
                alpha_p95_s=float(p.get("alpha_p95_s", p["alpha_s"])),
                conn_Bps=conn_bps,
                agg_Bps=agg_bps,
                connections=conns,
                chunk=c_bytes,
                slab_coalesced=slab_active,
                source=f"profile:{os.path.basename(profile)}"
                + (" + online rate" if online else "")
                + (" + slab" if slab_active else ""),
            )
        if _profile_required() and not profiling():
            raise RuntimeError("A calibrated S3 plan needs an explicit QUAIL_KV_IO_PROFILE")
        connections = optimal_s3_connections(0.025, 100e6, 2.5e9, chunk)
        return dict(
            alpha_s=0.025,
            alpha_p95_s=0.033,
            conn_Bps=100e6,
            agg_Bps=2.5e9,
            connections=connections,
            chunk=chunk,
            slab_coalesced=slab_active,
            source="default_s3",
        )
    local_workers = max(1, min(8, cpu_core_budget() - 2))
    if _env("QUAIL_KV_EMULATE_GBPS"):
        rate = float(os.environ["QUAIL_KV_EMULATE_GBPS"]) * 1e9
        return dict(
            alpha_s=0.0,
            file_alpha_s=2.5e-4 / local_workers,
            conn_Bps=rate,
            agg_Bps=rate,
            connections=1,
            chunk=1 << 62,
            source="emulated_gbps",
        )
    real_store = os.path.realpath(store)
    if real_store.startswith("/dev/shm/") or real_store == "/dev/shm":
        dram_rate = float(reader_bps() or 20e9)
        return dict(
            alpha_s=0.0,
            file_alpha_s=5e-5 / local_workers,
            conn_Bps=dram_rate,
            agg_Bps=dram_rate,
            connections=1,
            chunk=1 << 62,
            source="tmpfs_dram",
        )
    rate = 0.53e9
    has_disk_rate = False
    source = "default_local"
    local_profile = {}
    ssd_prof = _find_ssd_profile_path(store)
    if ssd_prof:
        try:
            with open(ssd_prof) as f:
                sp = json.load(f)
            rate = float(sp.get("best_direct_GBps") or sp["GBps"]) * 1e9
            source = f"ssd_profile:{os.path.basename(ssd_prof)}"
            if sp.get("method") == "lore_full_documents" and len(sp.get("device_Bps", {})) > 1:
                local_profile = {"device_Bps": sp["device_Bps"], "readers": sp["readers"]}
            has_disk_rate = True
        except (OSError, ValueError, KeyError):
            pass
    bound = _bound_storage()
    if not has_disk_rate and not bound:
        cur = os.path.abspath(store)
        for _ in range(5):
            cand = os.path.join(cur, ".rate.json")
            if os.path.isfile(cand):
                try:
                    with open(cand) as f:
                        rate = float(json.load(f)["GBps"]) * 1e9
                    source = "rate.json"
                    has_disk_rate = True
                    break
                except (OSError, ValueError, KeyError):
                    pass
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    profiled = reader_bps()
    if profiled:
        if has_disk_rate or (not bound and _env("QUAIL_KV_DIRECT") == "1"):
            # ComputeProfile `reader_Bps` is a host-copy ceiling clamp, never
            # overwriting a slower physical NVMe/EBS device rate!
            if profiled < rate:
                rate, source = profiled, f"{source}+cpu_clamp"
        else:
            rate, source = profiled, "profiled_readers"
    return dict(
        alpha_s=0.0,
        file_alpha_s=2.5e-4 / local_workers,
        conn_Bps=rate,
        agg_Bps=rate,
        connections=1,
        chunk=1 << 62,
        source=source,
        **local_profile,
    )


def reader_bps():
    """Profiled local reader throughput (bytes/s), scaled by io_curve under CPU caps.

    The most the prefetch threads copy into pinned memory, measured unthrottled from a
    store in memory. When available CPU cores restrict local I/O threads below the
    profiled `io_curve` peak, scales proportionally from `io_curve` so the planner
    never over-estimates storage bandwidth on CPU-constrained hosts.
    """
    entry = measured()
    if not entry or not entry.get("reader_Bps"):
        return None
    base = float(entry["reader_Bps"])
    curve = entry.get("io_curve") or {}
    if curve:
        parsed = sorted(
            (int(k), float(v)) for k, v in curve.items() if float(v) > 0
        )
        if parsed:
            peak = max(v for _, v in parsed)
            k_eff = max(1, read_split())
            cur_v = parsed[0][1]
            for k, v in parsed:
                if k <= k_eff:
                    cur_v = v
            if peak > 0 and cur_v < peak:
                return base * (cur_v / peak)
    return base


def planned_bps(model):
    """The read rate a decision assumes: the store's, within the readers' limit."""
    limit = reader_bps()
    return min(model["agg_Bps"], limit) if limit else model["agg_Bps"]


def io_stall_seconds(model, rate=None):
    """No-progress window shared by the rate estimator and scheduler guard."""
    if rate is None:
        rate = model["agg_Bps"]
    chunk_s = min(model["chunk"], 64 << 20) / max(rate, 1.0) + model["alpha_s"]
    return max(0.5, 4 * chunk_s)


def read_seconds(model, num_bytes):
    """Connection-seconds of one read: alpha per request plus bytes / conn rate."""
    if model.get("slab_coalesced"):
        requests = max(num_bytes / max(model["chunk"], 1), 0.02)
    else:
        requests = max(1, math.ceil(num_bytes / model["chunk"]))
    file_alpha = float(model.get("file_alpha_s", 0.0))
    return file_alpha + requests * model["alpha_s"] + num_bytes / model["conn_Bps"]


# GPU time per loaded token (us) for H2D + decode + scatter on H100 PCIe + Qwen3-8B,
# from kv-reuse-benchmark/scripts/profile_restore.py (fp8/int4: earlier measurement)
DECODE_US = {
    "bf16": 2.93,
    "raw": 2.93,
    "fp8": 3.45,
    "int4": 3.45,
    "bf16z": 2.78,
    "bf16zc": 2.93,
    "bf16e8": 2.75,
    "tbp": 2.75,
    "exp_ans": 2.75,
    "auto": 2.75,
    "fp16e5": 2.75,
    "fp16p8": 3.85,
    "fp8e4x2": 1.65,
    "fp8ans": 1.72,
    "fp32e8": 4.20,
    "int8zz": 1.75,
    "nvfp4ans": 1.25,
}


# ---------------------------------------------------------------- calibration
# The plan and the fallback weigh prefill seconds against read seconds. The prefill and
# restore times depend on the GPU and the model, so they are measured: every run with a
# store times its forward passes and restores, and the fit is kept per GPU and model.
# A costed run requires its own complete profile. Collection uses an explicit
# control so a missing calibration cannot silently change the benchmark arm.
_HARDWARE = {"key": None}


def profiling() -> bool:
    """QUAIL_KV_PROFILE=1: this run profiles the hardware; it records time constants.

    Every coefficient the cost model decides from comes from a profiling run on the
    hardware (GPU, CPU, model) it runs on; other runs only read them, so a query's
    decisions do not drift with the runs before it. Use the explicit Load All
    control when collecting restore and I/O measurements.
    """
    return _env("QUAIL_KV_PROFILE") == "1"


def cpu_name() -> str:
    """The host CPU's model name: the readers' copy rate depends on it."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or "cpu"
_FITS = {}                 # key -> (root, validated entry)
_FIT_LOCK = threading.RLock()
MIN_FIT_PASSES = 4         # passes a fit needs
MIN_FIT_TOKENS = 1024      # shorter passes are mostly launch overhead
MIN_RESTORE_TOKENS = 256   # shorter restores time mostly their launches
RESTORE_QUANTILE = 0.2     # of a run's restore seconds per token
FIT_DECAY = 0.8            # weight of the earlier runs when a run is added
_SUMS = ("tt", "tp", "pp", "ty", "py", "passes", "restore_tokens", "restore_s",
         "restore_docs", "restore_host_s", "host_t", "host_tt", "host_th",
         "start_n", "start_d", "start_dd", "start_y", "start_dy")
# restores timed from the landed copy, a run's least contended fifth (12/06); sums an
# earlier Quail wrote timed the copy and the waits behind passes and are dropped
RESTORE_METHOD = 3  # 3: per-token rate from restores of 256 tokens or more only


def pcie_link(torch, index) -> str:
    """The GPU's PCIe link, 'pcie<GT/s>x<width>' from sysfs, or 'pcie-unknown'.

    Two pods with the same GPU and CPU names differed in it (x8 against x16), and the
    copy rate to the GPU follows it.
    """
    try:
        p = torch.cuda.get_device_properties(index)
        path = (f"/sys/bus/pci/devices/{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:"
                f"{p.pci_device_id:02x}.0")
        with open(f"{path}/current_link_speed") as f:
            speed = f.read().split()[0]
        with open(f"{path}/current_link_width") as f:
            width = f.read().strip()
        return f"pcie{speed}x{width}"
    except (OSError, AttributeError, ValueError, IndexError):
        return "pcie-unknown"


def hardware_name(torch, device=None) -> str:
    """This machine as a profile names it.

    The GPU's model, its PCIe link and its own id (the last 8 hex digits of its
    UUID), the host CPU's model and the CPUs this process may run on. A profile is
    measured on one machine: another GPU of the same model, another link width or
    another CPU allotment gets its own, so new hardware is always profiled again.
    """
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 0
    if getattr(device, "type", None) == "cpu":
        return f"CPU {cpu_name()} {cpus}cpu"
    index = getattr(device, "index", device)
    if index is None:
        index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    uuid = str(getattr(props, "uuid", "")).replace("-", "")[-8:] or "unknown"
    return (f"{torch.cuda.get_device_name(index)} {pcie_link(torch, index)} "
            f"gpu-{uuid} {cpu_name()} {cpus}cpu")


def set_hardware(key, *, engine="quail", layout=None) -> None:
    """Name the GPU and model whose time constants this process measures and uses."""
    if (_HARDWARE.get("key"), _HARDWARE.get("engine"), _HARDWARE.get("layout")) != (
            key, engine, layout):
        _HARDWARE.pop("bundle_pin", None)
    _HARDWARE.update(key=key, engine=engine, layout=layout, context=None, used=None)
    _FITS.clear()
    _FIT_CHECKED.clear()
    _FIT_SOLVED.clear()


def _profile_context():
    from lore.core.profile_context import identify

    if _HARDWARE.get("context") is None:
        _HARDWARE["context"] = identify(
            _HARDWARE["key"], _HARDWARE.get("engine", "quail"), _HARDWARE.get("layout"), codec()
        )
    return _HARDWARE["context"]


def _fit_path(key):
    root = _env("QUAIL_KV_CALIBRATION") or os.path.join(
        lore_env("QUAIL_CACHE_DIR") or os.path.expanduser("~/.cache/quail"),
        "kv_calibration")
    name = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)
    engine = _HARDWARE.get("engine", "quail")
    return os.path.join(root, f"{name}.{engine}.json")


_FIT_CHECKED = {}  # key -> when measured() last looked at the file
_FIT_SOLVED = {}  # id(entry) -> (entry, fit_pass_seconds(entry))


def measured(*, refresh=False):
    """This GPU and model's measured sums, or None before the first run with a store."""
    key = _HARDWARE["key"]
    if key is None:
        return None
    if _env("QUAIL_KV_MEASURED_PROFILE"):
        # Never mix the driver's measured bundle with a different local fit.
        return None
    # A required plan pins one fit across all its per-document cost calls.
    # Unplanned diagnostics can look for a new fit once per second.
    now = time.monotonic()
    held = _FITS.get(key)
    root = _env("QUAIL_KV_CALIBRATION") or lore_env("QUAIL_CACHE_DIR")
    if (not refresh and held is not None and held[0] == root
            and (_HARDWARE.get("used") or now - _FIT_CHECKED.get(key, -1.0) < 1.0)):
        return held[1]
    # Publish only the validated result. Readers must never observe a
    # temporary miss while another thread refreshes an unchanged fit.
    with _FIT_LOCK:
        _HARDWARE["context"] = None
        entry = _read_fit(key)
        if entry and _HARDWARE.get("used") not in (None, _HARDWARE.get("verified")):
            raise RuntimeError("calibration changed during the current query")
        _FITS[key] = (root, entry)
        _FIT_CHECKED[key] = now
        return entry


def _read_fit(key):
    from lore.core.profile_context import digest

    try:
        with open(_fit_path(key)) as f:
            entry = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(entry, dict) or entry.get("key") != key or not entry.get("profiled"):
        return None
    if entry.get("environment") != _profile_context():
        return None
    checksum = entry.pop("measurement_sha256", None)
    try:
        if checksum != digest(entry):
            return None
    except ValueError:
        return None
    _HARDWARE["verified"] = checksum
    return entry


def calibration_evidence():
    """Return the exact measured profile used by a required cost plan."""
    used = _HARDWARE.get("used")
    if not used:
        return None
    return {"measurement_sha256": used, "engine": _HARDWARE["engine"]}


def fit_pass_seconds(sums):
    """Least squares of pass seconds on tokens and attention pairs.

    Args:
        sums: The products over the measured passes: tokens x tokens ("tt"),
            tokens x pairs ("tp"), pairs x pairs ("pp"), tokens x seconds ("ty")
            and pairs x seconds ("py").

    Returns:
        Seconds per token and seconds per attention pair; the pairs' share is
        zero when the passes cannot tell the two apart.
    """
    tt, tp, pp, ty, py = (sums[k] for k in ("tt", "tp", "pp", "ty", "py"))
    det = tt * pp - tp * tp
    if pp > 0 and det > 1e-6 * tt * pp:
        per_token = (ty * pp - py * tp) / det
        per_pair = (py * tt - ty * tp) / det
        if per_token > 0 and per_pair >= 0:
            return per_token, per_pair
    return (ty / tt if tt else 0.0), 0.0


def prefill_coefficients():
    """(a1, a2) in ms of prefill_seconds: set by hand, or measured here, or None."""
    if _env("QUAIL_KV_A1_MS"):
        return (float(os.environ["QUAIL_KV_A1_MS"]),
                float(_env("QUAIL_KV_A2_MS") or 0.0))
    entry = measured()
    if not entry or entry.get("passes", 0) < MIN_FIT_PASSES:
        return None
    fit = _FIT_SOLVED.get(id(entry))
    if fit is None or fit[0] is not entry:
        fit = (entry, fit_pass_seconds(entry))
        _FIT_SOLVED.clear()
        _FIT_SOLVED[id(entry)] = fit
    per_token, per_pair = fit[1]
    if per_token <= 0:
        return None
    # one n-token document attends to n (n + 1) / 2 pairs
    return per_token * 1e3, per_pair / 2 * 1e3


def profile_complete(entry=None) -> bool:
    """Whether a profile holds every coefficient the cost model uses.

    The prefill fit, the restore rate, the restore's host time, the readers'
    throughput and the query start: all measured on this hardware in profiling runs.
    """
    entry = measured() if entry is None else entry
    return bool(entry and entry.get("profiled")
                and entry.get("passes", 0) >= MIN_FIT_PASSES
                and entry.get("restore_method") == RESTORE_METHOD
                and entry.get("calibrated_codec") == codec()
                and all(type(entry.get(k)) in (float, int) and math.isfinite(entry[k])
                        and entry[k] > 0 for k in ("reader_Bps", "restore_tokens", "restore_s",
                                                  "host_min", "start_n", "start_y")))


def calibrated() -> bool:
    """Whether every time constant is known for this hardware and model.

    A complete profile, or prefill coefficients set by hand (QUAIL_KV_A1_MS, for
    what-if runs and tests). A partial profile decides nothing: its missing
    coefficients would come from another machine's defaults.
    """
    if prefill_coefficients() is None:
        return False
    return bool(_env("QUAIL_KV_A1_MS")) or profile_complete()


def require_profile() -> None:
    """Reject missing or changed calibration for explicitly costed runs.

    Profiling and unplanned diagnostics can run before calibration. The primary
    policy requires a measured fit on both engines.
    """
    if profiling() or not _profile_required():
        return
    bundle = _env("QUAIL_KV_MEASURED_PROFILE")
    if bundle:
        from lore.core.hybrid_calibration import verify_worker

        if _HARDWARE.get("engine") != "vllm" or not _HARDWARE.get("key"):
            raise RuntimeError("A measured vLLM bundle needs an initialized vLLM worker")
        verified = verify_worker(bundle, codec())
        _HARDWARE["context"] = None
        context = _profile_context()
        previous = _HARDWARE.get("bundle_pin")
        if previous and previous != (verified, context):
            raise RuntimeError("vLLM calibration or environment changed during the run")
        _HARDWARE.update(bundle_pin=(verified, context), used=verified)
        return
    overrides = ("A1_MS", "A2_MS", "TDEC_US", "WAVE_SETUP_MS", "RESTORE_OVERHEAD_US")
    if any(_env("QUAIL_KV_" + opt) for opt in overrides):
        raise RuntimeError("a required profile cannot use manual cost coefficients")
    # Validate again at planning boundaries, including rapid file replacements
    # and environment changes within a long-lived engine.
    key = _HARDWARE["key"]
    measured(refresh=True)
    if not calibrated():
        if not key:
            raise RuntimeError("no complete profile: hardware and model are not initialized")
        raise RuntimeError(
            f"no complete profile for {key!r} in {_fit_path(key)}: profile this "
            "hardware first (QUAIL_KV_PROFILE=1 runs; the benchmark's "
            "scripts/hw_profile.py)")
    _HARDWARE["used"] = _HARDWARE["verified"]


def record_measurements(passes, restores) -> None:
    """Add a run's timed passes and restores to this GPU and model's fit.

    Args:
        passes: (tokens, attention pairs, GPU seconds) per forward pass.
        restores: (tokens, GPU seconds[, host seconds]) per restored document; the
            host seconds launch the restore while the scheduler, and so the GPU,
            waits on it.
    """
    key = _HARDWARE["key"]
    if not profiling():  # the constants come from profiling runs only
        return
    passes = [m for m in passes if m[0] >= MIN_FIT_TOKENS and m[2] > 0]
    hosts = [(m[0], m[2]) for m in restores if len(m) > 2]
    restores = [m[:2] for m in restores if m[1] > 0]
    if key is None or not (passes or restores or hosts):
        return
    earlier = measured() or {}
    entry = {k: FIT_DECAY * earlier.get(k, 0.0) for k in _SUMS}
    for k in (
        "host_min",
        "restore_min",
        "restore_rate_min",
        "reader_Bps",
        "h2d_Bps",
        "io_curve",
        "knee_tokens",
        "restore_busy_ratio",
        "pass_host_sum",
        "pass_host_n",
        "calibrated_codec",
    ):  # preserved across measurement updates
        if k in earlier:
            entry[k] = earlier[k]
    if earlier.get("restore_method") != RESTORE_METHOD:
        entry["restore_tokens"] = entry["restore_s"] = 0.0
    entry["restore_docs"] += len(hosts)
    entry["restore_host_s"] += sum(h for _, h in hosts)
    entry["host_t"] += sum(t for t, _ in hosts)
    entry["host_tt"] += sum(t * t for t, _ in hosts)
    entry["host_th"] += sum(t * h for t, h in hosts)
    if hosts:  # the least host time any restore took: the launch itself
        entry["host_min"] = min(earlier.get("host_min", math.inf),
                                min(h for _, h in hosts))
    for tokens, pairs, seconds in passes:
        entry["tt"] += tokens * tokens
        entry["tp"] += tokens * pairs
        entry["pp"] += pairs * pairs
        entry["ty"] += tokens * seconds
        entry["py"] += pairs * seconds
        entry["passes"] += 1
    # a restore runs on its own stream beside the passes, and its elapsed time counts
    # the kernels it waited behind: the fastest fifth per token ran beside the least
    # a short restore's time is its kernels' fixed cost (restore_min), not a rate:
    # FEV-1's 90-token restores ran 15 us per token against 1.1 us for CUAD's
    rates = sorted(seconds / tokens for tokens, seconds in restores
                   if tokens >= MIN_RESTORE_TOKENS)
    if restores:  # the least GPU time any restore took: its kernels' fixed cost
        entry["restore_min"] = min(earlier.get("restore_min", math.inf),
                                   min(s for _, s in restores))
    if rates:
        rate = rates[int(RESTORE_QUANTILE * (len(rates) - 1))]
        tokens = sum(t for t, _ in restores if t >= MIN_RESTORE_TOKENS)
        entry["restore_tokens"] += tokens
        entry["restore_s"] += tokens * rate
        # beside a full prefill pass every restore shares the SMs and times slow (35 us
        # per token on SALES-1 and IMDB-1 with Qwen3-4B, 1.0 us with the GPU free), and
        # what loading costs is the restore's own work: the least rate a run saw
        entry["restore_rate_min"] = min(earlier.get("restore_rate_min", math.inf), rate)
        entry["calibrated_codec"] = "bf16" if backend_mode() == "lmcache" else codec()
    entry.update(key=key, restore_method=RESTORE_METHOD, profiled=True,
                 updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_fit(key, entry)


def record_reader_rate(nbytes, seconds) -> None:
    """Keep the most bytes/s the readers delivered in a profiling run (unthrottled)."""
    key = _HARDWARE["key"]
    if key is None or not profiling() or nbytes < (1 << 30) or seconds <= 0:
        return
    entry = dict(measured() or {})
    entry["reader_Bps"] = max(entry.get("reader_Bps", 0.0), nbytes / seconds)
    entry.update(key=key, profiled=True,
                 updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _write_fit(key, entry)


def _write_fit(key, entry):
    from lore.core.profile_context import digest

    path = _fit_path(key)
    entry = dict(entry, environment=_profile_context())
    entry.pop("measurement_sha256", None)
    entry["measurement_sha256"] = digest(entry)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(entry, f)
    os.replace(tmp, path)
    _FITS.pop(key, None)


def _hw_geometry_and_dtype() -> tuple[int, int, int, int, float]:
    """Parse `(layers, heads, dim, dtype_id, elem_bytes)` from `_HARDWARE['key']`."""
    import re
    from lore.core import kv_codec

    key = _HARDWARE["key"] or ""
    layers, heads, dim = 36, 8, 128
    match = re.search(r"(\d+)x(\d+)x(\d+)", key)
    if match:
        layers, heads, dim = (int(g) for g in match.groups())
    tail = key.rsplit(" ", 1)[-1].strip().lower() if key else "bfloat16"
    if tail in ("float8_e4m3fn", "float8_e4m3fnuz", "fp8_e4m3", "fp8"):
        dt_id, elem_b = kv_codec.DTypeId.FP8_E4M3, 1.0
    elif tail in ("float8_e5m2", "float8_e5m2fnuz", "fp8_e5m2"):
        dt_id, elem_b = kv_codec.DTypeId.FP8_E5M2, 1.0
    elif tail in ("float16", "fp16", "half"):
        dt_id, elem_b = kv_codec.DTypeId.FP16, 2.0
    elif tail in ("float32", "fp32", "float"):
        dt_id, elem_b = kv_codec.DTypeId.FP32, 4.0
    elif tail in ("int8",):
        dt_id, elem_b = kv_codec.DTypeId.INT8, 1.0625
    elif tail in ("nvfp4", "nvfp4_packed"):
        dt_id, elem_b = kv_codec.DTypeId.NVFP4_PACKED, 0.5625
    elif tail in ("int4", "int4_packed"):
        dt_id, elem_b = kv_codec.DTypeId.INT4_PACKED, 0.5625
    else:
        dt_id, elem_b = kv_codec.DTypeId.BF16, 2.0
    return layers, heads, dim, int(dt_id), elem_b


def _kv_bytes_per_token_for_codec(c_name: str) -> int:
    """Expected stored bytes per token for codec `c_name` on active hardware geometry."""
    from lore.core import kv_codec

    layers, heads, dim, dt_id, elem_b = _hw_geometry_and_dtype()
    raw = int(round(layers * 2 * heads * dim * elem_b))
    if c_name in ("bf16", "raw"):
        return max(1, raw)
    if c_name == "fp8":
        return max(1, int(layers * 2 * heads * dim * 2 * 0.52))
    if c_name == "int4":
        return max(1, int(layers * 2 * heads * dim * 2 * 0.28))
    if c_name == "bf16e8" and dt_id == kv_codec.DTypeId.BF16:
        return max(1, int(raw / 1.452))
    if c_name == "bf16zc" and dt_id == kv_codec.DTypeId.BF16:
        return max(1, int(raw / 1.62))
    if c_name == "bf16z" and dt_id == kv_codec.DTypeId.BF16:
        return max(1, int(raw / 1.44))
    if c_name == "fp8ans":
        return max(1, int(raw / 1.14))
    comp_ratio = kv_codec.EXPECTED_COMPRESSION_RATIO.get(dt_id, 1.0)
    return max(1, int(raw / max(comp_ratio, 1.0)))


def _codec_restore_delta_us(entry: dict) -> float:
    """Physical PCIe H2D + ANS decode delta (us/tok) when runtime codec != calibrated_codec."""
    cal_c = str(entry.get("calibrated_codec") or "bf16e8")
    cur_c = "bf16" if backend_mode() == "lmcache" else codec()
    if cur_c == cal_c:
        return 0.0
    b_cal = _kv_bytes_per_token_for_codec(cal_c)
    b_cur = _kv_bytes_per_token_for_codec(cur_c)
    cal_is_raw = cal_c in ("bf16", "raw")
    cur_is_raw = cur_c in ("bf16", "raw")
    if b_cal == b_cur and cal_is_raw == cur_is_raw:
        return 0.0
    layers, heads, dim, _, elem_b = _hw_geometry_and_dtype()
    raw_b = layers * 2 * heads * dim * elem_b
    h2d = max(float(entry.get("h2d_Bps") or 0.0) or pcie_h2d_bps(), 4e9)
    ans_bw = 580e9  # GPU ANS + fused scatter bandwidth (~580 GB/s on H100)
    cal_ans_s = 0.0 if cal_is_raw else (raw_b / ans_bw)
    cur_ans_s = 0.0 if cur_is_raw else (raw_b / ans_bw)
    return ((b_cur - b_cal) / h2d + (cur_ans_s - cal_ans_s)) * 1e6


def decode_us():
    """GPU time per loaded token (us); adjusts for PCIe H2D delta across codecs."""
    if _env("QUAIL_KV_TDEC_US"):
        return float(os.environ["QUAIL_KV_TDEC_US"])
    entry = measured()
    if entry and math.isfinite(entry.get("restore_rate_min", math.inf)):
        return max(0.2, entry["restore_rate_min"] * 1e6 + _codec_restore_delta_us(entry))
    if (entry and entry.get("restore_tokens", 0) > 0
            and entry.get("restore_method") == RESTORE_METHOD):
        return max(
            0.2,
            entry["restore_s"] / entry["restore_tokens"] * 1e6
            + _codec_restore_delta_us(entry),
        )
    if lore_env("QUAIL_KV_DECODE", "gpu") == "cpu":
        return DECODE_US["bf16"]
    c = "bf16" if backend_mode() == "lmcache" else codec()
    return DECODE_US.get(c, DECODE_US["bf16"])


def restore_contended_us():
    """Profiled concurrent GPU restore time per loaded token (us).

    Uses the profiled ``restore_s / restore_tokens`` measured alongside active
    forward passes rather than the isolated minimum ``restore_rate_min``.
    """
    if _env("QUAIL_KV_TDEC_US"):
        return float(os.environ["QUAIL_KV_TDEC_US"])
    entry = measured()
    if (
        entry
        and entry.get("restore_tokens", 0) > 0
        and entry.get("restore_method") == RESTORE_METHOD
    ):
        return max(
            0.2,
            entry["restore_s"] / entry["restore_tokens"] * 1e6
            + _codec_restore_delta_us(entry),
        )
    return decode_us()


def record_startup(documents, seconds) -> None:
    """Add one query start (creation to first pass) to this hardware's profile."""
    if not profiling() or _HARDWARE["key"] is None or seconds <= 0:
        return
    entry = dict(measured() or {})
    for k in ("start_n", "start_d", "start_dd", "start_y", "start_dy"):
        entry.setdefault(k, 0.0)
    entry["start_n"] += 1
    entry["start_d"] += documents
    entry["start_dd"] += documents * documents
    entry["start_y"] += seconds
    entry["start_dy"] += documents * seconds
    entry.update(key=_HARDWARE["key"], profiled=True)
    _write_fit(_HARDWARE["key"], entry)


def startup_seconds(documents):
    """A query's start before its first pass: fixed + per document, fitted.

    0 before any profiled start.
    """
    entry = measured() or {}
    n = entry.get("start_n", 0)
    if n <= 0:
        return 0.0
    d, dd, y, dy = (entry.get(k, 0.0) for k in ("start_d", "start_dd", "start_y",
                                                  "start_dy"))
    det = n * dd - d * d
    if det <= 1e-9 * max(1.0, n * dd):
        return y / n
    per_document = (n * dy - d * y) / det
    fixed = (y - per_document * d) / n
    if per_document < 0:
        return y / n
    return max(0.0, fixed) + per_document * documents


def restore_host_fit():
    """(seconds per document, seconds per token) the host spends on one restore.

    The scheduler launches restores between passes, so the GPU waits that long per
    loaded document: a fixed launch, and the wait for the copy, which grows with the
    document. Fitted by least squares over the measured restores; with one document
    size only (no spread to tell them apart), all of it counts per token, which never
    keeps a document from loading on a guess. (0, 0) before any restore.
    """
    entry = measured() or {}
    n = entry.get("restore_docs", 0)
    if n <= 0:
        return 0.0, 0.0
    t, tt, h, th = (entry.get(k, 0.0) for k in ("host_t", "host_tt", "restore_host_s",
                                                "host_th"))
    if t <= 0:  # sums from before the token counts (kv-reuse b1109813): not usable
        return 0.0, 0.0
    det = n * tt - t * t
    if det <= 1e-6 * n * tt:
        return 0.0, h / t
    per_token = (n * th - t * h) / det
    fixed = (h - per_token * t) / n
    if per_token < 0:
        return h / n, 0.0
    if fixed < 0:
        return 0.0, h / t
    return fixed, per_token


def restore_overhead_s(n=0):
    """GPU seconds one document's restore launch can cost, measured; 0 before any.

    The least host time any restore took: the launch of its copy, decode and
    scatter. Longer host times wait for the copy or for the stream, and the GPU
    keeps computing the passes already queued meanwhile (SALES-1 on a 4B model:
    42 ms of host time per 1.2k-token document, yet reading them ran 1.33x faster),
    so only the launch idles a GPU that has nothing queued. restore_host_fit()
    keeps the fixed and per-token split for analysis. QUAIL_KV_RESTORE_OVERHEAD_US
    sets it by hand.
    """
    if _env("QUAIL_KV_RESTORE_OVERHEAD_US"):
        return float(os.environ["QUAIL_KV_RESTORE_OVERHEAD_US"]) * 1e-6
    least = (measured() or {}).get("host_min", math.inf)
    return least if math.isfinite(least) else 0.0


def wave_setup_s() -> float:
    """One-time host/scheduler wave startup cost for spawning a new Prefetcher wave."""
    val = _env("QUAIL_KV_WAVE_SETUP_MS")
    if val is not None:
        return max(0.0, float(val) * 1e-3)
    return 0.022


def decode_step_s() -> float:
    """Per-step autoregressive multi-token decode duration (weight-streaming seconds)."""
    val = _env("QUAIL_KV_DECODE_STEP_MS")
    if val is not None:
        return max(0.0, float(val) * 1e-3)
    entry = measured() or {}
    if entry.get("decode_step_ms"):
        return max(0.0, float(entry["decode_step_ms"]) * 1e-3)
    return 0.0065


def encoder_coefficients(modality: str) -> tuple[float, float]:
    """Return (base_ms, per_token_ms) for a modality encoder ('image' or 'audio')."""
    mod = (modality or "text").lower()
    if mod in ("text", ""):
        return 0.0, 0.0
    if mod in ("image", "img", "vision", "video"):
        b_env, t_env = _env("QUAIL_KV_IMG_BASE_MS"), _env("QUAIL_KV_IMG_TOK_MS")
        if b_env is not None or t_env is not None:
            return float(b_env or 0.0), float(t_env or 0.0)
        mm = (measured() or {}).get("mm_encoder", {}).get("image")
        if mm:
            return float(mm.get("base_ms", 0.0)), float(mm.get("tok_ms", 0.0))
        return 0.0, 0.0
    if mod in ("audio", "aud", "speech"):
        b_env, t_env = _env("QUAIL_KV_AUD_BASE_MS"), _env("QUAIL_KV_AUD_TOK_MS")
        if b_env is not None or t_env is not None:
            return float(b_env or 0.0), float(t_env or 0.0)
        mm = (measured() or {}).get("mm_encoder", {}).get("audio")
        if mm:
            return float(mm.get("base_ms", 0.0)), float(mm.get("tok_ms", 0.0))
        return 0.0, 0.0
    return 0.0, 0.0


def encoder_seconds(modality: str, mm_tokens: int) -> float:
    """GPU+decode seconds of running a modality encoder producing `mm_tokens` tokens."""
    if mm_tokens <= 0:
        return 0.0
    base_ms, tok_ms = encoder_coefficients(modality)
    if base_ms <= 0.0 and tok_ms <= 0.0:
        return 0.0
    return max(0.0, (base_ms + tok_ms * float(mm_tokens)) * 1e-3)


def spans_encoder_seconds(
    mm_spans, covered_until: int, already_computed: int = 0
) -> float:
    """Total encoder seconds saved when external KV covers `[already_computed, covered_until)`.

    Matches vLLM V1 `_try_schedule_encoder_inputs`: an encoder span `[offset, offset + length)`
    is skipped iff its entire token range is covered (`offset + length <= covered_until`) and
    was not already computed locally (`offset + length > already_computed`).
    """
    if not mm_spans or covered_until <= already_computed:
        return 0.0
    saved = 0.0
    for span in mm_spans:
        if len(span) >= 4:
            _, offset, length, modality = span[:4]
        else:
            _, offset, length = span[:3]
            modality = "image"
        end = int(offset) + int(length)
        if int(length) > 0 and end > already_computed and end <= covered_until:
            saved += encoder_seconds(str(modality), int(length))
    return saved


def incremental_prefill_seconds(n: int, shared: int = 0) -> float:
    """GPU seconds to prefill `n` tokens given `shared` resident prefix tokens."""
    if n <= 0 or shared >= n:
        return 0.0
    if shared <= 0:
        return prefill_seconds(n)
    return max(0.0, prefill_seconds(n) - prefill_seconds(shared))


def worth_loading(
    n, suffix_tokens=0, suffix_squares=None, shared=0, encoder_s: float = 0.0
):
    """Quail's admission hook. Keep all candidates for the shared batch planner."""
    if overlap_enabled() and plan_mode() == "calibrated":
        return True
    return _profitable_read(n, suffix_tokens, suffix_squares, shared, encoder_s)


def _profitable_read(n, suffix_tokens=0, suffix_squares=None, shared=0, encoder_s=0.0):
    """Whether loading an n-token document costs the GPU less than prefilling it.

    With a shared prefix of `shared` tokens already computed or loaded on an ancestor,
    recomputing costs `incremental_prefill_seconds(n, shared) + encoder_s`.
    """
    if not calibrated():
        return True
    least = (measured() or {}).get("restore_min", 0.0)
    restore = max(n * decode_us() * 1e-6, least if math.isfinite(least) else 0.0)
    own = (rows_seconds(0, suffix_tokens, suffix_squares)
           if suffix_squares is not None and suffix_rows()
           else prefill_seconds(suffix_tokens))
    launch = max(0.0, restore_overhead_s(n) - own)
    return (
        incremental_prefill_seconds(n, shared) + max(0.0, float(encoder_s))
        > restore + launch
    )


def prefill_seconds(n):
    """Prefill seconds of one n-token document: a1 n + a2 n^2.

    Defaults are H100 PCIe + Qwen3-8B: the shape from scripts/profile_prefill.py (vLLM,
    packed batches) scaled so the sum over CUAD-5 matches one Quail recompute run.
    """
    coefficients = prefill_coefficients()
    if coefficients is None:
        raise RuntimeError(
            f"no prefill time is measured for {_HARDWARE['key']}: run a query with "
            "a KV store first, or set QUAIL_KV_A1_MS and QUAIL_KV_A2_MS")
    a1, a2 = coefficients
    return (a1 * n + a2 * n * n) * 1e-3


def suffix_seconds(n, s):
    """GPU seconds of s suffix tokens computed after an n-token prefix.

    The prefill model's extra cost of the longer sequence: s tokens of the linear
    term, and the attention of those tokens over the whole prefix.
    """
    return prefill_seconds(n + s) - prefill_seconds(n)


def suffix_rows() -> bool:
    """Price each document's suffix rows individually (QUAIL_KV_SUFFIX_ROWS=0 off)."""
    return _env("QUAIL_KV_SUFFIX_ROWS") != "0"


def rows_seconds(n, total, squares):
    """GPU seconds of suffix rows after an n-token prefix, each row its own sequence.

    The sum over rows of prefill(n + l) - prefill(n) = a1 l + a2 (2 n l + l^2), from
    the rows' total tokens and the sum of their squared lengths.
    """
    coefficients = prefill_coefficients()
    if coefficients is None:
        raise RuntimeError(f"no prefill time is measured for {_HARDWARE['key']}")
    a1, a2 = coefficients
    return (a1 * total + a2 * (squares + 2 * n * total)) * 1e-3


def document_suffix_seconds(n, total, squares=None):
    """A document's suffix seconds, row by row or as one sequence.

    Row by row with QUAIL_KV_SUFFIX_ROWS and the rows' squared lengths, else as one
    sequence of `total` tokens.
    """
    if squares is not None and suffix_rows():
        return rows_seconds(n, total, squares)
    return suffix_seconds(n, total)


def parents_first_mode() -> str:
    """Read order of planned loads when prefixes are shared (default: 'demand').

    demand (default): planned-load ancestors of queued recompute documents in queue
        order, root first, then an adjacent child run, then independent loads longest first.
    tree: prefix-tree admission order.
    0: longest first.
    """
    value = _env("QUAIL_KV_PARENTS_FIRST")
    if value == "0":
        return "off"
    if value == "tree":
        return "tree"
    return "demand"


def parents_first() -> bool:
    """Whether planned loads follow the documents waiting on them."""
    return parents_first_mode() != "off"


def topological_ancestors_first(loads, parent):
    """Preserve `loads` order while pulling any unplaced ancestor in `loads` ahead of its child."""
    wanted = set(loads)
    placed, order = set(), []
    for a in loads:
        if a not in wanted or a in placed:
            continue
        chain, cur, hops = [a], (parent[a] if a < len(parent) else None), 0
        while cur is not None and hops <= len(parent):
            if cur in wanted and cur not in placed:
                chain.append(cur)
            cur = parent[cur] if cur < len(parent) else None
            hops += 1
        for node in reversed(chain):
            if node not in placed:
                placed.add(node)
                order.append(node)
    return order


def demand_order(loads, queue, parent, lengths):
    """Planned loads in the order the queued documents need them.

    Walks the queue (the documents to prefill, in admission order); for each, its
    ancestors in the prefix tree that are planned loads not yet placed, root first,
    so no independent read delays a queued dependency. Continue the last
    path while consecutive planned loads are direct children. The remaining
    loads follow longest first, with loaded ancestors before descendants
    so bounded pinned staging never waits on an unread parent.

    Args:
        loads: Planned loads (anchors).
        queue: Anchors to prefill, in admission order.
        parent: Anchor -> its prefix-tree parent or None (Borrowing.tree_parent).
        lengths: Prefix tokens per anchor.
    """
    wanted = set(loads)
    placed, order = set(), []
    for a in queue:
        chain, p, hops = [], (parent[a] if a < len(parent) else None), 0
        while p is not None and hops <= len(parent):
            if p in wanted and p not in placed:
                chain.append(p)
            p = parent[p] if p < len(parent) else None
            hops += 1
        for p in reversed(chain):
            placed.add(p)
            order.append(p)
    if order and placed != wanted:
        # Break ties only after all queued paths. The current prefix-tree
        # traversal may already put a child right after its parent.
        for prev, child in itertools.pairwise(loads):
            if (prev == order[-1] and child not in placed
                    and child < len(parent) and parent[child] == prev):
                order.append(child)
                placed.add(child)
    rest = sorted((a for a in loads if a not in placed), key=lambda a: -lengths[a])
    return topological_ancestors_first(order + rest, parent)


def prefetch_order(loads, queue, parent, lengths, source, name, *, shared):
    """Prioritize dependencies of runnable work, grouping independent slab reads."""
    mode = parents_first_mode()
    if shared and mode == "demand":
        return demand_order(loads, queue, parent, lengths)
    if shared and mode == "tree":
        return topological_ancestors_first(loads, parent)
    ordered = sorted(loads, key=lambda a: slab_read_sort_key(source, name(a), -lengths[a]))
    return topological_ancestors_first(ordered, parent) if shared else ordered


def read_order_johnson() -> bool:
    """QUAIL_KV_ORDER=johnson: read planned loads in Johnson's two-stage order.

    Each document is a job read first, then worked on by the GPU (restore and its
    suffixes). Jobs whose read is shorter than their GPU work go first, shortest
    read first, so the GPU starts early; the rest go last, longest GPU work first,
    so the last read leaves the least work behind it.
    """
    return _env("QUAIL_KV_ORDER") == "johnson"


def johnson_order(jobs):
    """Anchors in Johnson's order; jobs = {anchor: (read seconds, gpu seconds)}."""
    first = sorted((a for a, (r, g) in jobs.items() if r < g),
                   key=lambda a: jobs[a][0])
    last = sorted((a for a, (r, g) in jobs.items() if r >= g),
                  key=lambda a: -jobs[a][1])
    return first + last


def plan_suffix() -> bool:
    """The calibrated plan counts each document's suffixes (QUAIL_KV_PLAN_SUFFIX=0 off).

    The GPU computes each document's suffixes (its questions, over its whole prefix)
    whether the prefix is loaded or prefilled; leaving that out makes the plan think
    the GPU finishes early, so it loads too few documents.
    """
    return _env("QUAIL_KV_PLAN_SUFFIX") != "0"


def decode_seconds():
    """GPU seconds a query spends decoding answers, which reads can overlap.

    Calibrate it from one recompute run of the query: its time, less the fixed
    seconds and the prefill of every document. Zero if QUAIL_KV_DECODE_S is unset.
    """
    return float(_env("QUAIL_KV_DECODE_S") or 0.0)


def _find_ssd_profile_path(hint_dir: str | None = None) -> str | None:
    """Locate an explicit or co-located `ssd_profile*.json` / `.rate.json`."""
    explicit = _env("QUAIL_KV_SSD_PROFILE")
    if explicit and explicit.lower() == "none":
        return None
    if explicit and os.path.isfile(explicit):
        return explicit
    if explicit and _bound_storage():
        raise RuntimeError("The configured SSD profile is missing")
    io_prof = _env("QUAIL_KV_IO_PROFILE")
    if io_prof:
        io_abs = os.path.abspath(io_prof)
        io_dir = os.path.dirname(io_abs)
        io_base = os.path.basename(io_abs)
        if os.path.isfile(io_abs):
            try:
                with open(io_abs) as _pf:
                    _pdata = json.load(_pf)
                if isinstance(_pdata, dict) and (
                    "best_direct_GBps" in _pdata or "GBps" in _pdata
                ) and "beta_agg_Bps" not in _pdata:
                    return io_abs
            except (OSError, ValueError):
                pass
        if _bound_storage():
            return None
        if io_base.startswith("s3_profile_"):
            sib = os.path.join(io_dir, "ssd_profile_" + io_base[len("s3_profile_") :])
            if os.path.isfile(sib):
                return sib
        sib_generic = os.path.join(io_dir, "ssd_profile.json")
        if os.path.isfile(sib_generic):
            return sib_generic
    if _bound_storage():
        return None
    for base_dir in (
        "/mnt/nvme/results",
        "/opt/dlami/nvme/results",
        "/tmp/sembench_eval",
        "/tmp/h100_work",
    ):
        if os.path.isdir(base_dir):
            if hint_dir:
                try:
                    if os.stat(hint_dir).st_dev != os.stat(base_dir).st_dev:
                        continue
                except OSError:
                    pass
            for fn in sorted(os.listdir(base_dir)):
                if fn.startswith("ssd_profile") and fn.endswith(".json"):
                    return os.path.join(base_dir, fn)
            for sub in sorted(os.listdir(base_dir)):
                sub_p = os.path.join(base_dir, sub)
                if os.path.isdir(sub_p):
                    for fn in sorted(os.listdir(sub_p)):
                        if fn.startswith("ssd_profile") and fn.endswith(".json"):
                            return os.path.join(sub_p, fn)
    ssd_dir = hint_dir or _env("QUAIL_KV_SSD_CACHE")
    if ssd_dir:
        rate_f = os.path.join(ssd_dir, ".rate.json")
        if os.path.isfile(rate_f):
            return rate_f
    return None


def ssd_model(writing_active: bool = False):
    """The SSD cache's read model: StorageProfile (with optional gamma_rw),
    emulated read rate, or 0.5 GB/s."""
    rate = 0.5e9
    gamma_rw = 1.0
    emulated = ssd_emulation()
    if emulated is not None:
        rate = emulated[0]
    profile = _find_ssd_profile_path()
    if profile and emulated is None:
        with open(profile) as f:
            p = json.load(f)
        rate = float(p.get("best_direct_GBps") or p["GBps"]) * 1e9
        gamma_rw = float(p.get("gamma_rw", 1.0))
    if writing_active and 0.1 <= gamma_rw < 1.0:
        rate *= gamma_rw
    return dict(
        alpha_s=0.0,
        conn_Bps=rate,
        agg_Bps=rate,
        connections=1,
        chunk=1 << 62,
        gamma_rw=gamma_rw,
        source="ssd",
    )


def ssd_emulation():
    """(read, write) bytes per second of QUAIL_KV_EMULATE_SSD, or None."""
    spec = _env("QUAIL_KV_EMULATE_SSD")
    if not spec:
        return None
    read_gbps, write_gbps = (float(x) for x in spec.split(":"))
    return read_gbps * 1e9, write_gbps * 1e9


class DevicePace:
    """A shared device rate: each caller sleeps until its bytes would have moved."""

    def __init__(self, rate):
        self.rate = rate
        self.lock = threading.Lock()
        self.until = 0.0

    def moved(self, start, nbytes):
        """Account `nbytes` moved since `start` and sleep off what the device owes."""
        with self.lock:
            self.until = max(self.until, start) + nbytes / self.rate
            until = self.until
        delay = until - time.perf_counter()
        if delay > 0:
            time.sleep(delay)


def select_batch(batch, available, q, model, sizes, *, ids=None, prior=None,
                 initial_io_s=0.0, setup_s=0.0):
    """Compare plans on the same read model before issuing a GET."""
    bandwidth = planned_bps(model)

    def read_cost(nodes):
        chunks = max(1, int(model["chunk"]))
        jobs = sum(max(1, math.ceil(sizes[i] / chunks)) for i in nodes)
        parallel = max(1, min(int(model["connections"]), jobs))
        service = sum(read_seconds(model, sizes[i]) for i in sorted(nodes))
        transfer = sum(sizes[i] for i in nodes) / bandwidth
        first = max(model["alpha_s"], model.get("alpha_p95_s", 0.0))
        first += min(chunks, max(sizes[i] for i in nodes)) / model["conn_Bps"]
        return max(first, service / parallel, transfer)

    return kv_policy.decide(
        batch, available, q, bandwidth, kv_policy.selector(), read_cost=read_cost,
        extra=kv_policy.lookahead(), prior=prior, pending=initial_io_s,
        setup=setup_s + float(_env("QUAIL_KV_SETUP_US") or 0) * 1e-6,
        dispatch=float(_env("QUAIL_KV_DISPATCH_US") or 0) * 1e-6, ids=ids,
    )


def tier_read_seconds(model, num_bytes):
    """Seconds one document adds to its tier's busy time."""
    return max(
        read_seconds(model, num_bytes) / model["connections"],
        num_bytes / model["agg_Bps"],
    )


def _expected_group_evals(group_size: int, k: int, p: float) -> float:
    """Expected anchor evaluations in a group of ``group_size`` before ``k`` survivors."""
    if group_size <= 0:
        return 0.0
    k = max(1, int(k))
    if group_size <= k:
        return float(group_size)
    p = min(max(float(p), 1e-6), 1.0)
    if p >= 1.0:
        return float(min(k, group_size))
    if k == 1:
        return (1.0 - (1.0 - p) ** group_size) / p
    probs = [0.0] * k
    probs[0] = 1.0
    q = 1.0 - p
    total = 0.0
    for _ in range(group_size):
        total += sum(probs)
        nxt = [0.0] * k
        for s in range(k):
            nxt[s] += probs[s] * q
            if s + 1 < k:
                nxt[s + 1] += probs[s] * p
        probs = nxt
    return total


def _group_counts(group):
    """Anchor's copy counts per stop key group; empty dict for None."""
    if group is None:
        return {}
    items = group if isinstance(group, tuple) else (group,)
    counts = {}
    for g in items:
        counts[g] = counts.get(g, 0) + 1
    return counts


def _safe_stop_frontier(active, parents, groups, done):
    """Avoid parking work behind a prefix that a different branch may cancel.

    A parent can own deferred children only when at least one live stop key
    is confined to that parent's subtree. Otherwise a sibling can satisfy
    every key while I/O is in flight and strand the children. Defer that
    subtree to normal admission. No input row is removed from the query.
    Independent leaves have no followers and keep their original prices.
    """
    children = collections.defaultdict(list)
    for node, parent in enumerate(parents):
        children[parent].append(node)
    if len(children) <= 1:
        return active
    # Iterative DFS gives a contiguous interval for each subtree, even for
    # very deep trajectories. A key is contained iff both extremes are.
    entry, end, bounds = {}, {}, {}
    stack = [(a, False) for a in children[None]]
    while stack:
        a, leaving = stack.pop()
        if leaving:
            end[a] = len(entry)
            continue
        if a in entry:
            continue
        pos = entry[a] = len(entry)
        for g in groups.get(a, ()):
            if g not in done:
                bounds.setdefault(g, [pos, pos])[1] = pos
        stack.append((a, True))
        stack.extend((b, False) for b in children.get(a, ()))
    blocked = set()
    for a, pos in entry.items():
        if parents[a] in blocked:
            blocked.add(a)
        elif a in children and groups.get(a) and not any(
            g in bounds and pos <= bounds[g][0] and bounds[g][1] < end[a]
            for g in groups[a]
        ):
            blocked.add(a)
    return active - blocked


def active_limit_anchors(
    num_anchors,
    limit,
    survival=None,
    prefix_tree=None,
    stop_groups=None,
    num_key_survivors=1,
    skip=None,
    done_groups=None,
    group_survivors=None,
):
    """Expected active anchor indices in admission order under early-stopping bounds.

    Handles:
    1. Dynamic skip predicates (e.g., top-k ``ServedHint`` pruning).
    2. Per-group stop keys (``stop_groups`` + ``num_key_survivors``, e.g.,
       ``SELECT DISTINCT``) using exact expected evaluations per group.
    3. Global result ``limit`` (``ceil(limit / survival)``).

    Closes the resulting active set under ``prefix_tree.parent`` so every active
    document's shared-prefix ancestors are included.
    """
    if num_anchors <= 0:
        return []
    has_limit = limit is not None and limit > 0
    if not has_limit and stop_groups is None and skip is None:
        return list(range(num_anchors))
    rate = max(float(survival) if survival is not None else 0.5, 1e-3)
    if prefix_tree is not None and getattr(prefix_tree, "order", None) is not None:
        order = [int(a) for a in prefix_tree.order if 0 <= int(a) < num_anchors]
        if len(order) < num_anchors:
            seen = set(order)
            order.extend(a for a in range(num_anchors) if a not in seen)
    else:
        order = list(range(num_anchors))
    if skip is not None:
        order = [a for a in order if not skip(a)]
    if stop_groups is not None:
        done = set(done_groups or ())
        surv_map = group_survivors or {}
        k_req = max(1, int(num_key_survivors))
        group_sizes = {}
        anchor_groups = {}
        for a in order:
            gc = _group_counts(stop_groups[a] if a < len(stop_groups) else None)
            anchor_groups[a] = gc
            for g, cnt in gc.items():
                if g not in done:
                    group_sizes[g] = group_sizes.get(g, 0) + cnt
        quotas = {}
        acc = 0.0
        prev_int = 0
        for g, m in group_sizes.items():
            already = len(surv_map.get(g, ())) if hasattr(surv_map.get(g, ()), "__len__") else int(surv_map.get(g, 0))
            rem_k = max(0, k_req - already)
            if rem_k <= 0:
                quotas[g] = 0
                continue
            exp_evals = _expected_group_evals(m, rem_k, rate)
            acc += exp_evals
            q_int = int(math.floor(acc + 1e-9)) - prev_int
            prev_int += q_int
            quotas[g] = max(min(rem_k, m), min(m, q_int))
        used = {}
        kept = []
        for a in order:
            gc = anchor_groups[a]
            if not gc:
                kept.append(a)
                continue
            if any(g not in done and used.get(g, 0) < quotas.get(g, 0) for g in gc):
                kept.append(a)
                for g, cnt in gc.items():
                    if g not in done:
                        used[g] = used.get(g, 0) + cnt
        order = kept
    if has_limit:
        horizon = min(len(order), max(int(limit), int(math.ceil(float(limit) / rate))))
        order = order[:horizon]
    active = set(order)
    parents = (
        getattr(prefix_tree, "parent", None) if prefix_tree is not None else None
    )
    if parents is not None:
        stack = list(active)
        while stack:
            cur = stack.pop()
            parent = parents[cur] if cur < len(parents) else None
            if parent is not None and parent not in active:
                active.add(parent)
                stack.append(parent)
        if stop_groups is not None and kv_policy.selector() == "native":
            active = _safe_stop_frontier(active, parents, anchor_groups, done)
    return sorted(active)


def rebalance_rates(pf, *, withheld, pending):
    """Use the same throughput thresholds and buffer checks in both schedulers."""
    planned = max(planned_bps(pf.model), 1.0)
    observed = pf.observed_tier_bps(None)
    slow = (bool(withheld) and observed < 0.65 * planned
            and not (pf.ready or getattr(pf, "uploaded", None))
            and not pf.slot_limited(window=2.0))
    fast = bool(pending) and observed > 1.35 * planned
    return planned, observed, slow, fast


def replan_enabled() -> bool:
    """Whether online early-pass selectivity/limit replanning is enabled."""
    return (kv_policy.selector() == "native" and _env("QUAIL_KV_REPLAN") != "0"
            and kv_overlap.mode() != "all" and _env("QUAIL_KV_PLAN") != "none")


def tree_plan_enabled() -> bool:
    """Whether shared-prefix batches use exact Tree-DP planning (default on)."""
    return _env("QUAIL_KV_TREE_PLAN") != "0"


def storage_tree_parents(
    lengths,
    parents,
    shared,
    page_tokens: int = 16,
) -> tuple[list[int | None] | None, list[int]]:
    """Keep storage parent edges only when an ancestor's aligned KV pages prefix `a`.

    `quail.common.tokens.prefix_tree` links independent sibling documents that merely
    share a short system preamble (`shared[a] = 32 << lengths[p] = 1029`) to whichever
    row sits at array index 0. Requiring row 0's full private body `[0..L_0)` as a
    mandatory storage ancestor breaks selective storage when subsequent queries filter
    or reorder rows (`SALES-2,3,4`) or retain row 0 in HBM. Walking up to the nearest
    ancestor `cur` with `(lengths[cur] // P) * P <= shared` preserves true cumulative
    prefix trees (`AGENT`, `REL_AGENT`) while keeping sibling documents independent
    without consulting storage availability, `Q`, or `B`.
    """
    n = len(lengths)
    if parents is None:
        return None, [0] * n
    p_tok = max(1, int(page_tokens))
    sh_in = [0] * n if shared is None else list(shared)
    out_par: list[int | None] = [None] * n
    out_sh: list[int] = [0] * n
    for a in range(n):
        cur = parents[a] if a < len(parents) else None
        s_a = min(int(sh_in[a]) if a < len(sh_in) else 0, int(lengths[a]))
        hops = 0
        while cur is not None and 0 <= cur < n and hops <= n:
            aligned_cur = (int(lengths[cur]) // p_tok) * p_tok
            if 0 < aligned_cur <= s_a:
                out_par[a] = cur
                out_sh[a] = aligned_cur
                break
            nxt = parents[cur] if cur < len(parents) else None
            s_cur = int(sh_in[cur]) if cur < len(sh_in) else 0
            s_a = min(s_a, s_cur)
            cur = nxt
            hops += 1
    return out_par, out_sh


def cost_plan(
    lengths,
    stored,
    document_bytes=None,
    model=None,
    t_dec_us=None,
    tiers=None,
    models=None,
    assignment=None,
    suffix_s=0.0,
    shared_tokens=None,
    active_anchors=None,
    initial_io_s=0.0,
    makespan_out=None,
    encoder_s=None,
    gpu_scale=1.0,
    h2d_bps=0.0,
    fixed_gpu_s=0.0,
    tail_io_s=0.0,
    restore_ovh_s=None,
    parent=None,
    resident_anchors=None,
    restore_costs=None,
):
    """Choose stored documents to load so the reads and the GPU finish together.

    Documents go in decreasing marginal GPU prefill+encoder seconds saved per read
    second; with shared prefixes (shared_tokens[a] > 0), recomputing document a on
    top of its resident parent costs incremental_prefill_seconds(lengths[a],
    shared_tokens[a]) plus any modality encoder cost encoder_s[a]. When profiled
    execution overheads (`h2d_bps`, `fixed_gpu_s`, `tail_io_s`) or an online GPU
    scale (`gpu_scale`) are supplied, the partition directly minimizes the full
    effective makespan `max(gpu_eff, io_eff)` including boundary crossings.
    """
    if model is None:
        model = dict(
            alpha_s=0.0, conn_Bps=0.53e9, agg_Bps=0.53e9, connections=1, chunk=1 << 62
        )
    if document_bytes is None:
        document_bytes = {a: lengths[a] * 147456 for a in stored}
    shared_of = [0] * len(lengths) if shared_tokens is None else list(shared_tokens)
    if encoder_s is None:
        enc_of = [0.0] * len(lengths)
    elif isinstance(encoder_s, dict):
        enc_of = [max(0.0, float(encoder_s.get(a, 0.0))) for a in range(len(lengths))]
    else:
        enc_of = [max(0.0, float(x)) for x in encoder_s]
    active = (
        list(range(len(lengths))) if active_anchors is None else list(active_anchors)
    )
    active_set = set(active)
    stored_active = [a for a in stored if a in active_set]
    models = dict(models or {"store": model})
    tiers = tiers or {}
    default = next(iter(models))

    def tier(a):
        return tiers.get(a) if tiers.get(a) in models else default

    t_dec = (decode_us() if t_dec_us is None else t_dec_us) * 1e-6
    g_scale = max(0.25, float(gpu_scale))
    h2d = max(0.0, float(h2d_bps))
    tail_io = max(0.0, float(tail_io_s))

    def options(a):
        t = tier(a)
        if t != "ssd":
            return [t]
        size_a = document_bytes.get(a, 0)
        if size_a < (32 << 20):
            return [t]
        cur_ssd_s = busy("ssd", connection_seconds.get("ssd", 0.0), total_bytes.get("ssd", 0))
        ssd_agg = float(models["ssd"].get("agg_Bps", 1.0))
        spills = [
            u
            for u in models
            if u != t
            and (
                float(models[u].get("agg_Bps", 0.0)) > ssd_agg
                or (cur_ssd_s + tier_read_seconds(models["ssd"], size_a))
                >= max(1.0, 8.0 * float(models[u].get("alpha_s", 0.025)))
            )
        ]
        return [t] + spills

    def prefill_cost(a):
        return g_scale * incremental_prefill_seconds(lengths[a], shared_of[a]) + enc_of[a]

    def load_gpu_cost(a):
        if restore_costs is not None:
            return float(restore_costs[a])
        h2d_part = (0.5 * document_bytes[a] / h2d) if h2d > 0.0 else 0.0
        ovh = (
            float(restore_ovh_s)
            if restore_ovh_s is not None
            else restore_overhead_s(lengths[a])
        )
        return max(0, lengths[a] - shared_of[a]) * t_dec + ovh + h2d_part

    def density(a):
        saved = prefill_cost(a) - load_gpu_cost(a)
        fastest = min(
            tier_read_seconds(models[t], document_bytes[a]) for t in options(a)
        )
        return saved / max(fastest, 1e-9)

    gpu = (
        sum(prefill_cost(a) for a in active)
        + g_scale * (decode_seconds() + suffix_s)
        + max(0.0, float(fixed_gpu_s))
    )
    connection_seconds = dict.fromkeys(models, 0.0)
    total_bytes = dict.fromkeys(models, 0)
    chosen = []
    base_io = max(0.0, float(initial_io_s))
    cur_io = base_io

    def busy(t, cs, tb):
        m = models[t]
        return (
            0.0
            if tb == 0
            else m["alpha_s"] + max(cs / m["connections"], tb / m["agg_Bps"])
        )

    # When shared-prefix tree structure (`parent`) is available and at least one
    # active stored anchor borrows a shared prefix, solve the exact parametric
    # Tree-DP `F_v(lambda) = Delta_v - lambda b_v + sum_u max(0, F_u(lambda))`
    # so shared ancestor bytes/savings are priced jointly across subtrees.
    if parent is not None:
        parent, _ = storage_tree_parents(lengths, parent, shared_of)
    has_shared_tree = (
        tree_plan_enabled()
        and parent is not None
        and any(
            0 <= a < len(parent)
            and parent[a] is not None
            and shared_of[a] > 0
            for a in stored_active
        )
    )
    if has_shared_tree:
        from lore.core.kv_branch_store import solve_tree_lagrangian

        stored_set_local = set(stored_active)
        avail_anc = stored_set_local | set(resident_anchors or ())
        # Filter to stored anchors whose stored/resident ancestors are also available
        valid_tree_anchors = []
        for a in stored_active:
            cur_p = parent[a] if a < len(parent) else None
            ok_anc = True
            hops = 0
            while cur_p is not None and hops <= len(lengths):
                if cur_p not in avail_anc:
                    ok_anc = False
                    break
                cur_p = parent[cur_p] if cur_p < len(parent) else None
                hops += 1
            if ok_anc:
                valid_tree_anchors.append(a)
        idx_map = {a: idx for idx, a in enumerate(valid_tree_anchors)}
        loc_parents = [
            idx_map.get(parent[a]) if (a < len(parent) and parent[a] is not None) else None
            for a in valid_tree_anchors
        ]
        loc_deltas = [prefill_cost(a) - load_gpu_cost(a) for a in valid_tree_anchors]
        loc_io_costs = [
            max(
                1,
                int(
                    round(
                        min(
                            tier_read_seconds(models[t], document_bytes[a])
                            for t in options(a)
                        )
                        * 1e9
                    )
                ),
            )
            for a in valid_tree_anchors
        ]
        _, _, tree_bundles = solve_tree_lagrangian(loc_parents, loc_deltas, loc_io_costs)
        candidate_bundles = [[valid_tree_anchors[i] for i in b.node_ids] for b in tree_bundles]
    else:
        candidate_bundles = [
            [a]
            for a in sorted(stored_active, key=lambda a: (-density(a), -lengths[a]))
        ]

    chosen_set_live: set[int] = set()
    for bundle_anchors in candidate_bundles:
        if len(bundle_anchors) == 1:
            a0 = bundle_anchors[0]
            if (
                not has_shared_tree
                and restore_ovh_s is None
                and not _profitable_read(
                    lengths[a0], shared=shared_of[a0], encoder_s=enc_of[a0]
                )
            ):
                continue
        bundle_set_local = set(bundle_anchors)
        resident_set_local = set(resident_anchors or ())
        if has_shared_tree and not all(
            (
                parent[a] is None
                or parent[a] in chosen_set_live
                or parent[a] in bundle_set_local
                or parent[a] in resident_set_local
            )
            for a in bundle_anchors
            if a < len(parent)
        ):
            continue
        delta_sum = sum(prefill_cost(a) - load_gpu_cost(a) for a in bundle_anchors)
        if delta_sum <= 0.0:
            continue
        gpu_after = gpu - delta_sum
        sim_cs = dict(connection_seconds)
        sim_tb = dict(total_bytes)
        sim_assign = {}
        sim_io = cur_io
        for a in bundle_anchors:
            best = None
            orig_tier = tier(a)
            for t in options(a):
                cs = sim_cs[t] + read_seconds(models[t], document_bytes[a])
                tb = sim_tb[t] + document_bytes[a]
                io = base_io + max(
                    [busy(t, cs, tb)]
                    + [
                        busy(u, sim_cs[u], sim_tb[u])
                        for u in models
                        if u != t
                    ]
                )
                spill_margin = (
                    float(models[t].get("alpha_s", 0.025))
                    if (orig_tier == "ssd" and t != "ssd")
                    else 0.0
                )
                if best is None or io + spill_margin < best[0]:
                    best = (io, t, cs, tb)
            sim_io, t_pick, cs_pick, tb_pick = best
            sim_cs[t_pick], sim_tb[t_pick] = cs_pick, tb_pick
            sim_assign[a] = t_pick
        cur_io_eff = cur_io + (tail_io if chosen else 0.0)
        io_eff = sim_io + tail_io
        if max(gpu_after, io_eff) < max(gpu, cur_io_eff) - 1e-12:
            chosen.extend(bundle_anchors)
            chosen_set_live.update(bundle_anchors)
            connection_seconds, total_bytes, gpu, cur_io = sim_cs, sim_tb, gpu_after, sim_io
            if assignment is not None:
                assignment.update(sim_assign)
    if makespan_out is not None:
        final_io_eff = cur_io + (tail_io if chosen else 0.0)
        makespan_out.update(
            gpu_s=gpu, io_s=cur_io, makespan_s=max(gpu, final_io_eff)
        )
    return sorted(chosen)


def choose_join_anchor_side(
    left_lengths,
    right_lengths,
    left_encoder_s=None,
    right_encoder_s=None,
    prompt_overhead_tokens: int = 24,
) -> str:
    """Choose 'left' or 'right' as the cached anchor side for a semantic join R x S.

    Caching side A evaluates A's KV once (or loads it from LORE, skipping A's encoder)
    and evaluates B as a suffix |A| x |B| times (requiring |A| x |B| partner prefill
    and partner encoder runs if B is multimodal). Picks the orientation minimizing
    total GPU work when cached.
    """
    n_l, n_r = len(left_lengths), len(right_lengths)
    if n_l == 0 or n_r == 0:
        return "left"
    l_enc = [0.0] * n_l if left_encoder_s is None else [float(x) for x in left_encoder_s]
    r_enc = [0.0] * n_r if right_encoder_s is None else [float(x) for x in right_encoder_s]
    coeffs = prefill_coefficients()
    a1, a2 = (coeffs if coeffs is not None else (0.012, 7.6e-7))

    def _side_as_anchor_cost(anc_lens, anc_encs, ptr_lens, ptr_encs) -> float:
        n_a = len(anc_lens)
        sum_a = sum(anc_lens)
        sum_p = sum(ptr_lens)
        sum_p2 = sum((p + prompt_overhead_tokens) ** 2 for p in ptr_lens)
        tot_p = sum_p + len(ptr_lens) * prompt_overhead_tokens
        # Suffix prefill across all (a, p) pairs + repeated partner encoder cost
        sfx_ms = n_a * a1 * tot_p + a2 * (n_a * sum_p2 + 2.0 * sum_a * tot_p)
        ptr_enc_total = n_a * sum(ptr_encs)
        # Residual anchor restore cost (small linear term vs full recompute)
        anc_restore = sum_a * (decode_us() * 1e-6)
        return sfx_ms * 1e-3 + ptr_enc_total + anc_restore

    cost_left_anchor = _side_as_anchor_cost(left_lengths, l_enc, right_lengths, r_enc)
    cost_right_anchor = _side_as_anchor_cost(right_lengths, r_enc, left_lengths, l_enc)
    return "left" if cost_left_anchor <= cost_right_anchor else "right"


def dump_contract_bw_bps() -> float | None:
    """Physical hardware bandwidth ceiling B_hw (bytes/s) for contract-selective dump, or None."""
    val = _env("QUAIL_KV_DUMP_CONTRACT_BW_GBPS")
    if not val:
        return None
    gbps = float(val)
    return gbps * 1e9 if gbps > 0.0 else None


def write_through_contract_bw_bps() -> float | None:
    """Physical hardware bandwidth ceiling B_hw (bytes/s) for online Pass-1 Write-Through, or None."""
    val = _env("QUAIL_KV_WRITE_THROUGH_CONTRACT_BW_GBPS")
    if not val:
        return None
    gbps = float(val)
    return gbps * 1e9 if gbps > 0.0 else None


def contract_max_suffix_tokens() -> int:
    """Explicit system guarantee scope S_contract (max suffix + decode tokens)."""
    val = _env("QUAIL_KV_CONTRACT_MAX_SUFFIX_TOKENS")
    return max(1, int(val)) if val else 256


def plan_contract_materialization(
    lengths: list[int],
    *,
    hw_bandwidth_cap_bps: float,
    contract_max_suffix_tokens: int = 256,
    contract_max_suffix_tok: int | None = None,
    beta_bytes_per_tok: float | None = None,
    anchor_bytes: list[float] | None = None,
    encoder_s: list[float] | None = None,
    shared_tokens: list[int] | None = None,
    parent: list[int | None] | None = None,
    layout: str | None = None,
    policy: str | None = None,
    seed: int = 0,
) -> set[int]:
    """Bounded offline KV materialization for the ordered candidate forest.

    Supports both Document-Major (`layout='row'`, default) and CLORE Layer-Major
    (`layout='columnar'` or `QUAIL_KV_DUMP_CONTRACT_LAYOUT=columnar`), where Row-Group
    execution eliminates per-document restore launch overhead (`c_doc = 0`) and uses
    CLORE's flat unpack / CPU-offload restore rate.
    """
    n = len(lengths)
    if n == 0:
        return set()
    if hw_bandwidth_cap_bps <= 0:
        raise ValueError("hw_bandwidth_cap_bps must be positive")
    require_profile()
    if not calibrated():
        raise RuntimeError(
            f"Contract-selective materialization requires hardware calibration "
            f"for {_HARDWARE['key']!r} (or QUAIL_KV_A1_MS)."
        )

    eff_layout = (
        layout
        or _env("QUAIL_KV_DUMP_CONTRACT_LAYOUT")
        or (
            "columnar"
            if (
                _env("QUAIL_KV_COLUMNAR") in ("1", "true", "auto", "force")
                or (_env("QUAIL_KV_DUMP_FORMAT") or "").strip().lower()
                in ("qcol", "qcol2", "columnar", "clore")
                or _env("QUAIL_KV_WRITE_THROUGH_QCOL2") == "1"
                or _env("QUAIL_KV_COLUMNAR_DUMP") == "1"
            )
            else "row"
        )
    ).strip().lower()
    is_col = eff_layout in ("columnar", "qcol", "qcol2", "clore")

    s_contract = (
        int(contract_max_suffix_tok)
        if contract_max_suffix_tok is not None
        else int(contract_max_suffix_tokens)
    )
    enc = [0.0] * n if encoder_s is None else [max(0.0, float(x)) for x in encoder_s]
    sh = [0] * n if shared_tokens is None else [int(x) for x in shared_tokens]
    if parent is not None:
        parent, sh = storage_tree_parents(lengths, parent, sh)
    eff_beta = (
        float(beta_bytes_per_tok)
        if beta_bytes_per_tok is not None
        else (float(kv_bytes_per_token()) if is_col else 102300.0)
    )

    if is_col:
        entry = measured() or {}
        if codec() == "bf16zc":
            # CPU-offloaded zstd uses 0 GPU SMs; only async DMA overlapped with compute
            t_dec_col = 0.0
        else:
            col_rate = entry.get("col_restore_rate_min")
            t_dec_col = float(col_rate) if col_rate else (decode_us() * 1e-6 * 0.45)
        p = [
            incremental_prefill_seconds(int(lengths[i]), sh[i]) + enc[i]
            for i in range(n)
        ]
        g = [int(lengths[i]) * t_dec_col for i in range(n)]
    else:
        t_dec = decode_us() * 1e-6
        p = [
            incremental_prefill_seconds(int(lengths[i]), sh[i]) + enc[i]
            for i in range(n)
        ]
        g = [
            int(lengths[i]) * t_dec + restore_overhead_s(int(lengths[i]))
            for i in range(n)
        ]

    if anchor_bytes is not None:
        if len(anchor_bytes) != n:
            raise ValueError("anchor_bytes length must match lengths")
        b_est = [max(0.0, float(anchor_bytes[i])) for i in range(n)]
    else:
        b_est = [
            max(0, int(lengths[i]) - sh[i]) * float(eff_beta)
            for i in range(n)
        ]
    r_hw = [b_est[i] / float(hw_bandwidth_cap_bps) for i in range(n)]
    q_contract = sum(suffix_seconds(int(lengths[i]), s_contract) for i in range(n))

    eff_policy = (policy or dump_select_policy()).strip().lower()

    def _apply_same_byte_baseline(cost_chosen: set[int]) -> set[int]:
        if eff_policy not in ("fifo", "random") or not cost_chosen:
            return cost_chosen
        import random as _random

        budget_r = sum(r_hw[idx] for idx in cost_chosen)
        cand = list(range(n))
        if eff_policy == "random":
            _random.Random(seed).shuffle(cand)
        picked: set[int] = set()
        used_r = 0.0
        for idx in cand:
            if used_r < budget_r:
                picked.add(idx)
                used_r += r_hw[idx]
        if parent is not None:
            stack = list(picked)
            while stack:
                cur = stack.pop()
                par = parent[cur] if cur < len(parent) else None
                if par is not None and par not in picked:
                    picked.add(par)
                    stack.append(par)
        return picked

    # The same bounded candidate set feeds every engine. Only batch_static
    # with the same prices, forest and budget is covered by the horizon proof.
    restore = g if is_col else [
        max(0, length - sh[i]) * t_dec + restore_overhead_s(length)
        for i, length in enumerate(lengths)
    ]
    batch = kv_policy.Batch.price(p, restore, b_est, parent)
    keep = batch.materialize(q_contract + decode_seconds(), hw_bandwidth_cap_bps,
                             kv_policy.lookahead())
    return _apply_same_byte_baseline(keep)


def tree_shared_lengths(lengths, names, stored, prefix_tree=None):
    """Shared resident prefix tokens per anchor from prefix_tree and duplicate keys."""
    n = len(lengths)
    shared = (
        [min(int(s), int(lengths[a])) for a, s in enumerate(prefix_tree.shared)]
        if tree_plan_enabled()
        and prefix_tree is not None
        and getattr(prefix_tree, "shared", None) is not None
        else [0] * n
    )
    seen = {names[a] for a in stored}
    for a, name in enumerate(names):
        if a in stored:
            continue
        if name in seen:
            shared[a] = lengths[a]
        seen.add(name)
    return shared


def shared_prefix_lengths(lengths, names, stored):
    """Prefix tokens per anchor, with 0 for an anchor whose prefix an earlier one has.

    Anchors with one prefix share its KV, so the GPU prefills it once; the plan's GPU
    time counts it once.

    Args:
        lengths: Prefix tokens per anchor.
        names: Anchor -> stored file name of its prefix.
        stored: Anchors with a stored file; each keeps its length.
    """
    seen = {names[a] for a in stored}
    out = list(lengths)
    for a, name in enumerate(names):
        if a in stored:
            continue
        if name in seen:
            out[a] = 0
        seen.add(name)
    return out


def load_fraction():
    """Compatibility hook for the Quail stage executor."""
    return None


# ----------------------------------------------------- sources & hardware solvers
SPLIT_MIN_BYTES = 8 << 20  # stripe files >= 16 MiB across read_split() threads


def cpu_core_budget() -> int:
    """CPU cores allotted to the current worker process (QUAIL_KV_CPU_CORES caps)."""
    try:
        real = max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        real = max(1, os.cpu_count() or 8)
    override = _env("QUAIL_KV_CPU_CORES")
    if override is not None:
        return max(1, min(real, int(override)))
    return real


def _cgroup_memory_limit_and_usage() -> tuple[int | None, int | None]:
    """Return (limit_bytes, current_bytes) from active Linux cgroup v2 or v1, if set."""
    best_limit: int | None = None
    best_current: int | None = None
    try:
        cg_lines = open("/proc/self/cgroup").read().splitlines()
    except OSError:
        cg_lines = []

    # cgroup v2 unified hierarchy: "0::<relpath>"
    v2_rel = None
    v1_mem_rel = None
    for ln in cg_lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        hid, ctrls, rel = parts
        if hid == "0" and ctrls == "":
            v2_rel = rel.lstrip("/")
        elif "memory" in ctrls.split(","):
            v1_mem_rel = rel.lstrip("/")

    if v2_rel is not None:
        cur_dir = os.path.normpath(os.path.join("/sys/fs/cgroup", v2_rel))
        while cur_dir.startswith("/sys/fs/cgroup"):
            max_p = os.path.join(cur_dir, "memory.max")
            if os.path.isfile(max_p):
                try:
                    raw = open(max_p).read().strip()
                    if raw and raw != "max":
                        lim = int(raw)
                        if lim > 0 and (best_limit is None or lim < best_limit):
                            best_limit = lim
                            # Prefer non-reclaimable anon+shmem from memory.stat over memory.current
                            # so reclaimable file page cache (e.g. 29.5 GB mmap'd safetensors weights)
                            # does not artificially zero out available staging RAM under MemoryMax=32G.
                            stat_p = os.path.join(cur_dir, "memory.stat")
                            cur_p = os.path.join(cur_dir, "memory.current")
                            best_current = None
                            if os.path.isfile(stat_p):
                                try:
                                    anon = shmem = 0
                                    for sl in open(stat_p):
                                        sp = sl.split()
                                        if len(sp) == 2 and sp[0] == "anon":
                                            anon = int(sp[1])
                                        elif len(sp) == 2 and sp[0] == "shmem":
                                            shmem = int(sp[1])
                                    if anon > 0 or shmem > 0:
                                        best_current = anon + shmem
                                except (OSError, ValueError):
                                    best_current = None
                            if best_current is None and os.path.isfile(cur_p):
                                try:
                                    best_current = int(open(cur_p).read().strip())
                                except (OSError, ValueError):
                                    best_current = None
                except (OSError, ValueError):
                    pass
            if cur_dir == "/sys/fs/cgroup":
                break
            cur_dir = os.path.dirname(cur_dir)

    if best_limit is None and v1_mem_rel is not None:
        cur_dir = os.path.normpath(os.path.join("/sys/fs/cgroup/memory", v1_mem_rel))
        while cur_dir.startswith("/sys/fs/cgroup/memory"):
            lim_p = os.path.join(cur_dir, "memory.limit_in_bytes")
            if os.path.isfile(lim_p):
                try:
                    lim = int(open(lim_p).read().strip())
                    if 0 < lim < (1 << 60) and (best_limit is None or lim < best_limit):
                        best_limit = lim
                        use_p = os.path.join(cur_dir, "memory.usage_in_bytes")
                        try:
                            best_current = int(open(use_p).read().strip())
                        except (OSError, ValueError):
                            best_current = None
                except (OSError, ValueError):
                    pass
            if cur_dir == "/sys/fs/cgroup/memory":
                break
            cur_dir = os.path.dirname(cur_dir)

    return best_limit, best_current


def host_memory_info() -> tuple[int, int]:
    """Return (total_bytes, available_bytes) of host RAM (cgroup + QUAIL_KV_HOST_RAM_GB capped)."""
    held = int(_POOL["buffer"].numel()) if "buffer" in _POOL else 0
    total = avail = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    if total <= 0:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            psize = os.sysconf("SC_PAGE_SIZE")
            total = int(pages) * int(psize)
            avail = int(total * 0.5)
        except (AttributeError, ValueError, OSError):
            total = 64 << 30
            avail = 32 << 30
    avail = min(total, max(avail, 0) + held)
    cg_limit, cg_used = _cgroup_memory_limit_and_usage()
    if cg_limit is not None and cg_limit > 0:
        total = min(total, cg_limit)
        if cg_used is not None:
            cg_avail = max(0, cg_limit - cg_used) + held
            avail = min(avail, total, cg_avail)
        else:
            avail = min(avail, total)
    override = _env("QUAIL_KV_HOST_RAM_GB")
    if override is not None:
        emu = max(1 << 30, int(float(override) * (1 << 30)))
        total = min(total, emu)
        avail = min(avail, emu)
    return total, avail


def knee_tokens(default: int = 0) -> int:
    """Profiled GEMM roofline knee in batch tokens, or default when unprofiled."""
    entry = measured() or {}
    val = entry.get("knee_tokens")
    return int(val) if val and int(val) > 0 else int(default or 0)


def restore_busy_ratio() -> float:
    """Profiled GPU restore slowdown ratio while compute runs concurrently."""
    entry = measured() or {}
    val = entry.get("restore_busy_ratio")
    return max(1.0, float(val)) if val else 1.0


def kv_bytes_per_token() -> int:
    """Expected stored bytes per token from model KV geometry, dtype, and active codec."""
    c = "bf16" if backend_mode() == "lmcache" else codec()
    return _kv_bytes_per_token_for_codec(c)


def columnar_execution_mode() -> str:
    """CLORE execution policy: 'auto' (default), 'fast', or 'memory_efficient'.

    - 'memory_efficient': enforces strict O(2)-layer HBM footprint (2-slot ping-pong,
      0 HBM slab cache, tight sub-batching, rolling per-doc restore) so massive models
      (64L 32B) and long documents (24K+ tokens) run even in 0.5-2 GB KV arenas.
    - 'fast': keeps strict 2-slot ping-pong (`window_slots = 2`) while harvesting unused
      GPU HBM (`arena.kv_all` in-place aliasing + free VRAM) to scale batch sizes
      (`alloc_p`, unclamped `max_sfx`, `max_sub_batches`), pin compressed Row-Group slabs
      in `HBMLayerSlabCache` across stages/queries, and run cost-gated Ignition Sub-Waves.
    - 'auto': smoothly scales from 'memory_efficient' to 'fast' as measured free HBM
      and KVArena headroom increase.
    """
    raw = (_env("QUAIL_KV_COL_MODE") or "auto").strip().lower()
    if raw in ("memory_efficient", "mem", "low_mem", "min_mem", "compact"):
        return "memory_efficient"
    if raw in ("fast", "speed", "perf", "max_speed"):
        return "fast"
    if raw == "auto":
        return "auto"
    raise ValueError(
        f"QUAIL_KV_COL_MODE must be auto|fast|memory_efficient, got {raw!r}"
    )


def hbm_layer_cache_budget_bytes(
    torch=None,
    *,
    free_vram_bytes: int = 0,
    arena_cap_bytes: int = 0,
    pingpong_bytes: int = 0,
    activation_reserve_bytes: int = 0,
) -> int:
    """Safe GPU HBM byte budget for opportunistic compressed QCOL2 slab caching.

    Batch scaling (`alloc_p`, `max_sfx`, `max_sub_batches`) always takes first
    priority on HBM via `pingpong_bytes` and `activation_reserve_bytes`; only
    surplus VRAM beyond batch execution is offered to `HBMLayerSlabCache`.
    """
    mode = columnar_execution_mode()
    explicit = _env("QUAIL_KV_COL_HBM_CACHE_GB")
    if explicit is not None:
        gb = float(explicit)
        return max(0, int(gb * 1e9))
    if mode == "memory_efficient":
        return 0
    min_cap_b = (1536 << 20) if mode == "fast" else (3 << 30)
    if arena_cap_bytes > 0 and arena_cap_bytes < min_cap_b:
        return 0

    avail_vram = int(free_vram_bytes)
    total_vram = 0
    if avail_vram <= 0 and torch is not None and _cuda_ready(torch):
        try:
            avail_vram, total_vram = torch.cuda.mem_get_info()
        except Exception:
            avail_vram, total_vram = 0, 0
    if avail_vram <= 0:
        # On CPU / mock tests: enable in explicit 'fast' mode so unit tests can
        # verify HBM slab cache hits deterministically without a physical GPU!
        return (2 << 30) if mode == "fast" else 0

    if mode == "auto" and avail_vram < (4 << 30):
        return 0
    reserve = max(
        int(0.03 * total_vram),
        int(0.20 * avail_vram),
        1536 << 20,
        int(activation_reserve_bytes),
    )
    usable = max(0, avail_vram - reserve - int(pingpong_bytes))
    share = 0.72 if mode == "fast" else 0.48
    budget = int(usable * share)
    if arena_cap_bytes > 0:
        cap_frac = 0.82 if mode == "fast" else 0.55
        budget = min(
            budget,
            max(
                0,
                int(arena_cap_bytes * cap_frac) - int(pingpong_bytes),
            ),
        )
    return budget if budget >= (64 << 20) else 0


def optimal_cpu_decode_threads() -> int:
    """CPU threads dedicated to background decompression without starving GPU/IO."""
    raw = _env("QUAIL_KV_CPU_DECODE_THREADS")
    if raw is not None:
        return max(1, int(raw))
    cores = cpu_core_budget()
    return max(1, min(20, cores - 3 if cores >= 6 else max(1, cores - 1)))


def optimal_local_io_threads(length_bytes: int, cpu_decode: bool = False) -> int:
    """Analytical/profiled local I/O stripe thread count k_io*."""
    raw = _env("QUAIL_KV_READ_SPLIT")
    if raw is not None:
        val = int(raw)
        return max(1, min(val, max(1, length_bytes // (1 << 20))))
    if length_bytes < (4 << 20):
        return 1
    cores = cpu_core_budget()
    avail_cores = max(
        1, cores - 1 - (optimal_cpu_decode_threads() if cpu_decode else 0)
    )
    entry = measured() or {}
    curve = entry.get("io_curve")
    if isinstance(curve, dict) and curve:
        pts = sorted(
            (int(k), float(v))
            for k, v in curve.items()
            if int(k) >= 1 and float(v) > 0
        )
        if pts:
            peak = max(v for _, v in pts)
            for k, v in pts:
                if v >= 0.97 * peak:
                    return max(
                        1, min(k, avail_cores, max(1, length_bytes // (2 << 20)))
                    )
    target = min(avail_cores, max(2, min(12, cores // 2)))
    return max(1, min(target, max(1, length_bytes // (2 << 20))))


def optimal_layer_workers(
    is_s3: bool, depth: int, max_layer_bytes: int, cpu_decode: bool = False
) -> int:
    """Concurrent layer prefetcher workers derived via Little's Law."""
    if is_s3:
        m = read_model(store_dir() or "s3://store")
        conns = max(1, int(m.get("connections", 16)))
        chunk = max(1 << 20, int(m.get("chunk", 16 << 20)))
        reqs_per_layer = max(1, math.ceil(max(max_layer_bytes, 1) / chunk))
        # Double-buffer `2.5 * conns` across layer workers (and >= 6 on high-TTFB S3)
        # so per-layer completion barriers and host caching never drain S3 connections.
        min_w = 6 if float(m.get("alpha_s", 0.0) or 0.0) > 0 else 2
        needed = max(min_w, math.ceil((2.5 * conns) / reqs_per_layer))
        return max(1, min(depth, 36, needed))
    if cpu_decode:
        return max(1, min(depth, 3))
    return max(1, min(depth, 2))


def optimal_prefetch_depth(
    is_s3: bool,
    max_layer_bytes: int,
    has_interleave: bool,
    pinned_budget_bytes: int,
) -> int:
    """Analytical pinned host ring depth D_ring* bounded by `pinned_budget_bytes`."""
    mode = columnar_execution_mode()
    pin_frac = (
        (0.80 if is_s3 else 0.55)
        if mode == "memory_efficient"
        else (0.85 if mode == "fast" else 0.80)
    )
    usable_pin = max(256 << 20, int(pin_frac * max(pinned_budget_bytes, 512 << 20)))
    max_slots = (
        max(2, usable_pin // max(max_layer_bytes, 1)) if max_layer_bytes > 0 else 24
    )
    if mode == "memory_efficient" and not is_s3:
        return max(2, min(8, max_slots))
    if has_interleave:
        return max(2, min(32 if mode == "fast" else 24, max_slots))
    if is_s3:
        m = read_model(store_dir() or "s3://store")
        ttfb_bytes = m.get("alpha_s", 0.05) * m.get("agg_Bps", 1e9)
        ttfb_layers = (
            math.ceil(ttfb_bytes / max(max_layer_bytes, 1)) + 3
            if max_layer_bytes > 0
            else 12
        )
        conns = max(1, int(m.get("connections", 16)))
        chunk = max(1 << 20, int(m.get("chunk", 16 << 20)))
        reqs_per_layer = max(1, math.ceil(max(max_layer_bytes, 1) / chunk))
        conn_layers = math.ceil((2.0 * conns) / reqs_per_layer)
        # Size ring deep enough within `usable_pin` so cross-cohort Stage-0 readers
        # keep streaming NVMe/S3 without backpressuring during Stage 1..K-1 GPU compute!
        pipe_target = 36 if mode in ("fast", "memory_efficient") else 28
        floor = 8 if mode == "fast" else 6
        return max(floor, min(48, max_slots, max(ttfb_layers, conn_layers, pipe_target)))
    local_target = 16 if mode == "fast" else 10
    return max(2, min(local_target, max_slots))


def optimal_interleave_tokens(budget_s: float | None = None) -> int:
    """Analytical [N_recomp^min, N_recomp^max] from profiled prefill curve and wait."""
    mode = columnar_execution_mode()
    coeffs = prefill_coefficients()
    if coeffs is None:
        cap = 32768 if mode == "fast" else 16384
        return 8192 if budget_s is None else max(256, min(cap, int(budget_s * 80000)))
    a1_ms, a2_ms = coeffs
    launch_s = pass_host_s() or 0.002
    amort_mult = 2.5 if mode == "fast" else 1.5
    n_min_amort = max(
        16, int(math.ceil((launch_s * 1e3 * amort_mult) / max(a1_ms, 1e-4)))
    )
    if mode == "fast":
        n_min_amort = max(n_min_amort, knee_tokens(1024))
    if budget_s is None:
        budget_s = 0.080 if mode == "fast" else 0.050
    avail_ms = budget_s * 1e3
    if avail_ms < max(2.5, launch_s * 1e3 * 1.5):
        return 0
    if a2_ms > 1e-9:
        disc = max(0.0, a1_ms * a1_ms + 4.0 * a2_ms * avail_ms)
        n_max = int((-a1_ms + math.sqrt(disc)) / (2.0 * a2_ms))
    else:
        n_max = int(avail_ms / max(a1_ms, 1e-4))
    if n_max < n_min_amort:
        return 0
    return min(65536, max(n_min_amort, n_max))


def optimal_columnar_window_slots(
    *,
    alloc_prefix_tokens: int,
    heads: int,
    dim: int,
    num_layers: int,
    free_vram_bytes: int,
    arena_total_bytes: int = 0,
    arena_cap_bytes: int = 0,
    has_recompute: bool = False,
) -> int:
    """Return HBM layer window slot count — strictly `2` (2-layer ping-pong) by default!

    Keeping strict 2-layer ping-pong (`num_slots = 2`) across `memory_efficient`,
    `auto`, and `fast` modes lets 100% of available HBM go toward expanding batch
    sizes (`alloc_p` prefix batch, `max_sfx` activation batch, and `max_sub_batches`)
    instead of fragmenting HBM across redundant ring slots. Explicit
    `QUAIL_KV_COL_SLOTS` still overrides for controlled ablations.
    """
    _ = (
        alloc_prefix_tokens,
        heads,
        dim,
        free_vram_bytes,
        arena_total_bytes,
        arena_cap_bytes,
        has_recompute,
    )
    explicit = _env("QUAIL_KV_COL_SLOTS")
    if explicit is not None:
        return max(2, min(int(num_layers), int(explicit)))
    return 2


def optimal_columnar_batch_bounds(
    *,
    executor: Any,
    index: Any,
    loaded_anchors: list[int],
    anchor_loaded_p: dict[int, int],
    has_recompute: bool,
    free_vram_bytes: int,
    layer_gb_cap: float,
    max_sfx_cap: int,
) -> tuple[int, int, int]:
    """Derive `(max_prefix_tokens, max_suffix_tokens, max_sub_batches)` for 2-layer ping-pong.

    Preserves strict 2-layer ping-pong (`num_slots = 2`) while adapting batch size:
      - `memory_efficient`: bounds layer KV, activation pass tokens (`max_sfx`), and
        inner sub-batches (`1`) tightly so huge documents/models run in minimal HBM.
      - `fast` / `auto`: channels idle `arena.kv_all` (with in-place KV + compressed
        staging aliasing!) and free VRAM directly into:
          1) Massive single-sweep Prefix-Group batches (`max_p_cap` up to 10-24 GB/layer,
             equivalent to 360-860 GB of 36-layer KV in ONE Prefix Group), and
          2) Unshackled Activation / Suffix batches (`max_sfx` up to hardware `pipe_cap`,
             freed from Paged `sched_budget`'s L-layer KV reservation) + up to 64
             concurrent inner sub-batches for multi-partner Joins.
    """
    mode = columnar_execution_mode()
    bytes_per_tok_layer = max(1, 2 * index.heads * index.dim * 2)
    explicit_layer_gb = _env("QUAIL_KV_COL_LAYER_GB") is not None
    total_loaded_p = sum(int(anchor_loaded_p[a]) for a in loaded_anchors)
    full_layer_bytes = total_loaded_p * bytes_per_tok_layer

    arena_k = getattr(executor.arena, "k", None)
    is_cuda = bool(arena_k and str(arena_k[0].device).startswith("cuda"))
    codec_name = getattr(index, "codec", "bf16z")
    # 2-layer ping-pong K/V (2.0x) + 2-slot compressed/hi-plane GPU staging:
    slot_mult = (
        2.10
        if (not is_cuda or codec_name == "bf16zc")
        else (4.15 if codec_name == "bf16" else 4.60)
    )

    whole = getattr(executor.arena, "kv_all", None)
    arena_total_b = (
        whole.numel() * whole.element_size()
        if (whole is not None and whole.is_contiguous())
        else 0
    )
    arena_gb_raw = _env("QUAIL_KV_ARENA_GB")
    arena_cap_bytes = 0
    if arena_gb_raw is not None:
        agb = float(arena_gb_raw)
        if agb > 0:
            arena_cap_bytes = int(agb * 1e9)

    if explicit_layer_gb:
        layer_budget_bytes = int(float(layer_gb_cap) * 1e9)
    elif mode == "memory_efficient":
        eff_gb_cap = min(float(layer_gb_cap), 0.42)
        layer_budget_bytes = int(eff_gb_cap * 1e9)
        if arena_cap_bytes > 0:
            layer_budget_bytes = min(
                layer_budget_bytes,
                max(16 << 10, int((arena_cap_bytes * 0.25) / slot_mult)),
            )
        elif is_cuda and (free_vram_bytes > 0 or arena_total_b > 0):
            avail_b = int(
                arena_total_b * (0.35 if has_recompute else 0.50)
            ) + int(free_vram_bytes * 0.20)
            if avail_b > 0:
                layer_budget_bytes = min(
                    layer_budget_bytes, max(128 << 20, int(avail_b / slot_mult))
                )
    else:
        ceiling_gb = 24.0 if mode == "fast" else 16.0
        layer_budget_bytes = max(
            int(float(layer_gb_cap) * 1e9),
            min(int(ceiling_gb * 1e9), full_layer_bytes + (64 << 20)),
        )
        if arena_cap_bytes > 0:
            arena_frac = 0.78 if mode == "fast" else 0.64
            layer_budget_bytes = min(
                layer_budget_bytes,
                max(16 << 10, int((arena_cap_bytes * arena_frac) / slot_mult)),
            )
        elif is_cuda and (free_vram_bytes > 0 or arena_total_b > 0):
            if has_recompute:
                usable_arena_b = (
                    int(arena_total_b * 0.55)
                    if (whole is not None and whole.is_contiguous())
                    else 0
                )
                vram_frac = 0.50 if mode == "fast" else 0.40
            else:
                usable_arena_b = arena_total_b
                vram_frac = 0.65 if mode == "fast" else 0.50
            max_usable_kv_b = usable_arena_b + int(free_vram_bytes * vram_frac)
            if max_usable_kv_b > 0:
                layer_budget_bytes = min(
                    layer_budget_bytes,
                    max(256 << 20, int(max_usable_kv_b / slot_mult)),
                )

        # Pipeline cold-start fill-bubble cap for 1-stage light-suffix local-disk scans:
        # on local NVMe/SSD (`< 16 GB/s`, non-S3) where a single-stage non-join filter
        # has short suffixes (`<= 96` tok/doc), splitting a huge corpus (`> 512 MiB`/layer)
        # into 3-4 streaming macro-batches (~320 MiB/layer) shrinks Layer-0 fill latency
        # without adding S3 Range-GET TTFB or starving multi-stage / Join / RAM scans.
        tile_env = _env("QUAIL_KV_COL_STREAM_TILE_MB")
        if tile_env != "0" and full_layer_bytes > (512 << 20) and len(loaded_anchors) >= 16:
            n_stages = len(getattr(executor, "stages", ()) or ())
            root_p = getattr(index, "root", "") or ""
            is_s3_src = root_p.startswith("s3://") or _env("QUAIL_KV_EMULATE_S3") is not None
            if n_stages == 1 and not is_s3_src:
                sched_obj = getattr(executor, "sched", None)
                multi_p = any(
                    int(sched_obj.num_partners(a, 0)) > 1
                    for a in loaded_anchors[: min(8, len(loaded_anchors))]
                ) if (sched_obj is not None and hasattr(sched_obj, "num_partners")) else False
                st0 = executor.stages[0]
                sfx_len0 = int(getattr(st0, "suffix_tokens", 0) or 32)
                if not multi_p and sfx_len0 <= 96:
                    rm_local = read_model(root_p) if root_p else {}
                    est_bps = float(planned_bps(rm_local)) if rm_local else 0.0
                    if tile_env is not None or (0.0 < est_bps < 16e9):
                        base_tile_b = int(float(tile_env or "320") * (1 << 20))
                        tile_cap_b = max(base_tile_b, -(-full_layer_bytes // 4))
                        layer_budget_bytes = min(layer_budget_bytes, tile_cap_b)

    longest_single_p = max((anchor_loaded_p[a] for a in loaded_anchors), default=1)
    rg_list = getattr(index, "rg_tokens", [])
    rg_tok = max(1, int(rg_list[0]) if len(rg_list) else 16384)
    raw_p_cap = max(longest_single_p, int(layer_budget_bytes // bytes_per_tok_layer))
    if raw_p_cap > rg_tok and raw_p_cap < total_loaded_p:
        raw_p_cap = (raw_p_cap // rg_tok) * rg_tok
    max_p_cap = max(longest_single_p, raw_p_cap)

    # Probe hidden & MLP intermediate dims to price 1-layer transient suffix activations
    hidden_dim = index.heads * index.dim * 4
    inter_dim = hidden_dim * 3
    try:
        l0 = executor.pipeline.layers[0]
        hidden_dim = int(l0.input_layernorm.weight.shape[0])
        inter_dim = int(l0.mlp.down_proj.weight.shape[1])
    except Exception:
        pass
    # Price 1-layer peak transient MLP+Attention workspace (`gate_up` [2*I] +
    # `silu_quant` [I] + `down` [H] + `qkv/attn` [3*H] + allocator rounding).
    act_per_sfx_tok = max(1, (4 * hidden_dim + 5 * inter_dim) * 2)

    sched_budget = int(getattr(executor.sched, "chunk_budget", 65536))
    pipe_cap = int(getattr(executor.pipeline, "max_chunk_tokens", sched_budget))
    used_pp_b = int(
        min(total_loaded_p, max_p_cap) * bytes_per_tok_layer * slot_mult
    )

    if max_sfx_cap > 0:
        max_sfx = max(1, min(int(max_sfx_cap), pipe_cap))
    elif mode == "memory_efficient":
        max_sfx = max(1, min(sched_budget, pipe_cap, 32768))
    else:
        # Unshackle suffix batch size from Paged `sched_budget` (which had to reserve
        # all L layers of KV in `chunk_leaving_kv`): scale up within actual free VRAM!
        if arena_cap_bytes > 0:
            rem_cap_b = max(0, arena_cap_bytes - min(arena_cap_bytes * 2 // 3, used_pp_b))
            sfx_pool_b = int(rem_cap_b * (0.55 if mode == "fast" else 0.45))
            hbm_sfx_cap = max(min(sched_budget, 16384), sfx_pool_b // act_per_sfx_tok)
        elif is_cuda and (free_vram_bytes > 0 or arena_total_b > 0):
            arena_cover_b = int(arena_total_b * 0.55) if has_recompute else arena_total_b
            spill_vram_b = max(0, used_pp_b - arena_cover_b)
            avail_act_vram_b = max(0, free_vram_bytes - spill_vram_b)
            sfx_pool_b = int(avail_act_vram_b * (0.42 if mode == "fast" else 0.34))
            hbm_sfx_cap = max(min(sched_budget, 16384), sfx_pool_b // act_per_sfx_tok)
        else:
            hbm_sfx_cap = (
                pipe_cap
                if mode == "fast"
                else max(sched_budget, min(pipe_cap, max(sched_budget * 4, 65536)))
            )
        max_sfx = max(1, min(pipe_cap, int(hbm_sfx_cap)))

    persistent_bytes_per_sub = max(1, max_sfx * hidden_dim * 2 * 2)
    if mode == "memory_efficient":
        max_sub_batches = 1
    else:
        if arena_cap_bytes > 0:
            rem_b = max(0, arena_cap_bytes - min(arena_cap_bytes * 2 // 3, used_pp_b))
            avail_persist_b = max(0, int(rem_b * 0.65) - max_sfx * act_per_sfx_tok)
            act_hbm_pool = max(persistent_bytes_per_sub, avail_persist_b)
        elif is_cuda and free_vram_bytes > 0:
            arena_cover_b = int(arena_total_b * 0.55) if has_recompute else arena_total_b
            spill_vram_b = max(0, used_pp_b - arena_cover_b)
            avail_act_vram_b = max(0, free_vram_bytes - spill_vram_b)
            share = 0.62 if mode == "fast" else 0.50
            avail_persist_b = max(
                0, int(avail_act_vram_b * share) - max_sfx * act_per_sfx_tok
            )
            act_hbm_pool = max(persistent_bytes_per_sub, avail_persist_b)
        else:
            act_hbm_pool = (32 if mode == "fast" else 16) * persistent_bytes_per_sub
        sub_cap = 64 if mode == "fast" else 32
        max_sub_batches = max(1, min(sub_cap, act_hbm_pool // persistent_bytes_per_sub))
    return max_p_cap, max_sfx, max_sub_batches


def should_cpu_decode_columnar(
    codec_id: int,
    layer_comp_bytes: int,
    layer_raw_bytes: int,
    batch_sfx_tokens: int,
) -> bool:
    """Cost-model decision whether to decode Row Groups on background CPU cores."""
    if codec_id == CODECS["bf16zc"]:
        return True
    mode = lore_env("QUAIL_KV_DECODE", "auto")
    if mode == "cpu":
        return codec_id == CODECS["bf16zc"]
    return False


def worth_loading_columnar(
    n: int,
    suffix_tokens: int = 0,
    suffix_squares: int | None = None,
    shared: int = 0,
    encoder_s: float = 0.0,
    batch_docs: int = 16,
    *,
    encoder_seconds: float | None = None,
) -> bool:
    """Whether loading an n-token document in CLORE QCOL2 costs less GPU time than prefill.

    Accounts for shared prefix tokens (`incremental_prefill_seconds`), multimodal
    encoder savings (`encoder_s` / `encoder_seconds`), Row-Group launch amortization
    (`1 / batch_docs`), and zero-SM CPU decompression (`bf16zc`).
    """
    if not calibrated():
        return True
    enc_val = max(
        0.0, float(encoder_seconds if encoder_seconds is not None else encoder_s)
    )
    recompute_s = incremental_prefill_seconds(n, shared) + enc_val
    if codec() == "bf16zc":
        # Pure Copy-Engine DMA overlapped with compute; near-zero GPU SM tax
        return recompute_s > max(1e-5, (n - shared) * 1e-7)
    entry = measured() or {}
    col_rate = entry.get("col_restore_rate_min")
    t_dec_s = float(col_rate) if col_rate else (decode_us() * 1e-6 * 0.4)
    amort_launch = restore_overhead_s(n) / max(1, int(batch_docs))
    own = (
        rows_seconds(0, suffix_tokens, suffix_squares)
        if suffix_squares is not None and suffix_rows()
        else prefill_seconds(suffix_tokens)
    )
    eff_launch = max(0.0, amort_launch - own)
    return recompute_s > max(0, n - shared) * t_dec_s + eff_launch


def host_pinned_ceiling() -> int:
    """Maximum host pinned pool bytes safe for this machine's RAM budget."""
    mem_total, mem_avail = host_memory_info()
    cap = min(int(0.10 * mem_total), int(0.20 * mem_avail))
    unit = 64 << 20
    return max(256 << 20, (cap // unit) * unit)


def optimal_pinned_bytes(
    torch=None,
    *,
    model=None,
    max_file_bytes: int = 0,
    mean_file_bytes: int = 0,
    total_plan_bytes: int = 0,
    upload_bytes: int = 0,
) -> int:
    """Derive pinned buffer size from host RAM, storage BDP, and GPU pass duration.

    Sizes host pinned staging via Little's Law (bandwidth-delay product over two GPU
    prefill chunks or two storage RTTs plus H2D drain and concurrent large files),
    capped by planned query bytes and available host RAM so readers never stall and
    small queries avoid excess pinned memory.
    """
    _, mem_avail = host_memory_info()
    h2d = max(pcie_h2d_bps(), 4e9)
    if model is not None:
        store_bps = max(float(planned_bps(model)), 1e7)
        chunk = max(1, int(model.get("chunk", 16 << 20)))
        req_b = min(int(mean_file_bytes or chunk), chunk)
        rtt_s = 2.0 * (
            float(model.get("alpha_s", 0.0))
            + req_b / max(float(model.get("conn_Bps", store_bps)), 1.0)
        )
    else:
        if _env("QUAIL_KV_EMULATE_S3") or _env("QUAIL_KV_EMULATE_GBPS"):
            probe = read_model("/dev/shm")
            store_bps = max(float(planned_bps(probe)), 1e7)
            chunk = max(1, int(probe.get("chunk", 16 << 20)))
            rtt_s = 2.0 * (
                float(probe.get("alpha_s", 0.0))
                + min(chunk, 16 << 20)
                / max(float(probe.get("conn_Bps", store_bps)), 1.0)
            )
        else:
            store_bps = min(h2d, float(reader_bps() or 12e9))
            rtt_s = 0.02
    chunk_tokens = max(65536, 128 * max(512, knee_tokens()))
    b_per_token = max(1, kv_bytes_per_token())
    mean_document_tokens = max(
        512,
        int(mean_file_bytes / b_per_token) if mean_file_bytes > 0 else 4096,
    )
    if calibrated():
        per_token_s = prefill_seconds(mean_document_tokens) / mean_document_tokens
        gpu_chunk_s = chunk_tokens * per_token_s
    else:
        gpu_chunk_s = 0.8
    pipe_s = max(2.0 * gpu_chunk_s, rtt_s) + max(upload_bytes, mean_file_bytes) / h2d
    if model is not None and int(model.get("connections", 1)) > 1:
        # High-fanout S3 multi-object / auto-ranged GET pipeline needs >= 2.5s of BDP
        # staging so 32-96 concurrent requests never experience slot backpressure.
        pipe_s = max(pipe_s, 2.5)
    default_max = 16384 * kv_bytes_per_token()
    b_max = max(int(max_file_bytes or 0), default_max if max_file_bytes <= 0 else 0)
    b_mean = int(mean_file_bytes or 0)
    bdp = int(store_bps * pipe_s) + 3 * b_max
    if total_plan_bytes and total_plan_bytes > 0:
        bdp = min(bdp, int(total_plan_bytes) + b_max)
    host_cap = host_pinned_ceiling()
    hard_cap = max(256 << 20, int(0.30 * mem_avail))
    floor = max(256 << 20, b_max + b_mean)
    target = max(floor, min(bdp, host_cap))
    target = min(target, hard_cap)
    unit = 64 << 20
    return max(unit, ((target + unit - 1) // unit) * unit)


def profile_hardware_capabilities(
    torch,
    store_dir: str | None = None,
    *,
    hidden_dim: int = 2560,
    intermediate_dim: int = 9728,
) -> dict:
    """Measure PCIe H2D BW, multi-thread I/O curve, GEMM knee, and SM contention.

    Records measured hardware capabilities into the active machine profile via
    `record_hw_capabilities()` so every analytical pipeline solver operates on real
    measurements rather than fallback estimates.
    """
    import tempfile

    out = {}
    cores = cpu_core_budget()
    avail = max(1, cores - 2)
    # 1. Multi-thread storage read scaling curve into pinned host memory
    root = store_dir if store_dir and os.path.isdir(store_dir) else "/dev/shm"
    probe_bytes = 256 << 20
    thread_counts = sorted({k for k in (1, 2, 4, 8, 12, 16) if k <= avail} | {1})
    io_curve = {}
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=".kv_io_probe_", dir=root)
        try:
            blk = bytes(4 << 20)
            for _ in range(probe_bytes // len(blk)):
                os.write(fd, blk)
        finally:
            os.close(fd)
        buf = torch.empty(probe_bytes, dtype=torch.uint8, pin_memory=_cuda_ready(torch))
        mv = memoryview(buf.numpy())
        for k in thread_counts:
            step = (probe_bytes + k - 1) // k

            def _read_slice(i, _step=step):
                lo = i * _step
                hi = min(probe_bytes, lo + _step)
                if lo >= hi:
                    return
                rfd = os.open(tmp_path, os.O_RDONLY)
                try:
                    pos = lo
                    while pos < hi:
                        chunk = os.pread(rfd, min(16 << 20, hi - pos), pos)
                        if not chunk:
                            break
                        mv[pos : pos + len(chunk)] = chunk
                        pos += len(chunk)
                finally:
                    os.close(rfd)

            with concurrent.futures.ThreadPoolExecutor(k) as ex:
                list(ex.map(_read_slice, range(k)))  # warmup
                samples = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    list(ex.map(_read_slice, range(k)))
                    samples.append(probe_bytes / max(time.perf_counter() - t0, 1e-6))
            io_curve[str(k)] = round(sorted(samples)[len(samples) // 2], 1)
        out["io_curve"] = io_curve
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if _cuda_ready(torch):
        dev = torch.device("cuda")
        # 2. Async PCIe H2D DMA bandwidth on high-priority stream
        h_buf = torch.empty(probe_bytes, dtype=torch.uint8, pin_memory=True)
        d_buf = torch.empty(probe_bytes, dtype=torch.uint8, device=dev)
        stream = torch.cuda.Stream(priority=-1)
        with torch.cuda.stream(stream):
            for _ in range(2):
                d_buf.copy_(h_buf, non_blocking=True)
        torch.cuda.synchronize()
        h2d_rates = []
        for _ in range(7):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                e0.record(stream)
                d_buf.copy_(h_buf, non_blocking=True)
                e1.record(stream)
            e1.synchronize()
            h2d_rates.append(probe_bytes / max(e0.elapsed_time(e1) * 1e-3, 1e-9))
        out["h2d_Bps"] = round(sorted(h2d_rates)[len(h2d_rates) // 2], 1)
        del h_buf, d_buf

        # 3. GEMM roofline knee (smallest N achieving >=80% peak linear TFLOP/s)
        w = torch.randn(
            hidden_dim, intermediate_dim, dtype=torch.bfloat16, device=dev
        )
        grid = (64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096)
        tflops = {}
        for n in grid:
            x = torch.randn(n, hidden_dim, dtype=torch.bfloat16, device=dev)
            for _ in range(3):
                _ = x @ w
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(10):
                _ = x @ w
            e1.record()
            e1.synchronize()
            dt = max(e0.elapsed_time(e1) * 1e-3 / 10.0, 1e-9)
            tflops[n] = (2.0 * n * hidden_dim * intermediate_dim) / dt / 1e12
        peak = max(tflops.values())
        knee = grid[-1]
        for n in grid:
            if tflops[n] >= 0.80 * peak:
                knee = n
                break
        out["knee_tokens"] = int(knee)

        # 4. GPU restore SM contention ratio (restore_busy_ratio = busy / free)
        try:
            syn_p = 2048
            syn_kv = torch.randn(
                36, 2, syn_p, 8, 128, dtype=torch.bfloat16, device=dev
            )
            prof_cid = (
                CODECS["bf16z"]
                if codec() in ("bf16z", "bf16zc")
                else CODECS["bf16e8"]
            )
            hdr_bytes, payload_bytes = encode(torch, syn_kv, prof_cid)
            hdr = parse_header(hdr_bytes)
            pieces = piece_table(payload_bytes[: min(len(payload_bytes), 4 + 8 * 4096)])
            g_pay = torch.frombuffer(bytearray(payload_bytes), dtype=torch.uint8).to(
                dev
            )
            del syn_kv

            def _time_decode(contend: bool) -> float:
                x_busy = (
                    torch.randn(2048, hidden_dim, dtype=torch.bfloat16, device=dev)
                    if contend
                    else None
                )
                r_stream = torch.cuda.Stream(priority=-1)
                c_stream = torch.cuda.current_stream()
                times = []
                for _ in range(5):
                    torch.cuda.synchronize()
                    if contend:
                        with torch.cuda.stream(c_stream):
                            for _ in range(6):
                                _ = x_busy @ w
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(r_stream):
                        e0.record(r_stream)
                        _ = decode_planes(torch, g_pay, hdr[6], pieces)
                        e1.record(r_stream)
                    torch.cuda.synchronize()
                    times.append(e0.elapsed_time(e1) * 1e-3)
                return sorted(times)[len(times) // 2]

            free_s = _time_decode(False)
            busy_s = _time_decode(True)
            out["restore_busy_ratio"] = round(max(1.0, busy_s / max(free_s, 1e-9)), 3)
            del g_pay
        except Exception:
            out["restore_busy_ratio"] = 1.0
        del w
        torch.cuda.empty_cache()

    record_hw_capabilities(**out)
    return out


def record_hw_capabilities(**fields) -> None:
    """Save profiled hardware capabilities (h2d_Bps, io_curve, knee_tokens)."""
    key = _HARDWARE["key"]
    if key is None or not profiling():
        return
    entry = dict(measured() or {})
    for k, v in fields.items():
        if v is not None:
            entry[k] = v
    entry.update(
        key=key,
        profiled=True,
        updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    _write_fit(key, entry)


def pcie_h2d_bps() -> float:
    """Profiled PCIe H2D DMA bandwidth (B/s), or link-width analytical bound."""
    calibrated_bps = _env("QUAIL_KV_H2D_BPS")
    if calibrated_bps is not None:
        bps = float(calibrated_bps)
        if not math.isfinite(bps) or bps <= 0:
            raise ValueError("Invalid measured H2D bandwidth")
        return bps
    entry = measured() or {}
    if entry.get("h2d_Bps"):
        return float(entry["h2d_Bps"])
    import re

    match = re.search(r"pcie([0-9.]+)x([0-9]+)", _HARDWARE["key"] or "")
    if match:
        gt_s = float(match.group(1))
        lanes = int(match.group(2))
        return max(4e9, gt_s * 1e9 * (128.0 / 130.0) / 8.0 * lanes * 0.88)
    return 28e9


def read_split(size: int | None = None) -> int:
    """Analytical/profiled local I/O stripe threads; QUAIL_KV_READ_SPLIT overrides.

    Picks the smallest thread count reaching >=95% of peak profiled `io_curve` speed
    within available CPU cores (reserving main launch and uploader cores).
    """
    override = _env("QUAIL_KV_READ_SPLIT")
    if override is not None:
        val = max(1, int(override))
        if size is not None:
            return max(1, min(val, max(1, size // SPLIT_MIN_BYTES)))
        return val
    cores = cpu_core_budget()
    avail = max(1, cores - 2)
    target = min(avail, max(2, min(8, cores // 3)))
    curve = (measured() or {}).get("io_curve")
    if isinstance(curve, dict) and curve:
        pts = sorted(
            (int(k), float(v)) for k, v in curve.items() if int(k) >= 1 and float(v) > 0
        )
        if pts:
            peak = max(v for _, v in pts)
            for k, v in pts:
                if v >= 0.95 * peak:
                    target = max(1, min(k, avail))
                    break
    if size is not None:
        return max(1, min(target, max(1, size // SPLIT_MIN_BYTES)))
    return max(1, target)


def decide_columnar_early_exit(
    index,
    *,
    store_dir: str = "",
    num_docs: int,
    pilot_docs: int,
    touched_rg_ids: list[int] | set[int],
    total_prefix_tokens: int,
    total_suffix_tokens: int,
    natural_waves: int,
    split_waves: int,
    num_checkpoints: int = 2,
    io_model: dict | None = None,
) -> dict:
    """Evaluate `QUAIL_KV_COL_EARLY_EXIT=auto` cost-model gate using profiled/emulated storage BW."""
    from lore.core import early_exit as ee_mod

    h2d_bps = pcie_h2d_bps()
    if io_model is not None:
        model = dict(io_model)
    elif store_dir:
        model = dict(read_model(store_dir))
    else:
        warm_bps = max(22.0e9, h2d_bps * 0.88)
        model = {
            "alpha_s": 0.0,
            "agg_Bps": warm_bps,
            "conn_Bps": warm_bps,
            "connections": 1,
            "chunk": 1 << 62,
            "source": "warm_page_cache_default",
        }

    if model.get("source") == "default_local" or (
        store_dir.startswith("/dev/shm")
        and _env("QUAIL_KV_EMULATE_GBPS") is None
        and _env("QUAIL_KV_EMULATE_S3") is None
        and _env("QUAIL_KV_DIRECT") != "1"
    ):
        if _env("QUAIL_KV_DIRECT") == "1":
            eff_bps = 5.0e9
            model["effective_source"] = "direct_nvme_default"
        else:
            eff_bps = max(22.0e9, h2d_bps * 0.88)
            model["effective_source"] = "warm_page_cache_default"
        model["agg_Bps"] = eff_bps
        model["conn_Bps"] = eff_bps
    else:
        eff_bps = planned_bps(model)

    rg_ids = [int(g) for g in touched_rg_ids]
    rg_totals = getattr(index, "rg_total_bytes", None)
    raw_tok_b = int(index.layers) * 2 * int(index.heads) * int(index.dim) * 2
    total_raw_bytes = int(total_prefix_tokens) * raw_tok_b
    codec_name = str(getattr(index, "codec", "bf16zc"))
    if rg_totals is not None and rg_ids:
        total_stored_bytes = sum(
            int(rg_totals[g]) for g in rg_ids if 0 <= g < len(rg_totals)
        )
    else:
        comp_ratio = 1.50 if codec_name in ("bf16z", "bf16zc") else 1.0
        total_stored_bytes = int(round(total_raw_bytes / comp_ratio))

    entry = measured() or {}
    col_dec_rate = float(entry.get("col_restore_rate_min") or (decode_us() * 1e-6 * 0.45))
    coeffs = prefill_coefficients()
    row_s_36 = (coeffs[0] * 1e-3) if coeffs else 3.8e-5

    return ee_mod.decide_auto_early_exit(
        num_layers=int(index.layers),
        num_docs=int(num_docs),
        pilot_docs=int(pilot_docs),
        touched_rgs=max(1, len(rg_ids)),
        total_stored_bytes=total_stored_bytes,
        total_raw_bytes=total_raw_bytes,
        total_prefix_tokens=int(total_prefix_tokens),
        total_suffix_tokens=int(total_suffix_tokens),
        natural_waves=int(natural_waves),
        split_waves=int(split_waves),
        io_model=model,
        effective_io_bps=eff_bps,
        h2d_bps=h2d_bps,
        codec=codec_name,
        col_dec_rate_s=col_dec_rate,
        row_prefill_s_36=row_s_36,
        num_checkpoints=int(num_checkpoints),
    )


_THREAD_SOURCE_WRAPPER = threading.local()


@contextlib.contextmanager
def source_wrapper(wrapper_fn):
    """Install a thread-local `(columnar_index, source) -> source` wrapper."""
    prev = getattr(_THREAD_SOURCE_WRAPPER, "fn", None)
    _THREAD_SOURCE_WRAPPER.fn = wrapper_fn
    try:
        yield
    finally:
        _THREAD_SOURCE_WRAPPER.fn = prev


@contextlib.contextmanager
def disable_load_context():
    """Disable `KVStore` loading on the current worker thread (pure recompute)."""
    prev = getattr(_THREAD_SOURCE_WRAPPER, "disable_load", False)
    _THREAD_SOURCE_WRAPPER.disable_load = True
    try:
        yield
    finally:
        _THREAD_SOURCE_WRAPPER.disable_load = prev


def multigpu_gpus() -> int:
    """Return configured multi-GPU worker count (`QUAIL_KV_MG_GPUS`, default 1)."""
    raw = lore_env("QUAIL_KV_MG_GPUS")
    return max(1, int(raw)) if raw else 1


_SPLIT_POOL = {"width": 0}


def _split_pool(parts):
    """A thread pool for split reads, grown cleanly if `parts` increases."""
    need = max(4, 2 * parts)
    if "pool" not in _SPLIT_POOL or _SPLIT_POOL["width"] < need:
        _SPLIT_POOL["pool"] = concurrent.futures.ThreadPoolExecutor(
            need, thread_name_prefix="kv-split-read")
        _SPLIT_POOL["width"] = need
    return _SPLIT_POOL["pool"]


class LocalSource:
    """KV files in a local directory; optionally behind an emulated object store."""

    def __init__(self, root):
        self.root = os.fspath(root)
        self._segments = {}
        self.staging_sizes = ()
        manifest = os.path.join(self.root, MANIFEST_NAME)
        if os.path.isfile(manifest):
            from lore.core.slab_store import index
            with open(manifest) as mf:
                info = json.load(mf)
            # Persistent vLLM prefetchers often start with a single, small request.
            self.staging_sizes = tuple(heapq.nlargest(2, (
                int(v) for k,v in info.get("files", {}).items() if k.endswith(".qkv"))))
            if info.get("slabs") or info.get("slab_only"):
                for path, entries in index(info, require_all=bool(info.get("slab_only"))).items():
                    physical = os.path.join(self.root, path)
                    if not os.path.isfile(physical):
                        if info.get("slab_only"):
                            raise IOError(f"Missing slab {physical}")
                        continue
                    end, length, _ = entries[-1]
                    if os.path.getsize(physical) != end + length:
                        raise IOError(f"Truncated slab {physical}")
                    for offset, length, key in entries:
                        self._segments[os.path.join(self.root, key)] = (physical, offset, length)
        self.emulated = _env("QUAIL_KV_EMULATE_S3") is not None
        self._fds = {}
        self._direct_fds = {}
        self._fd_lock = threading.Lock()
        # Foreground reads share this source with prefetch workers.
        self._delivery = threading.local()
        if self.emulated:
            self.model = read_model(root)
            self.pool = concurrent.futures.ThreadPoolExecutor(
                self.model["connections"], thread_name_prefix="kv-emu"
            )
            self.lock = threading.Lock()
            self.bucket = time.perf_counter()
            stall = _env("QUAIL_KV_EMULATE_STALL")
            start, length = (
                (float(x) for x in stall.split(":")) if stall else (0.0, 0.0)
            )
            self.stall = (self.bucket + start, self.bucket + start + length)
            self.cancelled = set()

    on_bytes = None  # progress callback(name, bytes) set by the Prefetcher

    def _get_cached_fd(self, name: str, direct: bool = False) -> int:
        table = self._direct_fds if direct else self._fds
        fd = table.get(name)
        if fd is not None:
            return fd
        with self._fd_lock:
            fd = table.get(name)
            if fd is None:
                flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
                fd = os.open(name, flags)
                table[name] = fd
            return fd

    def name(self, key):
        return os.path.join(self.root, key + ".qkv")

    def exists(self, name):
        """Whether the file exists; a directory listing answers most lookups."""
        if name in self._segments:
            return True
        if self.__dict__.get("_listing") is None:
            try:
                self._listing = {e.name: e for e in os.scandir(self.root)}
            except OSError:
                self._listing = {}
        base = os.path.basename(name)
        if os.path.dirname(name) == self.root and base in self._listing:
            return True
        return os.path.exists(name)

    def size(self, name):
        if name in self._segments:
            return self._segments[name][2]
        return os.path.getsize(name)

    def read_head(self, name, nbytes):
        """The file's first bytes (headers and chunk tables), read directly."""
        path, offset, size = self._segments.get(name, (name, 0, nbytes))
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read(min(size, nbytes))

    def _emulated_chunk(self, fd, view, offset, length):
        start = time.perf_counter()
        if self.stall[0] <= start < self.stall[1]:
            time.sleep(self.stall[1] - start)
            start = time.perf_counter()
        got = os.preadv(fd, [view[offset : offset + length]], offset)
        m = self.model
        with self.lock:
            self.bucket = max(self.bucket, start + m["alpha_s"]) + length / m["agg_Bps"]
            until = max(self.bucket, start + m["alpha_s"] + length / m["conn_Bps"])
        delay = until - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        return got

    def _chunk(self, fd, view, offset, length, name):
        if name in self.cancelled:
            return 0
        got = self._emulated_chunk(fd, view, offset, length)
        if self.on_bytes is not None:
            self.on_bytes(name, got)
        return got

    def read_into(self, name, view, limit=None):
        """Read a file, or its first `limit` bytes, into `view`; returns bytes."""
        if name in self._segments:
            size = self.size(name)
            return self.read_range_into(name, 0, min(size, limit) if limit is not None else size, view)
        size = os.path.getsize(name)
        if limit is not None:
            size = min(size, limit)
        if size > len(view):
            raise ValueError(f"{name}: {size} bytes exceed the {len(view)}-byte slot")
        fd = os.open(name, os.O_RDONLY)
        direct_fd = self._open_direct(name, view, size)
        try:
            if self.emulated:
                chunk = self.model["chunk"]
                futures = [
                    self.pool.submit(
                        self._chunk, fd, view, o, min(chunk, size - o), name
                    )
                    for o in range(0, size, chunk)
                ]
                got = sum(f.result() for f in futures)
                if name in self.cancelled:
                    raise ReadCancelledError(name)
            elif direct_fd is not None:
                got = self._read_direct(direct_fd, view, size, name)
            else:
                parts = read_split(size) if size >= 2 * SPLIT_MIN_BYTES else 1
                got = self._read_buffered(fd, view, name, [(0, size, 0)], parts)
        finally:
            if (
                (direct_fd is not None or _env("QUAIL_KV_DIRECT") == "1")
                and not name.startswith("/dev/shm")
                and hasattr(os, "posix_fadvise")
                and _env("QUAIL_KV_KEEP_PAGE_CACHE") != "1"
            ):
                with contextlib.suppress(OSError):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
            if direct_fd is not None:
                os.close(direct_fd)
        if got != size:
            raise IOError(f"short read {got}/{size} from {name}")
        self._delivery.direct = direct_fd is not None
        return size

    def _read_buffered(self, fd, view, name, spans, parts):
        """Report progress during local reads, including full multi-GiB documents.

        Each span is (file offset, length, destination offset). Waiting for the
        last stripe before reporting any bytes can trigger a false I/O stall.
        """
        report = self.on_bytes

        def read_span(src, size, dst):
            done = 0
            while done < size:
                count = size - done
                if report is not None:
                    count = min(count, DIRECT_PIECE)
                start = dst + done
                n = os.preadv(fd, [view[start : start + count]], src + done)
                if not n:
                    break
                if report is not None:
                    report(name, n)
                done += n
            return done

        if len(spans) == 1:
            src, size, dst = spans[0]
            if parts <= 1 or size == 0:
                return read_span(src, size, dst)
            step = -(-size // parts)
            step = -(-step // _ALIGN) * _ALIGN
            spans = [
                (src + pos, min(step, size - pos), dst + pos)
                for pos in range(0, size, step)
            ]
        if not spans:
            return 0
        pool = _split_pool(parts)
        futures = [pool.submit(read_span, *span) for span in spans]
        # A failing stripe must not release a descriptor or slot still in use.
        concurrent.futures.wait(futures)
        return sum(f.result() for f in futures)

    def _open_direct(self, name, view, size):
        """An O_DIRECT descriptor when QUAIL_KV_DIRECT=1 and `view` allows one, or None.

        Direct reads bypass the page cache, so every run reads the device rather than
        memory a previous run filled. They need block-aligned buffers and lengths:
        the read is rounded up to DIRECT_ALIGN, which the pinned memory has room for.
        """
        if _env("QUAIL_KV_DIRECT") != "1" or self.emulated:
            return None
        import ctypes

        address = ctypes.addressof(ctypes.c_char.from_buffer(view))
        rounded = -(-size // DIRECT_ALIGN) * DIRECT_ALIGN
        if address % DIRECT_ALIGN or rounded > len(view):
            return None
        try:
            return os.open(name, os.O_RDONLY | os.O_DIRECT)
        except OSError:
            return None

    def _read_direct(self, fd, view, size, name):
        """Read a file into `view` with 4 KiB-aligned multi-thread O_DIRECT striping."""
        return _read_direct_striped(
            fd,
            view,
            size,
            name,
            parts=read_split(size),
            on_bytes=self.on_bytes,
        )

    def file_path(self, filename):
        return os.path.join(self.root, filename)

    def read_bytes(self, name):
        return self.read_head(name, self.size(name))

    def _emulated_range_chunk(self, fd, view, dst_off, file_off, length, name):
        if name in self.cancelled:
            return 0
        start = time.perf_counter()
        if self.stall[0] <= start < self.stall[1]:
            time.sleep(self.stall[1] - start)
            start = time.perf_counter()
        got = os.preadv(fd, [view[dst_off : dst_off + length]], file_off)
        m = self.model
        with self.lock:
            self.bucket = max(self.bucket, start + m["alpha_s"]) + length / m["agg_Bps"]
            until = max(self.bucket, start + m["alpha_s"] + length / m["conn_Bps"])
        delay = until - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        if self.on_bytes is not None:
            self.on_bytes(name, got)
        return got

    def read_range_into(self, name, offset, length, view, **_):
        """Read [offset, offset + length) of `name` into `view[:length]`."""
        if length == 0:
            return 0
        if length > len(view):
            raise ValueError(
                f"{name}: range {length} bytes exceed {len(view)}-byte view"
            )
        path = name
        if name in self._segments:
            path, base, size = self._segments[name]
            if offset < 0 or length < 0 or offset + length > size:
                raise ValueError(f"Range outside slab record {name}")
            offset += base
        fd = self._get_cached_fd(path, direct=False)
        direct_fd = None
        if (
            _env("QUAIL_KV_DIRECT") == "1"
            and not self.emulated
            and offset % DIRECT_ALIGN == 0
        ):
            import ctypes

            address = ctypes.addressof(ctypes.c_char.from_buffer(view))
            rounded = -(-length // DIRECT_ALIGN) * DIRECT_ALIGN
            if address % DIRECT_ALIGN == 0 and rounded <= len(view):
                try:
                    direct_fd = self._get_cached_fd(path, direct=True)
                except OSError:
                    direct_fd = None

        if self.emulated:
            chunk = self.model["chunk"]
            futures = [
                self.pool.submit(
                    self._emulated_range_chunk,
                    fd,
                    view,
                    rel,
                    offset + rel,
                    min(chunk, length - rel),
                    name,
                )
                for rel in range(0, length, chunk)
            ]
            got = sum(f.result() for f in futures)
            if name in self.cancelled:
                raise ReadCancelledError(name)
        elif direct_fd is not None:
            rounded_total = -(-length // DIRECT_ALIGN) * DIRECT_ALIGN
            parts = optimal_local_io_threads(rounded_total)
            if parts > 1 and rounded_total >= (4 << 20):
                step = -(-rounded_total // parts)
                step = -(-step // DIRECT_ALIGN) * DIRECT_ALIGN

                def direct_piece(rel):
                    done = 0
                    end = min(rounded_total, rel + step)
                    while rel + done < min(length, end):
                        chunk_len = min(DIRECT_PIECE, end - (rel + done))
                        r = os.preadv(
                            direct_fd,
                            [view[rel + done : rel + done + chunk_len]],
                            offset + rel + done,
                        )
                        if not r:
                            break
                        # The planner watches live goodput, including while a
                        # large slab record is still being striped across readers.
                        if self.on_bytes is not None:
                            self.on_bytes(name, min(r, length - rel - done))
                        done += r
                    return min(done, max(0, length - rel))

                pool = _split_pool(parts)
                futures = [
                    pool.submit(direct_piece, r)
                    for r in range(0, rounded_total, step)
                ]
                # Keep the destination alive until every writer has stopped,
                # including on a failed read or progress callback.
                concurrent.futures.wait(futures)
                got = sum(f.result() for f in futures)
            else:
                got = 0
                while got < length:
                    piece = min(
                        DIRECT_PIECE,
                        -(-(length - got) // DIRECT_ALIGN) * DIRECT_ALIGN,
                    )
                    r = os.preadv(direct_fd, [view[got : got + piece]], offset + got)
                    if not r:
                        break
                    r = min(r, length - got)
                    got += r
                    if self.on_bytes is not None:
                        self.on_bytes(name, r)
        else:
            parts = optimal_local_io_threads(length) if length >= (4 << 20) else 1
            got = self._read_buffered(fd, view, name, [(offset, length, 0)], parts)
        if got != length:
            raise IOError(f"short range read {got}/{length} from {name}@{offset}")
        self._delivery.direct = direct_fd is not None
        return length

    def read_ranges_into(self, name, ranges, view, **_):
        """Read multiple `(file_offset, length, buf_offset)` spans concurrently."""
        if not ranges:
            return 0
        if name in self._segments:
            return sum(self.read_range_into(name, off, size, view[dst:dst + size])
                       for off, size, dst in ranges)
        if len(ranges) == 1:
            foff, flen, boff = ranges[0]
            return self.read_range_into(name, foff, flen, view[boff : boff + flen])
        fd = self._get_cached_fd(name, direct=False)
        total_expected = sum(flen for _, flen, _ in ranges)
        if self.emulated:
            chunk = self.model["chunk"]
            futures = []
            for foff, flen, boff in ranges:
                if flen <= 0:
                    continue
                sub_view = view[boff : boff + flen]
                for rel in range(0, flen, chunk):
                    futures.append(
                        self.pool.submit(
                            self._emulated_range_chunk,
                            fd,
                            sub_view,
                            rel,
                            foff + rel,
                            min(chunk, flen - rel),
                            name,
                        )
                    )
            got = sum(f.result() for f in futures)
            if name in self.cancelled:
                raise ReadCancelledError(name)
        else:
            tasks: list[tuple[int, int, int]] = []
            stripe_thresh = 16 << 20
            for foff, flen, boff in ranges:
                if flen <= 0:
                    continue
                if flen >= stripe_thresh:
                    step = max(8 << 20, -(-flen // 4))
                    step = -(-step // _ALIGN) * _ALIGN
                    for rel in range(0, flen, step):
                        tasks.append((foff + rel, min(step, flen - rel), boff + rel))
                else:
                    tasks.append((foff, flen, boff))

            parts = min(len(tasks), max(2, optimal_local_io_threads(total_expected)))
            got = self._read_buffered(fd, view, name, tasks, parts)
        if got != total_expected:
            raise IOError(
                f"short multi-range read {got}/{total_expected} from {name}"
            )
        return total_expected

    def tier(self, name):
        return "local"

    def cancel(self, name):
        """Skip the emulated range GETs of `name` not yet started."""
        if self.emulated:
            self.cancelled.add(name)

    def close(self):
        if self.emulated:
            self.pool.shutdown(wait=False)
        with self._fd_lock:
            for table in (self._fds, self._direct_fds):
                for fd in table.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                table.clear()


def _read_direct_striped(fd, view, size, name, parts=None, on_bytes=None, pace=None):
    """4 KiB-aligned multi-thread O_DIRECT reader for NVMe/EBS saturation.

    Splits `[0, size)` on `DIRECT_ALIGN` boundaries across `parts` threads using
    `os.preadv`, clamping the final block read to exact `size` so non-4 KiB tail
    bytes are preserved bit-identically without OS page-cache pollution.
    """
    if size <= 0:
        return 0
    rounded_total = min(len(view), -(-size // DIRECT_ALIGN) * DIRECT_ALIGN)
    nparts = max(1, int(parts if parts is not None else read_split(size)))
    if nparts <= 1 or size < 2 * SPLIT_MIN_BYTES:
        got = 0
        while got < size:
            start_t = time.perf_counter()
            want = min(DIRECT_PIECE, rounded_total - got)
            if want <= 0:
                break
            r = os.preadv(fd, [view[got : got + want]], got)
            if not r:
                break
            actual = min(r, size - got)
            got += actual
            if pace is not None:
                pace.moved(start_t, actual)
            if on_bytes is not None:
                on_bytes(name, actual)
        return got

    step = -(-size // nparts)
    step = max(DIRECT_ALIGN, -(-step // DIRECT_ALIGN) * DIRECT_ALIGN)
    offsets = list(range(0, size, step))

    def _slice(offset):
        logical_end = min(size, offset + step)
        aligned_end = min(rounded_total, -(-logical_end // DIRECT_ALIGN) * DIRECT_ALIGN)
        got = 0
        while offset + got < logical_end:
            start_t = time.perf_counter()
            want = min(DIRECT_PIECE, aligned_end - (offset + got))
            if want <= 0:
                break
            r = os.preadv(fd, [view[offset + got : offset + got + want]], offset + got)
            if not r:
                break
            actual = min(r, logical_end - (offset + got))
            got += actual
            if pace is not None:
                pace.moved(start_t, actual)
            if on_bytes is not None:
                on_bytes(name, actual)
        return got

    pool = _split_pool(len(offsets))
    futures = [pool.submit(_slice, o) for o in offsets]
    # A failed stripe must not release the descriptor or DMA slot of another.
    concurrent.futures.wait(futures)
    return sum(f.result() for f in futures)


MANIFEST_NAME = "_manifest.json"
SLAB_SUBDIR = "_slabs"
SLAB_ALIGN = 4096


def write_store_manifest(
    store_dir: str, *, write_through_s3: str | None = None, producer: dict | None = None
) -> str:
    """Write a single prefix-level `_manifest.json` indexing all .qkv and .meta files.

    Enables 1-GET (~30 ms) cold startup on S3Source and LOREKVConnectorV1 instead
    of paginated `list_objects_v2` plus thousands of serial `.meta` GETs.
    Preserves any existing valid `_slabs/*.qkvpack` mapping if already packed.
    """
    flush_async_dumps()
    out_path = os.path.join(store_dir, MANIFEST_NAME)
    existing_slabs: dict[str, list] = {}
    existing_slab_order: str | None = None
    if os.path.isfile(out_path):
        try:
            with open(out_path) as ef:
                prev = json.load(ef)
            if isinstance(prev.get("slabs"), dict):
                existing_slabs = dict(prev["slabs"])
                if prev.get("slab_only") or any(
                    not os.path.isfile(os.path.join(store_dir, k)) for k in existing_slabs
                ):
                    raise RuntimeError("Unpack a staged store before rewriting its manifest")
                existing_slab_order = prev.get("slab_order")
        except (OSError, ValueError):
            pass

    files: dict[str, int] = {}
    meta: dict[str, dict] = {}
    for entry in os.scandir(store_dir):
        if not entry.is_file(follow_symlinks=True):
            continue
        if entry.name.endswith(".qkv") or entry.name.endswith(".lmc"):
            files[entry.name] = int(entry.stat(follow_symlinks=True).st_size)
        elif entry.name.endswith(".meta"):
            try:
                with open(entry.path) as mf:
                    meta[entry.name] = json.load(mf)
            except (OSError, ValueError):
                continue

    valid_slabs: dict[str, list] = {}
    for fname, info in existing_slabs.items():
        if (
            fname in files
            and isinstance(info, list)
            and len(info) >= 3
            and int(info[2]) == files[fname]
            and os.path.isfile(os.path.join(store_dir, str(info[0])))
        ):
            valid_slabs[fname] = info

    payload: dict = {"version": 2 if valid_slabs else 1, "files": files, "meta": meta}
    if producer is not None:
        payload["producer"] = producer
    if valid_slabs:
        payload["slab_order"] = existing_slab_order or "lore_pi_star"
        payload["slabs"] = valid_slabs

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp_path, out_path)
    s3_target = write_through_s3 if write_through_s3 is not None else write_through_s3_url()
    if s3_target:
        if any(n.endswith(".qkv") for n in files):
            from lore.core.slab_store import streaming_manifest
            remote = streaming_manifest(payload)
            _upload_dump_object_to_s3(s3_target, MANIFEST_NAME,
                                      payload_bytes=json.dumps(remote, separators=(",", ":")).encode())
        else:
            _upload_dump_object_to_s3(s3_target, MANIFEST_NAME, local_path=out_path)
    return out_path


def pack_store_slabs(
    store_dir: str,
    *,
    slab_max_bytes: int = 512 << 20,
    max_item_bytes: int = 256 << 20,
    order: str = "pi",
    seed: int = 0,
    slab_only: bool = True,
) -> dict:
    """Pack KV files in priority order with a dedicated slab for large records.

    The build directory retains its inputs for layout comparisons. Publish the
    manifest and only the referenced slabs via lore.core.slab_store.publish.
    """
    # Existing benchmark publishers pass slab_only=True explicitly.
    if slab_only is not True:
        raise ValueError("Mixed KV writes were removed. Use slab-only packing.")
    if slab_max_bytes <= 0 or max_item_bytes <= 0:
        raise ValueError("Slab and item sizes must be positive")
    flush_async_dumps()
    existing = os.path.join(store_dir, MANIFEST_NAME)
    previous = {}
    if os.path.isfile(existing):
        with open(existing) as mf:
            previous = json.load(mf)
            old_map = previous.get("slabs", {})
        if any(not os.path.isfile(os.path.join(store_dir, key)) for key in old_map):
            raise ValueError("Unpack a staged store before changing its layout")
    files: dict[str, int] = {}
    meta: dict[str, dict] = {}
    qkv_records: list[tuple[float, int, int, str, str]] = []

    use_cal = calibrated()
    t_dec_s = (decode_us() if use_cal else 2.78) * 1e-6
    c_ovh_s = (restore_overhead_s(1024) if use_cal else 0.0) or 0.0009

    for entry in os.scandir(store_dir):
        if not entry.is_file(follow_symlinks=True):
            continue
        if entry.name.endswith(".meta"):
            try:
                with open(entry.path) as mf:
                    meta[entry.name] = json.load(mf)
            except (OSError, ValueError):
                pass
        elif entry.name.endswith(".lmc"):
            files[entry.name] = int(entry.stat(follow_symlinks=True).st_size)
        elif entry.name.endswith(".qkv"):
            sz = int(entry.stat(follow_symlinks=True).st_size)
            files[entry.name] = sz
            if sz <= 0:
                raise ValueError(f"Empty KV record: {entry.path}")
            tokens = 0
            try:
                with open(entry.path, "rb") as qf:
                    hdr_b = qf.read(HEADER_BYTES)
                if len(hdr_b) == HEADER_BYTES:
                    tokens = int(parse_header(hdr_b)[1])
            except Exception:
                tokens = max(1, sz // 102400)
            qkv_records.append((0.0, tokens, sz, entry.name, entry.path))

    # A pure layout change must keep the producer. Never attach an old
    # identity to a modified build directory or overwrite its existing slabs.
    if "producer" in previous:
        sealed_ns = os.stat(existing).st_mtime_ns
        if (files != previous["files"] or meta != previous.get("meta", {})
                or any(os.stat(os.path.join(store_dir, key)).st_mtime_ns > sealed_ns
                       for key in files)):
            raise ValueError("KV inputs changed after the producer manifest was written")

    # Re-score with modality encoder savings and optional 16-token prefix-tree
    # Tree-DP priority (`pi_tree`, §5.3 & §6.2) when `.meta` carries `b16_chain`.
    # When stored records are prefix-disjoint, `pi_tree` reduces identically to `pi*`.
    n_rec = len(qkv_records)
    rec_enc_s: list[float] = []
    rec_chains: list[list[str]] = []
    rec_start_tok: list[int] = []
    rec_parent_b16: list[str] = []
    digest_to_idx: dict[str, int] = {}
    for idx_r, (d0, tokens, sz, fname, fpath) in enumerate(qkv_records):
        stem = fname[:-4]
        m_rec = meta.get(f"{stem}.meta") or {}
        end_tok = int(m_rec.get("tokens") or tokens)
        s_tok = max(0, int(m_rec.get("start_tok") or 0))
        qkv_records[idx_r] = (d0, end_tok, sz, fname, fpath)
        rec_start_tok.append(s_tok)
        rec_parent_b16.append(str(m_rec.get("parent_b16") or ""))
        enc_s = 0.0
        for sp in (m_rec.get("mm_spans") or m_rec.get("b16_spans") or ()):
            if isinstance(sp, (list, tuple)) and len(sp) >= 3:
                sp_off = int(sp[1])
                if sp_off >= s_tok:
                    mod = str(sp[3]) if len(sp) >= 4 else "image"
                    enc_s += encoder_seconds(mod, int(sp[2]))
            elif isinstance(sp, dict):
                sp_off = int(sp.get("offset", 0))
                if sp_off >= s_tok:
                    enc_s += encoder_seconds(
                        str(sp.get("modality", "image")), int(sp.get("length", 0))
                    )
        rec_enc_s.append(enc_s)
        chain_raw = m_rec.get("b16_chain")
        chain = [str(x) for x in chain_raw] if isinstance(chain_raw, list) else []
        rec_chains.append(chain)
        b16_full = str(m_rec.get("b16") or (chain[-1] if chain else ""))
        if b16_full and b16_full not in digest_to_idx:
            digest_to_idx[b16_full] = idx_r

    rec_parents: list[int | None] = [None] * n_rec
    rec_shared: list[int] = [0] * n_rec
    has_tree_edges = False
    if digest_to_idx and tree_plan_enabled():
        for idx_r, (_, tokens, _sz, _fname, _fpath) in enumerate(qkv_records):
            s_tok = rec_start_tok[idx_r]
            p_b16 = rec_parent_b16[idx_r]
            if s_tok > 0:
                rec_shared[idx_r] = min(tokens, s_tok)
                anc_idx = digest_to_idx.get(p_b16) if p_b16 else None
                if anc_idx is not None and anc_idx != idx_r:
                    rec_parents[idx_r] = anc_idx
                    has_tree_edges = True
                    continue
            ch = rec_chains[idx_r]
            for k_blk in range(len(ch) - 2, -1, -1):
                anc_idx = digest_to_idx.get(ch[k_blk])
                if anc_idx is not None and anc_idx != idx_r:
                    rec_parents[idx_r] = anc_idx
                    rec_shared[idx_r] = min(tokens, (k_blk + 1) * 16)
                    has_tree_edges = True
                    break

    def _rec_prefill_s(tok: int, sh: int) -> float:
        if use_cal:
            return incremental_prefill_seconds(tok, sh)
        base = (0.020 * tok + 8e-7 * tok * tok) * 1e-3
        if sh <= 0:
            return base
        return max(0.0, base - (0.020 * sh + 8e-7 * sh * sh) * 1e-3)

    if has_tree_edges:
        from lore.core.kv_branch_store import solve_tree_lagrangian

        rec_deltas = [
            _rec_prefill_s(qkv_records[i][1], rec_shared[i])
            + rec_enc_s[i]
            - (max(0, qkv_records[i][1] - rec_shared[i]) * t_dec_s + c_ovh_s)
            for i in range(n_rec)
        ]
        rec_sizes = [max(1, qkv_records[i][2]) for i in range(n_rec)]
        _, pi_tree_vals, _ = solve_tree_lagrangian(rec_parents, rec_deltas, rec_sizes)
        depths = [0] * n_rec
        for i in range(n_rec):
            cur = rec_parents[i]
            d = 0
            while cur is not None and d <= n_rec:
                d += 1
                cur = rec_parents[cur]
            depths[i] = d
        scored = [
            (
                round(float(pi_tree_vals[i]), 12),
                -depths[i],
                qkv_records[i][1],
                qkv_records[i][2],
                qkv_records[i][3],
                qkv_records[i][4],
            )
            for i in range(n_rec)
        ]
        # Descending pi_tree order, ancestors before descendants on ties
        scored.sort(key=lambda r: (-r[0], -r[1], -r[2], -r[3], r[4]))
        scored_flat = [(r[0], r[2], r[3], r[4], r[5]) for r in scored]
    else:
        scored_flat = []
        for idx_r, (_, tokens, sz, fname, fpath) in enumerate(qkv_records):
            p_s = _rec_prefill_s(tokens, 0) + rec_enc_s[idx_r]
            g_s = tokens * t_dec_s + c_ovh_s
            density = (p_s - g_s) / max(sz, 1)
            scored_flat.append((round(density, 12), tokens, sz, fname, fpath))
        # Descending pi* order: highest GPU-seconds-saved-per-byte first
        scored_flat.sort(key=lambda r: (-r[0], -r[1], -r[2], r[3]))
    slab_order_tag = "lore_pi_tree" if has_tree_edges else "lore_pi_star"
    if order == "id":
        scored_flat.sort(key=lambda r: r[3])
        slab_order_tag = "id_order"
    elif order == "random":
        import random as _random

        scored_flat.sort(key=lambda r: r[3])
        _random.Random(seed).shuffle(scored_flat)
        slab_order_tag = f"random_order_s{seed}"
    elif order != "pi":
        raise ValueError(f"Unsupported pack_store_slabs order={order!r}; expected 'pi'|'id'|'random'")
    scored = scored_flat

    slab_dir = os.path.join(store_dir, SLAB_SUBDIR)
    os.makedirs(slab_dir, exist_ok=True)
    for old in os.scandir(slab_dir):
        if old.is_file() and (old.name.endswith(".qkvpack") or old.name.endswith(".tmp")):
            try:
                os.unlink(old.path)
            except OSError:
                pass

    slabs_map: dict[str, list] = {}
    slab_idx = 0
    cur_f = None
    cur_rel = ""
    cur_tmp = ""
    cur_final = ""
    cur_off = 0
    slab_count = 0
    packed_bytes = 0
    copy_chunk = 8 << 20

    def _close_slab():
        nonlocal cur_f
        if cur_f is not None:
            cur_f.flush()
            cur_f.close()
            os.replace(cur_tmp, cur_final)
            cur_f = None

    try:
        for rank, (_dens, _tok, sz, fname, fpath) in enumerate(scored):
            aligned_off = -(-cur_off // SLAB_ALIGN) * SLAB_ALIGN if cur_f is not None else 0
            if cur_f is None or sz >= max_item_bytes or aligned_off + sz > slab_max_bytes:
                _close_slab()
                sname = f"slab_{slab_idx:04d}.qkvpack"
                slab_idx += 1
                slab_count += 1
                cur_rel = f"{SLAB_SUBDIR}/{sname}"
                cur_final = os.path.join(slab_dir, sname)
                cur_tmp = cur_final + ".tmp"
                cur_f = open(cur_tmp, "wb")
                cur_off = 0
                aligned_off = 0
            if aligned_off > cur_off:
                cur_f.write(b"\0" * (aligned_off - cur_off))
                cur_off = aligned_off
            written = 0
            with open(fpath, "rb") as src_f:
                while True:
                    buf = src_f.read(copy_chunk)
                    if not buf:
                        break
                    cur_f.write(buf)
                    written += len(buf)
            if written != sz:
                raise IOError(f"slab pack short read on {fpath}: {written} != {sz}")
            slabs_map[fname] = [cur_rel, cur_off, sz, rank]
            cur_off += sz
            packed_bytes += sz
            if sz >= max_item_bytes:
                _close_slab()
        _close_slab()
    finally:
        if cur_f is not None:
            try:
                cur_f.close()
                os.unlink(cur_tmp)
            except OSError:
                pass

    records = {name for name in files if name.endswith(".qkv")}
    if slabs_map.keys() != records:
        raise RuntimeError("Incomplete KV slab packing")
    out_path = os.path.join(store_dir, MANIFEST_NAME)
    tmp_manifest = out_path + ".tmp"
    payload = {
        "version": 2 if slabs_map else 1,
        "files": files,
        "meta": meta,
    }
    if "producer" in previous:
        payload["producer"] = previous["producer"]
    if slabs_map:
        payload["slab_order"] = slab_order_tag
        payload["slabs"] = slabs_map
    with open(tmp_manifest, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp_manifest, out_path)
    return {
        "store_dir": store_dir,
        "slab_order": slab_order_tag,
        "total_qkv_files": len(records),
        "packed_qkv_files": len(slabs_map),
        "direct_large_files": len(records) - len(slabs_map),
        "num_slabs": slab_count,
        "packed_bytes": packed_bytes,
        "slab_bytes": sum(e.stat().st_size for e in os.scandir(slab_dir)
                          if e.name.endswith(".qkvpack")),
        "manifest_bytes": os.path.getsize(out_path),
        "manifest": out_path,
    }


def _s3_host_and_express(bucket: str, region: str) -> tuple[str, bool]:
    """Return `(host, is_s3_express)` for S3 Standard or S3 Express One Zone (`--x-s3`)."""
    if bucket.endswith("--x-s3"):
        # Directory bucket naming: <base>--<az-id>--x-s3
        parts = bucket.rsplit("--", 2)
        if len(parts) == 3 and parts[2] == "x-s3" and parts[1]:
            az_id = parts[1]
            return f"{bucket}.s3express-{az_id}.{region}.amazonaws.com", True
    return f"{bucket}.s3.{region}.amazonaws.com", False


class ReadCancelledError(Exception):
    """A read stopped because the GPU took the document for prefill."""


_CRT = {}


def _crt_client(region, part_bytes, gbps, is_express=False):
    """A process-wide awscrt S3 client; credentials come from botocore's default chain.

    botocore refreshes temporary credentials (such as `aws login`) before they expire,
    and the delegate hands awscrt the current ones on every signing. No key is stored.
    """
    key = (region, part_bytes, gbps, bool(is_express))
    if key not in _CRT:
        import boto3
        from awscrt import auth, io, s3

        credentials = boto3.Session().get_credentials()
        if credentials is None:
            raise RuntimeError(
                "no AWS credentials in the default chain; run `aws login`"
            )

        import datetime

        cred_lock = threading.Lock()
        cred_cache = [None, 0.0]

        def provide():
            now_m = time.monotonic()
            cached = cred_cache[0]
            if cached is not None and now_m < cred_cache[1]:
                return cached
            with cred_lock:
                now_m = time.monotonic()
                if cred_cache[0] is not None and now_m < cred_cache[1]:
                    return cred_cache[0]
                frozen = credentials.get_frozen_credentials()
                aws_cred = auth.AwsCredentials(
                    frozen.access_key, frozen.secret_key, frozen.token
                )
                ttl = 300.0
                exp = getattr(credentials, "_expiry_time", None)
                if isinstance(exp, datetime.datetime):
                    try:
                        now_dt = (
                            datetime.datetime.now(exp.tzinfo)
                            if exp.tzinfo is not None
                            else datetime.datetime.utcnow()
                        )
                        rem = (exp - now_dt).total_seconds() - 120.0
                        ttl = min(ttl, rem) if rem > 5.0 else 5.0
                    except Exception:
                        pass
                cred_cache[0] = aws_cred
                cred_cache[1] = now_m + ttl
                return aws_cred

        default_threads = min(12, max(4, cpu_core_budget() // 2))
        n_threads = max(2, int(lore_env("QUAIL_KV_S3_THREADS", str(default_threads))))
        loops = io.EventLoopGroup(n_threads)
        cred_prov = auth.AwsCredentialsProvider.new_delegate(provide)
        client_kw = dict(
            bootstrap=io.ClientBootstrap(loops, io.DefaultHostResolver(loops)),
            region=region,
            credential_provider=cred_prov,
            part_size=part_bytes,
            throughput_target_gbps=gbps,
        )
        if is_express:
            client_kw["enable_s3express"] = True
            if hasattr(s3, "create_default_s3_signing_config") and hasattr(
                auth.AwsSigningAlgorithm, "V4_S3EXPRESS"
            ):
                client_kw.pop("credential_provider", None)
                client_kw["signing_config"] = s3.create_default_s3_signing_config(
                    region=region,
                    credential_provider=cred_prov,
                    algorithm=auth.AwsSigningAlgorithm.V4_S3EXPRESS,
                )
        _CRT[key] = s3.S3Client(**client_kw)
    return _CRT[key]


class S3Source:
    """KV objects in an S3-compatible store, fetched with parallel byte-range GETs.

    On AWS the awscrt client splits each GET into part-size ranges and runs them in
    parallel in native code (QUAIL_KV_S3_CLIENT=crt, the default when awscrt is
    installed); an S3-compatible endpoint (S3EMU_ENDPOINT) uses boto3 range GETs on
    a thread pool. Supports Theorem-1 pi*-ordered `.qkvpack` slabs and multi-document
    byte-range coalescing (`QUAIL_KV_S3_SLABS=1`, `QUAIL_KV_S3_COALESCE=1`).
    """

    PROGRESS_BATCH_BYTES = 4 << 20  # Coalesce GIL/cv progress callbacks to 4 MiB units

    def __init__(self, url):
        import boto3
        from botocore.config import Config

        self.url = url.rstrip("/")
        bucket, _, prefix = url[len("s3://") :].partition("/")
        self.bucket, self.prefix = bucket, prefix.strip("/")
        self.model = read_model(url)
        # transfer settings, separate from the plan's read model (which may count a
        # whole object as one request)
        self.connections = int(
            self.model.get("connections")
            or optimal_s3_connections(
                self.model["alpha_s"],
                self.model["conn_Bps"],
                self.model["agg_Bps"],
                self.model["chunk"],
            )
        )
        self.chunk = int(float(lore_env("QUAIL_KV_S3_CHUNK_MB", "8")) * (1 << 20))
        endpoint = _env("S3EMU_ENDPOINT")
        session = boto3.Session()
        self.region = (
            _env("QUAIL_KV_S3_REGION")
            or _env("AWS_REGION")
            or _env("AWS_DEFAULT_REGION")
            or _env("S3_REGION")
            or session.region_name
        )
        if not self.region and not endpoint:
            try:
                resp = session.client("s3", region_name="us-east-1").head_bucket(
                    Bucket=self.bucket
                )
                self.region = (
                    (resp.get("ResponseMetadata", {}).get("HTTPHeaders") or {}).get(
                        "x-amz-bucket-region"
                    )
                    or resp.get("BucketRegion")
                )
            except Exception as exc:
                hdrs = (
                    (getattr(exc, "response", None) or {})
                    .get("ResponseMetadata", {})
                    .get("HTTPHeaders")
                    or {}
                )
                self.region = hdrs.get("x-amz-bucket-region")
        self.region = self.region or "us-east-1"
        pool_conns = max(self.connections + 8, 96)
        self.client = session.client(
            "s3",
            endpoint_url=endpoint,
            region_name=self.region,
            config=Config(
                max_pool_connections=pool_conns,
                connect_timeout=10,
                read_timeout=45,
                retries={"max_attempts": 3},
                tcp_keepalive=True,
            ),
        )
        kind = lore_env("QUAIL_KV_S3_CLIENT", "boto3" if endpoint else "crt")
        _, self.is_express = _s3_host_and_express(self.bucket, self.region)
        self.crt = None
        self.pool = None
        if kind == "crt":
            part = int(float(lore_env("QUAIL_KV_S3_CHUNK_MB", "8")) * (1 << 20))
            if self.is_express:
                default_gbps = max(60.0, min(100.0, float(self.model.get("agg_Bps", 10e9)) * 8.0 / 1e9 * 1.5))
            else:
                default_gbps = max(10.0, min(25.0, float(self.model.get("agg_Bps", 3e9)) * 8.0 / 1e9 * 1.5))
            gbps = float(lore_env("QUAIL_KV_S3_TARGET_GBPS", f"{default_gbps:.1f}"))
            self.part = part
            self.crt = _crt_client(self.region, part, gbps, is_express=self.is_express)
        else:
            self.part = self.chunk
            self.pool = concurrent.futures.ThreadPoolExecutor(
                max(self.connections, 32), thread_name_prefix="kv-s3"
            )
        self.requests = 0
        self.bytes_read = 0
        self.coalesced_batches = 0
        self.coalesced_docs = 0
        self.cancelled = set()
        self._active_crt_reqs = []  # list[(s3_req, tuple_of_names)] for shared/duplicate cancel safety
        self.lock = threading.Lock()
        self.index = {}
        self.slabs = {}  # full_name -> (slab_s3_key, byte_offset, byte_size, pi_rank)
        self.manifest_meta = None
        manifest_key = f"{self.prefix}/{MANIFEST_NAME}" if self.prefix else MANIFEST_NAME
        loaded_manifest = False
        use_slabs = lore_env("QUAIL_KV_S3_SLABS", "1") != "0"
        try:
            mbody = self.client.get_object(Bucket=self.bucket, Key=manifest_key)["Body"].read()
            mdata = json.loads(mbody)
            if mdata.get("slab_only"):
                from lore.core.slab_store import index
                index(mdata)
                use_slabs = True
            for fname, fsize in (mdata.get("files") or {}).items():
                key = f"{self.prefix}/{fname}" if self.prefix else fname
                self.index[key] = int(fsize)
            if use_slabs and isinstance(mdata.get("slabs"), dict):
                for fname, sinfo in mdata["slabs"].items():
                    if isinstance(sinfo, list) and len(sinfo) >= 3:
                        full_name = f"{self.prefix}/{fname}" if self.prefix else fname
                        slab_rel = str(sinfo[0]).lstrip("/")
                        slab_key = f"{self.prefix}/{slab_rel}" if self.prefix else slab_rel
                        off, sz = int(sinfo[1]), int(sinfo[2])
                        rank = int(sinfo[3]) if len(sinfo) > 3 else 0
                        self.slabs[full_name] = (slab_key, off, sz, rank)
                        self.index.setdefault(full_name, sz)
            self.manifest_meta = mdata.get("meta") or {}
            loaded_manifest = bool(self.index)
        except Exception:
            if isinstance(locals().get("mdata"), dict) and mdata.get("slab_only"):
                raise
            loaded_manifest = False
        if not loaded_manifest:
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=self.prefix + "/" if self.prefix else ""
            )
            direct_slabs = {}
            base = self.prefix + "/" if self.prefix else ""
            for page in pages:
                for obj in page.get("Contents", []):
                    k = obj["Key"]
                    if k.startswith(f"{base}{SLAB_SUBDIR}/") and k.endswith(".qkvpack"):
                        # Direct writers use the logical name plus 'pack'.
                        direct_slabs[base + k.rsplit("/", 1)[-1][:-4]] = (k, obj["Size"])
                        continue
                    if f"/{SLAB_SUBDIR}/" in k or k.endswith(".qkvpack"):
                        continue
                    self.index[k] = obj["Size"]
            for name, (key, size) in direct_slabs.items():
                if name[:-4] + ".meta" in self.index and name not in self.index:
                    self.index[name] = size
                    self.slabs[name] = (key, 0, size, len(self.slabs))
        if self.slabs:
            _SLAB_PREFIXES.add(self.url)
        else:
            _SLAB_PREFIXES.discard(self.url)
        self.model = read_model(url)

    on_bytes = None  # progress callback(name, bytes) set by the Prefetcher

    def _get_cached_fd(self, name: str, direct: bool = False) -> int:
        table = self._direct_fds if direct else self._fds
        fd = table.get(name)
        if fd is not None:
            return fd
        with self._fd_lock:
            fd = table.get(name)
            if fd is None:
                flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
                fd = os.open(name, flags)
                table[name] = fd
            return fd

    def name(self, key):
        return f"{self.prefix}/{key}.qkv" if self.prefix else f"{key}.qkv"

    def exists(self, name):
        return name in self.index

    def size(self, name):
        return self.index[name]

    def _count(self, requests, nbytes):
        with self.lock:
            self.requests += requests
            self.bytes_read += nbytes

    def _get_range_boto(self, s3_key, cancel_name, view, dst_off, src_off, length):
        if cancel_name and cancel_name in self.cancelled:
            return 0
        body = self.client.get_object(
            Bucket=self.bucket,
            Key=s3_key,
            Range=f"bytes={src_off}-{src_off + length - 1}",
        )["Body"]
        raw = getattr(body, "_raw_stream", None)
        got = 0
        pending_cb = 0
        batch_b = self.PROGRESS_BATCH_BYTES
        while got < length:
            if raw is not None and hasattr(raw, "readinto"):
                r = raw.readinto(view[dst_off + got : dst_off + length])
            else:
                b = body.read(length - got)
                r = len(b)
                view[dst_off + got : dst_off + got + r] = b
            if not r:
                break
            got += r
            pending_cb += r
            if pending_cb >= batch_b and self.on_bytes is not None and cancel_name:
                self.on_bytes(cancel_name, pending_cb)
                pending_cb = 0
        if pending_cb > 0 and self.on_bytes is not None and cancel_name:
            self.on_bytes(cancel_name, pending_cb)
        self._count(1, got)
        return got

    def _make_crt_get_kwargs(self, s3_key: str, on_body_fn, range_tuple: tuple[int, int] | None):
        from urllib.parse import quote

        from awscrt import http, s3

        host, is_express = _s3_host_and_express(self.bucket, self.region)
        headers = [("host", host)]
        if range_tuple is not None:
            r_start, r_len = range_tuple
            headers.append(("Range", f"bytes={r_start}-{r_start + r_len - 1}"))
        request = http.HttpRequest("GET", "/" + quote(s3_key), http.HttpHeaders(headers))
        make_kw = dict(
            type=s3.S3RequestType.GET_OBJECT, request=request, on_body=on_body_fn
        )
        # Note: for S3 Express One Zone (`is_express=True`), `_crt_client(..., is_express=True)`
        # already configures `enable_s3express=True` and client-level `V4_S3EXPRESS` signing
        # with the credential provider, so per-request signing_config override is unnecessary.
        return make_kw

    def _read_crt(self, name, view, size, *, s3_key=None, base_offset=0, whole_object=True):
        target_key = s3_key or name
        got = [0]
        unreported = [0]
        last_prog = [time.monotonic()]
        cb_lock = threading.Lock()
        req_holder = [None]
        batch_b = self.PROGRESS_BATCH_BYTES

        def on_body(chunk, offset, **_):
            if name in self.cancelled:
                req = req_holder[0]
                if req is not None:
                    try:
                        req.cancel()
                    except Exception:
                        pass
                return
            n = len(chunk)
            rel = offset - base_offset if offset >= base_offset else offset
            view[rel : rel + n] = chunk
            report_now = 0
            with cb_lock:
                last_prog[0] = time.monotonic()
                got[0] += n
                unreported[0] += n
                if unreported[0] >= batch_b:
                    report_now = unreported[0]
                    unreported[0] = 0
            if report_now > 0 and self.on_bytes is not None:
                self.on_bytes(name, report_now)

        range_arg = None if (whole_object and base_offset == 0) else (base_offset, size)
        make_kw = self._make_crt_get_kwargs(target_key, on_body, range_arg)
        s3_req = self.crt.make_request(**make_kw)
        req_holder[0] = s3_req
        req_entry = (s3_req, (name,))
        with self.lock:
            self._active_crt_reqs.append(req_entry)
        stalled = False
        try:
            while True:
                try:
                    s3_req.finished_future.result(timeout=5.0)
                    break
                except (concurrent.futures.TimeoutError, TimeoutError):
                    if name in self.cancelled:
                        try:
                            s3_req.cancel()
                        except Exception:
                            pass
                        raise ReadCancelledError(name)
                    with cb_lock:
                        idle_s = time.monotonic() - last_prog[0]
                    if idle_s > 45.0:
                        stalled = True
                        try:
                            s3_req.cancel()
                        except Exception:
                            pass
                        break
        except Exception as exc:
            if name in self.cancelled:
                raise ReadCancelledError(name)
            try:
                from awscrt.exceptions import AwsCrtError
            except ImportError:
                AwsCrtError = ()  # type: ignore[assignment]
            if isinstance(exc, AwsCrtError) and not self.is_express:
                stalled = True
            else:
                raise
        finally:
            with self.lock:
                try:
                    self._active_crt_reqs.remove(req_entry)
                except ValueError:
                    pass
        if stalled and name not in self.cancelled:
            chunk = self.chunk
            futures = [
                self.pool.submit(
                    self._get_range_boto,
                    target_key,
                    name,
                    view,
                    o,
                    base_offset + o,
                    min(chunk, size - o),
                )
                if self.pool is not None
                else None
                for o in range(0, size, chunk)
            ]
            if self.pool is not None:
                return sum(f.result() for f in futures if f is not None)
            tot_b = 0
            for o in range(0, size, chunk):
                tot_b += self._get_range_boto(target_key, name, view, o, base_offset + o, min(chunk, size - o))
            return tot_b
        if unreported[0] > 0 and self.on_bytes is not None and name not in self.cancelled:
            self.on_bytes(name, unreported[0])
        self._count(max(1, math.ceil(size / self.part)), got[0])
        return got[0]

    def read_into(self, name, view, limit=None):
        """Fetch an object (or its slab byte-range) into `view`; returns bytes read."""
        full_size = self.index[name]
        want = min(full_size, int(limit)) if limit else full_size
        if want > len(view):
            raise ValueError(f"{name}: {want} bytes exceed the {len(view)}-byte slot")
        if want <= 0:
            return 0
        slab_entry = self.slabs.get(name)
        if slab_entry is not None:
            s3_key, base_off, _sz, _rk = slab_entry
            whole_obj = False
        else:
            s3_key, base_off = name, 0
            whole_obj = (want == full_size)

        if self.crt is not None:
            got = self._read_crt(
                name, view, want, s3_key=s3_key, base_offset=base_off, whole_object=whole_obj
            )
        else:
            chunk = self.chunk
            futures = [
                self.pool.submit(
                    self._get_range_boto,
                    s3_key,
                    name,
                    view,
                    o,
                    base_off + o,
                    min(chunk, want - o),
                )
                for o in range(0, want, chunk)
            ]
            got = sum(f.result() for f in futures)
        if name in self.cancelled:
            raise ReadCancelledError(name)
        if got != want:
            raise IOError(f"short read {got}/{want} from s3://{self.bucket}/{s3_key}")
        return want

    def read_slab_coalesced(self, items: list[tuple[str, str, int, int, memoryview]]) -> list[int]:
        """Coalesced multi-document byte-range GET over a contiguous `.qkvpack` slab.

        Args:
            items: Sorted list of `(doc_name, slab_s3_key, slab_offset, want_bytes, dst_view)`
                belonging to the same `slab_s3_key` with `slab_offset` strictly ascending.
        Returns:
            List of bytes written per item.
        """
        import bisect

        if not items:
            return []
        if len(items) == 1:
            nm, _sk, _off, want, vw = items[0]
            return [self.read_into(nm, vw, limit=want)]

        slab_key = items[0][1]
        # Ensure non-decreasing offset order even if caller passed equal/unsorted items,
        # while tracking original positions for the returned per-item byte counts.
        indexed_items = sorted(enumerate(items), key=lambda pair: (pair[1][2], pair[1][3]))
        orig_indices = [pair[0] for pair in indexed_items]
        items = [pair[1] for pair in indexed_items]
        span_start = items[0][2]
        span_end = max(it[2] + it[3] for it in items)
        span_len = span_end - span_start
        prefix_max_ends = []
        running_max = 0
        for it in items:
            running_max = max(running_max, it[2] + it[3])
            prefix_max_ends.append(running_max)
        names = [it[0] for it in items]
        got_per_item = [0] * len(items)
        unreported = [0]
        cb_lock = threading.Lock()
        batch_b = self.PROGRESS_BATCH_BYTES
        lead_name = names[0]

        def _scatter(abs_off: int, data) -> bool:
            if all(nm in self.cancelled for nm in names):
                return False
            dlen = len(data)
            end_off = abs_off + dlen
            # First index i where max_{k<=i}(it_end_k) > abs_off; handles duplicate
            # offsets (e.g. multiple join/score anchors referencing the same .qkv)
            # without ever skipping earlier duplicate entries.
            idx = bisect.bisect_right(prefix_max_ends, abs_off)
            copied_now = 0
            while idx < len(items):
                nm, _sk, it_off, it_len, it_view = items[idx]
                if it_off >= end_off:
                    break
                it_end = it_off + it_len
                if it_end > abs_off and nm not in self.cancelled:
                    ov_s = max(abs_off, it_off)
                    ov_e = min(end_off, it_end)
                    if ov_e > ov_s:
                        it_view[ov_s - it_off : ov_e - it_off] = data[
                            ov_s - abs_off : ov_e - abs_off
                        ]
                        n_c = ov_e - ov_s
                        with cb_lock:
                            got_per_item[idx] += n_c
                        copied_now += n_c
                idx += 1
            if copied_now > 0:
                report_now = 0
                with cb_lock:
                    unreported[0] += copied_now
                    if unreported[0] >= batch_b:
                        report_now = unreported[0]
                        unreported[0] = 0
                if report_now > 0 and self.on_bytes is not None:
                    self.on_bytes(lead_name, report_now)
            return True

        if self.crt is not None:
            req_holder = [None]
            last_prog_slab = [time.monotonic()]

            def on_body(chunk, offset, **_):
                with cb_lock:
                    last_prog_slab[0] = time.monotonic()
                abs_off = offset if offset >= span_start else (span_start + offset)
                if not _scatter(abs_off, chunk):
                    req = req_holder[0]
                    if req is not None:
                        try:
                            req.cancel()
                        except Exception:
                            pass

            make_kw = self._make_crt_get_kwargs(
                slab_key, on_body, (span_start, span_len)
            )
            s3_req = self.crt.make_request(**make_kw)
            req_holder[0] = s3_req
            req_entry = (s3_req, tuple(names))
            with self.lock:
                self._active_crt_reqs.append(req_entry)
            try:
                while True:
                    try:
                        s3_req.finished_future.result(timeout=5.0)
                        break
                    except (concurrent.futures.TimeoutError, TimeoutError):
                        if all(nm in self.cancelled for nm in names):
                            try:
                                s3_req.cancel()
                            except Exception:
                                pass
                            raise ReadCancelledError(lead_name)
                        with cb_lock:
                            idle_s = time.monotonic() - last_prog_slab[0]
                        if idle_s > 45.0:
                            try:
                                s3_req.cancel()
                            except Exception:
                                pass
                            break
            except Exception as exc:
                if all(nm in self.cancelled for nm in names):
                    raise ReadCancelledError(lead_name)
                try:
                    from awscrt.exceptions import AwsCrtError
                except ImportError:
                    AwsCrtError = ()  # type: ignore[assignment]
                if not isinstance(exc, AwsCrtError):
                    raise
            finally:
                with self.lock:
                    try:
                        self._active_crt_reqs.remove(req_entry)
                    except ValueError:
                        pass
            n_reqs = max(1, math.ceil(span_len / self.part))
        else:
            chunk = self.chunk

            def _fetch_piece(p_off, p_len):
                if all(nm in self.cancelled for nm in names):
                    return 0
                body = self.client.get_object(
                    Bucket=self.bucket,
                    Key=slab_key,
                    Range=f"bytes={p_off}-{p_off + p_len - 1}",
                )["Body"].read()
                _scatter(p_off, body)
                return len(body)

            futures = [
                self.pool.submit(
                    _fetch_piece, span_start + o, min(chunk, span_len - o)
                )
                for o in range(0, span_len, chunk)
            ]
            for f in futures:
                f.result()
            n_reqs = len(futures)

        if unreported[0] > 0 and self.on_bytes is not None:
            self.on_bytes(lead_name, unreported[0])
        with self.lock:
            self.coalesced_batches += 1
            self.coalesced_docs += len(items)
        self._count(n_reqs, sum(got_per_item))
        for idx, (nm, _sk, _off, want, _vw) in enumerate(items):
            if nm not in self.cancelled and got_per_item[idx] != want:
                # Self-healing direct byte-range retry before failing the batch
                got_retry = self.read_into(nm, _vw, limit=want)
                got_per_item[idx] = got_retry
                if nm not in self.cancelled and got_per_item[idx] != want:
                    raise IOError(
                        f"short coalesced slab read {got_per_item[idx]}/{want} for {nm} in {slab_key}"
                    )
        out_counts = [0] * len(items)
        for sorted_i, orig_i in enumerate(orig_indices):
            out_counts[orig_i] = got_per_item[sorted_i]
        return out_counts

    def file_path(self, filename):
        return f"{self.prefix}/{filename}" if self.prefix else filename

    def read_bytes(self, name):
        if name in getattr(self, "slabs", {}):
            buf = bytearray(self.size(name))
            if self.read_into(name, memoryview(buf)) != len(buf):
                raise IOError(f"Truncated record {name}")
            return bytes(buf)
        body = self.client.get_object(Bucket=self.bucket, Key=name)["Body"]
        data = body.read()
        self._count(1, len(data))
        return data

    def _get_range(self, name, view, dst_off, file_off, length):
        if name in self.cancelled:
            return 0
        key, file_off = self._physical_range(name, file_off, length)
        body = self.client.get_object(
            Bucket=self.bucket,
            Key=key,
            Range=f"bytes={file_off}-{file_off + length - 1}",
        )["Body"]
        raw = getattr(body, "_raw_stream", None)
        got = 0
        while got < length:
            if raw is not None and hasattr(raw, "readinto"):
                r = raw.readinto(view[dst_off + got : dst_off + length])
            else:
                b = body.read(length - got)
                r = len(b)
                view[dst_off + got : dst_off + got + r] = b
            if not r:
                break
            got += r
        self._count(1, got)
        if self.on_bytes is not None:
            self.on_bytes(name, got)
        return got

    def _physical_range(self, name, offset, length):
        if name not in getattr(self, "slabs", {}):
            return name, offset
        key, base, size, _ = self.slabs[name]
        if offset < 0 or length < 0 or offset + length > size:
            raise ValueError(f"Range outside slab record {name}")
        return key, base + offset

    def _read_crt_range(self, name, view, start_offset, length):
        key, start_offset = self._physical_range(name, start_offset, length)
        got = [0]
        unreported = [0]
        cb_lock = threading.Lock()
        req_holder = [None]
        batch_b = self.PROGRESS_BATCH_BYTES
        is_native_crt = type(self.crt).__module__.startswith("awscrt")

        def on_body(chunk, offset, **_):
            if name in self.cancelled:
                req = req_holder[0]
                if req is not None:
                    try:
                        req.cancel()
                    except Exception:
                        pass
                return
            n = len(chunk)
            if is_native_crt:
                rel = offset - start_offset if offset >= start_offset else offset
            else:
                rel = (
                    offset - start_offset
                    if (offset >= start_offset and offset + n > length)
                    else offset
                )
            view[rel : rel + n] = chunk
            report_now = 0
            with cb_lock:
                got[0] += n
                unreported[0] += n
                if unreported[0] >= batch_b:
                    report_now = unreported[0]
                    unreported[0] = 0
            if report_now > 0 and self.on_bytes is not None:
                self.on_bytes(name, report_now)

        make_kw = self._make_crt_get_kwargs(
            key, on_body, (int(start_offset), int(length))
        )
        s3_req = self.crt.make_request(**make_kw)
        req_holder[0] = s3_req
        req_entry = (s3_req, (name,))
        with self.lock:
            self._active_crt_reqs.append(req_entry)
        try:
            s3_req.finished_future.result()
        except Exception:
            if name in self.cancelled:
                raise ReadCancelledError(name)
            raise
        finally:
            with self.lock:
                try:
                    self._active_crt_reqs.remove(req_entry)
                except ValueError:
                    pass
        if unreported[0] > 0 and self.on_bytes is not None and name not in self.cancelled:
            self.on_bytes(name, unreported[0])
        self._count(max(1, math.ceil(length / self.part)), got[0])
        return got[0]

    def read_range_into(self, name, offset, length, view, **_):
        """Fetch [offset, offset + length) of an S3 object into `view[:length]`."""
        if length == 0:
            return 0
        if length > len(view):
            raise ValueError(
                f"{name}: range {length} bytes exceed {len(view)}-byte view"
            )
        if self.crt is not None:
            got = self._read_crt_range(name, view, offset, length)
        else:
            chunk = self.chunk
            futures = [
                self.pool.submit(
                    self._get_range,
                    name,
                    view,
                    rel,
                    offset + rel,
                    min(chunk, length - rel),
                )
                for rel in range(0, length, chunk)
            ]
            got = sum(f.result() for f in futures)
        if name in self.cancelled:
            raise ReadCancelledError(name)
        if got != length:
            raise IOError(
                f"short range read {got}/{length} from s3://{self.bucket}/{name}@{offset}"
            )
        return length

    def read_ranges_into(self, name, ranges, view, **_):
        """Fetch multiple `(file_offset, length, buf_offset)` S3 spans concurrently."""
        if not ranges:
            return 0
        if len(ranges) == 1:
            foff, flen, boff = ranges[0]
            return self.read_range_into(name, foff, flen, view[boff : boff + flen])
        total_expected = sum(flen for _, flen, _ in ranges)
        if self.crt is not None:
            if self.pool is None:
                self.pool = concurrent.futures.ThreadPoolExecutor(
                    max(self.connections, 32), thread_name_prefix="kv-s3-crt"
                )
            futures = [
                self.pool.submit(
                    self._read_crt_range, name, view[boff : boff + flen], foff, flen
                )
                for foff, flen, boff in ranges
                if flen > 0
            ]
        else:
            chunk = self.chunk
            futures = []
            for foff, flen, boff in ranges:
                if flen <= 0:
                    continue
                sub_view = view[boff : boff + flen]
                for rel in range(0, flen, chunk):
                    futures.append(
                        self.pool.submit(
                            self._get_range,
                            name,
                            sub_view,
                            rel,
                            foff + rel,
                            min(chunk, flen - rel),
                        )
                    )
        got = sum(f.result() for f in futures)
        if name in self.cancelled:
            raise ReadCancelledError(name)
        if got != total_expected:
            raise IOError(
                f"short multi-range read {got}/{total_expected} from s3://{self.bucket}/{name}"
            )
        return total_expected

    def cancel(self, name):
        """Skip unstarted range GETs and immediately abort active CRT downloads."""
        self.cancelled.add(name)
        to_abort = []
        with self.lock:
            for s3_req, req_names in list(self._active_crt_reqs):
                if name in req_names and all(nm in self.cancelled for nm in req_names):
                    to_abort.append(s3_req)
        for req in to_abort:
            try:
                req.cancel()
            except Exception:
                pass

    def tier(self, name):
        return "s3"

    def close(self):
        pass  # the client, pool and index serve the process's later queries

    def reset_counters(self):
        self.requests = 0
        self.bytes_read = 0
        self.coalesced_batches = 0
        self.coalesced_docs = 0
        self.cancelled = set()
        self.on_bytes = None


class SSDCache:
    """A local-SSD cache of object-store KV files, shared by the queries of a process.

    Only files the plan already reads from the object store are offered, so the cache
    adds no transfer. An admitted file is copied out of its pinned slot (slots are
    reused by the next query) and written in the background, synced, and dropped from
    the page cache, so a later hit reads the SSD.

    Policies (QUAIL_KV_SSD_POLICY):
      none  cache nothing.
      lru   admit every offered file; evict the least recently used.
      cost  keep the files with the highest accesses x prefill seconds saved per
            byte; admit a file only if it outranks what it would evict.
    """

    def __init__(self, root, capacity, policy, epoch="0"):
        self.root, self.capacity, self.policy = root, capacity, policy
        self.epoch = str(epoch)
        self.index_path = os.path.join(root, "_ssd_cache_index.json")
        os.makedirs(root, exist_ok=True)
        self.lock = threading.Condition()
        self.files = {}  # name -> bytes on the SSD
        self.meta = {}  # name -> dict(size, tokens, accesses, last)
        self._used_bytes = 0
        self._last_index_save = 0.0
        self._direct_ok = not str(root).startswith("/dev/shm")
        self._inflight_data = {}  # name -> uint8 ndarray while queued for disk write
        self.queue = []  # (name, data)
        self.queued_bytes = 0
        self.pending = set()
        self.clock = 0
        self.stats = dict(
            hits=0,
            hit_bytes=0,
            hit_tokens=0,
            hit_saved_gpu_s=0.0,
            misses=0,
            writes=0,
            write_bytes=0,
            skipped=0,
            rejected=0,
            evictions=0,
            evicted_bytes=0,
            write_s=0.0,
            restored_files=0,
        )
        emulated = ssd_emulation()
        self.read_pace, self.write_pace = (
            (DevicePace(emulated[0]), DevicePace(emulated[1]))
            if emulated
            else (None, None)
        )
        # Clean incomplete .part files and restore persistent cache if epoch matches.
        for e in os.scandir(root):
            if e.name.endswith(".part"):
                try:
                    os.unlink(e.path)
                except OSError:
                    pass
        restored = False
        if os.path.isfile(self.index_path):
            try:
                with open(self.index_path) as f:
                    saved = json.load(f)
                if str(saved.get("epoch")) == self.epoch:
                    saved_files = saved.get("files") or {}
                    saved_meta = saved.get("meta") or {}
                    valid_paths = set()
                    for name, sz in saved_files.items():
                        p = self.path(name)
                        if os.path.isfile(p) and os.path.getsize(p) == int(sz):
                            self.files[name] = int(sz)
                            self._used_bytes += int(sz)
                            if name in saved_meta:
                                self.meta[name] = dict(saved_meta[name])
                            else:
                                self.meta[name] = dict(
                                    size=int(sz), tokens=0, encoder_s=0.0, accesses=1, last=0.0
                                )
                            valid_paths.add(os.path.basename(p))
                    # Remove orphan .qkv files not in index
                    for e in os.scandir(root):
                        if e.name.endswith(".qkv") and e.name not in valid_paths:
                            try:
                                os.unlink(e.path)
                            except OSError:
                                pass
                    # Trim if capacity shrank across sessions
                    while self.used() > self.capacity and self.files:
                        victim = min(self.files, key=self._score)
                        self._evict(victim)
                    self.stats["restored_files"] = len(self.files)
                    restored = True
            except (OSError, ValueError, KeyError):
                restored = False
        if not restored:
            for e in os.scandir(root):
                if e.name.endswith(".qkv"):
                    try:
                        os.unlink(e.path)
                    except OSError:
                        pass
            self._save_index_locked()
        self._offload_pool = concurrent.futures.ThreadPoolExecutor(
            4, thread_name_prefix="kv-ssd-copy"
        )
        self.writer = threading.Thread(
            target=self._write_loop, daemon=True, name="kv-ssd-writer"
        )
        self.writer.start()

    def _save_index_locked(self):
        """Persist `_ssd_cache_index.json` atomically; caller holds `self.lock`."""
        tmp = self.index_path + ".tmp"
        files_snap = dict(self.files)
        meta_snap = {
            k: {mk: mv for mk, mv in v.items() if mk != "_unit_saved"}
            for k, v in self.meta.items()
            if k in files_snap
        }
        payload = {
            "version": 1,
            "epoch": self.epoch,
            "policy": self.policy,
            "capacity": self.capacity,
            "files": files_snap,
            "meta": meta_snap,
        }
        self._last_index_save = time.perf_counter()
        try:
            with open(tmp, "w") as f:
                json.dump(payload, f, separators=(",", ":"))
            os.replace(tmp, self.index_path)
        except OSError:
            pass

    def writing_active(self) -> bool:
        with self.lock:
            return bool(self.queue or self.pending)

    def path(self, name):
        return os.path.join(self.root, name.replace("/", "_"))

    def used(self):
        return self._used_bytes

    def has(self, name):
        with self.lock:
            return name in self.files or name in self._inflight_data

    def note_requests(self, names_tokens):
        """Count one access per document a query asks the store for."""
        with self.lock:
            self.clock += 1
            for entry in names_tokens:
                if len(entry) >= 3:
                    name, tokens, enc_s = entry[:3]
                else:
                    name, tokens = entry[:2]
                    enc_s = 0.0
                m = self.meta.setdefault(
                    name, dict(size=0, tokens=tokens, encoder_s=0.0, accesses=0, last=0)
                )
                m["accesses"] += 1
                m["tokens"] = tokens
                m["encoder_s"] = max(float(m.get("encoder_s", 0.0)), float(enc_s))
                m.pop("_unit_saved", None)

    @staticmethod
    def _range_offset_rank(name: str) -> float:
        """Deterministic horizontal Row-Group affinity tie-breaker across all L layers."""
        at = name.rfind("@")
        if at < 0:
            return 0.0
        dot = name.find(".", at + 1)
        if dot < 0:
            return 0.0
        try:
            foff = int(name[at + 1 : dot])
            return 1e-3 / (1.0 + (foff / float(1 << 20)))
        except ValueError:
            return 0.0

    def _score(self, name):
        m = self.meta[name]
        if self.policy == "lru":
            if "@" in name:
                # Scan-resistant horizontal Row-Group striping for cyclic layer_00..{L-1} scans:
                # pins the same canonical Row-Group prefix across all L layers instead of
                # suffering 0%-hit Belady cyclic eviction when working_set > capacity!
                at = name.rfind("@")
                dot = name.find(".", at + 1)
                try:
                    foff = int(name[at + 1 : dot]) if (at >= 0 and dot > at) else 0
                except ValueError:
                    foff = 0
                return (int(m.get("accesses", 1)), -foff, float(m["last"]))
            return m["last"]
        unit_saved = m.get("_unit_saved")
        if unit_saved is None:
            try:
                prefill_s = prefill_seconds(m["tokens"])
                dec_s = m["tokens"] * decode_us() * 1e-6
            except RuntimeError:
                prefill_s = float(m["tokens"]) * 1e-4
                dec_s = 0.0
            saved = prefill_s + float(m.get("encoder_s", 0.0)) - dec_s
            eta_lat = float(lore_env("QUAIL_KV_SSD_LAT_WEIGHT", "0.0"))
            if eta_lat > 0 and m.get("s3_lat_bonus_s"):
                saved += eta_lat * float(m["s3_lat_bonus_s"])
            unit_saved = max(saved, 1e-6)
            m["_unit_saved"] = unit_saved
        base = m["accesses"] * unit_saved / max(m["size"], 1)
        return base * (1.0 + self._range_offset_rank(name))

    def touch(self, name):
        with self.lock:
            if name in self.meta:
                self.meta[name]["last"] = time.perf_counter()

    def _victims(self, name, size):
        """Files to evict to fit `size` bytes, or None if the policy rejects it."""
        free = self.capacity - self.used() - self.queued_bytes
        if size > self.capacity:
            return None
        if free >= size:
            return []
        mine = self._score(name)
        enforce_rank = self.policy == "cost" or (self.policy == "lru" and "@" in name)
        victims = []
        for other in sorted(self.files, key=self._score):
            if enforce_rank and self._score(other) >= mine:
                return None
            victims.append(other)
            free += self.files[other]
            if free >= size:
                return victims
        return None

    def offer(self, name, view, size, tokens):
        """Queue a copy of a file read from the object store; returns if taken."""
        if self.policy == "none":
            return False
        with self.lock:
            m = self.meta.setdefault(
                name, dict(size=size, tokens=tokens, accesses=1, last=0)
            )
            m["size"], m["last"] = size, time.perf_counter()
            if name in self.files or name in self.pending:
                return False
            limit = float(lore_env("QUAIL_KV_SSD_QUEUE_GB", "8")) * 1e9
            if self.queued_bytes + size > limit:
                self.stats["skipped"] += 1
                return False
            victims = self._victims(name, size)
            if victims is None:
                self.stats["rejected"] += 1
                return False
            for other in victims:
                self._evict(other)
            self.pending.add(name)
            self.queued_bytes += size
        data = parallel_copy(view, size)
        with self.lock:
            self._inflight_data[name] = data
            self.queue.append((name, data))
            self.lock.notify_all()
        return True

    def would_accept(self, name: str, size: int, tokens: int) -> bool:
        """Fast lock-protected admission check avoiding pinned-slot retains on rejections."""
        if self.policy == "none" or size <= 0 or size > self.capacity:
            return False
        with self.lock:
            if name in self.files or name in self.pending:
                return False
            limit = float(lore_env("QUAIL_KV_SSD_QUEUE_GB", "8")) * 1e9
            if self.queued_bytes + size > limit:
                return False
            m = self.meta.setdefault(
                name, dict(size=size, tokens=tokens, accesses=1, last=time.perf_counter())
            )
            m["size"] = size
            return self._victims(name, size) is not None

    def offer_async(self, name, view, size, tokens, on_copy_done=None):
        """Zero-blocking admission: immediately returns so the reader can mark ready
        and start the next S3 read while `parallel_copy` runs on a background thread.
        """
        if self.policy == "none":
            if on_copy_done is not None:
                on_copy_done()
            return False
        accepted = False
        with self.lock:
            m = self.meta.setdefault(
                name, dict(size=size, tokens=tokens, accesses=1, last=0)
            )
            m["size"], m["last"] = size, time.perf_counter()
            if name in self.files or name in self.pending:
                accepted = False
            else:
                limit = float(lore_env("QUAIL_KV_SSD_QUEUE_GB", "8")) * 1e9
                if self.queued_bytes + size > limit:
                    self.stats["skipped"] += 1
                    accepted = False
                else:
                    victims = self._victims(name, size)
                    if victims is None:
                        self.stats["rejected"] += 1
                        accepted = False
                    else:
                        for other in victims:
                            self._evict(other)
                        self.pending.add(name)
                        self.queued_bytes += size
                        accepted = True
        # IMPORTANT: Never invoke `on_copy_done()` while holding `self.lock`!
        # `Prefetcher._pick_next_locked` holds `Prefetcher.cv` -> `SSDCache.lock`,
        # so calling `_release_copy_ref` (`Prefetcher.cv`) inside `self.lock`
        # would invert lock order (ABBA deadlock).
        if not accepted:
            if on_copy_done is not None:
                on_copy_done()
            return False

        def _do_copy():
            try:
                data = parallel_copy(view, size)
            except Exception:
                with self.lock:
                    self.pending.discard(name)
                    self.queued_bytes -= size
                    self.lock.notify_all()
                return
            finally:
                if on_copy_done is not None:
                    on_copy_done()
            with self.lock:
                self._inflight_data[name] = data
                self.queue.append((name, data))
                self.lock.notify_all()

        self._offload_pool.submit(_do_copy)
        return True

    def _evict(self, name):
        size = self.files.pop(name)
        self._used_bytes = max(0, self._used_bytes - size)
        try:
            os.unlink(self.path(name))
        except OSError:
            pass
        self.stats["evictions"] += 1
        self.stats["evicted_bytes"] += size
        self._save_index_locked()

    def _write_loop(self):
        while True:
            with self.lock:
                while not self.queue:
                    self.lock.wait()
                name, data = self.queue.pop(0)
            view, size = memoryview(data), len(data)
            t0 = time.perf_counter()
            path = self.path(name)
            ok = False
            try:
                fd = os.open(
                    path + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
                )
                try:
                    written = 0
                    while written < size:
                        start = time.perf_counter()
                        n = os.write(
                            fd, view[written : min(size, written + (64 << 20))]
                        )
                        written += n
                        if self.write_pace is not None:
                            self.write_pace.moved(start, n)
                    if lore_env("QUAIL_KV_SSD_FSYNC", "0") == "1":
                        os.fdatasync(fd)
                    if self._direct_ok:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                os.rename(path + ".part", path)
                ok = True
            except OSError:
                try:
                    os.unlink(path + ".part")
                except OSError:
                    pass
            del view, data
            now_w = time.perf_counter()
            with self.lock:
                self._inflight_data.pop(name, None)
                self.pending.discard(name)
                self.queued_bytes -= size
                if ok:
                    prev_sz = self.files.get(name, 0)
                    self.files[name] = size
                    self._used_bytes += size - prev_sz
                    self.stats["writes"] += 1
                    self.stats["write_bytes"] += size
                    if (
                        not self.queue and not self.pending
                    ) or (now_w - self._last_index_save >= 0.75):
                        self._save_index_locked()
                self.stats["write_s"] += now_w - t0
                self.lock.notify_all()

    def drain(self):
        """Wait until every queued write has ended."""
        with self.lock:
            while self.queue or self.pending:
                self.lock.wait(0.05)
            self._save_index_locked()

    def read_into(self, name, view, on_bytes=None):
        """Read a cached file into `view` with striped O_DIRECT (buffered/inflight fallback)."""
        inflight = None
        with self.lock:
            inflight = self._inflight_data.get(name)
        if inflight is not None:
            got = len(inflight)
            view[:got] = memoryview(inflight)
            if on_bytes is not None:
                on_bytes(name, got)
            with self.lock:
                self.stats["hits"] += 1
                self.stats["hit_bytes"] += got
            self.touch(name)
            return got
        path = self.path(name)
        size = os.path.getsize(path)
        piece = 64 << 20
        got = None
        if self._direct_ok:
            try:
                got = self._read(name, path, view, size, piece, os.O_DIRECT, on_bytes)
            except OSError as exc:
                if getattr(exc, "errno", None) == 22:
                    self._direct_ok = False
                got = None
        if got is None:
            got = self._read(name, path, view, size, piece, 0, on_bytes)
        with self.lock:
            self.stats["hits"] += 1
            self.stats["hit_bytes"] += got
            m = self.meta.get(name)
            if m is not None:
                tok = int(m.get("tokens", 0))
                self.stats["hit_tokens"] += tok
                if tok > 0 and calibrated():
                    saved = (
                        prefill_seconds(tok)
                        + float(m.get("encoder_s", 0.0))
                        - tok * decode_us() * 1e-6
                    )
                    self.stats["hit_saved_gpu_s"] += max(saved, 0.0)
        self.touch(name)
        return got

    def _read(self, name, path, view, size, piece, flags, on_bytes):
        # Striped O_DIRECT saturates NVMe queue depth on multi-GB KV files.
        fd = os.open(path, os.O_RDONLY | flags)
        try:
            if flags & os.O_DIRECT:
                got = _read_direct_striped(
                    fd,
                    view,
                    size,
                    name,
                    parts=read_split(size) if size >= (16 << 20) else 1,
                    on_bytes=on_bytes,
                    pace=self.read_pace,
                )
            else:
                got = 0
                while got < size:
                    start = time.perf_counter()
                    r = os.readv(fd, [view[got : min(size, got + piece)]])
                    if not r:
                        break
                    got += r
                    if self.read_pace is not None:
                        self.read_pace.moved(start, r)
                    if on_bytes is not None:
                        on_bytes(name, min(r, size - (got - r)))
                if self._direct_ok:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return min(got, size)

    def snapshot(self):
        with self.lock:
            return dict(
                self.stats,
                used_bytes=self.used(),
                files=len(self.files),
                capacity=self.capacity,
                policy=self.policy,
                root=self.root,
            )


_COPY_POOL = []


def parallel_copy(view, size, num_threads=8):
    """A new host copy of view[:size], made by threads that release the GIL.

    One thread on a fresh buffer copies at a few GB/s (page faults included), which
    would slow the reader that offers the file and stall the GPU thread on the GIL.
    """
    import numpy as np

    if not _COPY_POOL:
        _COPY_POOL.append(
            concurrent.futures.ThreadPoolExecutor(num_threads, "kv-copy")
        )
    source = np.frombuffer(view, dtype=np.uint8, count=size)
    data = np.empty(size, dtype=np.uint8)
    step = max(1, -(-size // num_threads))
    list(
        _COPY_POOL[0].map(
            lambda offset: np.copyto(
                data[offset : offset + step], source[offset : offset + step]
            ),
            range(0, size, step),
        )
    )
    return data


_CACHES = {}


def ssd_cache():
    """The process's SSD cache for the current settings, or None.

    QUAIL_KV_SSD_CACHE=<dir>, QUAIL_KV_SSD_CAPACITY_GB, QUAIL_KV_SSD_POLICY; a new
    QUAIL_KV_SSD_EPOCH (or other settings) starts an empty cache.
    """
    root = _env("QUAIL_KV_SSD_CACHE")
    if root is None:
        return None
    key = (
        root,
        float(lore_env("QUAIL_KV_SSD_CAPACITY_GB", "6")),
        lore_env("QUAIL_KV_SSD_POLICY", "cost"),
        lore_env("QUAIL_KV_SSD_EPOCH", "0"),
    )
    if key not in _CACHES:
        for old_key, old in list(_CACHES.items()):
            if old_key[0] == root:
                old.drain()
                del _CACHES[old_key]
        _CACHES[key] = SSDCache(root, key[1] * 1e9, key[2], epoch=key[3])
    return _CACHES[key]


def slab_read_sort_key(source, name: str, fallback_neg_priority: float):
    """Order S3 reads: large uncoalescable objects first in strict pi* priority order,
    then coalescable slab items grouped by (slab_key, byte_offset)."""
    raw = source.base if isinstance(source, LMCacheSource) else source
    remote = getattr(raw, "remote", raw)
    if (
        isinstance(remote, S3Source)
        and getattr(remote, "slabs", None)
        and os.environ.get("QUAIL_KV_S3_SLABS", "1") != "0"
        and os.environ.get("QUAIL_KV_S3_COALESCE", "1") != "0"
    ):
        tier_fn = getattr(raw, "tier", None)
        if tier_fn is None or tier_fn(name) == "s3":
            s_info = remote.slabs.get(name)
            if s_info is not None:
                span_max = int(
                    float(os.environ.get("QUAIL_KV_S3_COALESCE_MAX_MB", "128"))
                    * (1 << 20)
                )
                item_sz = int(s_info[2]) if len(s_info) >= 3 else 0
                # Objects larger than half the max coalescing span (>64 MiB by default)
                # cannot coalesce with another large sibling; preserve strict pi* order.
                if 0 < item_sz <= (span_max // 2):
                    return (1, s_info[0], int(s_info[1]), float(fallback_neg_priority))
        return (0, "", 0, float(fallback_neg_priority))
    return (0, "", 0, float(fallback_neg_priority))


class TieredSource:
    """An object store behind a local-SSD cache: hits read the SSD, misses the store."""

    def __init__(self, remote, cache):
        self.remote, self.cache = remote, cache
        self.served = {}  # name -> "ssd" | "s3", for the reads of this query
        self.prefer = {}  # name -> the tier the plan assigned
        self._tier_pool = concurrent.futures.ThreadPoolExecutor(
            16, thread_name_prefix="kv-tier-outer"
        )
        self._ssd_pool = concurrent.futures.ThreadPoolExecutor(
            16, thread_name_prefix="kv-tier-ssd"
        )

    def __getattr__(self, attr):
        # bucket, region, model, ...: the object store's
        return getattr(self.remote, attr)

    @property
    def on_bytes(self):
        return self.remote.on_bytes

    @on_bytes.setter
    def on_bytes(self, callback):
        self.remote.on_bytes = callback

    def name(self, key):
        return self.remote.name(key)

    def exists(self, name):
        return self.remote.exists(name) or self.cache.has(name)

    def size(self, name):
        return self.remote.size(name)

    def tier(self, name):
        return "ssd" if self.cache.has(name) else "s3"

    def read_into(self, name, view, limit=None):
        if self.cache.has(name) and self.prefer.get(name, "ssd") == "ssd":
            try:
                got = (
                    self.cache.read_into(name, view, self.remote.on_bytes, limit=limit)
                    if limit is not None
                    else self.cache.read_into(name, view, self.remote.on_bytes)
                )
                self.served[name] = "ssd"
                return got
            except OSError:
                pass  # evicted meanwhile: read the store
        got = (
            self.remote.read_into(name, view, limit=limit)
            if limit is not None
            else self.remote.read_into(name, view)
        )
        with self.cache.lock:
            self.cache.stats["misses"] += 1
        self.served[name] = "s3"
        return got

    def file_path(self, filename):
        return self.remote.file_path(filename)

    def read_bytes(self, name):
        return self.remote.read_bytes(name)

    @staticmethod
    def range_cache_key(name: str, offset: int, length: int) -> str:
        return f"{name}@{int(offset)}.{int(length)}.qkv"

    def has_range(self, name: str, offset: int, length: int) -> bool:
        if self.cache is None:
            return False
        return self.cache.has(self.range_cache_key(name, offset, length))

    def _offer_range_async(
        self,
        rkey: str,
        sub_view: memoryview,
        length: int,
        tokens: int,
        retain_cb=None,
        release_cb=None,
    ) -> None:
        if self.cache is None or self.cache.policy == "none" or length <= 0:
            return
        est_toks = max(1, int(tokens) if tokens > 0 else length // 3072)
        if not self.cache.would_accept(rkey, length, est_toks):
            return
        if retain_cb is not None and release_cb is not None:
            retain_cb()
            self.cache.offer_async(
                rkey, sub_view, length, est_toks, on_copy_done=release_cb
            )
        else:
            # Copy slice into standalone buffer so caller's ring slot may recycle safely
            owned = memoryview(bytes(sub_view[:length]))
            self.cache.offer_async(rkey, owned, length, est_toks)

    def read_range_into(
        self,
        name,
        offset,
        length,
        view,
        *,
        rg_slices=None,
        retain_cb=None,
        release_cb=None,
    ):
        """Serve columnar range reads via local `SSDCache`, offering misses async."""
        if length == 0:
            return 0
        if rg_slices and len(rg_slices) > 1:
            # Multi-RG span: delegate to RG-granular dual-tier read_ranges_into!
            ranges = [(foff, flen, boff) for foff, flen, boff, _ in rg_slices]
            rg_toks = {
                (foff, flen): toks for foff, flen, _, toks in rg_slices
            }
            got = self.read_ranges_into(
                name,
                ranges,
                view,
                rg_tokens_map=rg_toks,
                retain_cb=retain_cb,
                release_cb=release_cb,
            )
            return got

        rkey = self.range_cache_key(name, offset, length)
        if (
            self.cache is not None
            and self.cache.has(rkey)
            and self.prefer.get(rkey, "ssd") == "ssd"
        ):
            try:
                got = self.cache.read_into(rkey, view, self.remote.on_bytes)
                if got == length:
                    self.served[rkey] = "ssd"
                    return got
            except OSError:
                pass
        got = self.remote.read_range_into(name, offset, length, view)
        if self.cache is not None:
            with self.cache.lock:
                self.cache.stats["misses"] += 1
            self.served[rkey] = "s3"
            tok_hint = rg_slices[0][3] if rg_slices else 0
            self._offer_range_async(
                rkey, view[:length], length, tok_hint, retain_cb, release_cb
            )
        return got

    def read_ranges_into(
        self,
        name,
        ranges,
        view,
        *,
        rg_items=None,
        rg_tokens_map=None,
        retain_cb=None,
        release_cb=None,
    ):
        """Dual-tier concurrent NVMe SSD + remote S3 reader for CLORE Row-Group plans.

        Splits Row Groups into SSD-hit RGs (served concurrently via striped local NVMe
        O_DIRECT) and S3-miss RGs (coalesced into concurrent S3 Range-GETs), overlapping
        NVMe and S3 bandwidth (`B_SSD + B_S3`) while admitting every S3-fetched RG into
        `SSDCache` at canonical Row-Group granularity via non-blocking `offer_async`!
        """
        if not ranges:
            return 0
        if self.cache is None:
            return self.remote.read_ranges_into(name, ranges, view)

        # Canonical Row-Group decomposition when `rg_items` `[(file_off, pad_len, buf_off, rg_tokens)]`
        # is provided; otherwise fall back to `ranges`.
        units = (
            list(rg_items)
            if rg_items
            else [
                (
                    foff,
                    flen,
                    boff,
                    (rg_tokens_map or {}).get((foff, flen), 0),
                )
                for foff, flen, boff in ranges
                if flen > 0
            ]
        )
        ssd_units = []
        s3_units = []
        for foff, flen, boff, toks in units:
            if flen <= 0:
                continue
            rkey = self.range_cache_key(name, foff, flen)
            if self.cache.has(rkey) and self.prefer.get(rkey, "ssd") == "ssd":
                ssd_units.append((foff, flen, boff, toks, rkey))
            else:
                s3_units.append((foff, flen, boff, toks, rkey))

        def _serve_ssd() -> int:
            if not ssd_units:
                return 0

            def _one_ssd(u):
                foff, flen, boff, toks, rkey = u
                sub = view[boff : boff + flen]
                try:
                    got = self.cache.read_into(rkey, sub, self.remote.on_bytes)
                    if got == flen:
                        self.served[rkey] = "ssd"
                        return got
                except OSError:
                    pass
                got = self.remote.read_range_into(name, foff, flen, sub)
                with self.cache.lock:
                    self.cache.stats["misses"] += 1
                self.served[rkey] = "s3"
                self._offer_range_async(
                    rkey, sub, flen, toks, retain_cb, release_cb
                )
                return got

            if len(ssd_units) == 1:
                return _one_ssd(ssd_units[0])
            return sum(
                f.result()
                for f in [self._ssd_pool.submit(_one_ssd, u) for u in ssd_units]
            )

        def _serve_s3() -> int:
            if not s3_units:
                return 0
            # Coalesce adjacent S3 units that are contiguous in BOTH file and buffer!
            s3_sorted = sorted(s3_units, key=lambda u: u[0])
            coalesced = []
            c_foff, c_flen, c_boff = s3_sorted[0][0], s3_sorted[0][1], s3_sorted[0][2]
            for foff, flen, boff, _, _ in s3_sorted[1:]:
                gap = foff - (c_foff + c_flen)
                buf_gap = boff - (c_boff + c_flen)
                if 0 <= gap <= 4096 and gap == buf_gap:
                    c_flen = (foff + flen) - c_foff
                else:
                    coalesced.append((c_foff, c_flen, c_boff))
                    c_foff, c_flen, c_boff = foff, flen, boff
            coalesced.append((c_foff, c_flen, c_boff))

            got = self.remote.read_ranges_into(name, coalesced, view)
            with self.cache.lock:
                self.cache.stats["misses"] += len(s3_units)
            for foff, flen, boff, toks, rkey in s3_units:
                self.served[rkey] = "s3"
                self._offer_range_async(
                    rkey,
                    view[boff : boff + flen],
                    flen,
                    toks,
                    retain_cb,
                    release_cb,
                )
            return got

        if ssd_units and s3_units:
            f_s3 = self._tier_pool.submit(_serve_s3)
            got_ssd = _serve_ssd()
            got_s3 = f_s3.result()
            total_got = got_ssd + got_s3
        elif ssd_units:
            total_got = _serve_ssd()
        else:
            total_got = _serve_s3()
        return total_got

    def close(self):
        self._tier_pool.shutdown(wait=False)
        self._ssd_pool.shutdown(wait=False)
        self.remote.close()


_S3_SOURCES = {}


def open_raw_source(store):
    """Open the underlying storage tier (local directory, S3, or tiered S3+SSD)."""
    if not store.startswith("s3://"):
        local = LocalSource(store)
        cache = ssd_cache()
        return local if cache is None else TieredSource(local, cache)
    key = (store,) + tuple(
        os.environ.get(n, "")
        for n in (
            "QUAIL_KV_S3_CLIENT",
            "QUAIL_KV_S3_CONNECTIONS",
            "QUAIL_KV_HOST_RAM_GB",
            "QUAIL_KV_CPU_CORES",
            "QUAIL_KV_S3_CHUNK_MB",
            "QUAIL_KV_S3_REGION",
            "QUAIL_KV_S3_TARGET_GBPS",
            "QUAIL_KV_S3_SLABS",
            "QUAIL_KV_S3_COALESCE",
            "QUAIL_KV_MANIFEST_REV",
            "S3EMU_ENDPOINT",
        )
    )
    if key not in _S3_SOURCES:
        _S3_SOURCES[key] = S3Source(store)
    remote = _S3_SOURCES[key]
    remote.reset_counters()
    remote.model = read_model(store)
    cache = ssd_cache()
    return remote if cache is None else TieredSource(remote, cache)


class LMCacheSource:
    """LMCache 256-token bf16 chunk adapter over LocalSource, S3Source, or TieredSource.

    Emulates LMCache's 256-token chunked uncompressed bf16 storage (`save_unfull_chunk`
    false) and concurrent chunk reads (`LMCACHE_FS_READ_CONCURRENCY`) over the unified
    storage source and DevicePace bandwidth model.
    """

    def __init__(self, base, layers=36, heads=8, dim=128):
        self.base = base
        self.layers = layers
        self.heads = heads
        self.dim = dim
        self.manifests = {}  # virtual_name -> list[chunk_file_name]
        self.served = {}
        self.virtual_chunks: dict[str, tuple[str, int, int]] = {}  # cfile -> (qkv_key, chunk_idx, qkv_bytes)
        self.virtual_docs: dict[str, tuple[str, int, int]] = {}    # vname -> (qkv_key, num_chunks, qkv_bytes)
        self._virtual_indexed = False

    def __getattr__(self, attr):
        return getattr(self.base, attr)

    @property
    def chunk_bytes(self) -> int:
        return LMCACHE_CHUNK * self.layers * 2 * self.heads * self.dim * 2

    @property
    def on_bytes(self):
        return self.base.on_bytes

    @on_bytes.setter
    def on_bytes(self, callback):
        self.base.on_bytes = callback

    def set_geometry(self, layers: int, heads: int, dim: int) -> None:
        self.layers, self.heads, self.dim = layers, heads, dim

    def chunk_name(self, digest: str) -> str:
        raw = getattr(self.base, "remote", self.base)
        root = getattr(raw, "root", None)
        if root is not None:
            return os.path.join(root, f"{digest}.lmc")
        prefix = getattr(raw, "prefix", "").strip("/")
        return f"{prefix}/{digest}.lmc" if prefix else f"{digest}.lmc"

    def ensure_virtual_index(self) -> None:
        """Lazily index 256-token chunk digests (`b256` or `b16_chain[15::16]`) from `.meta`
        when standalone `.lmc` files were not pre-materialized on S3 or multi-TB NVMe stores."""
        if self._virtual_indexed:
            return
        self._virtual_indexed = True
        raw = getattr(self.base, "remote", self.base)
        root = getattr(raw, "root", None)
        if root is not None:
            if not os.path.isdir(root):
                return
            if any(e.name.endswith(".lmc") for e in os.scandir(root)):
                return
            meta_iter = []
            manifest_p = os.path.join(root, MANIFEST_NAME)
            if os.path.isfile(manifest_p):
                try:
                    mdata = json.load(open(manifest_p))
                    if isinstance(mdata.get("meta"), dict) and mdata["meta"]:
                        meta_iter = list(mdata["meta"].values())
                except (OSError, ValueError):
                    meta_iter = []
            if not meta_iter:
                for entry in os.scandir(root):
                    if entry.name.endswith(".meta"):
                        try:
                            meta_iter.append(json.load(open(entry.path)))
                        except (OSError, ValueError):
                            continue
            for info in meta_iter:
                if not isinstance(info, dict):
                    continue
                qname = info.get("name") or ""
                if not qname:
                    continue
                qpath = os.path.join(root, qname)
                try:
                    qbytes = int(info.get("bytes") or raw.size(qpath))
                except OSError:
                    continue
                if qbytes <= HEADER_BYTES or not raw.exists(qpath):
                    continue
                b256 = info.get("b256") or (info.get("b16_chain") or [])[15::16]
                for c_idx, dig in enumerate(b256):
                    if not dig:
                        continue
                    cf = self.chunk_name(dig)
                    prev = self.virtual_chunks.get(cf)
                    if prev is None or qbytes < prev[2]:
                        self.virtual_chunks[cf] = (qpath, c_idx, qbytes)
            return

        # S3Source path
        s3_index = getattr(raw, "index", None)
        if not isinstance(s3_index, dict):
            return
        if any(k.endswith(".lmc") for k in s3_index):
            return
        prefix = getattr(raw, "prefix", "").strip("/")
        manifest_meta = getattr(raw, "manifest_meta", None)
        meta_list: list[dict] = []
        if isinstance(manifest_meta, dict) and manifest_meta:
            meta_list = [v for v in manifest_meta.values() if isinstance(v, dict)]
        else:
            meta_keys = sorted(k for k in s3_index if k.endswith(".meta"))
            if meta_keys:
                import hashlib as _hl
                from concurrent.futures import ThreadPoolExecutor as _TPE

                cache_dir = os.path.expanduser("~/.cache/quail/lmc_virtual_index")
                os.makedirs(cache_dir, exist_ok=True)
                ckey = _hl.sha1(
                    f"{getattr(raw, 'bucket', '')}/{prefix}:{len(meta_keys)}".encode()
                ).hexdigest()[:20]
                cpath = os.path.join(cache_dir, f"{ckey}.json")
                if os.path.isfile(cpath):
                    try:
                        for dig, qkey, c_idx, qb in json.load(open(cpath)):
                            if raw.exists(qkey):
                                self.virtual_chunks[self.chunk_name(dig)] = (qkey, int(c_idx), int(qb))
                        return
                    except (OSError, ValueError, TypeError):
                        pass

                def _fetch_m(mk: str):
                    try:
                        body = raw.client.get_object(Bucket=raw.bucket, Key=mk)["Body"].read()
                        return json.loads(body)
                    except Exception:
                        return None

                with _TPE(max_workers=min(64, max(1, len(meta_keys)))) as ex:
                    meta_list = [m for m in ex.map(_fetch_m, meta_keys) if isinstance(m, dict)]

                serial_rows = []
                for info in meta_list:
                    qname = info.get("name") or ""
                    if not qname:
                        continue
                    qkey = f"{prefix}/{qname}" if prefix else qname
                    qbytes = int(s3_index.get(qkey) or info.get("bytes") or 0)
                    if qbytes <= HEADER_BYTES or not raw.exists(qkey):
                        continue
                    b256 = info.get("b256") or (info.get("b16_chain") or [])[15::16]
                    for c_idx, dig in enumerate(b256):
                        if dig:
                            serial_rows.append([dig, qkey, c_idx, qbytes])
                try:
                    tmp_p = cpath + f".{os.getpid()}.tmp"
                    with open(tmp_p, "w") as wf:
                        json.dump(serial_rows, wf)
                    os.replace(tmp_p, cpath)
                except OSError:
                    pass

        for info in meta_list:
            qname = info.get("name") or ""
            if not qname:
                continue
            qkey = f"{prefix}/{qname}" if prefix else qname
            qbytes = int(s3_index.get(qkey) or info.get("bytes") or 0)
            if qbytes <= HEADER_BYTES or not raw.exists(qkey):
                continue
            b256 = info.get("b256") or (info.get("b16_chain") or [])[15::16]
            for c_idx, dig in enumerate(b256):
                if not dig:
                    continue
                cf = self.chunk_name(dig)
                prev = self.virtual_chunks.get(cf)
                if prev is None or qbytes < prev[2]:
                    self.virtual_chunks[cf] = (qkey, c_idx, qbytes)

    def has_chunk(self, cfile: str) -> bool:
        if self.base.exists(cfile):
            return True
        self.ensure_virtual_index()
        return cfile in self.virtual_chunks

    def bind(self, virtual_name: str, chunk_files: list[str]) -> str:
        self.manifests[virtual_name] = chunk_files
        exists_fn = getattr(self.base, "exists", None)
        if chunk_files and callable(exists_fn) and not exists_fn(chunk_files[-1]):
            self.ensure_virtual_index()
            vinfo = self.virtual_chunks.get(chunk_files[-1])
            if vinfo is not None:
                qkv_key, _c_idx, qkv_bytes = vinfo
                self.virtual_docs[virtual_name] = (qkv_key, len(chunk_files), qkv_bytes)
        else:
            self.virtual_docs.pop(virtual_name, None)
        return virtual_name

    def name(self, key: str) -> str:
        return f"{key}.lmc.v"

    def exists(self, name: str) -> bool:
        return bool(self.manifests.get(name))

    def size(self, name: str) -> int:
        vdoc = self.virtual_docs.get(name)
        if vdoc is not None:
            _qkv_key, k_chunks, qkv_bytes = vdoc
            return max(HEADER_BYTES + k_chunks * self.chunk_bytes, qkv_bytes)
        chunks = self.manifests.get(name) or []
        return HEADER_BYTES + len(chunks) * self.chunk_bytes

    def tier(self, name: str) -> str:
        vdoc = self.virtual_docs.get(name)
        if vdoc is not None:
            return self.base.tier(vdoc[0])
        if name in self.virtual_chunks:
            return self.base.tier(self.virtual_chunks[name][0])
        chunks = self.manifests.get(name)
        if chunks is not None:
            if not chunks:
                return "local"
            tiers = {self.base.tier(c) for c in chunks}
            return "s3" if "s3" in tiers else next(iter(tiers))
        try:
            return self.base.tier(name)
        except Exception:
            return "local"

    def _read_virtual_doc(self, name: str, view, chunks: list[str], vdoc: tuple[str, int, int]) -> int:
        """Issue `K` independent uncoalesced `cb`-byte reads over real S3 / NVMe `O_DIRECT`
        populating `view[:qkv_bytes]` with the lossless KV payload and transferring the full
        uncompressed `bf16` byte volume (`max(HEADER_BYTES + K * cb, qkv_bytes)`)."""
        from concurrent.futures import ThreadPoolExecutor

        qkv_key, k_chunks, qkv_bytes = vdoc
        cb = self.chunk_bytes
        total_bytes = max(HEADER_BYTES + k_chunks * cb, qkv_bytes)
        base_emu = getattr(self.base, "emulated", False) or getattr(
            getattr(self.base, "remote", None), "emulated", False
        )
        conc = (
            1
            if base_emu
            else max(1, int(os.environ.get("LMCACHE_FS_READ_CONCURRENCY", "16")))
        )
        raw = getattr(self.base, "remote", self.base)
        is_s3 = isinstance(raw, S3Source) and self.base.tier(qkv_key) == "s3"

        if is_s3:
            slab_entry = raw.slabs.get(qkv_key)
            s3_key, base_off = (slab_entry[0], int(slab_entry[1])) if slab_entry is not None else (qkv_key, 0)

            def _fetch_s3_range(req_name: str, dst_mv, src_rel_off: int, length: int) -> None:
                if length <= 0:
                    return
                if raw.crt is not None:
                    got = raw._read_crt(
                        req_name,
                        dst_mv,
                        length,
                        s3_key=s3_key,
                        base_offset=base_off + src_rel_off,
                        whole_object=False,
                    )
                else:
                    chunk_b = raw.chunk
                    futs = [
                        raw.pool.submit(
                            raw._get_range_boto,
                            s3_key,
                            req_name,
                            dst_mv,
                            o,
                            base_off + src_rel_off + o,
                            min(chunk_b, length - o),
                        )
                        for o in range(0, length, chunk_b)
                    ]
                    got = sum(f.result() for f in futs)
                if got != length:
                    raise IOError(f"short virtual LMCache S3 read {got}/{length} from {s3_key}")

            def _load_vchunk_s3(pair: tuple[int, str]) -> None:
                idx, cfile = pair
                dst_s = idx * cb
                dst_e = total_bytes if idx == k_chunks - 1 else min(total_bytes, (idx + 1) * cb)
                rem = dst_e - dst_s
                if rem <= 0:
                    return
                cur_dst = dst_s
                if cur_dst < qkv_bytes:
                    take_q = min(rem, qkv_bytes - cur_dst)
                    _fetch_s3_range(cfile, view[cur_dst : cur_dst + take_q], cur_dst, take_q)
                    cur_dst += take_q
                    rem -= take_q
                pad_cursor = (idx * 1048576) % max(1, qkv_bytes)
                while rem > 0:
                    avail = qkv_bytes - pad_cursor
                    if avail <= 0:
                        pad_cursor = 0
                        avail = qkv_bytes
                    take_p = min(rem, avail)
                    _fetch_s3_range(cfile, view[cur_dst : cur_dst + take_p], pad_cursor, take_p)
                    cur_dst += take_p
                    rem -= take_p
                    pad_cursor = (pad_cursor + take_p) % max(1, qkv_bytes)

            if conc == 1 or k_chunks <= 1:
                for p in enumerate(chunks):
                    _load_vchunk_s3(p)
            else:
                with ThreadPoolExecutor(max_workers=min(conc, k_chunks)) as ex:
                    list(ex.map(_load_vchunk_s3, enumerate(chunks)))
            self.served[name] = "s3"
            return total_bytes

        # Local NVMe / Tiered SSD path: K independent 40 MiB O_DIRECT / pread chunk reads
        src_path = qkv_key
        if not os.path.isabs(src_path) and hasattr(self.base, "cache") and self.base.cache.has(qkv_key):
            src_path = self.base.cache.path(qkv_key)

        def _pread_local_range(cfile: str, dst_mv, src_off: int, length: int) -> None:
            import ctypes
            import mmap

            if length <= 0:
                return
            use_direct = _env("QUAIL_KV_DIRECT") == "1" and not base_emu
            fd = -1
            used_odirect = False
            if use_direct:
                try:
                    fd = os.open(src_path, os.O_RDONLY | os.O_DIRECT)
                    used_odirect = True
                except OSError:
                    fd = -1
            if fd < 0:
                fd = os.open(src_path, os.O_RDONLY)
            try:
                if used_odirect:
                    aligned_off = (src_off // DIRECT_ALIGN) * DIRECT_ALIGN
                    lead = src_off - aligned_off
                    need_b = -(-(lead + length) // DIRECT_ALIGN) * DIRECT_ALIGN
                    can_inplace = False
                    if lead == 0 and need_b <= len(dst_mv):
                        try:
                            addr = ctypes.addressof(ctypes.c_char.from_buffer(dst_mv))
                            can_inplace = (addr % DIRECT_ALIGN == 0)
                        except (TypeError, ValueError):
                            can_inplace = False
                    if can_inplace:
                        got = 0
                        while got < length:
                            t0 = time.perf_counter()
                            want = min(DIRECT_PIECE, need_b - got)
                            r = os.preadv(fd, [dst_mv[got : got + want]], aligned_off + got)
                            if not r:
                                break
                            act = min(r, length - got)
                            got += act
                            if getattr(raw, "pace", None) is not None:
                                raw.pace.moved(t0, act)
                            if self.base.on_bytes is not None:
                                self.base.on_bytes(cfile, act)
                        if got == length:
                            return
                    bounce = mmap.mmap(-1, need_b)
                    bmv = memoryview(bounce)
                    try:
                        got_b = 0
                        while got_b < lead + length:
                            t0 = time.perf_counter()
                            want = min(DIRECT_PIECE, need_b - got_b)
                            r = os.preadv(fd, [bmv[got_b : got_b + want]], aligned_off + got_b)
                            if not r:
                                break
                            got_b += r
                            if getattr(raw, "pace", None) is not None:
                                raw.pace.moved(t0, r)
                        if got_b < lead + length:
                            raise IOError(f"short O_DIRECT virtual chunk {src_path}: {got_b} < {lead + length}")
                        dst_mv[:length] = bmv[lead : lead + length]
                        if self.base.on_bytes is not None:
                            self.base.on_bytes(cfile, length)
                        return
                    finally:
                        bmv.release()
                        bounce.close()

                got = 0
                while got < length:
                    t0 = time.perf_counter()
                    want = min(64 << 20, length - got)
                    r = os.preadv(fd, [dst_mv[got : got + want]], src_off + got)
                    if not r:
                        break
                    got += r
                    if getattr(raw, "pace", None) is not None:
                        raw.pace.moved(t0, r)
                    if self.base.on_bytes is not None:
                        self.base.on_bytes(cfile, r)
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(fd, src_off, length, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                if got != length:
                    raise IOError(f"short virtual LMCache local read {got}/{length} from {src_path}")
            finally:
                os.close(fd)

        def _load_vchunk_local(pair: tuple[int, str]) -> None:
            idx, cfile = pair
            dst_s = idx * cb
            dst_e = total_bytes if idx == k_chunks - 1 else min(total_bytes, (idx + 1) * cb)
            rem = dst_e - dst_s
            if rem <= 0:
                return
            cur_dst = dst_s
            if cur_dst < qkv_bytes:
                take_q = min(rem, qkv_bytes - cur_dst)
                _pread_local_range(cfile, view[cur_dst : cur_dst + take_q], cur_dst, take_q)
                cur_dst += take_q
                rem -= take_q
            pad_cursor = ((idx * 1048576) // DIRECT_ALIGN * DIRECT_ALIGN) % max(DIRECT_ALIGN, qkv_bytes)
            if pad_cursor >= qkv_bytes:
                pad_cursor = 0
            while rem > 0:
                avail = qkv_bytes - pad_cursor
                if avail <= 0:
                    pad_cursor = 0
                    avail = qkv_bytes
                take_p = min(rem, avail)
                _pread_local_range(cfile, view[cur_dst : cur_dst + take_p], pad_cursor, take_p)
                cur_dst += take_p
                rem -= take_p
                pad_cursor = (pad_cursor + take_p) % max(1, qkv_bytes)

        if conc == 1 or k_chunks <= 1:
            for p in enumerate(chunks):
                _load_vchunk_local(p)
        else:
            with ThreadPoolExecutor(max_workers=min(conc, k_chunks)) as ex:
                list(ex.map(_load_vchunk_local, enumerate(chunks)))
        self.served[name] = self.base.tier(qkv_key)
        return total_bytes

    def read_into(self, name: str, view, limit=None) -> int:
        from concurrent.futures import ThreadPoolExecutor

        chunks = self.manifests.get(name) or []
        vdoc = self.virtual_docs.get(name)
        if vdoc is not None and chunks:
            return self._read_virtual_doc(name, view, chunks, vdoc)
        cb = self.chunk_bytes
        total_tokens = len(chunks) * LMCACHE_CHUNK
        hdr = (
            _HDR.pack(
                MAGIC,
                total_tokens,
                self.layers,
                self.heads,
                self.dim,
                CODECS["bf16"],
            )
            + _EXT.pack(1, 0)
        ).ljust(HEADER_BYTES, b"\0")
        view[:HEADER_BYTES] = hdr
        if not chunks:
            return HEADER_BYTES
        base_emu = getattr(self.base, "emulated", False) or getattr(
            getattr(self.base, "remote", None), "emulated", False
        )
        conc = (
            1
            if base_emu
            else max(1, int(os.environ.get("LMCACHE_FS_READ_CONCURRENCY", "16")))
        )

        def _load_chunk(index_and_file):
            import ctypes
            import mmap

            index, cfile = index_and_file
            start = HEADER_BYTES + index * cb
            sub = view[start : start + cb]
            use_aligned_bounce = False
            if _env("QUAIL_KV_DIRECT") == "1" and not base_emu:
                try:
                    c_tier = self.base.tier(cfile)
                except Exception:
                    c_tier = "local"
                if c_tier in ("local", "ssd"):
                    try:
                        addr = ctypes.addressof(ctypes.c_char.from_buffer(sub))
                        rounded_cb = -(-cb // DIRECT_ALIGN) * DIRECT_ALIGN
                        use_aligned_bounce = (
                            addr % DIRECT_ALIGN != 0 or rounded_cb > len(sub)
                        )
                    except (TypeError, ValueError):
                        use_aligned_bounce = False

            if use_aligned_bounce:
                rounded_cb = -(-cb // DIRECT_ALIGN) * DIRECT_ALIGN
                bounce = mmap.mmap(-1, rounded_cb)
                bview = memoryview(bounce)
                try:
                    got = self.base.read_into(cfile, bview)
                    if got != cb:
                        raise OSError(f"short LMCache chunk {cfile}: {got} != {cb}")
                    sub[:] = bview[:cb]
                finally:
                    bview.release()
                    bounce.close()
            else:
                got = self.base.read_into(cfile, sub)
                if got != cb:
                    raise OSError(f"short LMCache chunk {cfile}: {got} != {cb}")
            if getattr(self.base, "served", {}).get(cfile) == "s3":
                cache = getattr(self.base, "cache", None)
                if cache is not None:
                    cache.offer(cfile, sub, cb, LMCACHE_CHUNK)

        if conc == 1 or len(chunks) == 1:
            for pair in enumerate(chunks):
                _load_chunk(pair)
        else:
            with ThreadPoolExecutor(max_workers=min(conc, len(chunks))) as ex:
                list(ex.map(_load_chunk, enumerate(chunks)))
        served_map = getattr(self.base, "served", {})
        self.served[name] = (
            "s3"
            if any(served_map.get(c) == "s3" for c in chunks)
            else self.tier(name)
        )
        return HEADER_BYTES + len(chunks) * cb

    def close(self):
        self.base.close()


def open_source(store):
    """The store's source; wraps in LMCacheSource when QUAIL_KV_BACKEND=lmcache."""
    raw = open_raw_source(store)
    if backend_mode() == "lmcache":
        return LMCacheSource(raw)
    return raw


def _pread_exact(fd: int, mv: memoryview, file_off: int, nbytes: int) -> int:
    done = 0
    while done < nbytes:
        r = os.preadv(fd, [mv[done:nbytes]], file_off + done)
        if not r:
            raise IOError(f"short pread {done}/{nbytes} at offset {file_off}")
        done += r
    return done


def _preadv2_exact(
    fd: int,
    view: memoryview,
    dst0: int,
    len0: int,
    dst1: int,
    len1: int,
    file_off: int,
) -> int:
    """Single-syscall vectored scatter read of contiguous [file_off, file_off+len0+len1)."""
    total = len0 + len1
    if total == 0:
        return 0
    r = os.preadv(
        fd,
        [view[dst0 : dst0 + len0], view[dst1 : dst1 + len1]],
        file_off,
    )
    if r == total:
        return total
    if r < len0:
        _pread_exact(fd, view[dst0 + r : dst0 + len0], file_off + r, len0 - r)
        _pread_exact(fd, view[dst1 : dst1 + len1], file_off + len0, len1)
    else:
        rem1 = r - len0
        _pread_exact(
            fd, view[dst1 + rem1 : dst1 + len1], file_off + r, len1 - rem1
        )
    return total


class QcolRollingDocSource:
    """Assemble individual documents directly from a QCOL2 store into pinned slots.

    Eliminates multi-wave drain barriers under tight HBM (`4-12 GB` KVArena) by
    feeding `StageExecutor`'s continuous-batching `Prefetcher` 1 document at a time
    with `1.000x` Read Amplification, and supports off-thread `DeviceUploadPool`
    GPU pre-upload (`MAGIC_QCOL_DOC`) when HBM headroom is available!
    """

    def __init__(self, index, base_source):
        self.index = index
        self.base_source = base_source
        self.remote = getattr(base_source, "remote", base_source)
        self.cancelled = set()
        self._stats_lock = threading.Lock()
        self.total_read_bytes = 0
        self.useful_bytes = 0
        self.io_requests = 0
        self.docs_read = 0
        self.batched_nvcomp_docs = 0
        self._parsed_cache: dict[
            int, tuple[list[int], list[int], list[int], list[int]]
        ] = {}

    def __getattr__(self, attr):
        return getattr(self.base_source, attr)

    @property
    def on_bytes(self):
        return self.base_source.on_bytes

    @property
    def cache(self):
        # Rolling per-doc assembly constructs virtual `MAGIC_QCOL_DOC` payloads across L
        # layer files rather than single whole-object S3 files; underlying `base_source`
        # handles any range-level `SSDCache` caching transparently.
        return None

    @on_bytes.setter
    def on_bytes(self, callback):
        self.base_source.on_bytes = callback

    def name(self, key_hex: str) -> str:
        return key_hex

    def exists(self, name: str) -> bool:
        if self.index.has_key(name):
            return True
        return self.base_source.exists(name)

    def tier(self, name: str) -> str:
        if self.index.has_key(name) and hasattr(self.base_source, "has_range"):
            d = self.index.doc_index(name)
            g = int(self.index.doc_rg[d])
            off0 = int(self.index.offsets[0, g, 0])
            sz0 = int(self.index.offsets[0, g, 1])
            if self.base_source.has_range(self.index.layer_paths[0], off0, sz0):
                return "ssd"
        return self.base_source.tier(self.index.layer_paths[0])

    def cancel(self, name: str) -> None:
        self.cancelled.add(name)

    def close(self) -> None:
        self.base_source.close()

    def size(self, name: str) -> int:
        if not self.index.has_key(name):
            return self.base_source.size(name)
        d = self.index.doc_index(name)
        if self.index.codec == "bf16":
            P = int(self.index.tokens[d])
            return (
                HEADER_BYTES
                + self.index.layers * 2 * P * self.index.heads * self.index.dim * 2
            )
        g = int(self.index.doc_rg[d])
        total_hi = int(self.index.offsets[:, g, 2].sum())
        total_lo = int(self.index.offsets[:, g, 3].sum())
        return HEADER_BYTES + total_hi + total_lo

    def read_into(self, name: str, view: memoryview, limit: int | None = None) -> int:
        if name in self.cancelled:
            raise ReadCancelledError(name)
        idx = self.index
        d = idx.doc_index(name)
        g = int(idx.doc_rg[d])
        P = int(idx.tokens[d])
        L, H, D, cid = idx.layers, idx.heads, idx.dim, idx.codec_id
        fast_local = (
            isinstance(self.base_source, LocalSource)
            and not self.base_source.emulated
            and _env("QUAIL_KV_DIRECT") != "1"
        )

        if idx.codec == "bf16":
            tok_b = H * D * 2
            k_bytes = P * tok_b
            layer_b = 2 * k_bytes
            total_payload = L * layer_b
            total_size = HEADER_BYTES + total_payload
            if total_size > len(view):
                raise ValueError(
                    f"{name}: {total_size} bytes exceed {len(view)}-byte slot"
                )
            hdr_b = _HDR.pack(MAGIC, P, L, H, D, cid) + _EXT.pack(0, 0)
            view[: len(hdr_b)] = hdr_b
            if len(hdr_b) < HEADER_BYTES:
                view[len(hdr_b) : HEADER_BYTES] = b"\0" * (
                    HEADER_BYTES - len(hdr_b)
                )

            tok0 = int(idx.doc_in_rg_tok[d])
            rg_P = int(idx.rg_tokens[g])
            offs_l = idx.offsets[:, g, 0]
            paths = idx.layer_paths

            def _read_bf16_range(l_start: int, l_end: int) -> int:
                reqs = 0
                for l_i in range(l_start, l_end):
                    if name in self.cancelled:
                        raise ReadCancelledError(name)
                    off_l = int(offs_l[l_i])
                    dst_l = HEADER_BYTES + l_i * layer_b
                    if rg_P == P:
                        if fast_local:
                            fd = self.base_source._get_cached_fd(
                                paths[l_i], direct=False
                            )
                            _pread_exact(
                                fd, view[dst_l : dst_l + layer_b], off_l, layer_b
                            )
                        else:
                            self.base_source.read_range_into(
                                paths[l_i],
                                off_l,
                                layer_b,
                                view[dst_l : dst_l + layer_b],
                            )
                        reqs += 1
                    else:
                        k_off = off_l + tok0 * tok_b
                        v_off = off_l + (rg_P + tok0) * tok_b
                        if fast_local:
                            fd = self.base_source._get_cached_fd(
                                paths[l_i], direct=False
                            )
                            _pread_exact(
                                fd, view[dst_l : dst_l + k_bytes], k_off, k_bytes
                            )
                            _pread_exact(
                                fd,
                                view[dst_l + k_bytes : dst_l + layer_b],
                                v_off,
                                k_bytes,
                            )
                        else:
                            self.base_source.read_range_into(
                                paths[l_i],
                                k_off,
                                k_bytes,
                                view[dst_l : dst_l + k_bytes],
                            )
                            self.base_source.read_range_into(
                                paths[l_i],
                                v_off,
                                k_bytes,
                                view[dst_l + k_bytes : dst_l + layer_b],
                            )
                        reqs += 2
                return reqs

            parts = (
                min(L, max(1, read_split()))
                if (fast_local and total_payload >= 2 * SPLIT_MIN_BYTES)
                else 1
            )
            if parts > 1:
                step = -(-L // parts)
                pool = _split_pool(parts)
                futs = [
                    pool.submit(_read_bf16_range, s, min(L, s + step))
                    for s in range(0, L, step)
                ]
                reqs = sum(f.result() for f in futs)
            else:
                reqs = _read_bf16_range(0, L)

            if fast_local and self.on_bytes is not None:
                self.on_bytes(name, total_size)
            with self._stats_lock:
                self.total_read_bytes += total_payload
                self.useful_bytes += total_payload
                self.io_requests += reqs
                self.docs_read += 1
            return total_size

        offs_g = idx.offsets[:, g, :]
        total_hi = int(offs_g[:, 2].sum())
        total_lo = int(offs_g[:, 3].sum())
        total_payload = total_hi + total_lo
        total_size = HEADER_BYTES + total_payload
        if total_size > len(view):
            raise ValueError(
                f"{name}: {total_size} bytes exceed {len(view)}-byte slot"
            )
        hdr_b = _HDR.pack(MAGIC_QCOL_DOC, P, L, H, D, cid) + _EXT.pack(
            total_hi, total_lo
        )
        view[: len(hdr_b)] = hdr_b
        if len(hdr_b) < HEADER_BYTES:
            view[len(hdr_b) : HEADER_BYTES] = b"\0" * (HEADER_BYTES - len(hdr_b))

        hi_dst = [0] * L
        lo_dst = [0] * L
        hi_cur = HEADER_BYTES
        lo_cur = HEADER_BYTES + total_hi
        for l_i in range(L):
            hi_dst[l_i] = hi_cur
            lo_dst[l_i] = lo_cur
            hi_cur += int(offs_g[l_i, 2])
            lo_cur += int(offs_g[l_i, 3])
        paths = idx.layer_paths

        def _read_comp_range(l_start: int, l_end: int) -> int:
            reqs = 0
            for l_i in range(l_start, l_end):
                if name in self.cancelled:
                    raise ReadCancelledError(name)
                off_l = int(offs_g[l_i, 0])
                hi_l = int(offs_g[l_i, 2])
                lo_l = int(offs_g[l_i, 3])
                hd = hi_dst[l_i]
                ld = lo_dst[l_i]
                if fast_local:
                    fd = self.base_source._get_cached_fd(paths[l_i], direct=False)
                    _preadv2_exact(fd, view, hd, hi_l, ld, lo_l, off_l)
                    reqs += 1
                else:
                    self.base_source.read_range_into(
                        paths[l_i], off_l, hi_l, view[hd : hd + hi_l]
                    )
                    self.base_source.read_range_into(
                        paths[l_i], off_l + hi_l, lo_l, view[ld : ld + lo_l]
                    )
                    reqs += 2
            return reqs

        parts = (
            min(L, max(1, read_split()))
            if (fast_local and total_payload >= 2 * SPLIT_MIN_BYTES)
            else 1
        )
        if parts > 1:
            step = -(-L // parts)
            pool = _split_pool(parts)
            futs = [
                pool.submit(_read_comp_range, s, min(L, s + step))
                for s in range(0, L, step)
            ]
            reqs = sum(f.result() for f in futs)
        else:
            reqs = _read_comp_range(0, L)

        if fast_local and self.on_bytes is not None:
            self.on_bytes(name, total_size)
        parsed = _parse_qcol_doc_headers(
            memoryview(view), HEADER_BYTES, L, total_lo, cid
        )
        with self._stats_lock:
            self._parsed_cache[g] = parsed
            self.total_read_bytes += total_payload
            self.useful_bytes += total_payload
            self.io_requests += reqs
            self.docs_read += 1
        return total_size


# ---------------------------------------------------------------- codecs
# Decompression stays GPU-only with bf16z (nvCOMP ANS, ~1.3 TB/s on H100) for now:
# nvCOMP ANS has no host decoder, while nvCOMP zstd decodes 18-34x slower on the GPU
# (8-68 GB/s) and contends for SMs. TODO: adopt a unified CPU/GPU lossless codec
# with ANS-class GPU speed, letting one stored format offload decode to idle CPU
# cores whenever GPU compute saturates.
_NVCOMP = {}
_NVCOMP_LOCK = threading.Lock()
_NVCOMP_ALLOC_SET = False
PIECE_BYTES = (
    256 << 20
)  # nvCOMP encodes the high-byte plane in pieces of this many bytes


class _TorchBuffer:
    """nvCOMP device memory from torch's caching allocator (stream-ordered frees)."""

    def __init__(self, torch, nbytes):
        dev = torch.device("cuda", torch.cuda.current_device())
        self.tensor = torch.empty(max(nbytes, 1), dtype=torch.uint8, device=dev)
        self.ptr = self.tensor.data_ptr()


def _nvcomp_codec(torch):
    """An nvCOMP codec on torch's current CUDA device & stream, with torch-owned memory."""
    import nvidia.nvcomp as nv

    algorithm = lore_env("QUAIL_KV_ZALGO", "ANS")
    dev_idx = int(torch.cuda.current_device())
    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    key = (algorithm, dev_idx, stream)
    hit = _NVCOMP.get(key)
    if hit is not None:
        return nv, hit
    with _NVCOMP_LOCK:
        global _NVCOMP_ALLOC_SET
        if not _NVCOMP_ALLOC_SET:
            import atexit

            nv.set_device_allocator(lambda nbytes, _stream: _TorchBuffer(torch, nbytes))
            _NVCOMP_ALLOC_SET = True

            def _cleanup_nvcomp() -> None:
                global _NVCOMP_ALLOC_SET
                with _NVCOMP_LOCK:
                    _NVCOMP.clear()
                    _DECOMPRESS_CONFIGS.clear()
                    _DECOMPRESS_BATCH_CONFIGS.clear()
                    _NVCOMP_ALLOC_SET = False
                    try:
                        nv.set_device_allocator(None)
                    except Exception:
                        pass

            atexit.register(_cleanup_nvcomp)
        codec = _NVCOMP.get(key)
        if codec is None:
            codec = nv.Codec(algorithm=algorithm, cuda_stream=stream)
            _NVCOMP[key] = codec
        return nv, codec


_DECOMPRESS_CONFIGS = {}
_DECOMPRESS_BATCH_CONFIGS = collections.OrderedDict()


def sync_free() -> bool:
    """QUAIL_KV_SYNC_FREE (default on): decode bf16z without reading its headers back.

    nvCOMP's decode without a DecompressConfig parses each piece's header on the host,
    which synchronizes the codec's stream, and so does letting it allocate its own
    output: the main thread waited for every queued restore before the next (IMDB-1:
    2.6 s of 3.8 s of GPU idle). Every piece but the last holds PIECE_BYTES of the
    high-byte plane, so the config comes from the size, the output is ours, and the
    decode stays in stream order (0.08 ms on the host with 280 ms of work queued,
    285 ms before); 0 brings back the header parse.
    """
    return _env("QUAIL_KV_SYNC_FREE") != "0"


def _decompress_config(codec, size):
    """A header-free DecompressConfig for pieces of `size` uncompressed bytes."""
    key = (id(codec), size)
    hit = _DECOMPRESS_CONFIGS.get(key)
    if hit is not None:
        return hit
    with _NVCOMP_LOCK:
        hit = _DECOMPRESS_CONFIGS.get(key)
        if hit is None:
            hit = codec.decompression_config(codec.compression_config(size))
            _DECOMPRESS_CONFIGS[key] = hit
        return hit


def _decompress_config_batch(codec, sizes):
    """A header-free Batched DecompressConfig for a list of uncompressed piece sizes."""
    key = (id(codec), tuple(sizes))
    with _NVCOMP_LOCK:
        hit = _DECOMPRESS_BATCH_CONFIGS.get(key)
        if hit is not None:
            _DECOMPRESS_BATCH_CONFIGS.move_to_end(key)
            return hit
        cfg = codec.decompression_config(codec.compression_config(list(sizes)))
        _DECOMPRESS_BATCH_CONFIGS[key] = cfg
        while len(_DECOMPRESS_BATCH_CONFIGS) > 256:
            _DECOMPRESS_BATCH_CONFIGS.popitem(last=False)
        return cfg


def _pad16(n):
    return (n + 15) // 16 * 16


def piece_table(host):
    """Compressed piece lengths at the start of a bf16z/bf16zc payload (host bytes).

    Every piece starts at a 16-byte boundary (nvCOMP's input alignment), after a table
    of 4 + 8 * k bytes padded to 16.
    """
    (k,) = struct.unpack_from("<I", host, 0)
    return list(struct.unpack_from(f"<{k}Q", host, 4))


def batch_restore() -> bool:
    """Restore a pass's prefetched documents in bounded batches (default on)."""
    return _env("QUAIL_KV_BATCH_RESTORE") != "0"


def _releasable_cuda_bytes(torch):
    """Completely inactive allocator segments, excluding split and active blocks.

    The persistent connector keeps the PyTorch allocator warm. Driver free bytes
    alone can shrink to zero after a few requests with no change in live tensors.
    """
    try:
        stats = torch.cuda.memory_stats()
        reserved = int(stats["reserved_bytes.all.current"])
        active = int(stats["active_bytes.all.current"])
        split = int(stats["inactive_split_bytes.all.current"])
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return 0
    return max(0, reserved - active - split)


def _hbm_transfer_budget(
    torch, held_upload: int = 0, *, persistent=False, telemetry=None
) -> tuple[int, int]:
    """Partition free GPU HBM into (compute_reserve, transfer_budget) without magic GB.

    Reserves at least 6% of total GPU HBM (or 45% of currently free HBM) for
    forward-pass activations and cuBLAS/FlashInfer workspaces so restore-stream
    allocations never force cross-stream `sync_all_streams` stalls.
    """
    try:
        free_hbm, total_hbm = torch.cuda.mem_get_info()
    except Exception:
        return 0, 0
    cached = _releasable_cuda_bytes(torch) if persistent else 0
    pool_free = min(int(total_hbm), int(free_hbm) + int(held_upload) + cached)
    compute_reserve = max(int(0.06 * total_hbm), int(0.45 * pool_free))
    transfer_budget = max(0, pool_free - compute_reserve)
    if telemetry is not None:
        telemetry.update(
            driver_free_bytes=int(free_hbm),
            allocator_releasable_bytes=cached,
            prior_upload_bytes=held_upload,
            reserve_bytes=compute_reserve,
            transfer_bytes=transfer_budget,
        )
    return compute_reserve, transfer_budget


def restore_batch_bounds(
    torch=None,
    *,
    stage_bytes: int = 0,
    gpu_rem_s: float = 0.0,
    preuploaded: bool = False,
    max_document_bytes: int = 0,
    queued_bytes: int = 0,
) -> tuple[int, int]:
    """Analytical (min_tokens, max_payload_bytes) bounds for batched KV restores.

    Lower bound amortizes per-launch restore overhead against GPU decode rate.
    Upper bound combines:
    1. Closed-form EOQ batch size `sqrt(queued_bytes * c_launch / t_per_byte)`
       balancing launch amortization against sub-batch pipeline latency.
    2. Available HBM transfer workspace derived from `_hbm_transfer_budget()`.
    3. Active GPU pass overlap window weighted by H2D BW and SM contention ratio.
    """
    per_token_s = max(decode_us() * 1e-6, 1e-7)
    launch_s = max(restore_overhead_s(), 1e-4)
    min_tokens = max(1, int(math.ceil(restore_overhead_s() / per_token_s)))
    busy_token_s = per_token_s * restore_busy_ratio()
    b_per_token = max(1, kv_bytes_per_token())
    t_per_byte = (
        0.0 if preuploaded else 1.0 / max(pcie_h2d_bps(), 1e9)
    ) + busy_token_s / b_per_token
    overlap_s = max(float(gpu_rem_s or 0.0), pass_host_s() or 0.015)
    overlap_bytes = int(overlap_s / max(t_per_byte, 1e-12))
    # Compressed + decompressed plane factor: ~1.9x raw payload (0.9x if preuploaded)
    ws_factor = 0.9 if preuploaded else 1.9
    hbm_cap = 512 << 20
    if (
        torch is not None
        and hasattr(torch, "cuda")
        and callable(getattr(torch.cuda, "is_available", None))
        and torch.cuda.is_available()
    ):
        _, transfer_budget = _hbm_transfer_budget(torch)
        if transfer_budget > 0:
            hbm_cap = max(64 << 20, int(transfer_budget / ws_factor))
    batch_total = max(int(queued_bytes or 0), int(stage_bytes or 0), 256 << 20)
    eoq_bytes = int(math.sqrt(batch_total * launch_s / max(t_per_byte, 1e-12)))
    caps = [hbm_cap, overlap_bytes, max(64 << 20, eoq_bytes)]
    if stage_bytes and stage_bytes > 0:
        caps.append(int(stage_bytes))
    floor = max(64 << 20, int(max_document_bytes or 0))
    max_bytes = max(floor, min(caps))
    return min_tokens, max_bytes


def fused_scatter() -> bool:
    """Join bf16z's planes into the arena in one kernel (QUAIL_KV_FUSED_SCATTER=0: off).

    Bit-identical to stacking the planes and index_copy_ing them, with two fewer
    passes over the KV in HBM; with the high-priority restore stream it took the GPU's
    idle time of IMDB-1 from 2.26 s to 0.59 s and SALES-1 from 1.29 s to 0.47 s.
    """
    return _env("QUAIL_KV_FUSED_SCATTER") != "0"


def decode_planes(t, g, ext, pieces):
    """The (low, high) byte planes of a bf16z payload on the GPU, sync-free.

    Args:
        t: The torch module.
        g: The payload bytes after the header, on the GPU.
        ext: (high-plane bytes, low-plane bytes).
        pieces: Compressed piece lengths of the high plane.
    """
    hi_bytes, lo_bytes = ext
    offset = _pad16(4 + 8 * len(pieces))
    nv, c = _nvcomp_codec(t)
    hi = t.empty(lo_bytes, dtype=t.uint8, device=g.device)
    at = 0
    for n in pieces:
        size = min(PIECE_BYTES, lo_bytes - at)
        c.decode(nv.as_array(g[offset : offset + n]),
                 decompression_config=_decompress_config(c, size),
                 out=hi[at : at + size])
        at += size
        offset += _pad16(n)
    return g[hi_bytes : hi_bytes + lo_bytes], hi


def decode(t, g, cid, L, H, D, P, ext=(0, 0), pieces=None, piece_bytes=None):
    """Decode a payload (uint8 tensor, CPU or GPU) to bf16 [L, 2, P, H, D].

    Args:
        t: The torch module.
        g: The payload bytes after the header.
        cid: The codec id (CODECS).
        L: Layers.
        H: KV heads.
        D: Head dim.
        P: Prefix tokens.
        ext: (high-plane bytes, low-plane bytes) of a bf16z/bf16zc payload.
        pieces: Compressed piece lengths of a bf16z/bf16zc payload; read from `g`
            if None.
        piece_bytes: Optional uncompressed piece size (defaults to PIECE_BYTES).
    """
    p_bytes = PIECE_BYTES if piece_bytes is None else int(piece_bytes)
    if cid == CODECS["bf16"]:
        if ext and ext[0] == 1:
            return (
                g.view(t.bfloat16)
                .view(P, L, 2, H, D)
                .permute(1, 2, 0, 3, 4)
            )
        return g.view(t.bfloat16).view(L, 2, P, H, D)
    if cid in PIECE_TABLE_CODECS:
        hi_bytes, lo_bytes = ext
        if pieces is None:
            pieces = piece_table(g[: 4 + 8 * 4096].cpu().numpy().tobytes())
        offset = _pad16(4 + 8 * len(pieces))
        lo = g[hi_bytes : hi_bytes + lo_bytes]
        if cid in GPU_ANS_CODECS:
            nv, c = _nvcomp_codec(t)
            is_e8 = cid == CODECS["bf16e8"]
            if sync_free():
                hi = t.empty(lo_bytes, dtype=t.uint8, device=g.device)
                at = 0
                for n in pieces:
                    size = min(p_bytes, lo_bytes - at)
                    c.decode(nv.as_array(g[offset : offset + n]),
                             decompression_config=_decompress_config(c, size),
                             out=hi[at : at + size])
                    at += size
                    offset += _pad16(n)
                if is_e8:
                    lo_b = ((lo & 0x7F) | ((hi & 1) << 7)).to(t.uint8)
                    hi_b = ((lo & 0x80) | (hi >> 1)).to(t.uint8)
                    return t.stack((lo_b, hi_b), dim=-1).view(t.bfloat16).view(L, 2, P, H, D)
                return (
                    t.stack((lo, hi), dim=-1).view(t.bfloat16).view(L, 2, P, H, D)
                )
            arrays = []
            for n in pieces:
                arrays.append(c.decode(nv.as_array(g[offset : offset + n])))
                offset += _pad16(n)
            hi = t.cat([t.from_dlpack(a).view(t.uint8).flatten() for a in arrays])[:lo_bytes]
            # `arrays` stays referenced until the stack below is queued
            if is_e8:
                lo_b = ((lo & 0x7F) | ((hi & 1) << 7)).to(t.uint8)
                hi_b = ((lo & 0x80) | (hi >> 1)).to(t.uint8)
                return t.stack((lo_b, hi_b), dim=-1).view(t.bfloat16).view(L, 2, P, H, D)
            return (
                t.stack((lo, hi), dim=-1)
                .view(t.bfloat16)
                .view(L, 2, P, H, D)
            )
        import numpy as np
        from lore.core.kv_cpu_fast import get_zstandard_compat
        zstandard = get_zstandard_compat()

        host = g.cpu().numpy()
        z = zstandard.ZstdDecompressor()
        parts = []
        for n in pieces:
            parts.append(
                np.frombuffer(
                    z.decompress(host[offset : offset + n].tobytes()), dtype=np.uint8
                )
            )
            offset += _pad16(n)
        out = np.empty((lo_bytes, 2), dtype=np.uint8)
        out[:, 0] = host[hi_bytes : hi_bytes + lo_bytes]
        out[:, 1] = np.concatenate(parts)
        return t.from_numpy(out).view(t.bfloat16).view(L, 2, P, H, D).to(g.device)
    if cid == CODECS["fp8"]:
        q_bytes = L * 2 * P * H * D
        q = g[:q_bytes].view(t.float8_e4m3fn).view(L, 2, P, H, D)
        s = g[q_bytes:].view(t.bfloat16).view(L, 2, P, H, 1)
        return q.to(t.bfloat16) * s
    q_bytes = L * 2 * P * H * D // 2
    packed = g[:q_bytes].view(L, 2, P, H, D // 2)
    lo = (packed & 0x0F).to(t.int16) - 8
    hi = (packed >> 4).to(t.int16) - 8
    q = t.stack((lo, hi), dim=-1).view(L, 2, P, H, D // INT4_GROUP, INT4_GROUP)
    s = g[q_bytes:].view(t.bfloat16).view(L, 2, P, H, D // INT4_GROUP, 1)
    return (q.to(t.bfloat16) * s).view(L, 2, P, H, D)


_SHARED_RESTORE_STREAMS: dict[tuple[int, bool], object] = {}


def prior_compute_event(torch, stream, compute=None):
    """Fence recycled pages at their first write, leaving H2D and decode independent."""
    if stream is None:
        return None
    event = torch.cuda.Event(enable_timing=False)
    if compute is None:
        event.record()
    else:
        event.record(compute)
    return event


def restore_stream(torch, device):
    """Share one restore stream per CUDA device and priority across adapters."""
    if _env("QUAIL_KV_RESTORE_STREAM") == "0" or device.type != "cuda" or not _cuda_ready(torch):
        return None
    high = _env("QUAIL_KV_RESTORE_PRIORITY") != "0"
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(idx), high)
    if key not in _SHARED_RESTORE_STREAMS:
        with torch.cuda.device(idx):
            _SHARED_RESTORE_STREAMS[key] = torch.cuda.Stream(priority=-1 if high else 0)
    return _SHARED_RESTORE_STREAMS[key]



def _parse_qcol_doc_headers(
    host_np, base_off: int, L: int, total_lo: int, cid: int
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Parse L concatenated `QCOL2-Doc` layer high-plane headers in O(L)."""
    mv = host_np if isinstance(host_np, memoryview) else memoryview(host_np)
    lo_per_layer = total_lo // L
    p_cap = (1 << 20) if cid == CODECS["bf16zc"] else PIECE_BYTES
    src_offs: list[int] = []
    src_sizes: list[int] = []
    dst_offs: list[int] = []
    uncomp_sizes: list[int] = []
    cur = 0
    for l_idx in range(L):
        h_pos = base_off + cur
        k = int.from_bytes(mv[h_pos : h_pos + 4], "little")
        dst_base = l_idx * lo_per_layer
        if k == 1:
            b0 = int.from_bytes(mv[h_pos + 4 : h_pos + 12], "little")
            src_offs.append(cur + 16)
            src_sizes.append(b0)
            dst_offs.append(dst_base)
            uncomp_sizes.append(lo_per_layer)
            cur += 16 + _pad16(b0)
        else:
            p_lens = struct.unpack_from(
                f"<{k}Q", mv[h_pos + 4 : h_pos + 4 + 8 * k]
            )
            off_in_g = cur + _pad16(4 + 8 * k)
            done = 0
            for m in p_lens:
                sz = min(p_cap, lo_per_layer - done)
                src_offs.append(off_in_g)
                src_sizes.append(int(m))
                dst_offs.append(dst_base + done)
                uncomp_sizes.append(int(sz))
                done += sz
                off_in_g += _pad16(int(m))
            cur = off_in_g
    return src_offs, src_sizes, dst_offs, uncomp_sizes


def _decode_qcol_doc_cpu(
    t, g, cid: int, L: int, H: int, D: int, P: int, ext, parsed=None
):
    """CPU/fallback decoder for `MAGIC_QCOL_DOC` payloads (`bf16zc` or `bf16z`)."""
    import numpy as np

    total_hi, total_lo = ext
    host = g.cpu().numpy()
    if parsed is None:
        src_offs, src_sizes, dst_offs, uncomp_sizes = _parse_qcol_doc_headers(
            host, 0, L, total_lo, cid
        )
    else:
        src_offs, src_sizes, dst_offs, uncomp_sizes = parsed

    if cid == CODECS["bf16zc"]:
        from lore.core.kv_cpu_fast import get_zstandard_compat
        zstandard = get_zstandard_compat()

        z = zstandard.ZstdDecompressor()
        hi_np = np.empty(total_lo, dtype=np.uint8)
        for so, ss, do, us in zip(src_offs, src_sizes, dst_offs, uncomp_sizes):
            hi_np[do : do + us] = np.frombuffer(
                z.decompress(host[so : so + ss].tobytes()), dtype=np.uint8
            )
        out = np.empty((total_lo, 2), dtype=np.uint8)
        out[:, 0] = host[total_hi : total_hi + total_lo]
        out[:, 1] = hi_np
        return t.from_numpy(out).view(t.bfloat16).view(L, 2, P, H, D).to(g.device)

    dev = g.device
    nv, c = _nvcomp_codec(t)
    hi = t.empty(total_lo, dtype=t.uint8, device=dev)
    for so, ss, do, us in zip(src_offs, src_sizes, dst_offs, uncomp_sizes):
        c.decode(
            nv.as_array(g[so : so + ss]),
            decompression_config=_decompress_config(c, us),
            out=hi[do : do + us],
        )
    lo = g[total_hi : total_hi + total_lo]
    return t.stack((lo, hi), dim=-1).view(t.bfloat16).view(L, 2, P, H, D)


_ENCODE_PINNED = {}


def _host_bytes(t, gpu_u8) -> bytes:
    """Copy a 1-D uint8 tensor to host bytes through one reusable pinned buffer."""
    n = int(gpu_u8.numel())
    if n == 0 or not getattr(gpu_u8, "is_cuda", False):
        return gpu_u8.cpu().numpy().tobytes()
    buf = _ENCODE_PINNED.get("buf")
    if buf is None or buf.numel() < n:
        with t.inference_mode(False):
            buf = t.empty(max(n, 64 << 20), dtype=t.uint8, pin_memory=True)
        _ENCODE_PINNED["buf"] = buf
    dst = buf[:n]
    dst.copy_(gpu_u8, non_blocking=False)
    return dst.numpy().tobytes()


def encode(t, kv, name):
    """Encode bf16 KV [L, 2, P, H, D] on the GPU; returns (payload bytes, (hi, lo))."""
    L, _, P, H, D = kv.shape
    validate_bf16_kv(kv.dtype, name)
    if name in ("bf16z", "bf16zc", "bf16e8"):
        pairs = kv.contiguous().view(t.uint8).view(-1, 2)
        total_elems = int(pairs.shape[0])
        if name in ("bf16z", "bf16e8"):
            nv, c = _nvcomp_codec(t)
            blobs = []
            low_parts = []
            use_cuda_slice = not getattr(pairs, "is_cuda", False)
            for o in range(0, total_elems, PIECE_BYTES):
                p_slice = pairs[o : o + PIECE_BYTES]
                if use_cuda_slice:
                    p_slice = p_slice.to("cuda", non_blocking=False)
                if name == "bf16e8":
                    # 1-bit sign rotation: hi = full 8-bit exponent E[7:0], lo = S || M[6:0]
                    hi_c = ((p_slice[:, 1] << 1) | (p_slice[:, 0] >> 7)).contiguous()
                    lo_c = ((p_slice[:, 1] & 0x80) | (p_slice[:, 0] & 0x7F)).contiguous()
                else:
                    hi_c = p_slice[:, 1].contiguous()
                    lo_c = p_slice[:, 0].contiguous()
                arr = c.encode(nv.as_array(hi_c))
                n = int(arr.buffer_size)
                blobs.append(_host_bytes(t, t.from_dlpack(arr).view(t.uint8)[:n]))
                low_parts.append(_host_bytes(t, lo_c))
                del hi_c, lo_c, arr, p_slice
            table = struct.pack(f"<I{len(blobs)}Q", len(blobs), *(len(b) for b in blobs))
            high = b"".join(x.ljust(_pad16(len(x)), b"\0") for x in [table] + blobs)
            low = b"".join(low_parts)
            return high + low, (len(high), len(low))
        from lore.core.kv_cpu_fast import get_zstandard_compat
        zstandard = get_zstandard_compat()

        if name == "bf16e8":
            hi = ((pairs[:, 1] << 1) | (pairs[:, 0] >> 7)).contiguous()
            lo = ((pairs[:, 1] & 0x80) | (pairs[:, 0] & 0x7F)).contiguous()
        else:
            hi, lo = pairs[:, 1].contiguous(), pairs[:, 0].contiguous()
        z = zstandard.ZstdCompressor(level=1, threads=-1)
        host = hi.cpu().numpy()
        blobs = [
            z.compress(host[o : o + PIECE_BYTES].tobytes())
            for o in range(0, host.size, PIECE_BYTES)
        ]
        table = struct.pack(f"<I{len(blobs)}Q", len(blobs), *(len(b) for b in blobs))
        high = b"".join(x.ljust(_pad16(len(x)), b"\0") for x in [table] + blobs)
        low = _host_bytes(t, lo)
        return high + low, (len(high), len(low))
    if name == "int4":
        g = kv.float().view(L, 2, P, H, D // INT4_GROUP, INT4_GROUP)
        scale = (g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
        q = (t.round(g / scale).clamp(-8, 7) + 8).to(t.uint8).view(L, 2, P, H, D)
        packed = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()
        return (
            packed.cpu().numpy().tobytes()
            + scale.to(t.bfloat16).contiguous().view(t.uint8).cpu().numpy().tobytes()
        ), (0, 0)
    if name == "fp8":
        amax = kv.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-6)
        scale = amax / 448.0
        q = (kv.float() / scale).to(t.float8_e4m3fn)
        return (
            q.contiguous().view(t.uint8).cpu().numpy().tobytes()
            + scale.to(t.bfloat16).contiguous().view(t.uint8).cpu().numpy().tobytes()
        ), (0, 0)
    return kv.contiguous().view(t.uint8).cpu().numpy().tobytes(), (0, 0)


# ---------------------------------------------------------------- prefetch
_POOL = {}
_POOL_LOCK = threading.Lock()
_UPLOAD = {}
_UPLOAD_LOCK = threading.Lock()
_ALIGN = 4096  # byte ranges of the pinned buffer start at page boundaries
DIRECT_ALIGN = 4096  # O_DIRECT buffers and lengths: the device's block size or more
DIRECT_PIECE = 16 << 20  # a direct read reports progress every 16 MiB


def release_upload_buffer() -> None:
    """Release static device upload and HBM slab caches before an arena resize."""
    with _UPLOAD_LOCK:
        idle_devs = [
            k[1]
            for k, v in list(_UPLOAD.items())
            if isinstance(k, tuple) and len(k) == 2 and k[0] == "buffer"
            and _UPLOAD.get(("owner", k[1])) is None
        ]
        for dev_i in idle_devs:
            _UPLOAD.pop(("buffer", dev_i), None)
            _UPLOAD.pop(("stream", dev_i), None)
            _UPLOAD.pop(("owner", dev_i), None)
        if _UPLOAD.get("owner") is None:
            _UPLOAD.pop("buffer", None)
            _UPLOAD.pop("stream", None)
            _UPLOAD.pop("owner", None)
    try:
        from lore.core import kv_columnar

        kv_columnar.clear_hbm_slab_cache()
    except Exception:
        pass


def _cuda_ready(torch) -> bool:
    cuda = getattr(torch, "cuda", None)
    fn = getattr(cuda, "is_available", None)
    return bool(callable(fn) and fn())


def _graph_lock():
    from lore.core.types import get_graph_lock
    GRAPH_LOCK = get_graph_lock()

    return GRAPH_LOCK


class DeviceUploadPool:
    """Fixed byte-range staging pool on GPU HBM for off-thread H2D KV uploads."""

    def __init__(self, buffer, stream):
        self.buffer = buffer
        self.stream = stream
        self.device = buffer.device
        self.capacity = int(buffer.numel())
        self.spans = [(0, self.capacity)]
        self.held = {}
        self.slots = {}
        self.next_id = 0

    def fits(self, size: int) -> bool:
        return 0 < size <= self.capacity

    def take(self, size: int):
        need = -(-size // _ALIGN) * _ALIGN
        for i, (offset, length) in enumerate(self.spans):
            if length >= need:
                if length == need:
                    del self.spans[i]
                else:
                    self.spans[i] = (offset + need, length - need)
                slot = self.next_id
                self.next_id += 1
                self.held[slot] = (offset, need)
                self.slots[slot] = self.buffer[offset : offset + size]
                return slot
        return None

    def give(self, slot) -> None:
        if slot not in self.held:
            return
        offset, need = self.held.pop(slot)
        self.slots.pop(slot, None)
        spans = sorted(self.spans + [(offset, need)])
        merged = [spans[0]]
        for start, length in spans[1:]:
            previous, size = merged[-1]
            if previous + size == start:
                merged[-1] = (previous, size + length)
            else:
                merged.append((start, length))
        self.spans = merged


def overlap_enabled():
    return kv_overlap.mode() in kv_overlap.MODES


def _staging_size(budget, sizes, persistent=False, source=None):
    limit = _env("QUAIL_KV_UPLOAD_GB")
    if limit is not None:
        return max(0, int(float(limit) * 1e9))
    if persistent and getattr(source, "staging_sizes", ()):
        sizes = [*sizes, *source.staging_sizes]
    return kv_overlap.upload_bytes(sizes, budget)


def _persistent_pinned_floor(source):
    """A one-request first wave should not size every later pair of reads."""
    floor = host_pinned_ceiling()
    largest = getattr(source, "staging_sizes", ())
    if len(largest) < 2:
        return floor
    # Use the same RAM guard and allocation granularity as optimal_pinned_bytes.
    unit = 64 << 20
    pair = sum(kv_overlap.aligned(size) for size in largest[:2])
    _, available = host_memory_info()
    cap = int(0.30 * available) // unit * unit
    return max(floor, min(cap, ((pair + unit - 1) // unit) * unit))


def _profiled_drives(source, model, names):
    """Use the physical target of each symlink only for calibrated local stores."""
    rates = model.get("device_Bps")
    if not rates or not names or not isinstance(source, LocalSource) or source.emulated:
        return {}
    jobs = {}
    for i, name in names.items():
        path = source._segments[name][0] if name in source._segments else name
        device = str(os.stat(path).st_dev)
        if device not in rates or rates[device] <= 0:
            return {}
        jobs[i] = (device, source.size(name) / rates[device])
    return jobs


def overlap_window(
    torch,
    engine,
    sizes,
    model,
    chunk,
    *,
    source=None,
    prefetcher=None,
    initial_io_s=0.0,
    tier_jobs=None,
    pending_costs=None,
    pending_suffixes=None,
    suffix_tokens=(),
    local_names=None,
):
    """Use allocated capacities when available, otherwise price the upcoming pool."""
    persistent = engine == "vllm"
    if prefetcher is not None and not prefetcher.closed:
        pinned = prefetcher.pool.capacity
        device = prefetcher.upload_capacity
    else:
        peak = max(sizes, default=0)
        device = 0
        if _cuda_ready(torch):
            index = torch.cuda.current_device()
            old = _UPLOAD.get(("buffer", index))
            held = int(old.numel()) if old is not None else 0
            _, budget = _hbm_transfer_budget(torch, held, persistent=persistent)
            want = _staging_size(budget, sizes, persistent, source)
            if want >= (64 << 20) and want + (64 << 20) <= budget:
                device = want
        if _env("QUAIL_KV_PINNED_GB") is not None:
            pinned = int(float(_env("QUAIL_KV_PINNED_GB")) * 1e9)
        else:
            pinned = optimal_pinned_bytes(
                torch,
                model=model,
                max_file_bytes=peak,
                mean_file_bytes=int(sum(sizes) / max(len(sizes), 1)),
                total_plan_bytes=sum(sizes),
                upload_bytes=device,
            )
            if persistent:
                pinned = max(pinned, _persistent_pinned_floor(source))
    bps = max(1.0, planned_bps(model))
    drives = _profiled_drives(source, model, local_names) if persistent and not tier_jobs else {}
    return kv_overlap.Window(
        engine,
        pinned,
        device,
        bps,
        max(pcie_h2d_bps(), 1e9),
        max(1, int(chunk or 8192)),
        pass_host_s() or 0.0,
        float(model.get("file_alpha_s", 0.0)),
        kv_overlap.mode() == "auto",
        max(0.0, initial_io_s),
        tier_jobs=drives or tier_jobs,
        local_readers=(getattr(prefetcher, "num_readers", model.get("readers", 2)) if drives else 0),
        suffix_tokens=suffix_tokens,
        pending=(prefetcher.pending_reads(pending_costs, drives=bool(drives), suffixes=pending_suffixes)
                 if persistent and pending_costs and prefetcher is not None and not prefetcher.closed
                 else ()),
        landed=engine == "quail" and not _env("QUAIL_KV_TDEC_US"),
    )


def overlap_tiers(sizes, tiers, models, assignment):
    """Preserve the existing placement, using the source tier for additional reads."""
    if not models:
        return None
    jobs = {}
    for a, size in sizes.items():
        tier = assignment.get(a, tiers[a])
        jobs[a] = (tier, tier_read_seconds(models[tier], size))
    return jobs


def _ensure_upload_pool(torch, max_needed_bytes: int, owner=None, *, sizes=None, source=None):
    """Allocate or reuse one static HBM upload buffer per CUDA device within free-VRAM bounds."""
    if not _cuda_ready(torch) or _env("QUAIL_KV_UPLOAD_GB") == "0":
        return None
    cur_fn = getattr(getattr(torch, "cuda", None), "current_device", None)
    dev_idx = int(cur_fn()) if callable(cur_fn) else 0
    buf_k = ("buffer", dev_idx)
    str_k = ("stream", dev_idx)
    own_k = ("owner", dev_idx)

    def _clear_dev() -> None:
        _UPLOAD.pop(buf_k, None)
        _UPLOAD.pop(str_k, None)
        _UPLOAD.pop(own_k, None)

    with _UPLOAD_LOCK:
        if owner is not None and _UPLOAD.get(own_k) not in (None, owner):
            return None
        buf = _UPLOAD.get(buf_k)
        held = int(buf.numel()) if buf is not None else 0
        compute_reserve, transfer_budget = _hbm_transfer_budget(
            torch,
            held_upload=held,
            persistent=not max_needed_bytes,
            telemetry=getattr(owner, "hbm_budget", None),
        )
        if compute_reserve <= 0:
            if buf is not None:
                _clear_dev()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return None
        want = _staging_size(
            transfer_budget, sizes or [max_needed_bytes], not max_needed_bytes, source
        )
        if want < (64 << 20) or transfer_budget - want < (64 << 20):
            if buf is not None:
                _clear_dev()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return None
        dev_str = f"cuda:{dev_idx}"
        if buf is None or held < want or held + (64 << 20) > transfer_budget:
            alloc = want
            _clear_dev()
            del buf
            try:
                with torch.inference_mode(False):
                    _UPLOAD[buf_k] = torch.empty(
                        alloc, dtype=torch.uint8, device=dev_str
                    )
                _UPLOAD[str_k] = torch.cuda.Stream(device=dev_str, priority=-1)
            except Exception:
                try:
                    torch.cuda.empty_cache()
                    with torch.inference_mode(False):
                        _UPLOAD[buf_k] = torch.empty(
                            want, dtype=torch.uint8, device=dev_str
                        )
                    _UPLOAD[str_k] = torch.cuda.Stream(device=dev_str, priority=-1)
                except Exception:
                    _clear_dev()
                    return None
        if owner is not None:
            _UPLOAD[own_k] = owner
        return DeviceUploadPool(_UPLOAD[buf_k][:want], _UPLOAD[str_k])


def _release_upload_owner(owner) -> None:
    with _UPLOAD_LOCK:
        for k, val in list(_UPLOAD.items()):
            if val is owner and (k == "owner" or (isinstance(k, tuple) and k[0] == "owner")):
                _UPLOAD[k] = None


def _pool_key(base_key: str):
    if threading.current_thread() is threading.main_thread():
        return base_key
    return (base_key, threading.get_ident())


def slot_pool(torch):
    """Pinned host slots shared by every executor of this worker; allocated once."""
    key = _pool_key("slots")
    with _POOL_LOCK:
        if key not in _POOL:
            n = int(lore_env("QUAIL_KV_SLOTS", "8"))
            size = int(float(lore_env("QUAIL_KV_SLOT_GB", "3.7")) * 1e9)
            pin = _cuda_ready(torch)
            _POOL[key] = [
                torch.empty(size, dtype=torch.uint8, pin_memory=pin) for _ in range(n)
            ]
        return _POOL[key]


def pinned_buffer(torch, size, owner=None):
    """One pinned host buffer per worker thread; returns a zero-copy view of `size` bytes.

    If another active Prefetcher on the same thread owns the shared buffer, allocates
    an isolated buffer so concurrent prefetchers never alias offset 0.
    """
    pin = _cuda_ready(torch)
    buf_key = _pool_key("buffer")
    own_key = _pool_key("owner")
    with _POOL_LOCK:
        if owner is not None and _POOL.get(own_key) not in (None, owner):
            return torch.empty(size, dtype=torch.uint8, pin_memory=pin)
        buf = _POOL.get(buf_key)
        if buf is None or buf.numel() < size:
            # Release any prior buffer first so reallocating never doubles pinned RAM.
            _POOL.pop(buf_key, None)
            buf = None
            if _env("QUAIL_KV_PINNED_GB") is not None:
                alloc = size
            else:
                ceil_b = host_pinned_ceiling()
                grow_b = max(size + (size >> 2), min(4 << 30, ceil_b))
                alloc = max(size, min(ceil_b, grow_b))
            _POOL[buf_key] = torch.empty(alloc, dtype=torch.uint8, pin_memory=pin)
            buf = _POOL[buf_key]
        if owner is not None:
            _POOL[own_key] = owner
        return buf[:size]


def _release_pool_owner(owner) -> None:
    own_key = _pool_key("owner")
    with _POOL_LOCK:
        if _POOL.get(own_key) is owner:
            _POOL[own_key] = None


class PinnedPool:
    """The pinned host memory read files wait in until the GPU restores them.

    By default one byte-range buffer sized analytically by `optimal_pinned_bytes()`
    from host RAM limits, storage bandwidth-delay product, and GPU pass duration
    (QUAIL_KV_PINNED_GB overrides). QUAIL_KV_POOL=slots selects fixed slots.
    """

    def __init__(
        self,
        torch,
        *,
        model=None,
        max_file_bytes: int = 0,
        mean_file_bytes: int = 0,
        total_plan_bytes: int = 0,
        upload_bytes: int = 0,
        owner=None,
        min_bytes: int = 0,
    ):
        gb = _env("QUAIL_KV_PINNED_GB")
        self.ranges = _env("QUAIL_KV_POOL") != "slots"
        self.held = {}  # id -> (offset, size) of a byte range
        self._refs = {}  # id -> refcount (supports zero-blocking off-path SSD copy)
        self.next_id = 0
        self._aliases = {}
        self._next_alias = -1
        # Live records are already owned by a reader, DMA or cache writer.
        # Only idle records can consume space that would otherwise be free.
        self.parents = {}
        self._parent_slots = {}
        # Oldest first within each tier. Pending demand outranks fan-out.
        self._idle = [{} for _ in range(4)]
        self._demand = collections.Counter()
        self.branch_names = frozenset()
        self._idle_bytes = 0
        self.parent_reuse = collections.Counter()
        if self.ranges:
            if gb is not None:
                size = int(float(gb) * 1e9)
            else:
                size = max(
                    min_bytes,
                    optimal_pinned_bytes(
                        torch,
                        model=model,
                        max_file_bytes=max_file_bytes,
                        mean_file_bytes=mean_file_bytes,
                        total_plan_bytes=total_plan_bytes,
                        upload_bytes=upload_bytes,
                    ),
                )
            self.buffer = (
                pinned_buffer(torch, size)
                if owner is None
                else pinned_buffer(torch, size, owner=owner)
            )
            self.capacity = self.buffer.numel()
            self.spans = [(0, self.capacity)]  # free (offset, size), by offset
            self.slots = {}
        else:
            self.slots = dict(enumerate(slot_pool(torch)))
            self.free = list(self.slots)
            self.capacity = sum(t.numel() for t in self.slots.values())
            self.largest = max((t.numel() for t in self.slots.values()), default=0)

    def fits(self, size):
        """Whether a file of size bytes can ever be held."""
        return size <= (self.capacity if self.ranges else self.largest)

    def take(self, size, *, protect_pending=False):
        """Allocate a slot. Optional staging cannot displace a pending parent."""
        slot = self._allocate(size)
        if slot is not None or not self._idle_bytes or not self.fits(size):
            return slot
        # Do not discard a single record unless this allocation can progress.
        victims = self._reclaimable(size) if self.ranges else [self._oldest()]
        if not victims:
            return None
        if protect_pending and any(self._parent_slots[v] in self._demand for v in victims):
            return None
        for victim in victims:
            self._drop_idle(victim, "pressure")
        return self._allocate(size)

    def _aligned(self, size):
        # Only starts require alignment. The pool may end mid-page.
        return min(self.capacity, -(-size // _ALIGN) * _ALIGN)

    def _reclaimable(self, size):
        """Find a contiguous window of free and idle bytes, never crossing a live slot."""
        need = self._aligned(size)
        if self.free_bytes() < need:
            return ()
        # Scan both ends once after ordering by offset. Minimize discarded
        # bytes in the most valuable tier first. Free spans cost nothing.
        spans = [(offset, n, None, 0) for offset, n in self.spans]
        for tier, idle in enumerate(self._idle):
            spans.extend((*self.held[slot], slot, tier) for slot in idle)
        spans.sort()
        best = None
        left = end = 0
        cost = [0] * len(self._idle)
        for right, (offset, n, slot, tier) in enumerate(spans):
            if offset != end:
                left = right
                cost = [0] * len(self._idle)
            end = offset + n
            if slot is not None:
                cost[tier] += n
            while left <= right and end - spans[left][0] >= need:
                score = tuple(reversed(cost))
                if best is None or score < best[0]:
                    best = (score, left, right)
                _, length, old, level = spans[left]
                if old is not None:
                    cost[level] -= length
                left += 1
        if best is None:
            return ()
        return [s for _, _, s, _ in spans[best[1] : best[2] + 1] if s is not None]

    def _allocate(self, size):
        if not self.ranges:
            if not self.free:
                return None
            slot = self.free.pop()
            self._refs[slot] = 1
            return slot
        if size > self.capacity:
            return None
        need = self._aligned(size)
        for i, (offset, length) in enumerate(self.spans):
            if length >= need:
                if length == need:
                    del self.spans[i]
                else:
                    self.spans[i] = (offset + need, length - need)
                slot = self.next_id
                self.next_id += 1
                self.held[slot] = (offset, need)
                self.slots[slot] = self.buffer[offset : offset + need]
                self._refs[slot] = 1
                return slot
        return None

    def remember_parent(self, name, slot, hdr, n):
        """Index immutable bytes without extending the lifetime of a live slot."""
        if name not in self.parents:
            self.parents[name] = (slot, hdr, n)
            self._parent_slots[slot] = name

    def _tier(self, name):
        return 2 * (name in self._demand) + (name in self.branch_names)

    def adjust_demand(self, name, delta, links):
        """Track active subtrees, not copies of every root-to-leaf path.

        Each child contributes one reference while its subtree has any
        unconsumed plan entries. Stop at the first unchanged ancestor.
        """
        while name is not None:
            before = self._tier(name)
            self._demand[name] += delta
            if not self._demand[name]:
                del self._demand[name]
            after = self._tier(name)
            if before == after:
                break
            item = self.parents.get(name)
            if item and item[0] in self._idle[before]:
                slot = item[0]
                self._idle[after][slot] = self._idle[before].pop(slot)
            name = links.get(name)

    def _oldest(self):
        return next(next(iter(queue)) for queue in self._idle if queue)

    def _drop_idle(self, slot, reason=None):
        name = self._parent_slots.pop(slot)
        self._idle_bytes -= self._idle[self._tier(name)].pop(slot)
        del self.parents[name]
        if reason:
            self.parent_reuse["evicted"] += 1
            self.parent_reuse["evicted_" + reason] += 1
            if name in self._demand:
                self.parent_reuse["evicted_pending"] += 1
        self.give(slot)

    def clear_parents(self):
        while self._idle_bytes:
            self._drop_idle(self._oldest())
        self._demand.clear()
        self.parents.clear()
        self._parent_slots.clear()

    def alias(self, slot):
        """An independent release handle for one more DMA from immutable bytes."""
        assert slot in self._refs and slot >= 0
        alias = self._next_alias
        self._next_alias -= 1
        # Transfer an idle reference or add one to a live reader. In both
        # cases the completion event belongs to the new alias alone.
        idle = self._idle[self._tier(self._parent_slots.get(slot))]
        if slot in idle:
            self._idle_bytes -= idle.pop(slot)
        else:
            self.retain(slot)
        self._aliases[alias] = slot
        self.slots[alias] = self.slots[slot]
        self._refs[alias] = 1
        return alias

    def retain(self, slot):
        """Increment reference count of a held pinned slot."""
        if slot in self._refs:
            self._refs[slot] += 1

    def give(self, slot):
        """Decrement refcount and return a slot's memory once all owners release it."""
        ref = self._refs.get(slot, 1) - 1
        if ref > 0:
            self._refs[slot] = ref
            return
        if slot in self._parent_slots:
            held = self.slots[slot].numel()
            # Match the batched restore hold cap of half the pool. Any
            # allocation (including a coalesced GET) can reclaim idle bytes.
            if held <= self.capacity // 2:
                self._idle[self._tier(self._parent_slots[slot])][slot] = held
                self._idle_bytes += held
                while self._idle_bytes > self.capacity // 2:
                    self._drop_idle(self._oldest(), "budget")
                self.parent_reuse["peak_pinned_bytes"] = max(
                    self._idle_bytes, self.parent_reuse["peak_pinned_bytes"]
                )
                return
            del self.parents[self._parent_slots.pop(slot)]
        self._refs.pop(slot, None)
        if slot < 0:
            del self.slots[slot]
            self.give(self._aliases.pop(slot))
            return
        if not self.ranges:
            self.free.append(slot)
            return
        offset, need = self.held.pop(slot)
        del self.slots[slot]
        spans = sorted(self.spans + [(offset, need)])
        merged = [spans[0]]
        for start, length in spans[1:]:
            previous, size = merged[-1]
            if previous + size == start:
                merged[-1] = (previous, size + length)
            else:
                merged.append((start, length))
        self.spans = merged

    def free_bytes(self):
        if not self.ranges:
            return self._idle_bytes + sum(self.slots[s].numel() for s in self.free)
        return self._idle_bytes + sum(n for _, n in self.spans)


_ACTIVE_PREFETCH_LOCK = threading.Lock()
_ACTIVE_PREFETCHERS: set[Prefetcher] = set()


def active_prefetch() -> bool:
    """Whether any KV prefetcher currently has pending background I/O or H2D upload."""
    with _ACTIVE_PREFETCH_LOCK:
        pfs = tuple(_ACTIVE_PREFETCHERS)
    return any(pf.has_pending_io() for pf in pfs)


def parent_record_links(index, leaves=None):
    """Physical child -> parent. Include leaves hidden by an aligned digest."""
    links = {}
    for records in (index, leaves or {}):
        for child in records.values():
            parent = index.get(child[-1])
            if parent and parent[0] != child[0] and parent[1] < parent[2] == child[1] < child[2]:
                links[child[0]] = parent[0]
    return links


def parent_record_counts(index):
    return collections.Counter(parent_record_links(index).values())


class Prefetcher:
    """Reads stored KV in admission order into pinned slots on background threads."""

    def __init__(
        self,
        torch,
        plan,
        source,
        planned=None,
        limits=None,
        persistent: bool = False,
        keep_alive: bool = False,
        parent_names=(),
        parent_links=None,
    ):
        """Start reading.

        Args:
            torch: The torch module.
            plan: (anchor, name) pairs in the order the anchors will be admitted.
            source: The LocalSource or S3Source that holds the names.
            planned: How many leading plan entries are planned loads; the rest are
                opportunistic and start only after every planned read finished, so they
                never take bandwidth from a planned load. All entries are planned if
                None.
            limits: Anchor -> bytes to read from the start of its file (the first
                chunks of a chunked file); the whole file if absent.
            persistent: Keep reader threads alive after draining `plan` so later
                waves can append reads without aliasing shared buffers.
            keep_alive: Keep reader threads alive until `release_keep_alive()` is
                called (e.g. awaiting an online selectivity/limit replan).
            parent_links: Physical child-to-parent edges for pending reuse hints.
            parent_names: Eligible parents when no edge index is available.
        """
        self.limits = dict(limits or {})  # anchor -> bytes of its file to read
        self.persistent = bool(persistent)
        self._keep_alive = bool(keep_alive)
        self.plan = list(plan)
        self._order_index = {a: idx for idx, (a, _) in enumerate(self.plan)}
        self.names = dict(self.plan)
        self.planned = len(self.plan) if planned is None else planned
        self._slab_entries: dict[str, list[tuple[int, int, int, int, str]]] = {}
        raw_for_slab = source.base if isinstance(source, LMCacheSource) else source
        rem_for_slab = getattr(raw_for_slab, "remote", raw_for_slab)
        if isinstance(rem_for_slab, S3Source) and getattr(rem_for_slab, "slabs", None):
            for idx_p, (a_p, nm_p) in enumerate(self.plan):
                si = rem_for_slab.slabs.get(nm_p)
                if si is not None:
                    self._slab_entries.setdefault(si[0], []).append(
                        (int(si[1]), int(si[2]), idx_p, a_p, nm_p)
                    )
            for lst in self._slab_entries.values():
                lst.sort(key=lambda x: x[0])
        self.inflight = set()
        self.reading = set()  # anchors a reader is reading now, planned or not
        self._pending_ssd_copies = 0
        self.close_wait_s = 0.0
        self.source = source
        self.cv = threading.Condition()
        self.busy = {}  # slot -> CUDA event that releases it
        self.space_waiters = 0  # readers waiting for pinned memory now
        # (start, end) spans in which every reader waited for pinned memory: the GPU,
        # not the store, held the reads back, so the read rate leaves them out
        self.blocked = []
        self.blocked_since = None
        self.ready = {}  # anchor -> (slot, header tuple, payload bytes)
        self.next = 0
        self._s3_cursor = 0
        self._ssd_cursor = 0
        self._s3_evict_epoch = -1
        self._ssd_write_epoch = -1
        self._started = set()  # anchors already picked by a reader thread
        self._tier_recent = {}  # tier -> list[(t, bytes)] for per-tier Goodput
        self.read_s = 0.0
        self.slot_wait_s = 0.0  # reader time blocked on a free pinned slot
        self.closed = False
        self.error = None
        self.claimed = set()  # anchors the GPU took for prefill; not read
        self.wasted = 0  # files read but never used
        self.cancelled_reads = 0  # reads stopped once the GPU took the document
        self.decode_cpu = lore_env("QUAIL_KV_DECODE", "gpu") == "cpu"
        self.decode_s = 0.0
        self.first_ready_s = None
        self.last_ready_at = None
        self.started = time.perf_counter()
        rate = _env("QUAIL_KV_EMULATE_GBPS")
        self.rate = None if rate is None else float(rate) * 1e9
        self.bucket = time.perf_counter()
        # QUAIL_KV_EMULATE_STALL with an emulated rate: no read of this prefetcher
        # delivers a byte in the window; a read that would overlap it starts after it
        stall = _env("QUAIL_KV_EMULATE_STALL") if self.rate is not None else None
        self.stall = None
        if stall:
            begin, length = (float(x) for x in stall.split(":"))
            self.stall = (self.bucket + begin, self.bucket + begin + length)
        self.progress = {}  # name -> bytes read
        self.read_bytes = 0
        self.read_tokens = 0  # physical prefetch completions, excluding retained parents
        self.last_bytes_at = None
        self.recent = []  # (time, bytes) of finished chunks, for the read rate
        self.slot_waited_at = None  # when a reader last waited for a free slot
        self.tier_span = {}  # tier -> [first read start, last read end, bytes]
        raw_source = source.base if isinstance(source, LMCacheSource) else source
        remote = getattr(raw_source, "remote", raw_source)
        self.model = read_model(
            remote.root
            if isinstance(remote, LocalSource)
            else getattr(remote, "url", f"s3://{remote.bucket}/{getattr(remote, 'prefix', '')}".rstrip("/"))
        )
        if self.rate is None:
            source.on_bytes = self._on_bytes
        self.torch = torch
        self.uploaded = {}  # anchor -> (dslot, hdr, payload_bytes, pieces, h2d_event)
        self.upload_busy = {}  # dslot -> CUDA event releasing device staging
        self.uploaded_documents = 0
        self.hbm_budget = {}
        self.read_intervals = []
        self.read_trace = []
        self._uploading = 0
        sample_sizes = []
        for a, name in self.plan[:64]:
            try:
                sample_sizes.append(self._bytes(a, name))
            except Exception:
                continue
        max_plan_bytes = max(sample_sizes, default=0)
        self.max_file_bytes = max_plan_bytes
        mean_plan_bytes = (
            int(sum(sample_sizes) / len(sample_sizes)) if sample_sizes else 0
        )
        total_plan_bytes = 0
        if self.planned > 0:
            if self.planned <= len(sample_sizes):
                total_plan_bytes = sum(sample_sizes[: self.planned])
            else:
                total_plan_bytes = mean_plan_bytes * self.planned
        self.upload_pool = (
            None
            if (self.decode_cpu or lore_env("QUAIL_KV_UPLOAD_GB") == "0")
            else _ensure_upload_pool(
                torch, 0 if self.persistent else max_plan_bytes, owner=self,
                sizes=sample_sizes, source=remote,
            )
        )
        self.upload_capacity = (
            self.upload_pool.capacity if self.upload_pool is not None else 0
        )
        self.pool = PinnedPool(
            torch,
            model=self.model,
            max_file_bytes=max_plan_bytes,
            mean_file_bytes=mean_plan_bytes,
            total_plan_bytes=total_plan_bytes,
            upload_bytes=self.upload_capacity,
            owner=self,
            min_bytes=_persistent_pinned_floor(remote) if self.persistent else 0,
        )
        self.slots = self.pool.slots  # id -> tensor of a slot that holds a file
        # Only immutable, complete BF16 parent records qualify. These references
        # come out of the existing pinned pool, never a second host allocation.
        self._parent_links = parent_links or {}
        self._pending_parents = {}
        self._bf16e8_parents = set()
        candidates = self._parent_links.values() if self._parent_links else parent_names
        self._parents = collections.Counter(candidates) if (
            _env("QUAIL_KV_REUSE_PARENTS") != "0" and not self.decode_cpu
            and not isinstance(source, (LMCacheSource, QcolRollingDocSource))
        ) else {}
        self.pool.branch_names = frozenset(name for name, n in self._parents.items() if n > 1)
        self.parent_reuse = self.pool.parent_reuse
        if self._parents:
            for anchor, name in self.plan:
                self._expect_parent(anchor, name)
        readers = _env("QUAIL_KV_READERS")
        num = int(readers) if readers is not None else self._default_readers()
        self.num_readers = num
        # Local vLLM plans simulate ordered reservations. Concurrent readers
        # must not keep stealing a freed span from an earlier, larger file.
        self._ordered_slots = (self.persistent and isinstance(raw_source, LocalSource)
                               and not raw_source.emulated and not self._parents)
        self._reserving = False
        self._dual_queue = isinstance(raw_source, TieredSource)
        if self._dual_queue:
            c_cpu = max(2, cpu_core_budget())
            ssd_workers = max(4, min(8, c_cpu - 2))
            s3_workers = max(2, num)
            self.threads = [
                threading.Thread(
                    target=self._run, args=("s3",), daemon=True, name=f"kv-s3-{i}"
                )
                for i in range(s3_workers)
            ] + [
                threading.Thread(
                    target=self._run, args=("ssd",), daemon=True, name=f"kv-ssd-{i}"
                )
                for i in range(ssd_workers)
            ]
        else:
            self.threads = [
                threading.Thread(
                    target=self._run, args=(None,), daemon=True, name=f"kv-prefetch-{i}"
                )
                for i in range(num)
            ]
        self.cuda_device = (
            self.upload_pool.device
            if self.upload_pool is not None
            else (torch.cuda.current_device() if _cuda_ready(torch) else None)
        )
        self.uploader = (
            threading.Thread(target=self._upload_loop, daemon=True, name="kv-uploader")
            if (_cuda_ready(torch) and self.upload_pool is not None)
            else None
        )
        self._active_counted = True
        with _ACTIVE_PREFETCH_LOCK:
            _ACTIVE_PREFETCHERS.add(self)
        for th in self.threads:
            th.start()
        if self.uploader is not None:
            self.uploader.start()
        # Anchor start timestamps AFTER PinnedPool cudaHostAlloc completes and
        # reader threads launch so one-time host page pinning never masquerades
        # as a storage I/O stall.
        self.started = time.perf_counter()
        self.bucket = self.started
        if stall:
            begin, length = (float(x) for x in stall.split(":"))
            self.stall = (self.bucket + begin, self.bucket + begin + length)

    def has_pending_io(self) -> bool:
        """Whether readers or the H2D uploader still have unfinished background work.

        Returns False as soon as all queued reads and eligible H2D uploads have
        completed (even before ``close()``), so pure multi-token decoding steps
        can safely capture and replay CUDA graphs without stalling.
        """
        with self.cv:
            if self.closed:
                return False
            if self.reading or self.inflight or self._uploading > 0:
                return True
            if self.upload_pool is not None and any(
                hdr[0] != MAGIC2 and self.upload_pool.fits(n)
                for _, hdr, n in self.ready.values()
            ):
                return True
            for idx in range(len(self.plan)):
                a = self.plan[idx][0]
                if a not in self.claimed and a not in self._started:
                    return True
            return False

    def read_gap_seconds(self):
        """Wall-clock gaps between nonoverlapping file reads across all readers."""
        last = gap = 0.0
        for start, end in sorted(self.read_intervals):
            if last:
                gap += max(0., start-last)
            last = max(last, end)
        return gap

    def _default_readers(self):
        """Analytical documents in flight from Little's Law and CPU core budget."""
        m = self.model
        mean_bytes = max(1, int(self._mean_file_bytes()))
        held = max(1, (self.pool.capacity + self.upload_capacity) // mean_bytes)
        if m["connections"] <= 1:
            io_knee = max(2, read_split())
            split_k = max(1, read_split(mean_bytes))
            core_readers = max(2, io_knee // split_k)
            pin_cap = max(2, (self.pool.capacity // 2) // mean_bytes)
            return max(2, min(held, pin_cap, core_readers))
        sizes = []
        for _, name in self.plan[:64]:
            try:
                sizes.append(self.source.size(name))
            except Exception:
                continue
        raw_src = self.source.base if isinstance(self.source, LMCacheSource) else self.source
        remote_src = getattr(raw_src, "remote", raw_src)
        is_s3 = isinstance(remote_src, S3Source)
        has_slabs = bool(
            is_s3
            and getattr(remote_src, "slabs", None)
            and os.environ.get("QUAIL_KV_S3_COALESCE", "1") != "0"
            and os.environ.get("QUAIL_KV_S3_SLABS", "1") != "0"
        )
        chunks = [max(1, math.ceil(x / m["chunk"])) for x in sizes]
        per_document = sum(chunks) / len(chunks) if chunks else 1
        target_conns = max(64, int(m["connections"])) if is_s3 else int(m["connections"])
        conn_need = math.ceil(target_conns / max(per_document, 1e-6))
        little = math.ceil(
            m["agg_Bps"]
            * (m["alpha_s"] + mean_bytes / max(m["conn_Bps"], 1.0))
            / mean_bytes
        )
        if not self.pool.ranges:
            pin_cap = max(2, len(self.pool.slots))
        elif is_s3:
            pin_cap = max(4, int(0.80 * self.pool.capacity) // mean_bytes)
        else:
            pin_cap = max(2, (self.pool.capacity // 2) // mean_bytes)
        if isinstance(self.source, LMCacheSource):
            cap = 16
        elif has_slabs:
            # Small/medium objects (<16-64 MiB) selected sparsely across a slab need
            # 32-64 reader threads to saturate S3 when non-adjacent gaps exceed 4 MiB.
            # Large objects (>=64 MiB) over native C99 awscrt already issue 8-32+
            # parallel range GETs per object internally, so capping Python feeder
            # threads to half the CPU budget avoids GIL/pinned-slot thrashing.
            uses_crt = getattr(remote_src, "crt", None) is not None
            large_cap = (
                min(8, max(3, cpu_core_budget() // 2)) if uses_crt else 16
            )
            default_slab_cap = (
                64
                if mean_bytes < (16 << 20)
                else (32 if mean_bytes < (64 << 20) else large_cap)
            )
            cap = int(
                os.environ.get("QUAIL_KV_S3_SLAB_READERS", str(default_slab_cap))
            )
            conn_need = max(min(24, cap), min(cap, conn_need))
        elif is_s3:
            uses_crt = getattr(remote_src, "crt", None) is not None
            if uses_crt and mean_bytes >= (64 << 20):
                default_max_r = min(8, max(3, cpu_core_budget() // 2))
            else:
                default_max_r = max(96, target_conns)
            cap = int(os.environ.get("QUAIL_KV_S3_MAX_READERS", str(default_max_r)))
        else:
            cap = max(16, int(m["connections"]))
        return max(2, min(held, pin_cap, cap, max(conn_need, little)))

    def _on_bytes(self, name, n):
        with self.cv:
            now = time.perf_counter()
            self.progress[name] = self.progress.get(name, 0) + n
            self.read_bytes += n
            self.last_bytes_at = now
            self.recent.append((now, n))
            if len(self.recent) > 4096:
                del self.recent[:2048]
            tier = getattr(self.source, "served", {}).get(name) or self.source.tier(name)
            tr = self._tier_recent.setdefault(tier, [])
            tr.append((now, n))
            if len(tr) > 4096:
                del tr[:2048]

    def _window_rate(self, model, tier=None, *, short=False):
        """Sample under cv. The two horizons share a history, never a cursor."""
        prior = max(planned_bps(model), 1.0)
        if self.slot_limited():
            return prior
        now = time.perf_counter()
        start = getattr(self, "_wave_started", self.started)
        events = self._tier_recent.get(tier, []) if tier else self.recent
        last = max(start, (events[-1][0] if events else self.last_bytes_at) or start)
        io_active = (
            (bool(self.reading or self.inflight) and self.space_waiters == 0)
            if hasattr(self, "reading")
            else True
        )
        if io_active and now - last > io_stall_seconds(model, prior):
            return 1.0
        chunk_s = min(model["chunk"], 64 << 20) / prior + model["alpha_s"]
        window = max(0.5, 6 * chunk_s) if short else max(1.0, 8 * chunk_s)
        begin = max(start, now - window)
        observed = sum(n for t, n in events if t > begin)
        if not observed:
            return prior
        held = sum(max(0.0, min(b, now) - max(a, begin)) for a, b in self.blocked)
        active_s = max(now - begin - held, 1e-3)
        rate = max(observed / active_s, 1.0)
        if not short:
            return rate
        alpha_bytes = min(1.0, observed / (64 << 20))
        alpha_time = min(1.0, max(0.0, active_s - 0.08) / 0.25)
        alpha = max(alpha_bytes, alpha_time)
        return alpha * rate + (1.0 - alpha) * prior

    def observed_tier_bps(self, tier: str | None = None) -> float:
        """Short-window goodput excluding backpressure, with cold-start blending."""
        cache = getattr(self.source, "cache", None)
        model = (
            ssd_model(writing_active=bool(cache and cache.writing_active()))
            if tier == "ssd"
            else self.model
        )
        with self.cv:
            return self._window_rate(model, tier, short=True)

    def _effective_rate(self) -> float:
        """Live Goodput rate used by fallback/rebalancing (falls back to planned)."""
        if self.slot_limited():
            return max(planned_bps(self.model), 1.0)
        return self.observed_tier_bps(None)

    def rebalance_plan(
        self,
        remaining_gpu_s: float,
        withheld,
        pending_recompute,
        prefill_fn,
        encoder_fn=None,
        deadband_frac: float = 0.12,
        trace=None,
    ) -> dict[str, list]:
        """Intra-query bidirectional hysteresis rebalancer (Phase 3).

        Compares remaining GPU time `W_rem` against live observed I/O time
        `I_rem = B_rem / B_hat(t)` with deadband `delta = max(0.12*W_rem, 2*h_pass)`:
          - Slowdown (`I_rem > W_rem + delta`): proactively demote lowest-ROI
            unstarted (or <15% read & remaining > p_i) loads only when
            the resulting GPU and I/O completion times both beat the old tail.
          - Headroom (`I_rem + delta < W_rem` and >50% pinned pool free):
            opportunistically promote highest-ROI pending recompute docs.
          - Dual-tier spillover (`SSD <-> S3`): reroute unstarted cached docs
            when one tier falls behind the other by more than `delta`.
        """
        demote: list = []
        promote_list: list = []
        rerouted: list = []
        h_pass = pass_host_s() or 0.01
        w_rem = max(0.0, float(remaining_gpu_s))
        delta = max(deadband_frac * w_rem, 2.0 * h_pass)
        enc_fn = encoder_fn or (lambda _a: 0.0)

        with self.cv:
            if self.closed:
                return {"demote": demote, "promote": promote_list, "rerouted": rerouted}
            rate_all = self._effective_rate()
            b_rem = 0
            candidates_demote = []
            tier_rem_bytes = {"s3": 0, "ssd": 0}
            for a, name in self.plan:
                if a in self.claimed or a in self.ready or a in self.uploaded:
                    continue
                size = self._bytes(a, name)
                done = self.progress.get(name, 0)
                rem = max(0, size - done)
                b_rem += rem
                t = self.source.tier(name)
                if t in tier_rem_bytes:
                    tier_rem_bytes[t] += rem
                if a in withheld and (done == 0 or done < 0.15 * size):
                    p_s = max(1e-6, float(prefill_fn(a)) + float(enc_fn(a)))
                    r_s = rem / max(rate_all, 1.0)
                    if done == 0 or r_s > p_s:
                        roi = p_s / max(r_s, 1e-6)
                        candidates_demote.append((roi, a, rem, p_s))

            i_rem = b_rem / max(rate_all, 1.0)
            if trace is not None:
                trace.update(observed_Bps=rate_all, remaining_io_s=i_rem,
                             remaining_gpu_s=w_rem, candidates=len(candidates_demote))

            # 1. Slowdown -> Proactive Demotion (lowest ROI first)
            if i_rem > w_rem + delta and candidates_demote:
                candidates_demote.sort(key=lambda x: x[0])
                cur_i, cur_w = i_rem, w_rem
                for _roi, a, rem, p_s in candidates_demote:
                    if cur_i <= cur_w + 0.5 * delta:
                        break
                    # An idle GPU alone does not justify another full prefill.
                    # Compare the two critical paths after each discrete move.
                    next_i = max(0.0, cur_i - rem / max(rate_all, 1.0))
                    next_w = cur_w + p_s
                    gain = max(cur_i, cur_w) - max(next_i, next_w)
                    if gain <= h_pass:
                        continue
                    cur_i, cur_w = next_i, next_w
                    demote.append(a)
                if trace is not None:
                    trace.update(demotions=len(demote), predicted_gain_s=i_rem - max(cur_i, cur_w))

            # 2. Headroom -> Opportunistic Promotion (highest ROI first, downside 0)
            elif (
                i_rem + delta < w_rem
                and pending_recompute
                and self.pool.free_bytes() > 0.5 * max(self.pool.capacity, 1)
            ):
                prom_cands = []
                for a, name in pending_recompute:
                    if a in self.claimed or a in self.ready or a in self.uploaded or a in self.reading:
                        continue
                    try:
                        sz = self._bytes(a, name)
                    except Exception:
                        continue
                    p_s = float(prefill_fn(a)) + float(enc_fn(a))
                    r_s = sz / max(rate_all, 1.0)
                    if p_s > 0 and r_s > 0:
                        prom_cands.append((p_s / r_s, a, name, r_s, p_s))
                prom_cands.sort(key=lambda x: -x[0])
                cur_i, cur_w = i_rem, w_rem
                for _roi, a, name, r_s, p_s in prom_cands:
                    if cur_i + r_s > cur_w - 0.5 * delta:
                        break
                    cur_i += r_s
                    cur_w = max(0.0, cur_w - p_s)
                    promote_list.append((a, name))

            # 3. Dual-tier SSD <-> S3 dynamic spillover for unstarted cached docs
            if self._dual_queue and hasattr(self.source, "prefer"):
                r_s3 = self.observed_tier_bps("s3")
                r_ssd = self.observed_tier_bps("ssd")
                i_s3 = tier_rem_bytes["s3"] / max(r_s3, 1.0)
                i_ssd = tier_rem_bytes["ssd"] / max(r_ssd, 1.0)
                if i_ssd > i_s3 + delta and i_ssd >= 1.0:
                    for a, name in reversed(self.plan):
                        if a in self._started or a in self.claimed:
                            continue
                        if self.source.tier(name) == "ssd":
                            sz = self._bytes(a, name)
                            if sz < (32 << 20):
                                continue
                            self.source.prefer[name] = "s3"
                            i_ssd -= sz / max(r_ssd, 1.0)
                            i_s3 += sz / max(r_s3, 1.0)
                            rerouted.append((a, "s3"))
                            if i_ssd <= i_s3 + 0.5 * delta:
                                break
                elif i_s3 > i_ssd + delta:
                    cache = getattr(self.source, "cache", None)
                    for a, name in reversed(self.plan):
                        if a in self._started or a in self.claimed:
                            continue
                        if self.source.tier(name) == "s3" and cache is not None and cache.has(name):
                            self.source.prefer[name] = "ssd"
                            sz = self._bytes(a, name)
                            i_s3 -= sz / max(r_s3, 1.0)
                            i_ssd += sz / max(r_ssd, 1.0)
                            rerouted.append((a, "ssd"))
                            if i_s3 <= i_ssd + 0.5 * delta:
                                break

        return {"demote": demote, "promote": promote_list, "rerouted": rerouted}

    def _throttle(self, name, start, size):
        """Sleep until a capped read of size bytes from start ends, piece by piece.

        Reports each 16 MiB piece as it would arrive, so the fallback sees a long
        read progress rather than stall.
        """
        piece = 16 << 20
        done = 0
        while done < size and not getattr(self, "closed", False):
            n = min(piece, size - done)
            delay = start + (done + n) / self.rate - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            done += n
            self._on_bytes(name, n)

    def _read_rate(self):
        """Long-window goodput used by the slow-read gate."""
        with self.cv:
            return self._window_rate(self.model)

    def _mean_file_bytes(self):
        """Mean size of the first planned files, or 0 when none has a size."""
        sizes = []
        for _, name in self.plan[:64]:
            try:
                sizes.append(self.source.size(name))
            except Exception:  # a missing or remote file: no size to plan with
                continue
        return sum(sizes) / len(sizes) if sizes else 0.0

    def buffer_seconds(self):
        """Seconds of reading the pinned and staging buffers hold before full."""
        mean = self._mean_file_bytes()
        if not mean:
            return math.inf
        if not self.pool.ranges:
            held = len(self.pool.slots)
        else:
            total_cap = self.pool.capacity + getattr(self, "upload_capacity", 0)
            held = total_cap // max(_ALIGN, int(mean))
        rate = self.rate or planned_bps(self.model)
        return held * mean / rate

    def safe_buffer_seconds(self, recompute_s: float = 0.0):
        """Analytical safe pass duration balancing pinned buffer and PCIe H2D overlap.

        Bounds pass duration by two hardware constraints:
        1. Pinned/staging capacity so readers never stall waiting for free memory.
        2. Closed-form H2D pipeline tail EOQ minimizing
           `recompute_s * pass_host / t + (rate / h2d) * t`, preventing multi-second
           recompute passes from deferring H2D transfers into an unoverlapped tail.
        """
        mean = self._mean_file_bytes()
        if not mean:
            return math.inf
        rate = self.rate or planned_bps(self.model)
        total_cap = self.pool.capacity + getattr(self, "upload_capacity", 0)
        peak_file = max(mean, getattr(self, "max_file_bytes", 0))
        inflight = min(self.num_readers * peak_file, total_cap * 0.5)
        # Reserve 25% of pinned staging for coalesced ready files awaiting the next
        # pass so readers never block (`slot_wait_s`) during long recompute passes.
        staged_reserve = 0.25 * total_cap if total_cap > 2.5 * inflight else 0.0
        usable = max(mean, total_cap - inflight - staged_reserve)
        h2d = max(pcie_h2d_bps(), 1e9)
        host = pass_host_s() or 0.0
        overhead = host + peak_file / h2d
        t_buf = max(0.0, usable / max(rate, 1.0) - overhead)
        if recompute_s > 0.0 and rate > 0.0:
            t_h2d = math.sqrt(recompute_s * max(host, 0.01) * h2d / max(rate, 1.0))
            t_buf = min(t_buf, t_h2d)
        # Both engines ask for this bound at their admission boundary.
        # Leave pass size and the minimum useful batch to the caller.
        if kv_overlap.mode() == "auto" and self.pool.ranges:
            with self.cv:
                free = sum(length for _, length in self.pool.spans)
                if self.upload_pool is not None:
                    free += sum(length for _, length in self.upload_pool.spans)
            available_s = free / max(rate, 1.0)
            if available_s < t_buf:
                self.overlap_caps = getattr(self, "overlap_caps", 0) + 1
                return available_s
        return t_buf

    def full(self):
        """Whether a reader waits for pinned memory that only the GPU can free."""
        return self.space_waiters > 0

    def slot_limited(self, window=0.5):
        """Whether a reader is waiting (or recently waited) for a free pinned slot."""
        if getattr(self, "space_waiters", 0) > 0 or getattr(self, "blocked_since", None) is not None:
            return True
        waited = getattr(self, "slot_waited_at", None)
        return waited is not None and time.perf_counter() - waited < window

    def slower_than_planned(self, share=0.5, settle_s=0.5):
        """Whether the store reads below share of the rate the plan assumed.

        Only once the reads have run settle_s seconds: before that the observed rate
        is a few files' worth and says nothing about the store.
        """
        if not fallback_gated():
            return True
        with self.cv:
            if time.perf_counter() - getattr(self, "_wave_started", self.started) < settle_s:
                return False
            return self._read_rate() < share * planned_bps(self.model)

    def fallback_choice(self, withheld, prefill):
        """A withheld anchor to prefill instead of waiting for its read, or None.

        Args:
            withheld: Withheld anchors not yet released, in read order.
            prefill: Function from an anchor to its prefill seconds.
        """
        with self.cv:
            self._reap()
            if self.slot_limited():
                # every slot holds a read file: the reads are ahead of the GPU,
                # and a prefill would only keep the slots full longer
                return None
            eff = getattr(self, "_effective_rate", None)
            rate = eff() if eff is not None else planned_bps(self.model)
            uploaded = getattr(self, "uploaded", ())
            ahead, remaining = 0.0, {}
            for a, name in self.plan:
                if a in self.claimed or a in self.ready or a in uploaded:
                    continue
                ahead += self._bytes(a, name) - self.progress.get(name, 0)
                remaining[a] = ahead / rate
        for a in reversed(withheld):
            if a in remaining and prefill(a) < remaining[a]:
                return a
        return None

    def pending_reads(self, costs, *, drives=False, suffixes=None):
        """Snapshot still-owned segments in prefetch order, without waiting on CUDA."""
        with self.cv:
            jobs = []
            for a, name in self.plan:
                if a not in costs or a in self.claimed:
                    continue
                size = self._bytes(a, name)
                uploaded = a in self.uploaded
                if uploaded and self.upload_pool is not None:
                    # The staged payload excludes the on-disk header.
                    size = self.uploaded[a][2]
                unread = (0 if uploaded or a in self.ready
                          else max(0, size - self.progress.get(name, 0)))
                disk = _profiled_drives(self.source, self.model, {a: name}) if drives else {}
                lane, seconds = disk.get(a, (None, None))
                if seconds is not None:
                    seconds *= unread / max(size, 1)
                suffix = (suffixes or {}).get(a, 1)
                jobs.append(kv_overlap.PendingRead(size, unread, costs[a], uploaded, lane, seconds, suffix))
            return tuple(jobs)

    def unread(self):
        """The planned reads left: (seconds, unstarted anchor -> bytes, rate).

        Seconds are at the live observed rate; only anchors whose read has not started
        are listed, since dropping a started read wastes what it read.
        """
        with self.cv:
            self._reap()
            eff = getattr(self, "_effective_rate", None)
            rate = eff() if eff is not None else planned_bps(self.model)
            uploaded = getattr(self, "uploaded", ())
            left, untouched = 0.0, {}
            for a, name in self.plan:
                if a in self.claimed or a in self.ready or a in uploaded:
                    continue
                done = self.progress.get(name, 0)
                size = self._bytes(a, name)
                left += (size - done) / rate
                if done == 0 and a not in self.reading:
                    untouched[a] = size
            return left, untouched, rate

    def _bytes(self, anchor, name):
        """Bytes this prefetcher reads of the anchor's file."""
        return self.limits.get(anchor) or self.source.size(name)

    def _expect_parent(self, anchor, name):
        # A read can finish well before the scheduler actually restores it.
        # Retire the hint on consumption or cancellation, never on I/O completion.
        if self._parents and anchor not in self._pending_parents:
            record = name if name in self._parents else self._parent_links.get(name)
            if record is not None:
                self._pending_parents[anchor] = record
                self.pool.adjust_demand(record, 1, self._parent_links)

    def _retire_parent(self, anchor):
        record = getattr(self, "_pending_parents", {}).pop(anchor, None)
        if record is not None:
            self.pool.adjust_demand(record, -1, self._parent_links)

    def _remember_parent(self, anchor, name, slot, hdr, n):
        """Called with cv held, after the physical read and before upload."""
        if (name not in self._parents or self.limits.get(anchor) or self.closed
                or hdr[0] != MAGIC or hdr[5] not in (CODECS["bf16"], CODECS["bf16e8"])
                or n <= 0):
            return
        self.pool.remember_parent(name, slot, hdr, n)
        if hdr[5] == CODECS["bf16e8"]:
            self._bf16e8_parents.add(name)

    def _reuse_parent(self, name, reason):
        """Never wait for a parent. Each consumer owns its own CUDA event."""
        item = self.pool.parents.get(name)
        if item is None or self.closed:
            return None
        slot, hdr, n = item
        self.parent_reuse[reason + "_hits"] += 1
        self.parent_reuse[reason + "_bytes"] += HEADER_BYTES + n
        return self.pool.alias(slot), hdr, n

    def take_parents(self, names, reason):
        # Acquire the whole chain before the first DMA can displace the next
        # parent. No lock is held across staging, I/O or a CUDA operation.
        with self.cv:
            items = [self._reuse_parent(name, reason) for name in names]
        return [self._host_payload(None, *item) if item else None for item in items]

    def take_parent(self, name, reason):
        return self.take_parents([name], reason)[0]

    def try_parent_slot(self, name, size):
        """Use spare space for a demand miss without waiting or displacing future users."""
        if name not in self._parents:
            return None
        with self.cv:
            if self.closed or not self.pool.fits(size):
                return None
            self._reap_nonblocking()
            return self.pool.take(size, protect_pending=True)

    def try_gap_tiles(self, name, size):
        """Borrow two aligned tiles without reclaiming even one retained parent."""
        with self.cv:
            if self.closed or name not in self._bf16e8_parents or not self.pool.ranges:
                return None
            # Amortize range setup, but cap the reservation at 128 MiB. Keep
            # smaller holes useful when a large document no longer fits.
            for pieces in (4, 2, 1):
                needed = 2 * pieces * DIRECT_PIECE
                if needed < size:
                    slot = self.pool._allocate(needed)
                    if slot is not None:
                        return slot
            return None

    def finish_parent_slot(self, name, slot, hdr, n, event):
        """Publish only successful full reads. The DMA still owns the original handle."""
        with self.cv:
            if hdr is not None:
                self._remember_parent(None, name, slot, hdr, n)
                self.parent_reuse["demand_staged"] += 1
            self.busy[slot] = event
            self.cv.notify_all()

    def _take_slot(self, name, anchor=None):
        try:
            size = self._bytes(anchor, name)
        except Exception:  # no size to ask for: the largest a slot holds
            size = self.pool.capacity if self.pool.ranges else self.pool.largest
        if not self.pool.fits(size):
            raise RuntimeError(
                f"{name} ({size / 1e9:.2f} GB) does not fit the pinned memory "
                f"({self.pool.capacity / 1e9:.2f} GB): raise QUAIL_KV_PINNED_GB or "
                "QUAIL_KV_SLOT_GB")
        with self.cv:
            waiting = False
            try:
                while True:
                    if self.closed:
                        return None
                    if anchor in self.claimed:
                        raise ReadCancelledError(name)
                    self._reap_nonblocking()
                    slot = self.pool.take(size)
                    if slot is not None:
                        return slot
                    if not waiting:
                        waiting = True
                        self.space_waiters += 1
                        if (
                            (self.space_waiters >= max(1, (self.num_readers + 1) // 2)
                             or not (self.reading or self.inflight))
                            and self.blocked_since is None
                        ):
                            self.blocked_since = time.perf_counter()
                    self.slot_waited_at = time.perf_counter()
                    self.cv.wait(0.01)
            finally:
                if waiting:
                    now_end = time.perf_counter()
                    self.slot_waited_at = now_end
                    self.space_waiters -= 1
                    if (
                        self.blocked_since is not None
                        and self.space_waiters < max(1, (self.num_readers + 1) // 2)
                    ):
                        self.blocked.append((self.blocked_since, now_end))
                        if len(self.blocked) > 4096:
                            del self.blocked[:2048]
                        self.blocked_since = None

    def _reap(self):
        """Free pinned and upload slots whose GPU events completed; caller holds cv."""
        done = [s for s, ev in self.busy.items() if ev is None or ev.query()]
        for s in done:
            del self.busy[s]
            self.pool.give(s)
        udone = [
            s
            for s, ev in self.upload_busy.items()
            if ev is None or ev.query()
        ]
        for s in udone:
            del self.upload_busy[s]
            if self.upload_pool is not None:
                self.upload_pool.give(s)
        if done or udone:
            self.cv.notify_all()

    def _reap_nonblocking(self):
        """Query completed CUDA events from a worker thread unless a graph captures."""
        if not (self.busy or self.upload_busy):
            return
        lock = _graph_lock()
        if lock.acquire(blocking=False):
            try:
                self._reap()
            finally:
                lock.release()

    def _upload_loop(self):
        """Stream ready files from pinned memory to HBM and reap slots mid-pass."""
        if self.cuda_device is not None:
            self.torch.cuda.set_device(self.cuda_device)
        ctx = (
            self.torch.inference_mode()
            if hasattr(self.torch, "inference_mode")
            else contextlib.nullcontext()
        )
        with ctx:
            self._upload_loop_body()

    def _upload_loop_body(self):
        lock = _graph_lock()
        while True:
            item = None
            with self.cv:
                if self.closed:
                    return
                self._reap_nonblocking()
                if self.upload_pool is not None and self.ready:
                    candidates = sorted(
                        self.ready, key=lambda a: self._order_index.get(a, 1 << 30)
                    )
                    for a in candidates:
                        slot, hdr, n = self.ready[a]
                        if hdr[0] == MAGIC2 or not self.upload_pool.fits(n):
                            continue
                        dslot = self.upload_pool.take(n)
                        if dslot is None:
                            break
                        self.ready.pop(a)
                        self._uploading += 1
                        item = (a, slot, hdr, n, dslot)
                        break
                if item is None:
                    self.cv.wait(0.002)
                    continue
            a, slot, hdr, n, dslot = item
            try:
                pieces = None
                if hdr[0] == MAGIC and hdr[5] in PIECE_TABLE_CODECS:
                    head = self.slots[slot][
                        HEADER_BYTES : HEADER_BYTES + min(n, 4 + 8 * 4096)
                    ]
                    pieces = piece_table(head.numpy().tobytes())
                elif hdr[0] == MAGIC_QCOL_DOC and hdr[5] in (
                    CODECS["bf16z"],
                    CODECS["bf16zc"],
                ):
                    parsed = None
                    if isinstance(self.source, QcolRollingDocSource):
                        khex = self.names.get(a)
                        if khex and self.source.index.has_key(khex):
                            g_id = int(
                                self.source.index.doc_rg[
                                    self.source.index.doc_index(khex)
                                ]
                            )
                            parsed = self.source._parsed_cache.get(g_id)
                    if parsed is None:
                        parsed = _parse_qcol_doc_headers(
                            self.slots[slot].numpy(),
                            HEADER_BYTES,
                            hdr[2],
                            hdr[6][1],
                            hdr[5],
                        )
                    pieces = parsed
                elif hdr[0] == MAGIC3:
                    from lore.core import kv_codec

                    qhdr = kv_codec.parse_qkv3_header(
                        bytes(self.slots[slot][:HEADER_BYTES].numpy())
                    )
                    m_b = bytes(
                        self.slots[slot][
                            HEADER_BYTES : HEADER_BYTES + qhdr.meta_bytes
                        ].numpy()
                    )
                    pieces = (qhdr, kv_codec.parse_qkv3_meta(m_b, qhdr))
                src = self.slots[slot][HEADER_BYTES : HEADER_BYTES + n]
                dst = self.upload_pool.slots[dslot]
                with lock:
                    with self.torch.cuda.stream(self.upload_pool.stream):
                        dst.copy_(src, non_blocking=True)
                        ev = self.torch.cuda.Event()
                        ev.record(self.upload_pool.stream)
            except Exception:
                with self.cv:
                    self._uploading = max(0, self._uploading - 1)
                    self.upload_pool.give(dslot)
                    self.upload_pool = None
                    if a in self.claimed or self.closed:
                        self.pool.give(slot)
                        self.wasted += 1
                    else:
                        self.ready[a] = (slot, hdr, n)
                    self.cv.notify_all()
                continue
            with self.cv:
                self._uploading = max(0, self._uploading - 1)
                self.busy[slot] = ev
                if a in self.claimed or self.closed:
                    self.upload_busy[dslot] = ev
                    self.wasted += 1
                else:
                    self.uploaded[a] = (dslot, hdr, n, pieces, ev)
                    self.uploaded_documents += 1
                self.cv.notify_all()

    def _reading_parents_locked(self):
        """Full parent reads in this prefetcher, including reserved slab ranges."""
        return {
            self.names[a] for a in self.reading
            if not self.limits.get(a) and self.names[a] in self._parents
        }

    def _pick_next_locked(self, worker_tier: str | None):
        """Pick work for this tier, revisiting deferred parents on completion."""
        while self.next < len(self.plan) and (
            self.plan[self.next][0] in self.claimed
            or self.plan[self.next][0] in self._started
        ):
            self.next += 1
        limit = len(self.plan) if not self.inflight else min(self.planned, len(self.plan))
        start_idx = self.next
        cache = getattr(self.source, "cache", None)
        if cache is None and isinstance(self.source, LMCacheSource):
            cache = getattr(self.source.base, "cache", None)
        if worker_tier == "s3":
            ev_now = int(cache.stats.get("evictions", 0)) if cache is not None else 0
            if ev_now != self._s3_evict_epoch:
                self._s3_cursor = self.next
                self._s3_evict_epoch = ev_now
            start_idx = max(self.next, self._s3_cursor)
        elif worker_tier == "ssd":
            wr_now = int(cache.stats.get("writes", 0)) if cache is not None else 0
            if wr_now != self._ssd_write_epoch:
                self._ssd_cursor = self.next
                self._ssd_write_epoch = wr_now
            start_idx = max(self.next, self._ssd_cursor)

        # A new wave can arrive while a reader is still fetching its parent.
        # Leave the duplicate unstarted. The next pass can alias the finished
        # BF16 record or issue a read if the original did not publish one.
        reading = self._reading_parents_locked() if self._parents and start_idx < limit else ()
        revisit = None
        for idx in range(start_idx, limit):
            anchor, name = self.plan[idx]
            if anchor in self.claimed or anchor in self._started:
                continue
            if worker_tier is not None:
                t = self.source.tier(name)
                if worker_tier == "ssd" and t != "ssd":
                    continue
                if worker_tier == "s3" and t == "ssd":
                    continue
            if name in reading and not self.limits.get(anchor) and name not in self.pool.parents:
                if revisit is None:
                    revisit = idx
                continue
            picked = (idx, anchor, name)
            break
        else:
            picked = None

        cursor = picked[0] + 1 if picked else limit
        if revisit is not None:
            cursor = revisit
        if worker_tier == "s3":
            self._s3_cursor = max(self._s3_cursor, cursor)
        elif worker_tier == "ssd":
            self._ssd_cursor = max(self._ssd_cursor, cursor)
        return picked

    def _run(self, worker_tier: str | None = None):
        while True:
            with self.cv:
                while True:
                    if self.closed:
                        return
                    if self._reserving:
                        self.cv.wait()
                        continue
                    picked = self._pick_next_locked(worker_tier)
                    if picked is not None:
                        idx, anchor, name = picked
                        self._started.add(anchor)
                        if self.pool.parents and not self.limits.get(anchor):
                            item = self._reuse_parent(name, "prefetch")
                            if item is not None:
                                self.ready[anchor] = item
                                self.cv.notify_all()
                                continue
                        if idx < self.planned:
                            self.inflight.add(anchor)
                        self.reading.add(anchor)
                        self._reserving = self._ordered_slots
                        break
                    if (
                        worker_tier == "s3"
                        and self._s3_cursor >= len(self.plan)
                        and not self.persistent
                        and not self._keep_alive
                    ):
                        return
                    any_left = any(
                        a not in self.claimed and a not in self._started
                        for a, _ in self.plan[self.next :]
                    )
                    if not any_left and not self.persistent and not self._keep_alive:
                        return
                    self.cv.wait(0.01)
            w0 = time.perf_counter()
            try:
                slot = self._take_slot(name, anchor)
            except ReadCancelledError:
                with self.cv:
                    self.inflight.discard(anchor)
                    self.reading.discard(anchor)
                    self.cv.notify_all()
                continue
            except RuntimeError as e:  # a file larger than the pinned memory
                with self.cv:
                    self.inflight.discard(anchor)
                    self.reading.discard(anchor)
                    self.error = e
                    self.cv.notify_all()
                return
            finally:
                if self._ordered_slots:
                    # Let the next reader reserve while this file is in I/O.
                    # Also advance on cancellation, shutdown and size errors.
                    with self.cv:
                        self._reserving = False
                        self.cv.notify_all()
            with self.cv:
                self.slot_wait_s += (
                    time.perf_counter() - w0
                )  # readers stalled on full buffers
            if slot is None:
                with self.cv:
                    self.reading.discard(anchor)
                return

            # Opportunistic, deadlock-free non-blocking S3 slab range coalescing ([S4])
            raw_s3 = getattr(self.source, "remote", self.source)
            coalesce_group = None
            if (
                isinstance(raw_s3, S3Source)
                and name in raw_s3.slabs
                and self.source.tier(name) == "s3"
                and self.rate is None
                and not self.decode_cpu
                and lore_env("QUAIL_KV_S3_COALESCE", "1") != "0"
                and lore_env("QUAIL_KV_S3_SLABS", "1") != "0"
            ):
                slab_key, off0, full_sz0, _ = raw_s3.slabs[name]
                lim0 = self.limits.get(anchor)
                want0 = min(full_sz0, int(lim0)) if lim0 else full_sz0
                gap_max = int(float(lore_env("QUAIL_KV_S3_COALESCE_GAP_MB", "4")) * (1 << 20))
                span_max = int(float(lore_env("QUAIL_KV_S3_COALESCE_MAX_MB", "128")) * (1 << 20))
                max_docs = max(1, int(lore_env("QUAIL_KV_S3_COALESCE_MAX_DOCS", "64")))
                with self.cv:
                    import bisect as _bisect

                    self._reap_nonblocking()
                    plan_cap = (
                        len(self.plan)
                        if not (self.inflight - {anchor})
                        else min(self.planned, len(self.plan))
                    )
                    slab_list = self._slab_entries.get(slab_key) or []
                    pos = _bisect.bisect_left(slab_list, (off0, -1, -1, -1, ""))
                    lo_scan = max(0, pos - max_docs - 8)
                    hi_scan = min(len(slab_list), pos + max_docs + 16)
                    cands = []
                    reading = self._reading_parents_locked()
                    for off_j, full_sz_j, j, a_j, nm_j in slab_list[lo_scan:hi_scan]:
                        if a_j == anchor or j >= plan_cap:
                            continue
                        if a_j in self.claimed or a_j in self._started:
                            continue
                        if self.source.tier(nm_j) != "s3":
                            continue
                        if nm_j in self._parents and not self.limits.get(a_j):
                            if nm_j in self.pool.parents or nm_j in reading:
                                continue
                            reading.add(nm_j)
                        lim_j = self.limits.get(a_j)
                        want_j = min(full_sz_j, int(lim_j)) if lim_j else full_sz_j
                        cands.append((off_j, want_j, j, a_j, nm_j))

                    group = [(off0, want0, idx, anchor, name, slot)]
                    span_s, span_e = off0, off0 + want0
                    right = sorted((c for c in cands if c[0] >= off0), key=lambda c: c[0])
                    left = sorted((c for c in cands if c[0] + c[1] <= off0), key=lambda c: -c[0])
                    for off_j, want_j, j, a_j, nm_j in right:
                        if len(group) >= max_docs:
                            break
                        new_e = max(span_e, off_j + want_j)
                        if off_j - span_e > gap_max or (new_e - span_s) > span_max:
                            break
                        if not self.pool.fits(want_j):
                            break
                        slot_j = self.pool.take(want_j)
                        if slot_j is None:
                            break
                        self._started.add(a_j)
                        if j < self.planned:
                            self.inflight.add(a_j)
                        self.reading.add(a_j)
                        span_e = new_e
                        group.append((off_j, want_j, j, a_j, nm_j, slot_j))
                    for off_j, want_j, j, a_j, nm_j in left:
                        if len(group) >= max_docs:
                            break
                        new_s = min(span_s, off_j)
                        if span_s - (off_j + want_j) > gap_max or (span_e - new_s) > span_max:
                            break
                        if not self.pool.fits(want_j):
                            break
                        slot_j = self.pool.take(want_j)
                        if slot_j is None:
                            break
                        self._started.add(a_j)
                        if j < self.planned:
                            self.inflight.add(a_j)
                        self.reading.add(a_j)
                        span_s = new_s
                        group.append((off_j, want_j, j, a_j, nm_j, slot_j))
                    if len(group) > 1:
                        group.sort(key=lambda g: g[0])
                        coalesce_group = (slab_key, group)

            if coalesce_group is not None:
                slab_key, group = coalesce_group
                views = [memoryview(self.slots[g[5]].numpy()) for g in group]
                c_items = [
                    (g[4], slab_key, g[0], g[1], vw)
                    for g, vw in zip(group, views)
                ]
                try:
                    t0 = time.perf_counter()
                    got_list = raw_s3.read_slab_coalesced(c_items)
                    dt = time.perf_counter() - t0
                except ReadCancelledError:
                    with self.cv:
                        for _off, _want, _j, a_g, _nm, slot_g in group:
                            self.inflight.discard(a_g)
                            self.reading.discard(a_g)
                            self.pool.give(slot_g)
                            self.wasted += 1
                            self.cancelled_reads += 1
                        self.cv.notify_all()
                    continue
                except Exception as e:
                    with self.cv:
                        for _off, _want, _j, a_g, _nm, slot_g in group:
                            self.inflight.discard(a_g)
                            self.reading.discard(a_g)
                            self.pool.give(slot_g)
                        self.error = e
                        self.cv.notify_all()
                    return

                has_cache = hasattr(self.source, "cache") and self.source.cache is not None
                if isinstance(self.source, TieredSource):
                    for g in group:
                        self.source.served[g[4]] = "s3"
                    if has_cache:
                        with self.source.cache.lock:
                            self.source.cache.stats["misses"] += len(group)

                to_offer = []
                now_end = time.perf_counter()
                with self.cv:
                    span = self.tier_span.setdefault("s3", [t0, t0, 0])
                    span[0] = min(span[0], t0)
                    span[1] = max(span[1], now_end)
                    span[2] += sum(got_list)
                    self.read_s += dt
                    self.last_ready_at = now_end
                    if self.first_ready_s is None:
                        self.first_ready_s = self.last_ready_at - self.started
                    for (off_g, want_g, _j, a_g, nm_g, slot_g), vw_g in zip(group, views):
                        self.inflight.discard(a_g)
                        self.reading.discard(a_g)
                        if a_g in self.claimed or nm_g in raw_s3.cancelled:
                            self.pool.give(slot_g)
                            self.wasted += 1
                        else:
                            hdr_g = parse_header(bytes(vw_g[:HEADER_BYTES]))
                            n_g = want_g - HEADER_BYTES
                            if has_cache:
                                self.pool.retain(slot_g)
                                to_offer.append((nm_g, vw_g, want_g, hdr_g[1], slot_g))
                            self.read_tokens += hdr_g[1]
                            self._remember_parent(a_g, nm_g, slot_g, hdr_g, n_g)
                            self.ready[a_g] = (slot_g, hdr_g, n_g)
                    self.cv.notify_all()

                for nm_g, vw_g, want_g, tok_g, slot_g in to_offer:
                    def _rel_ref(s=slot_g):
                        with self.cv:
                            self.pool.give(s)
                            self.cv.notify_all()

                    self.source.cache.offer_async(
                        nm_g, vw_g, want_g, tok_g, on_copy_done=_rel_ref
                    )
                continue
            try:
                t0 = time.perf_counter()
                view = memoryview(self.slots[slot].numpy())
                limit = self.limits.get(anchor)
                size = (self.source.read_into(name, view, limit) if limit
                        else self.source.read_into(name, view))
                if name in self._parents and not limit and size != self.source.size(name):
                    raise IOError("Short parent KV record")
                hdr = parse_header(bytes(view[:HEADER_BYTES]))
                n = size - HEADER_BYTES
                if self.decode_cpu and hdr[5] != CODECS["bf16"]:
                    hdr, n = self._decode_cpu(slot, hdr, n)
                dt = time.perf_counter() - t0
                if self.rate is not None:
                    with self.cv:
                        start = max(self.bucket, t0)
                        if self.stall and (self.stall[0] < start + size / self.rate
                                           and start < self.stall[1]):
                            start = self.stall[1]
                        self.bucket = start + size / self.rate
                    self._throttle(name, start, size)
                    dt = time.perf_counter() - t0
            except ReadCancelledError:
                with self.cv:
                    self.inflight.discard(anchor)
                    self.reading.discard(anchor)
                    self.pool.give(slot)
                    self.wasted += 1
                    self.cancelled_reads += 1
                    self.cv.notify_all()
                continue
            except Exception as e:  # surfaced to the consumer
                with self.cv:
                    self.inflight.discard(anchor)
                    self.reading.discard(anchor)
                    self.error = e
                    self.cv.notify_all()
                return
            tier = getattr(self.source, "served", {}).get(name) or self.source.tier(
                name
            )
            offer_ssd = getattr(self.source, "served", {}).get(name) == "s3" and hasattr(
                self.source, "cache"
            )
            with self.cv:
                span = self.tier_span.setdefault(tier, [t0, t0, 0])
                span[0] = min(span[0], t0)
                span[1] = max(span[1], time.perf_counter())
                span[2] += size
                self.inflight.discard(anchor)
                self.reading.discard(anchor)
                self.read_s += dt
                self.read_intervals.append((t0, t0 + dt))
                if self.persistent and len(self.read_trace) < 64:
                    self.read_trace.append({
                        "queue_index": self._order_index.get(anchor, idx), "bytes": size,
                        "start_s": t0 - self.started, "duration_s": dt,
                    })
                self.last_ready_at = time.perf_counter()
                if self.first_ready_s is None:
                    self.first_ready_s = self.last_ready_at - self.started
                if anchor in self.claimed:  # the GPU took it while it was read
                    self.pool.give(slot)
                    self.wasted += 1
                    offer_ssd = False
                else:
                    if offer_ssd:
                        self.pool.retain(slot)
                        self._pending_ssd_copies += 1
                    self.read_tokens += hdr[1]
                    self._remember_parent(anchor, name, slot, hdr, n)
                    self.ready[anchor] = (slot, hdr, n)
                self.cv.notify_all()
            if offer_ssd:
                def _release_copy_ref(s=slot):
                    with self.cv:
                        self._pending_ssd_copies = max(0, self._pending_ssd_copies - 1)
                        self.pool.give(s)
                        self.cv.notify_all()

                self.source.cache.offer_async(
                    name, view, size, hdr[1], on_copy_done=_release_copy_ref
                )

    def _decode_cpu(self, slot, hdr, n):
        """Decode a compressed payload on the CPU into bf16, after the header."""
        # Unused in production until a unified CPU/GPU codec matches bf16z GPU speed.
        t = self.torch
        magic, P, L, H, D, cid, ext = hdr
        t0 = time.perf_counter()
        g = self.slots[slot][HEADER_BYTES : HEADER_BYTES + n].clone()
        if magic == MAGIC_QCOL_DOC:
            kv = _decode_qcol_doc_cpu(t, g, cid, L, H, D, P, ext)
        else:
            kv = decode(t, g, cid, L, H, D, P, ext)
        out = self.slots[slot][HEADER_BYTES : HEADER_BYTES + kv.numel() * 2]
        out.view(t.bfloat16).view(kv.shape).copy_(kv)
        self.decode_s += time.perf_counter() - t0
        return (MAGIC, P, L, H, D, CODECS["bf16"], (0, 0)), kv.numel() * 2

    def release_keep_alive(self):
        """Allow reader threads to exit once queued reads drain."""
        with self.cv:
            self._keep_alive = False
            self.cv.notify_all()

    def inflight_read_seconds(self) -> float:
        """Remaining read seconds of anchors currently being read by reader threads."""
        with self.cv:
            rate = max(planned_bps(self.model), 1.0)
            rem = 0.0
            for a in self.reading:
                name = self.names.get(a)
                if name is None:
                    continue
                done = self.progress.get(name, 0)
                rem += max(0, self._bytes(a, name) - done) / rate
            return rem

    def promote(self, entries):
        """Promote anchors into the planned read queue (for online replanning).

        Args:
            entries: Sequence of ``(anchor, name)`` pairs to read as planned loads.

        Returns:
            List of anchors accepted into the planned queue (or already ready/reading).
        """
        promoted = []
        with self.cv:
            if self.closed:
                return promoted
            alive = any(th.is_alive() for th in self.threads)
            for a, name in entries:
                if a in self.claimed:
                    continue
                if a in self.ready or a in self.uploaded or a in self.reading:
                    promoted.append(a)
                    continue
                if not alive:
                    continue
                existing = None
                for idx in range(self.next, len(self.plan)):
                    if self.plan[idx][0] == a:
                        existing = idx
                        break
                if existing is not None:
                    if existing >= self.planned:
                        item = self.plan.pop(existing)
                        insert_at = max(self.next, self.planned)
                        self.plan.insert(insert_at, item)
                        self.planned = insert_at + 1
                else:
                    insert_at = max(self.next, self.planned)
                    self.plan.insert(insert_at, (a, name))
                    self.names[a] = name
                    self._expect_parent(a, name)
                    self.planned = insert_at + 1
                promoted.append(a)
            if promoted:
                self._order_index = {
                    a: idx for idx, (a, _) in enumerate(self.plan)
                }
                self._s3_cursor = self.next
                self._ssd_cursor = self.next
                self.cv.notify_all()
        return promoted

    def claim(self, anchor):
        """Cancel one read or all private segment reads of an abandoned anchor."""
        with self.cv:
            # Replanning and LIMIT can cancel a document directly. Its earlier
            # segments occupy independent slots and have no other consumer.
            for sid in getattr(self, "_anchor_parts", {}).get(anchor, ()):
                self._claim_locked(sid)
            self._claim_locked(anchor)
            self.cv.notify_all()

    def _claim_locked(self, anchor):
        if anchor in self.claimed:
            return
        self.claimed.add(anchor)
        self._retire_parent(anchor)
        name = self.names.get(anchor)
        if (
            anchor not in self.ready
            and anchor not in self.uploaded
            and name is not None
        ):
            still_needed = any(
                a2 != anchor and nm2 == name and a2 not in self.claimed
                for a2, nm2 in self.plan
            )
            cancel = getattr(self.source, "cancel", None)
            if cancel is not None and not still_needed:
                cancel(name)
        if anchor in self.ready:
            slot, _, _ = self.ready.pop(anchor)
            self.pool.give(slot)
            self.wasted += 1
            self.cv.notify_all()
        if anchor in self.uploaded:
            dslot, *_, ev = self.uploaded.pop(anchor)
            self.upload_busy[dslot] = ev
            self.wasted += 1
            self.cv.notify_all()

    def is_ready(self, anchor) -> bool:
        """Whether `anchor`'s file is already in pinned DRAM or HBM upload pool."""
        with self.cv:
            return anchor in self.ready or anchor in self.uploaded

    def take_payload(self, anchor):
        """Wait for anchor's payload: (payload_tensor, hdr, bytes, pieces, handle)."""
        with self.cv:
            while anchor not in self.uploaded and anchor not in self.ready:
                if self.error is not None:
                    raise self.error
                if anchor in self.claimed:
                    raise RuntimeError(
                        f"prefetch anchor {anchor} was claimed before take_payload"
                    )
                self._reap()
                self.cv.wait(0.005)
            self._retire_parent(anchor)
            if anchor in self.uploaded:
                dslot, hdr, n, pieces, ev = self.uploaded.pop(anchor)
                return (
                    self.upload_pool.slots[dslot],
                    hdr,
                    n,
                    pieces,
                    ("gpu", dslot, ev),
                )
            slot, hdr, n = self.ready.pop(anchor)
        return self._host_payload(anchor, slot, hdr, n)

    def _host_payload(self, anchor, slot, hdr, n):
        buf = self.slots[slot]
        pieces = None
        if hdr[0] == MAGIC and hdr[5] in PIECE_TABLE_CODECS:
            head = buf[HEADER_BYTES : HEADER_BYTES + min(n, 4 + 8 * 4096)]
            pieces = piece_table(head.numpy().tobytes())
        elif hdr[0] == MAGIC_QCOL_DOC and hdr[5] in (CODECS["bf16z"], CODECS["bf16zc"]):
            parsed = None
            if isinstance(self.source, QcolRollingDocSource):
                khex = self.names.get(anchor)
                if khex and self.source.index.has_key(khex):
                    g_id = int(
                        self.source.index.doc_rg[self.source.index.doc_index(khex)]
                    )
                    parsed = self.source._parsed_cache.get(g_id)
            if parsed is None:
                parsed = _parse_qcol_doc_headers(
                    buf.numpy(), HEADER_BYTES, hdr[2], hdr[6][1], hdr[5]
                )
            pieces = parsed
        elif hdr[0] == MAGIC3:
            from lore.core import kv_codec

            qhdr = kv_codec.parse_qkv3_header(bytes(buf[:HEADER_BYTES].numpy()))
            m_b = bytes(
                buf[HEADER_BYTES : HEADER_BYTES + qhdr.meta_bytes].numpy()
            )
            pieces = (qhdr, kv_codec.parse_qkv3_meta(m_b, qhdr))
        return buf[HEADER_BYTES : HEADER_BYTES + n], hdr, n, pieces, ("cpu", slot, None)

    def take(self, anchor):
        """Wait until the anchor's file is in a slot: (tensor, header, bytes, slot)."""
        with self.cv:
            while anchor not in self.ready and anchor not in self.uploaded:
                if self.error is not None:
                    raise self.error
                self._reap()
                self.cv.wait(0.01)
            self._retire_parent(anchor)
            if anchor in self.ready:
                slot, hdr, n = self.ready.pop(anchor)
                return self.slots[slot], hdr, n, slot
            dslot, hdr, n, _, ev = self.uploaded.pop(anchor)
            return self.upload_pool.slots[dslot], hdr, n, ("gpu", dslot, ev)

    def wait_ready(
        self, among, block, *, min_ready: int = 1, coalesce_s: float = 0.0,
        first_timeout_s: float | None = None,
    ):
        """Return ready anchors, optionally coalescing arrivals after the first.

        With a bounded first wait, None means still pending at the deadline.
        An empty list from a blocking wait means no read can deliver a payload.
        """
        with self.cv:
            deadline = None if first_timeout_s is None else time.perf_counter() + first_timeout_s
            coal_deadline: float | None = None
            target = max(1, int(min_ready))
            while True:
                self._reap()
                got = [a for a in among if a in self.ready or a in self.uploaded]
                if not block:
                    return got
                if got:
                    if len(got) >= target or coalesce_s <= 0.0:
                        return got
                    now_c = time.perf_counter()
                    if coal_deadline is None:
                        coal_deadline = now_c + float(coalesce_s)
                    elif now_c >= coal_deadline:
                        return got
                if self.error is not None:
                    raise self.error
                pending_any = self._uploading > 0 or any(
                    a in self.reading
                    or (
                        a in self._order_index
                        and a not in self._started
                        and a not in self.claimed
                    )
                    for a in among
                )
                if not pending_any:
                    return got
                wait_dt = (
                    min(0.005, max(0.0005, coal_deadline - time.perf_counter()))
                    if coal_deadline is not None
                    else 0.005
                )
                if not got and deadline is not None:
                    wait_dt = min(wait_dt, deadline - time.perf_counter())
                    if wait_dt <= 0:
                        return None
                self.cv.wait(wait_dt)

    def release(self, slot, event):
        with self.cv:
            if isinstance(slot, tuple) and slot[0] == "gpu":
                self.upload_busy[slot[1]] = event
            elif isinstance(slot, tuple) and slot[0] == "cpu":
                self.busy[slot[1]] = event
            else:
                self.busy[slot] = event
            self.cv.notify_all()

    def append_plan(self, extra_plan) -> None:
        """Append additional (anchor, name) reads to a persistent prefetcher."""
        with self.cv:
            if self.closed or not extra_plan:
                return
            if not (self.reading or self.inflight):
                now_ap = time.perf_counter()
                # Exclude earlier waits from rate samples, retaining wait metrics.
                self.last_bytes_at = now_ap
                self._wave_started = now_ap
            raw_for_slab = (
                self.source.base if isinstance(self.source, LMCacheSource) else self.source
            )
            rem_for_slab = getattr(raw_for_slab, "remote", raw_for_slab)
            slabs_dict = (
                getattr(rem_for_slab, "slabs", None)
                if isinstance(rem_for_slab, S3Source)
                else None
            )
            touched_slabs: set[str] = set()
            for anchor, name in extra_plan:
                idx_p = len(self.plan)
                self._order_index[anchor] = idx_p
                self.names[anchor] = name
                self.plan.append((anchor, name))
                self._expect_parent(anchor, name)
                if slabs_dict:
                    si = slabs_dict.get(name)
                    if si is not None:
                        self._slab_entries.setdefault(si[0], []).append(
                            (int(si[1]), int(si[2]), idx_p, anchor, name)
                        )
                        touched_slabs.add(si[0])
            for sk in touched_slabs:
                self._slab_entries[sk].sort(key=lambda x: x[0])
            self.planned = len(self.plan)
            self._s3_cursor = min(self._s3_cursor, self.next)
            self._ssd_cursor = min(self._ssd_cursor, self.next)
            self.cv.notify_all()

    def close(self):
        """Stop readers and uploader cleanly before the next executor reuses memory."""
        started = time.perf_counter()
        with self.cv:
            self.closed = True
            self._pending_parents.clear()
            self._bf16e8_parents.clear()
            self.pool.clear_parents()
            cancel = getattr(self.source, "cancel", None)
            if cancel is not None:
                for a in self.inflight | self.reading:
                    cancel(self.names[a])
            self.cv.notify_all()
        for th in self.threads:
            th.join()
        if self.uploader is not None:
            self.uploader.join()
        with self.cv:
            while self._pending_ssd_copies > 0:
                self.cv.wait(0.002)
        if _cuda_ready(self.torch):
            with self.cv:
                for _, (dslot, *_, ev) in list(self.uploaded.items()):
                    self.upload_busy[dslot] = ev
                self.uploaded.clear()
                for ev in list(self.busy.values()) + list(self.upload_busy.values()):
                    if ev is not None:
                        ev.synchronize()
                self._reap()
        if getattr(self, "_active_counted", False):
            self._active_counted = False
            with _ACTIVE_PREFETCH_LOCK:
                _ACTIVE_PREFETCHERS.discard(self)
        _release_upload_owner(self)
        if lore_env("QUAIL_KV_CLOSE_EMPTY_CACHE", "1") != "0":
            release_upload_buffer()
        _release_pool_owner(self)
        if _cuda_ready(self.torch) and lore_env("QUAIL_KV_CLOSE_EMPTY_CACHE", "1") != "0":
            try:
                self.torch.cuda.empty_cache()
            except Exception:
                pass
        self.close_wait_s = time.perf_counter() - started


_MM_SPAN_SALT_CACHE: dict[tuple[str, str, int], list[int]] = {}


def mm_augmented_token_ids(
    prompt_ids, mm_spans, max_tokens: int | None = None
) -> list[int]:
    """Return a copy of `prompt_ids` (optionally truncated to `max_tokens`) with
    multimodal placeholder spans deterministically salted by content hash (`mm_hash`)
    and intra-span offset using negative int32 IDs.

    Because vocabulary token IDs are non-negative, negative int32 IDs never collide with
    text tokens, and salting by position distinguishes every sub-block boundary across
    distinct images or audio clips of identical resolution/duration.
    """
    ids = (
        list(prompt_ids[:max_tokens])
        if max_tokens is not None
        else list(prompt_ids)
    )
    if not mm_spans or not ids:
        return ids
    import numpy as np

    n = len(ids)
    for span in mm_spans:
        if len(span) >= 4:
            mm_hash, offset, length, modality = span[:4]
        else:
            mm_hash, offset, length = span[:3]
            modality = "image"
        off_i = int(offset)
        len_i = int(length)
        if off_i >= n or len_i <= 0:
            continue
        start = max(0, off_i)
        end = min(n, off_i + len_i)
        if start >= end:
            continue
        need_len = end - max(0, off_i)
        ckey = (str(modality), str(mm_hash), len_i)
        salt = _MM_SPAN_SALT_CACHE.get(ckey)
        if salt is None or len(salt) < need_len:
            gen_len = max(len_i, need_len)
            n_blks = (gen_len + 7) // 8
            seed = hashlib.sha256(f"{modality}:{mm_hash}\0".encode()).digest()
            raw = b"".join(
                hashlib.sha256(seed + struct.pack("<I", blk)).digest()
                for blk in range(n_blks)
            )
            u32 = np.frombuffer(raw, dtype="<u4")[:gen_len]
            salt = (-1 - (u32 & np.uint32(0x7FFFFFFE)).astype(np.int64)).tolist()
            if len(_MM_SPAN_SALT_CACHE) >= 4096:
                _MM_SPAN_SALT_CACHE.clear()
            _MM_SPAN_SALT_CACHE[ckey] = salt
        rel_s = start - off_i if off_i < 0 else 0
        ids[start:end] = salt[rel_s : rel_s + (end - start)]
    return ids


def align_mm_prefix_tokens(
    prefix_tokens: int,
    mm_spans,
    block_size: int = 16,
    total_prompt_tokens: int | None = None,
) -> int:
    """Ensure the stored prefix length covers all multimodal spans up to a full block
    boundary so vLLM V1 `_try_schedule_encoder_inputs` skips the modality encoder.
    """
    target = int(prefix_tokens)
    for span in mm_spans or ():
        _, offset, length = span[:3]
        end = int(offset) + int(length)
        if end > 0 and int(offset) < target:
            aligned_end = ((end + block_size - 1) // block_size) * block_size
            if aligned_end > target:
                target = aligned_end
    aligned = (target // block_size) * block_size
    if total_prompt_tokens is not None:
        max_usable = ((max(0, int(total_prompt_tokens) - 1)) // block_size) * block_size
        aligned = min(aligned, max_usable)
    return max(0, aligned)


_S3_UPLOADERS: dict[tuple, tuple] = {}
_S3_UPLOADERS_LOCK = threading.Lock()


def _resolve_dump_targets(
    dump_to: str, write_through_s3: str | None = None
) -> tuple[str | None, str | None, str]:
    """Return `(local_dir, s3_url, target_id)` for a dump destination."""
    s3_override = write_through_s3 if write_through_s3 is not None else write_through_s3_url()
    if dump_to.startswith("s3://"):
        s3_url = dump_to.rstrip("/")
        return None, s3_url, s3_url
    s3_url = s3_override.rstrip("/") if s3_override else None
    return dump_to, s3_url, dump_to


def _get_s3_write_uploader(s3_url: str):
    """Return a cached thread-safe `(boto3_s3_client, transfer_cfg, bucket, prefix)`."""
    if not s3_url.startswith("s3://"):
        raise ValueError(f"Expected s3://<bucket>/<prefix>, got {s3_url!r}")
    norm_url = s3_url.rstrip("/")
    bucket, _, prefix = norm_url[len("s3://") :].partition("/")
    prefix = prefix.strip("/")
    if not bucket:
        raise ValueError(f"Missing S3 bucket in {s3_url!r}")
    endpoint = _env("S3EMU_ENDPOINT")
    region_hint = (
        _env("QUAIL_KV_S3_REGION")
        or _env("AWS_REGION")
        or _env("AWS_DEFAULT_REGION")
        or _env("S3_REGION")
    )
    key = (norm_url, endpoint, region_hint)
    with _S3_UPLOADERS_LOCK:
        cached = _S3_UPLOADERS.get(key)
        if cached is not None:
            return cached
        import boto3
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config

        session = boto3.Session()
        region = region_hint or session.region_name or "us-east-1"
        client = session.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            config=Config(
                max_pool_connections=32,
                retries={"total_max_attempts": 3, "mode": "adaptive"},
                tcp_keepalive=True,
            ),
        )
        chunk_bytes = max(
            5 << 20,
            int(float(lore_env("QUAIL_KV_S3_CHUNK_MB", "8")) * (1 << 20)),
        )
        transfer_cfg = TransferConfig(
            multipart_threshold=chunk_bytes,
            multipart_chunksize=chunk_bytes,
            max_concurrency=4,
            use_threads=True,
        )
        entry = (client, transfer_cfg, bucket, prefix)
        _S3_UPLOADERS[key] = entry
        return entry


def _upload_dump_object_to_s3(
    s3_url: str,
    rel_name: str,
    *,
    local_path: str | None = None,
    payload_bytes: bytes | None = None,
) -> int:
    """Upload one dumped object (`.qkvpack`, `.meta`, `.lmc`, or `_manifest.json`) to S3."""
    client, transfer_cfg, bucket, prefix = _get_s3_write_uploader(s3_url)
    s3_key = f"{prefix}/{rel_name}" if prefix else rel_name
    if local_path is not None and os.path.isfile(local_path):
        nbytes = os.path.getsize(local_path)
        client.upload_file(local_path, bucket, s3_key, Config=transfer_cfg)
        return nbytes
    if payload_bytes is None:
        raise ValueError(f"Either local_path or payload_bytes is required for {rel_name}")
    buf = io.BytesIO(payload_bytes)
    client.upload_fileobj(buf, bucket, s3_key, Config=transfer_cfg)
    return len(payload_bytes)


def _snapshot_int32_tokens(prefix_ids, limit: int | None = None):
    """Copy `prefix_ids` into a detached contiguous 1-D CPU int32 numpy array."""
    import numpy as np

    parts = getattr(prefix_ids, "token_parts", None) or (prefix_ids,)
    arrays = [
        np.asarray(p.numpy() if hasattr(p, "numpy") else p, dtype=np.int32)
        for p in parts
    ]
    arr = arrays[0].copy() if len(arrays) == 1 else np.concatenate(arrays)
    return arr[:limit] if limit is not None else arr


class BF16Layers(NamedTuple):
    """Borrow a sequence of [K/V, tokens, heads, dim] views until the write returns."""

    shape: tuple[int, int, int, int, int]
    layers: Iterable


def _raw_bf16_parts(t, header, kv):
    """Consume a layer at a time, reusing at most 64 MiB of pinned staging."""
    yield header
    layers = kv.layers if isinstance(kv, BF16Layers) else kv
    count, *shape = kv.shape
    capacity = min(math.prod(shape) * 2, 64 << 20)
    if not capacity:
        raise ValueError("Empty BF16 layer")
    staging = None
    for _, layer in zip(range(count), layers, strict=True):
        if layer.dtype != t.bfloat16 or list(layer.shape) != shape:
            raise ValueError("Unexpected BF16 layer dtype or layout")
        data = layer.contiguous().view(t.uint8).reshape(-1)
        for part in data.split(capacity):
            if part.is_cuda:
                if staging is None:
                    staging = t.empty(capacity, dtype=t.uint8, pin_memory=True)
                part = staging[:part.numel()].copy_(part)
            yield memoryview(part.numpy())
        del layer, data, part


def _write_atomic_bytes(
    target_path: str, parts: Iterable[bytes | memoryview], in_ram: bool
) -> None:
    """Atomically write `parts` via a thread-unique `.tmp` file and `os.replace`."""
    tmp = f"{target_path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as f:
            for part in parts:
                f.write(part)
            if not in_ram and _env("QUAIL_KV_DUMP_FSYNC") != "0":
                f.flush()
                os.fsync(f.fileno())
                if _env("QUAIL_KV_DIRECT") == "1" and hasattr(os, "posix_fadvise"):
                    with contextlib.suppress(OSError):
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.replace(tmp, target_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def local_qkv_path(index_dir: str, name: str) -> str:
    """Optional deterministic payload striping across private local directories."""
    shards = _env("QUAIL_KV_SHARD_DIRS")
    if not shards:
        return os.path.join(index_dir, name)
    dirs = shards.split(os.pathsep)
    if (any(not os.path.isabs(d) for d in dirs) or len(name) != 68
            or not name.endswith(".qkv") or any(c not in "0123456789abcdef" for c in name[:-4])):
        raise ValueError("Expected absolute KV shard directories and a QKV content key")
    return os.path.join(dirs[int(name[:8], 16) % len(dirs)], name)


def _build_and_persist_lore_dump(
    local_dir: str | None,
    s3_url: str | None,
    stem: str,
    data_parts: Iterable[bytes | memoryview],
    size: int,
    token_arr,
    P: int,
    model: str | None,
    in_ram: bool,
    include_b256: bool,
    mm_spans=(),
    mm_meta: dict | None = None,
    start_tok: int = 0,
    full_tokens: int | None = None,
) -> tuple[float, int, int, float]:
    """Persist LORE `.qkv` + `.meta` locally and/or upload via S3 write-through."""
    t_w0 = time.perf_counter()
    qkv_name = stem + ".qkv"
    meta_name = stem + ".meta"
    qkv_path = os.path.join(local_dir, qkv_name) if local_dir is not None else None
    meta_path = os.path.join(local_dir, meta_name) if local_dir is not None else None
    if local_dir is not None:
        os.makedirs(local_dir, exist_ok=True)
        payload = local_qkv_path(local_dir, qkv_name)
        if payload == qkv_path:
            _write_atomic_bytes(qkv_path, data_parts, in_ram)
        else:
            if in_ram or s3_url:
                raise ValueError("KV sharding requires a local disk store")
            os.makedirs(os.path.dirname(payload), exist_ok=True)
            _write_atomic_bytes(payload, data_parts, False)
            try:
                os.symlink(payload, qkv_path)
            except FileExistsError:
                if not os.path.samefile(qkv_path, payload):
                    raise

    s_tok = max(0, int(start_tok or 0))
    end_tok = int(full_tokens if full_tokens is not None else (s_tok + int(P)))
    b16_list = rolling_block_digests(token_arr, 16, model)
    b32 = b16_list[(end_tok // 32) * 2 - 1] if end_tok >= 32 and len(b16_list) >= (end_tok // 32) * 2 else ""
    b64 = b16_list[(end_tok // 64) * 4 - 1] if end_tok >= 64 and len(b16_list) >= (end_tok // 64) * 4 else ""
    parent_b16 = (
        b16_list[(s_tok // 16) - 1]
        if (s_tok >= 16 and len(b16_list) >= (s_tok // 16))
        else ""
    )
    meta_obj: dict = dict(
        name=qkv_name,
        tokens=int(end_tok),
        bytes=int(size),
        b16=b16_list[-1] if b16_list else "",
        b16_chain=b16_list,
        b32=b32,
        b64=b64,
        full_sha=key_of(token_arr, model),
    )
    if s_tok > 0:
        meta_obj["start_tok"] = int(s_tok)
        meta_obj["seg_tokens"] = int(P)
        meta_obj["parent_b16"] = parent_b16
    if include_b256 and s_tok == 0:
        meta_obj["b256"] = rolling_block_digests(token_arr, LMCACHE_CHUNK, model)
    if mm_spans:
        meta_obj["mm_spans"] = [
            dict(
                hash=str(s[0]),
                offset=int(s[1]),
                length=int(s[2]),
                modality=str(s[3] if len(s) >= 4 else "image"),
            )
            for s in mm_spans
            if int(s[1]) < end_tok
        ]
    if mm_meta:
        meta_obj.update(mm_meta)
    meta_bytes = json.dumps(meta_obj).encode("utf-8")
    if local_dir is not None:
        _write_atomic_bytes(meta_path, (meta_bytes,), in_ram=True)
    host_write_s = time.perf_counter() - t_w0

    if s3_url:
        t_s3 = time.perf_counter()
        slab = f"_slabs/{qkv_name}pack"
        if qkv_path is not None:
            # The local manifest builder publishes all metadata in a single PUT.
            uploaded = _upload_dump_object_to_s3(s3_url, slab, local_path=qkv_path)
        else:
            # A direct streaming writer has no local index. Publish metadata
            # last so discovery can ignore incomplete or abandoned slabs.
            uploaded = _upload_dump_object_to_s3(s3_url, slab, payload_bytes=b"".join(data_parts))
            uploaded += _upload_dump_object_to_s3(s3_url, meta_name, payload_bytes=meta_bytes)
        return host_write_s, 1, uploaded, time.perf_counter() - t_s3
    return host_write_s, 0, 0, 0.0


def _persist_lmcache_chunks(
    local_dir: str | None,
    s3_url: str | None,
    chunk_items: list[tuple[str, bytes]],
    in_ram: bool,
) -> tuple[float, int, int, float]:
    """Persist 256-token `.lmc` chunks locally and/or upload via S3 write-through."""
    t_w0 = time.perf_counter()
    if local_dir is not None:
        os.makedirs(local_dir, exist_ok=True)
        for digest, raw in chunk_items:
            cpath = os.path.join(local_dir, f"{digest}.lmc")
            if not os.path.exists(cpath):
                _write_atomic_bytes(cpath, (raw,), in_ram)
    host_write_s = time.perf_counter() - t_w0
    if s3_url and chunk_items:
        t_s3 = time.perf_counter()
        up_bytes = 0
        for digest, raw in chunk_items:
            cname = f"{digest}.lmc"
            if local_dir is not None:
                cpath = os.path.join(local_dir, cname)
                up_bytes += _upload_dump_object_to_s3(
                    s3_url, cname, local_path=cpath
                )
            else:
                up_bytes += _upload_dump_object_to_s3(
                    s3_url, cname, payload_bytes=raw
                )
        return host_write_s, 1, up_bytes, time.perf_counter() - t_s3
    return host_write_s, 0, 0, 0.0


class AsyncDumpSink:
    """Per-session accumulator for asynchronous background dump metrics and errors."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pending = 0
        self.async_write_s = 0.0
        self.backpressure_wait_s = 0.0
        self.drain_wait_s = 0.0
        self.s3_uploaded_documents = 0
        self.s3_uploaded_bytes = 0
        self.s3_upload_s = 0.0
        self.errors: list[BaseException] = []

    def consume(self) -> dict[str, float | int]:
        with self.lock:
            snap = dict(
                async_write_s=self.async_write_s,
                wait_s=self.backpressure_wait_s + self.drain_wait_s,
                s3_uploaded_documents=self.s3_uploaded_documents,
                s3_uploaded_bytes=self.s3_uploaded_bytes,
                s3_upload_s=self.s3_upload_s,
            )
            self.async_write_s = 0.0
            self.backpressure_wait_s = 0.0
            self.drain_wait_s = 0.0
            self.s3_uploaded_documents = 0
            self.s3_uploaded_bytes = 0
            self.s3_upload_s = 0.0
            return snap


class _AsyncDumpPool:
    """Bounded background thread pool for non-blocking KV dump writes and S3 uploads."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._pool_workers = 0
        self._inflight_bytes = 0
        self._pending_tasks = 0
        self._inflight_keys: set[tuple[str, str]] = set()
        self._errors: list[BaseException] = []

    def _ensure_pool_locked(self) -> concurrent.futures.ThreadPoolExecutor:
        want = async_dump_threads()
        if self._pool is None or (self._pending_tasks == 0 and self._pool_workers != want):
            old = self._pool
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=want, thread_name_prefix="kv-dump"
            )
            self._pool_workers = want
            if old is not None:
                old.shutdown(wait=False)
        return self._pool

    def try_claim(self, target_id: str, rel_name: str) -> bool:
        key = (target_id, rel_name)
        with self._cond:
            if key in self._inflight_keys:
                return False
            self._inflight_keys.add(key)
            return True

    def try_claim_many(
        self, target_id: str, rel_names: list[str]
    ) -> list[str]:
        claimed: list[str] = []
        with self._cond:
            for name in rel_names:
                key = (target_id, name)
                if key not in self._inflight_keys:
                    self._inflight_keys.add(key)
                    claimed.append(name)
        return claimed

    def release_claims(
        self, target_id: str, rel_names: list[str] | tuple[str, ...]
    ) -> None:
        if not rel_names:
            return
        with self._cond:
            for name in rel_names:
                self._inflight_keys.discard((target_id, name))
            self._cond.notify_all()

    def is_inflight(self, target_id: str, rel_name: str) -> bool:
        with self._cond:
            return (target_id, rel_name) in self._inflight_keys

    def submit(
        self,
        byte_cost: int,
        target_id: str,
        claimed_names: list[str] | tuple[str, ...],
        fn,
        *args,
        stats_sink: AsyncDumpSink | None = None,
        **kwargs,
    ) -> float:
        max_bytes = async_dump_max_bytes()
        t_bp0 = time.perf_counter()
        with self._cond:
            while (
                max_bytes > 0
                and self._inflight_bytes > 0
                and self._inflight_bytes + byte_cost > max_bytes
            ):
                self._cond.wait(0.05)
            bp_wait_s = time.perf_counter() - t_bp0
            self._inflight_bytes += byte_cost
            self._pending_tasks += 1
            if stats_sink is not None:
                with stats_sink.lock:
                    stats_sink.pending += 1
                    stats_sink.backpressure_wait_s += bp_wait_s
            pool = self._ensure_pool_locked()

        def _runner():
            err: BaseException | None = None
            res = (0.0, 0, 0, 0.0)
            try:
                res = fn(*args, **kwargs)
            except BaseException as exc:
                err = exc
            finally:
                host_w_s, s3_docs, s3_bytes, s3_s = res
                if stats_sink is not None:
                    with stats_sink.lock:
                        stats_sink.async_write_s += host_w_s
                        stats_sink.s3_uploaded_documents += s3_docs
                        stats_sink.s3_uploaded_bytes += s3_bytes
                        stats_sink.s3_upload_s += s3_s
                        if err is not None:
                            stats_sink.errors.append(err)
                        stats_sink.pending -= 1
                with self._cond:
                    self._inflight_bytes = max(0, self._inflight_bytes - byte_cost)
                    self._pending_tasks = max(0, self._pending_tasks - 1)
                    for name in claimed_names:
                        self._inflight_keys.discard((target_id, name))
                    if err is not None and stats_sink is None:
                        self._errors.append(err)
                    self._cond.notify_all()

        pool.submit(_runner)
        return bp_wait_s

    def flush(self, stats_sink: AsyncDumpSink | None = None) -> float:
        t0 = time.perf_counter()
        with self._cond:
            if stats_sink is None:
                while self._pending_tasks > 0:
                    self._cond.wait(0.05)
                errs = list(self._errors)
                self._errors.clear()
            else:
                while True:
                    with stats_sink.lock:
                        done = stats_sink.pending <= 0
                    if done:
                        break
                    self._cond.wait(0.05)
                with stats_sink.lock:
                    stats_sink.drain_wait_s += time.perf_counter() - t0
                    errs = list(stats_sink.errors)
                    stats_sink.errors.clear()
        if errs:
            raise errs[0]
        return time.perf_counter() - t0


_ASYNC_DUMP_POOL = _AsyncDumpPool()


def flush_all_async_dumps() -> float:
    """Wait for all global background dump/write-through uploads and return wait seconds."""
    return float(_ASYNC_DUMP_POOL.flush(None))


def flush_async_dumps(stats_sink: AsyncDumpSink | None = None) -> float:
    """Block until all queued asynchronous KV dump writes and S3 uploads complete."""
    return _ASYNC_DUMP_POOL.flush(stats_sink)


def _atexit_flush_async_dumps() -> None:
    with contextlib.suppress(Exception):
        _ASYNC_DUMP_POOL.flush()


atexit.register(_atexit_flush_async_dumps)


def salted_model_id(model: str | None, kv_dtype=None) -> str | None:
    """Return dtype-salted model identifier for content addressing.

    Preserves unsalted `model` for `bfloat16` (100% backward compatibility with
    existing S3/NVMe `.qkv` stores) while isolating `fp16`, `fp8_e4m3fn`, `fp8_e5m2`,
    `fp32`, `int8`, and `nvfp4`/`int4` KV entries from cross-dtype collisions.
    """
    if kv_dtype is None:
        return model
    from lore.core import kv_codec

    s = str(kv_dtype).lower().replace("torch.", "").strip()
    dt_id = kv_codec.NAME_TO_DTYPE_ID.get(s)
    if dt_id is None or dt_id == kv_codec.DTypeId.BF16:
        return model
    canon = kv_codec.DTYPE_NAMES[dt_id]
    return f"{model}@{canon}" if model else f"@{canon}"


def dump_target_has(
    dump_to: str,
    prefix_ids,
    model: str | None,
    dump_mode: str = "lore",
    mm_spans=(),
    write_through_s3: str | None = None,
    kv_dtype=None,
) -> bool:
    """Return True if `prefix_ids` is already on disk or in-flight for `dump_to`."""
    eff_model = salted_model_id(model, kv_dtype)
    local_dir, _s3_url, target_id = _resolve_dump_targets(dump_to, write_through_s3)
    aug_ids = mm_augmented_token_ids(prefix_ids, mm_spans) if mm_spans else prefix_ids
    if dump_mode == "lmcache":
        digests = rolling_block_digests(aug_ids, LMCACHE_CHUNK, eff_model)
        if not digests:
            return True
        for digest in digests:
            cname = f"{digest}.lmc"
            on_disk = local_dir is not None and os.path.exists(
                os.path.join(local_dir, cname)
            )
            if not on_disk and not _ASYNC_DUMP_POOL.is_inflight(target_id, cname):
                return False
        return True
    stem = key_of(aug_ids, eff_model)
    qkv_name = stem + ".qkv"
    if _ASYNC_DUMP_POOL.is_inflight(target_id, qkv_name):
        return True
    if local_dir is not None:
        return os.path.exists(os.path.join(local_dir, qkv_name)) and os.path.exists(
            os.path.join(local_dir, stem + ".meta")
        )
    return False


def dump_kv_tensor(
    t,
    kv,
    prefix_ids,
    dump_to: str,
    model: str | None,
    codec_name: str = "bf16e8",
    dump_mode: str = "lore",
    mm_spans=(),
    mm_meta: dict | None = None,
    *,
    logical_dtype: str | None = None,
    kv_scales=None,
    async_write: bool = False,
    write_through_s3: str | None = None,
    stats_sink: AsyncDumpSink | None = None,
) -> tuple[str, int]:
    """Serialize a `[L, 2, P, H, D]` KV tensor of ANY supported dtype (`bf16`, `fp16`,
    `fp8_e4m3fn`, `fp8_e5m2`, `fp32`, `int8`, packed `nvfp4`/`int4` + optional `kv_scales`)
    into `dump_to` in LORE (`.qkv` + `.meta`) or LMCache (`.lmc` 256-token chunks) format.
    """
    layered = isinstance(kv, BF16Layers)
    if layered and (dump_mode != "lore" or codec_name != "bf16" or async_write
                    or dump_to.startswith("s3://") or logical_dtype is not None
                    or kv_scales is not None or kv.shape[1] != 2 or min(kv.shape) <= 0):
        raise ValueError("Layered dumps require a synchronous local BF16 store")
    dtype = t.bfloat16 if layered else kv.dtype
    if dump_mode == "lore":
        validate_bf16_kv(dtype, codec_name)
        if logical_dtype is not None:
            validate_bf16_kv(logical_dtype, codec_name)
    eff_model = (
        model
        if dump_mode == "lmcache"
        else salted_model_id(model, logical_dtype or dtype)
    )
    local_dir, s3_url, target_id = _resolve_dump_targets(dump_to, write_through_s3)
    if local_dir is not None:
        os.makedirs(local_dir, exist_ok=True)
    aug_ids = mm_augmented_token_ids(prefix_ids, mm_spans)
    L, _, P, H, D = kv.shape
    aug_ids = aug_ids[:P]
    in_ram = bool(local_dir and local_dir.startswith("/dev/shm"))

    if dump_mode == "lmcache":
        digests = rolling_block_digests(aug_ids, LMCACHE_CHUNK, model)
        if not digests:
            return "", 0
        missing_pairs = [
            (idx, digest)
            for idx, digest in enumerate(digests)
            if local_dir is None
            or not os.path.exists(os.path.join(local_dir, f"{digest}.lmc"))
        ]
        claimed_names = _ASYNC_DUMP_POOL.try_claim_many(
            target_id, [f"{d}.lmc" for _, d in missing_pairs]
        )
        if not claimed_names:
            return digests[-1], 0
        claimed_set = set(claimed_names)
        try:
            total = len(digests) * LMCACHE_CHUNK
            token_major = kv[:, :, :total].permute(2, 0, 1, 3, 4).contiguous()
            chunk_items: list[tuple[str, bytes]] = []
            written = 0
            for idx, digest in missing_pairs:
                if f"{digest}.lmc" not in claimed_set:
                    continue
                chunk = token_major[idx * LMCACHE_CHUNK : (idx + 1) * LMCACHE_CHUNK]
                raw = _host_bytes(t, chunk.contiguous().view(t.uint8).view(-1))
                chunk_items.append((digest, raw))
                written += len(raw)
        except BaseException:
            _ASYNC_DUMP_POOL.release_claims(target_id, claimed_names)
            raise
        if async_write:
            _ASYNC_DUMP_POOL.submit(
                written,
                target_id,
                claimed_names,
                _persist_lmcache_chunks,
                local_dir,
                s3_url,
                chunk_items,
                in_ram,
                stats_sink=stats_sink,
            )
        else:
            try:
                host_w_s, s3_docs, s3_bytes, s3_s = _persist_lmcache_chunks(
                    local_dir, s3_url, chunk_items, in_ram
                )
                if stats_sink is not None:
                    with stats_sink.lock:
                        stats_sink.async_write_s += host_w_s
                        stats_sink.s3_uploaded_documents += s3_docs
                        stats_sink.s3_uploaded_bytes += s3_bytes
                        stats_sink.s3_upload_s += s3_s
            finally:
                _ASYNC_DUMP_POOL.release_claims(target_id, claimed_names)
        return digests[-1], written

    stem = key_of(aug_ids, eff_model)
    qkv_name = stem + ".qkv"
    if not _ASYNC_DUMP_POOL.try_claim(target_id, qkv_name):
        return qkv_name, 0
    if local_dir is not None:
        qkv_path = os.path.join(local_dir, qkv_name)
        meta_path = os.path.join(local_dir, stem + ".meta")
        if os.path.exists(qkv_path) and os.path.exists(meta_path):
            _ASYNC_DUMP_POOL.release_claims(target_id, (qkv_name,))
            return qkv_name, os.path.getsize(qkv_path)

    _nvcomp_ok = False
    if codec_name in ("bf16e8", "bf16z") and kv.is_cuda:
        try:
            import nvidia.nvcomp  # noqa: F401
            _nvcomp_ok = True
        except Exception:
            _nvcomp_ok = False
    use_qkv3 = (
        codec_name in TBP_CODEC_NAMES
        or (codec_name in ("bf16e8", "bf16z") and not _nvcomp_ok)
        or dtype != t.bfloat16
        or logical_dtype is not None
        or kv_scales is not None
    )
    try:
        if use_qkv3:
            from lore.core import kv_codec

            raw_only = codec_name == "raw" or (
                codec_name == "bf16" and kv.dtype != t.bfloat16 and logical_dtype is None
            )
            fp16_compact = True if codec_name == "fp16p8" else (False if codec_name == "fp16e5" else None)
            groups = [
                kv_codec.PlaneGroupInput(
                    kind=kv_codec.GroupKind.FULL_KV,
                    tensor=kv,
                    n_tokens=P,
                    heads=H,
                    dim=D,
                    logical_hint=logical_dtype,
                )
            ]
            if kv_scales is not None:
                groups.append(
                    kv_codec.PlaneGroupInput(
                        kind=kv_codec.GroupKind.KV_SCALE,
                        tensor=kv_scales,
                        n_tokens=int(kv_scales.shape[2]) if kv_scales.ndim == 5 else 1,
                        heads=int(kv_scales.shape[3]) if kv_scales.ndim == 5 else 0,
                        dim=int(kv_scales.shape[4]) if kv_scales.ndim == 5 else 0,
                    )
                )
            hdr, payload = kv_codec.encode_qkv3_groups(
                t,
                groups,
                P,
                cid=CODECS["raw" if raw_only else "tbp"],
                raw_only=raw_only,
                fp16_compact=fp16_compact,
                total_layers=L,
            )
        else:
            streaming = codec_name == "bf16" and local_dir and not async_write
            payload, ext = (None, (0, 0)) if streaming else encode(t, kv, codec_name)
            if codec_name == "bf16e8" and os.getenv("LORE_BUILD_TILES") == "1":
                from lore.vllm.hybrid_tiles import pack_tiles

                if not local_dir or s3_url:
                    raise ValueError("Seekable BF16E8 requires a local store")
                pack_tiles(t, kv, local_qkv_path(local_dir, qkv_name))
            if codec_name == "bf16e8" and _env("QUAIL_KV_VERIFY_ENCODE") == "1":
                # Untimed materialization diagnostic. Check even signed zero
                # and NaN payloads against the original BF16 activation bits.
                encoded = t.frombuffer(bytearray(payload), dtype=t.uint8).to(kv.device)
                restored = decode(t, encoded, CODECS[codec_name], L, H, D, P, ext, piece_table(payload))
                if not t.equal(kv.view(t.int16), restored.view(t.int16)):
                    raise RuntimeError(f"Lossless BF16E8 check failed for {qkv_name}")
                del restored, encoded
            hdr = (
                _HDR.pack(MAGIC, P, L, H, D, CODECS[codec_name]) + _EXT.pack(*ext)
            ).ljust(HEADER_BYTES, b"\0")
        if payload is None:
            size = len(hdr) + math.prod(kv.shape) * 2
            data_parts = _raw_bf16_parts(t, hdr, kv)
        else:
            size = len(hdr) + len(payload)
            data_parts = [hdr, payload]
        token_arr = _snapshot_int32_tokens(aug_ids, P)
        spans_copy = tuple(mm_spans) if mm_spans else ()
        meta_copy = dict(mm_meta) if mm_meta else {}
        if use_qkv3:
            meta_copy.setdefault(
                "kv_dtype",
                logical_dtype or str(kv.dtype).replace("torch.", ""),
            )
        meta_copy = meta_copy or None
    except BaseException:
        _ASYNC_DUMP_POOL.release_claims(target_id, (qkv_name,))
        raise

    if async_write:
        _ASYNC_DUMP_POOL.submit(
            size,
            target_id,
            (qkv_name,),
            _build_and_persist_lore_dump,
            local_dir,
            s3_url,
            stem,
            data_parts,
            size,
            token_arr,
            P,
            eff_model,
            in_ram,
            True,
            spans_copy,
            meta_copy,
            stats_sink=stats_sink,
        )
    else:
        try:
            host_w_s, s3_docs, s3_bytes, s3_s = _build_and_persist_lore_dump(
                local_dir,
                s3_url,
                stem,
                data_parts,
                size,
                token_arr,
                P,
                eff_model,
                in_ram,
                True,
                spans_copy,
                meta_copy,
            )
            if stats_sink is not None:
                with stats_sink.lock:
                    stats_sink.async_write_s += host_w_s
                    stats_sink.s3_uploaded_documents += s3_docs
                    stats_sink.s3_uploaded_bytes += s3_bytes
                    stats_sink.s3_upload_s += s3_s
        finally:
            _ASYNC_DUMP_POOL.release_claims(target_id, (qkv_name,))
    return qkv_name, size


def rolling_block_digests(
    prefix_ids, block_size: int = 16, model: str | None = None
) -> list[str]:
    """Rolling 16-byte SHA-256 hex digest at every `block_size`-token boundary."""
    import numpy as np

    parts = getattr(prefix_ids, "token_parts", None) or (prefix_ids,)
    arrays = [
        np.asarray(p.numpy() if hasattr(p, "numpy") else p, dtype=np.int32)
        for p in parts
    ]
    arr = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
    num_blocks = int(arr.size) // block_size
    if num_blocks <= 0:
        return []
    raw = arr[: num_blocks * block_size].tobytes()
    step = block_size * 4
    digest = hashlib.sha256(f"{model}\0".encode() if model else b"")
    out = []
    for idx in range(num_blocks):
        digest.update(raw[idx * step : (idx + 1) * step])
        out.append(digest.hexdigest()[:32])
    return out


def key_of(prefix_ids, model=None) -> str:
    """The store key of a prefix: sha256 of the model's name and the token ids.

    Models that share a tokenizer and a KV geometry (Qwen3-4B and -8B) would
    otherwise read each other's KV without an error.
    """
    import numpy as np

    digest = hashlib.sha256(f"{model}\0".encode() if model else b"")
    # the same bytes as the whole sequence at once, part by part (a TokenConcat
    # iterates one token at a time)
    parts = getattr(prefix_ids, "token_parts", None) or (prefix_ids,)
    for part in parts:
        values = part.numpy() if hasattr(part, "numpy") else part
        digest.update(np.asarray(values, dtype=np.int32).tobytes())
    return digest.hexdigest()


def seg_key_of(prefix_ids, start_tok: int = 0, model=None) -> str:
    """Store key of an incremental prefix-tree segment `[start_tok, len(prefix_ids))`.

    Reduces identically to `key_of(prefix_ids, model)` when `start_tok == 0`.
    """
    s_tok = max(0, int(start_tok or 0))
    if s_tok == 0:
        return key_of(prefix_ids, model)
    import numpy as np

    digest = hashlib.sha256(
        f"{model or ''}\0seg:{s_tok}\0".encode()
    )
    parts = getattr(prefix_ids, "token_parts", None) or (prefix_ids,)
    for part in parts:
        values = part.numpy() if hasattr(part, "numpy") else part
        digest.update(np.asarray(values, dtype=np.int32).tobytes())
    return digest.hexdigest()


class KVStore:
    """Per-executor helper: lookup, load into the arena, dump from the arena, stats."""

    columnar_index = None
    columnar_stats = None
    columnar_decode_stats = None
    columnar_decode_plan = None

    def __init__(self, torch, arena, model=None):
        self.torch = torch
        self.arena = arena
        arena_dt = getattr(arena, "dtype", None)
        if arena_dt is None and getattr(arena, "k", None):
            arena_dt = arena.k[0].dtype
        self.model = salted_model_id(model, arena_dt)  # part of every store key
        self.load_dir = (
            None
            if getattr(_THREAD_SOURCE_WRAPPER, "disable_load", False)
            else store_dir()
        )
        self.dump_to = dump_dir()
        self.codec = codec()
        if self.load_dir or self.dump_to:
            validate_bf16_kv(arena_dt, self.codec)
        self.source = open_source(self.load_dir) if self.load_dir else None
        budget = _env("QUAIL_KV_DUMP_BUDGET_GB")
        self.dump_budget = None if budget is None else float(budget) * 1e9
        self.loaded_documents = 0
        self.loaded_tokens = 0
        self.loaded_bytes = 0
        self.read_s = 0.0  # store -> pinned host
        self.copy_s = 0.0  # host -> GPU + decode + scatter into pages
        self.dumped_documents = 0
        self.dumped_bytes = 0
        self.dump_s = 0.0
        self.dump_async_write_s = 0.0
        self.dump_wait_s = 0.0
        self.s3_uploaded_documents = 0
        self.s3_uploaded_bytes = 0
        self.s3_upload_s = 0.0
        self._async_dump_sink = AsyncDumpSink()
        self.missing = 0
        self._pinned = None
        self._copy_stream = None
        self.prefetcher = None
        self._consumed = set()
        self._restores = []  # (tokens, start event, end event) of timed restores
        layers, heads, dim = self._geometry()
        if isinstance(self.source, LMCacheSource):
            self.source.set_geometry(layers, heads, dim)
        device = self.arena.k[0].device
        # the model's name too: Qwen3-4B and -8B share the KV geometry, not the time
        dtype = str(self.arena.k[0].dtype).replace("torch.", "")
        hw = (
            hardware_name(torch, device)
            if str(device).startswith("cuda")
            else f"cpu {cpu_name()}"
        )
        set_hardware(f"{model or 'model'} {hw} {layers}x{heads}x{dim} {dtype}")
        self.columnar_index = None
        self.columnar_stats = None
        if self.source is not None and not isinstance(self.source, LMCacheSource):
            from lore.core import kv_columnar

            if kv_columnar.columnar_enabled():
                if kv_columnar.ColumnarIndex.exists(self.source):
                    self.columnar_index = kv_columnar.ColumnarIndex.load(
                        self.source, self.load_dir
                    )
                    wrap_fn = getattr(_THREAD_SOURCE_WRAPPER, "fn", None)
                    if wrap_fn is not None:
                        wrapped = wrap_fn(self.columnar_index, self.source)
                        self.source = wrapped
                        self.columnar_index.source = wrapped
                elif kv_columnar.columnar_required():
                    raise RuntimeError(
                        f"QUAIL_KV_COLUMNAR=force set but {self.load_dir!r} "
                        f"has no columnar index ({kv_columnar.MANIFEST_FILE})"
                    )
        self.wait_s = 0.0  # main thread blocked waiting for a prefetched file
        self.prefetched_documents = 0
        self.direct_read_stats = {}
        self.fallback_documents = 0
        self.early_fallback_documents = 0
        self.loaded_lengths = []
        self.plan_model = None
        self.plan_models = None
        self.plan_tiers = None

    # ---- lookup -------------------------------------------------------
    def key_hex(self, prefix_ids) -> str:
        """The prefix's sha256 hex key, cached once per prefix object."""
        cache = self.__dict__.setdefault("_keys", {})
        hit = cache.get(id(prefix_ids))
        if hit is None or hit[0] is not prefix_ids:
            hit = (prefix_ids, key_of(prefix_ids, self.model))
            cache[id(prefix_ids)] = hit
        return hit[1]

    def name(self, prefix_ids):
        """The prefix's file name; hashed once per prefix object."""
        cache = self.__dict__.setdefault("_names", {})
        hit = cache.get(id(prefix_ids))
        if hit is None or hit[0] is not prefix_ids:
            khex = self.key_hex(prefix_ids)
            col_idx = getattr(self, "columnar_index", None)
            if col_idx is not None:
                hit = (prefix_ids, khex)
            else:
                hit = (prefix_ids, self.source.name(khex))
            cache[id(prefix_ids)] = hit
        return hit[1]

    def size(self, name):
        """The stored file's size, asked of the source once."""
        cache = self.__dict__.setdefault("_sizes", {})
        if name not in cache:
            col_idx = getattr(self, "columnar_index", None)
            if col_idx is not None and col_idx.has_key(name):
                cache[name] = col_idx.total_bytes(name)
            else:
                cache[name] = self.source.size(name)
        return cache[name]

    def _ensure_segment_index(self) -> bool:
        """Lazily index incremental prefix-tree segments (`start_tok > 0`) if present."""
        if "_has_delta_segments" in self.__dict__:
            return bool(self._has_delta_segments)
        self._has_delta_segments = False
        self._seg_by_b16: dict[str, tuple[str, int, int, int, str]] = {}
        self._seg_by_full_sha: dict[str, tuple[str, int, int, int, str]] = {}
        if self.source is None or isinstance(self.source, LMCacheSource):
            return False
        raw_src = getattr(self.source, "remote", self.source)
        meta_dicts: list[dict] = []
        prefix_s3 = ""
        m_meta = getattr(raw_src, "manifest_meta", None)
        if isinstance(m_meta, dict) and m_meta:
            meta_dicts = list(m_meta.values())
            prefix_s3 = getattr(raw_src, "prefix", "").strip("/")
        elif self.load_dir and not str(self.load_dir).startswith("s3://") and os.path.isdir(self.load_dir):
            mpath = os.path.join(self.load_dir, MANIFEST_NAME)
            if os.path.isfile(mpath):
                try:
                    with open(mpath) as mf:
                        mp = json.load(mf)
                    if isinstance(mp.get("meta"), dict):
                        meta_dicts = list(mp["meta"].values())
                except (OSError, ValueError):
                    meta_dicts = []
            if not meta_dicts:
                for entry in os.scandir(self.load_dir):
                    if entry.is_file() and entry.name.endswith(".meta"):
                        try:
                            with open(entry.path) as mf:
                                meta_dicts.append(json.load(mf))
                        except (OSError, ValueError):
                            pass
        if not meta_dicts or not any(int(m.get("start_tok") or 0) > 0 for m in meta_dicts if isinstance(m, dict)):
            return False
        for m in meta_dicts:
            if not isinstance(m, dict):
                continue
            try:
                qname = str(m["name"])
                s_tok = max(0, int(m.get("start_tok") or 0))
                e_tok = int(m["tokens"])
                sz = int(m["bytes"])
                p_b16 = str(m.get("parent_b16") or "")
                b16_d = str(m.get("b16") or "")
                f_sha = str(m.get("full_sha") or "")
                resolved_name = (
                    (f"{prefix_s3}/{qname}" if prefix_s3 else qname)
                    if m_meta is not None
                    else self.source.name(qname[:-4] if qname.endswith(".qkv") else qname)
                )
                rec = (resolved_name, s_tok, e_tok, sz, p_b16)
                if b16_d and e_tok % 16 == 0:
                    self._seg_by_b16[b16_d] = rec
                elif b16_d and b16_d not in self._seg_by_b16:
                    self._seg_by_b16[b16_d] = rec
                if f_sha:
                    self._seg_by_full_sha[f_sha] = rec
            except (KeyError, ValueError, TypeError):
                continue
        self._has_delta_segments = bool(self._seg_by_b16 or self._seg_by_full_sha)
        return self._has_delta_segments

    def resolve_segment_chain(
        self, prefix_ids, after_tok: int = 0
    ) -> list[tuple[str, int, int, int]] | None:
        """Resolve contiguous stored segments `[(name, start_tok, end_tok, nbytes), ...]`
        covering `[after_tok, len(prefix_ids))` in a prefix-tree segmented store."""
        if not self._ensure_segment_index():
            return None
        cache = self.__dict__.setdefault("_seg_chains", {})
        ckey = (id(prefix_ids), int(after_tok))
        cached = cache.get(ckey)
        if cached is not None and cached[0] is prefix_ids:
            return cached[1]
        L_p = len(prefix_ids)
        if L_p <= after_tok:
            cache[ckey] = (prefix_ids, [])
            return []
        f_sha = key_of(prefix_ids, self.model)
        leaf = self._seg_by_full_sha.get(f_sha)
        if leaf is None and L_p % 16 == 0 and L_p >= 16:
            b16s = rolling_block_digests(prefix_ids, 16, self.model)
            if b16s:
                cand = self._seg_by_b16.get(b16s[-1])
                if cand is not None and cand[2] == L_p:
                    leaf = cand
        if leaf is None or leaf[2] != L_p:
            cache[ckey] = (prefix_ids, None)
            return None
        chain_rev: list[tuple[str, int, int, int]] = []
        cur = leaf
        guard = 0
        while cur is not None and guard < 4096:
            guard += 1
            r_name, s_tok, e_tok, sz, p_b16 = cur
            if e_tok <= after_tok:
                break
            if not self.source.exists(r_name):
                cache[ckey] = (prefix_ids, None)
                return None
            chain_rev.append((r_name, s_tok, e_tok, sz))
            if s_tok <= after_tok:
                break
            if not p_b16:
                cache[ckey] = (prefix_ids, None)
                return None
            nxt = self._seg_by_b16.get(p_b16)
            if nxt is None or nxt[2] != s_tok:
                cache[ckey] = (prefix_ids, None)
                return None
            cur = nxt
        if not chain_rev:
            cache[ckey] = (prefix_ids, None)
            return None
        chain = list(reversed(chain_rev))
        if chain[0][1] > after_tok or chain[-1][2] != L_p:
            cache[ckey] = (prefix_ids, None)
            return None
        for idx in range(1, len(chain)):
            if chain[idx][1] != chain[idx - 1][2]:
                cache[ckey] = (prefix_ids, None)
                return None
        cache[ckey] = (prefix_ids, chain)
        return chain

    def anchor_load_bytes(self, prefix_ids, after_tok: int = 0) -> int:
        chain = self.resolve_segment_chain(prefix_ids, after_tok=after_tok)
        if chain is not None:
            return sum(seg[3] for seg in chain)
        return self.size(self.name(prefix_ids))

    def has(self, prefix_ids) -> bool:
        if self.source is None:
            return False
        if isinstance(self.source, LMCacheSource):
            ok = self.lmcache_matched_tokens(prefix_ids) > 0
            self.missing += int(not ok)
            return ok
        col_idx = getattr(self, "columnar_index", None)
        if col_idx is not None:
            ok = col_idx.has_key(self.key_hex(prefix_ids))
            self.missing += int(not ok)
            return ok
        if isinstance(self.source, LMCacheSource):
            ok = self.lmcache_matched_tokens(prefix_ids) > 0
            self.missing += int(not ok)
            return ok
        ok = self.source.exists(self.name(prefix_ids))
        if not ok and self._ensure_segment_index():
            ok = self.resolve_segment_chain(prefix_ids, after_tok=0) is not None
        self.missing += int(not ok)
        return ok

    def lmcache_matched_tokens(self, prefix_ids) -> int:
        """Bind contiguous hit 256-token LMCache chunks and return hit tokens."""
        if not isinstance(self.source, LMCacheSource):
            return 0
        cache = self.__dict__.setdefault("_lmc_hits", {})
        hit = cache.get(id(prefix_ids))
        if hit is not None and hit[0] is prefix_ids:
            return hit[1]
        vname = self.name(prefix_ids)
        digests = rolling_block_digests(prefix_ids, LMCACHE_CHUNK, self.model)
        chunks = []
        for digest in digests:
            cfile = self.source.chunk_name(digest)
            if not self.source.base.exists(cfile):
                break
            chunks.append(cfile)
        self.source.bind(vname, chunks)
        matched = len(chunks) * LMCACHE_CHUNK
        cache[id(prefix_ids)] = (prefix_ids, matched)
        return matched

    def _profiled_plan_overheads(
        self,
        lengths,
        stored_active,
        sizes,
        active,
        suffix_tokens,
        shared_tokens,
        chunk_budget=None,
        decode_passes=0,
    ):
        """Hardware-profiled planning overheads shared by `plan()` and `predict()`.

        Returns `(t_dec_us, h2d_bps, fixed_gpu_s, tail_io_s)` so the planner and
        predictor optimize and evaluate the exact same effective GPU/I/O objective.
        """
        entry = measured() or {}
        is_profiled = bool(entry.get("profiled") and not _env("QUAIL_KV_A1_MS"))
        if not is_profiled:
            return decode_us(), 0.0, 0.0, 0.0
        t_rest_us = restore_contended_us()
        h2d_bps = float(entry.get("h2d_Bps") or 0.0)
        host_pass_s = pass_host_s() or 0.0
        dec_p = max(0, int(decode_passes or 0))
        # Estimate typical pass count (half stored loaded as neutral pre-solve estimate).
        total_sfx_tok = len(active) * max(0, int(suffix_tokens or 0))
        fresh_tok = sum(
            max(0, lengths[a] - (shared_tokens[a] if a < len(shared_tokens) else 0))
            for a in active
        )
        stored_tok = sum(
            max(0, lengths[a] - (shared_tokens[a] if a < len(shared_tokens) else 0))
            for a in stored_active
        )
        est_prefill_tok = max(0, fresh_tok - stored_tok // 2)
        if chunk_budget and chunk_budget > 0 and host_pass_s > 0.0:
            est_passes = (
                max(1, math.ceil((est_prefill_tok + total_sfx_tok) / float(chunk_budget)))
                + dec_p
            )
        elif host_pass_s > 0.0:
            est_passes = 1 + dec_p
        else:
            est_passes = 0
        fixed_gpu_s = est_passes * host_pass_s
        if stored_active:
            mean_bytes = sum(sizes[a] for a in stored_active) / len(stored_active)
            mean_tok = sum(lengths[a] for a in stored_active) / len(stored_active)
            tail_io_s = (
                (mean_bytes / h2d_bps if h2d_bps > 0.0 else 0.0)
                + mean_tok * (decode_us() * 1e-6)
                + host_pass_s
            )
        else:
            tail_io_s = 0.0
        return t_rest_us, h2d_bps, fixed_gpu_s, tail_io_s

    def predict(
        self,
        lengths,
        prefixes,
        stored,
        suffix_tokens,
        suffix_squares=None,
        prefix_tree=None,
        doc_suffix_s=None,
        active_anchors=None,
        chunk_budget=None,
        decode_passes=0,
        chosen_override=None,
        gpu_scale=1.0,
    ):
        """Predicted query seconds for recompute-all, load-all, and LORE."""
        model = read_model(self.load_dir)
        rate = planned_bps(model)
        t_dec = decode_us() * 1e-6
        g_scale = max(0.25, float(gpu_scale))
        active = (
            list(range(len(lengths)))
            if active_anchors is None
            else list(active_anchors)
        )
        active_set = set(active)
        stored_set = set(stored) & active_set
        every = [self.name(p) for p in prefixes]
        shared_recompute = tree_shared_lengths(lengths, every, set(), prefix_tree)
        shared_load = tree_shared_lengths(lengths, every, stored_set, prefix_tree)
        if self._ensure_segment_index():
            sizes = {
                a: self.anchor_load_bytes(
                    prefixes[a],
                    after_tok=(shared_load[a] if a < len(shared_load) else 0),
                )
                for a in stored_set
            }
            size = sum(sizes.values())
        else:
            sizes = {a: self.size(every[a]) for a in stored_set}
            size = sum(sizes.values())
        start = startup_seconds(len(active))

        def gpu(sfx):
            load = sum(
                (
                    max(0, lengths[a] - (shared_load[a] if self._ensure_segment_index() else 0)) * t_dec
                    + restore_overhead_s(lengths[a])
                    + g_scale * sfx(a)
                )
                if a in stored_set
                else g_scale * (incremental_prefill_seconds(lengths[a], shared_load[a]) + sfx(a))
                for a in active
            )
            recompute = sum(
                g_scale * (incremental_prefill_seconds(lengths[a], shared_recompute[a]) + sfx(a))
                for a in active
            )
            return load, recompute

        if doc_suffix_s is not None:
            sfx_fn = lambda a: doc_suffix_s[a]
        else:
            sfx_fn = lambda a: document_suffix_seconds(
                lengths[a], suffix_tokens, suffix_squares
            )
        load, recompute = gpu(sfx_fn)
        effective_lengths = shared_prefix_lengths(lengths, every, stored_set)
        sfx_total = sum(sfx_fn(a) for a in active) if plan_suffix() else 0.0
        lore_ms = {}
        if chosen_override is None:
            # Keep cost_plan() on uncontended SM restore work (decode_us) so concurrent
            # restore contention / H2D copy-engine overlap never tricks the planner into
            # over-loading into I/O-bound territory (while predict() still accounts for
            # contended restore, H2D, pass launch, tail, and balanced overlap bubble).
            chosen = cost_plan(
                effective_lengths,
                sorted(stored_set),
                sizes,
                model,
                suffix_s=sfx_total,
                shared_tokens=shared_load,
                active_anchors=active,
                makespan_out=lore_ms,
                gpu_scale=g_scale,
                parent=getattr(prefix_tree, "parent", None) if prefix_tree is not None else None,
            )
        else:
            chosen = sorted(set(chosen_override) & stored_set)

        # Compute raw (uncontended lower-bound) gpu_lore and io_lore for chosen set
        # so T_lore_lb remains directly comparable with the analytical Eq. (4) bound.
        chosen_set = set(chosen)
        gpu_lore_raw = g_scale * (decode_seconds() + sfx_total)
        gpu_recomp_part = 0.0
        for a in active:
            if a in chosen_set:
                gpu_lore_raw += (
                    effective_lengths[a] * t_dec
                    + restore_overhead_s(effective_lengths[a])
                )
            else:
                p_a = g_scale * incremental_prefill_seconds(
                    effective_lengths[a], shared_load[a]
                )
                gpu_lore_raw += p_a
                gpu_recomp_part += p_a
        cs_ch = sum(read_seconds(model, sizes[a]) for a in chosen)
        tb_ch = sum(sizes[a] for a in chosen)
        io_lore_raw = (
            0.0
            if tb_ch == 0
            else model["alpha_s"]
            + max(cs_ch / model["connections"], tb_ch / model["agg_Bps"])
        )

        # Analytical execution overheads derived purely from the hardware profile:
        # (1) per-pass host launch cost, (2) contended GPU restore + partial
        # unoverlapped PCIe H2D transfer cost, (3) last-document pipeline drain
        # tail, and (4) balanced async pass-boundary / host-dispatch overlap bubble.
        entry = measured() or {}
        is_profiled = bool(entry.get("profiled") and not _env("QUAIL_KV_A1_MS"))
        host_pass_s = (pass_host_s() or 0.0) if is_profiled else 0.0
        extra_rest_rate = (
            max(0.0, restore_contended_us() - decode_us()) * 1e-6
            if is_profiled
            else 0.0
        )
        h2d_bps = float(entry["h2d_Bps"]) if (is_profiled and entry.get("h2d_Bps")) else 0.0
        dec_p = max(0, int(decode_passes or 0))
        total_sfx_tok = len(active) * max(0, int(suffix_tokens or 0))
        prefill_tok_lore = sum(
            max(0, effective_lengths[a] - shared_load[a])
            for a in active
            if a not in chosen_set
        )
        prefill_tok_rec = sum(
            max(0, lengths[a] - shared_recompute[a]) for a in active
        )
        prefill_tok_all = sum(
            max(0, effective_lengths[a] - shared_load[a])
            for a in active
            if a not in stored_set
        )
        if chunk_budget and chunk_budget > 0 and host_pass_s > 0.0:
            n_recomp_passes = (
                max(1, math.ceil((prefill_tok_lore + total_sfx_tok) / float(chunk_budget)))
                if prefill_tok_lore > 0
                else 1
            )
            n_passes_lore = n_recomp_passes + dec_p
            n_passes_rec = (
                max(1, math.ceil((prefill_tok_rec + total_sfx_tok) / float(chunk_budget)))
                + dec_p
            )
            n_passes_all = (
                max(1, math.ceil((prefill_tok_all + total_sfx_tok) / float(chunk_budget)))
                + dec_p
            )
        elif host_pass_s > 0.0:
            n_recomp_passes = 1
            n_passes_lore = n_passes_rec = n_passes_all = 1 + dec_p
        else:
            n_recomp_passes = 0
            n_passes_lore = n_passes_rec = n_passes_all = 0
        pass_launch_lore = n_passes_lore * host_pass_s
        pass_launch_rec = n_passes_rec * host_pass_s
        pass_launch_all = n_passes_all * host_pass_s

        loaded_tok_lore = sum(lengths[a] for a in chosen)
        loaded_bytes_lore = sum(sizes[a] for a in chosen)
        restore_extra_lore = loaded_tok_lore * extra_rest_rate
        # Copy engine overlaps ~half of H2D with compute passes; remainder serializes
        # across restore waves (`flush_loads`) and PCIe contention.
        h2d_lore = (0.5 * loaded_bytes_lore / h2d_bps) if h2d_bps > 0.0 else 0.0
        tail_lore = (
            (
                ((loaded_bytes_lore / len(chosen)) / h2d_bps if h2d_bps > 0.0 else 0.0)
                + (loaded_tok_lore / len(chosen)) * t_dec
                + host_pass_s
            )
            if chosen and is_profiled
            else 0.0
        )

        loaded_tok_all = sum(lengths[a] for a in stored_set)
        restore_extra_all = loaded_tok_all * extra_rest_rate
        h2d_all = (0.5 * size / h2d_bps) if h2d_bps > 0.0 else 0.0
        tail_all = (
            (
                ((size / len(stored_set)) / h2d_bps if h2d_bps > 0.0 else 0.0)
                + (loaded_tok_all / len(stored_set)) * t_dec
                + host_pass_s
            )
            if stored_set and is_profiled
            else 0.0
        )

        gpu_lore_eff = gpu_lore_raw + pass_launch_lore + restore_extra_lore + h2d_lore
        io_lore_eff = io_lore_raw + tail_lore

        # Balanced async pipeline overlap bubble: when GPU recompute and storage I/O
        # finish near the same wall time (hybrid crossover), discrete pass boundaries
        # and interleaved host restore dispatch add an unoverlapped stall (`wait_s`).
        # Smoothly vanishes when strongly GPU-bound or I/O-bound (or load-all).
        overlap_bubble_s = 0.0
        if (
            is_profiled
            and chosen
            and len(chosen) < len(active)
            and gpu_lore_eff > 0.0
            and io_lore_eff > 0.0
        ):
            balance = math.exp(
                -abs(gpu_lore_eff - io_lore_eff)
                / (0.25 * max(gpu_lore_eff, io_lore_eff, 1e-6))
            )
            mean_pass_s = (
                gpu_recomp_part / max(1, n_recomp_passes)
                if gpu_recomp_part > 0.0
                else 0.0
            )
            pass_quant_s = 0.5 * min(mean_pass_s, 0.08 * io_lore_eff)
            # Interleaved host restore dispatch contention grows only on streaming
            # multi-document plans (beyond small single-wave plans like CUAD).
            host_min_s = restore_overhead_s()
            dispatch_s = max(0, len(chosen) - 32) * host_min_s * 5.0
            raw_bubble = pass_quant_s + dispatch_s
            overlap_bubble_s = balance * min(0.18 * io_lore_eff, raw_bubble)

        out = dict(
            read_s=round(size / rate, 4),
            read_GB=round(size / 1e9, 3),
            startup_s=round(start, 4),
            rate_GBps=round(rate / 1e9, 2),
            stored=len(stored_set),
            planned=len(chosen),
            active_documents=len(active),
            suffix_tokens=suffix_tokens,
            gpu_load_all=round(load, 4),
            gpu_recompute_all=round(recompute, 4),
            gpu_lore=round(gpu_lore_raw, 4),
            io_lore=round(io_lore_raw, 4),
            pass_launch_s=round(pass_launch_lore, 4),
            restore_extra_s=round(restore_extra_lore, 4),
            h2d_s=round(h2d_lore, 4),
            tail_s=round(tail_lore, 4),
            overlap_bubble_s=round(overlap_bubble_s, 4),
            gpu_scale=round(g_scale, 4),
            T_lore_lb=round(start + max(gpu_lore_raw, io_lore_raw), 4),
            T_lore=round(start + max(gpu_lore_eff, io_lore_eff) + overlap_bubble_s, 4),
        )
        out["T_load_all"] = round(
            start + max(out["read_s"] + tail_all, load + pass_launch_all + restore_extra_all + h2d_all),
            4,
        )
        out["T_recompute_all"] = round(start + recompute + pass_launch_rec, 4)
        if suffix_squares is not None:
            load_r, recompute_r = gpu(
                sfx_fn
                if doc_suffix_s is not None
                else (lambda a: rows_seconds(lengths[a], suffix_tokens, suffix_squares))
            )
            out.update(
                suffix_squares=suffix_squares,
                gpu_load_all_rows=round(load_r, 4),
                gpu_recompute_all_rows=round(recompute_r, 4),
                T_load_all_rows=round(
                    start + max(out["read_s"] + tail_all, load_r + pass_launch_all + restore_extra_all + h2d_all),
                    4,
                ),
                T_recompute_all_rows=round(start + recompute_r + pass_launch_rec, 4),
            )
        return out

    def plan(
        self,
        lengths,
        prefixes,
        stored,
        suffix_tokens=0,
        suffix_squares=None,
        prefix_tree=None,
        doc_suffix_s=None,
        active_anchors=None,
        initial_io_s=0.0,
        makespan_out=None,
        chunk_budget=None,
        decode_passes=0,
        gpu_scale=1.0,
        resident_anchors=None,
    ):
        """The calibrated cost plan with prefix-tree marginal prefill pricing."""
        self.overlap_order = None
        self.overlap_read_order = None
        model = read_model(self.load_dir)
        self.plan_model = model
        active = (
            list(range(len(lengths)))
            if active_anchors is None
            else list(active_anchors)
        )
        active_set = set(active)
        stored_active = [a for a in stored if a in active_set]
        every = [self.name(p) for p in prefixes]
        names = {a: every[a] for a in stored_active}
        shared_tokens = tree_shared_lengths(
            lengths, every, set(stored_active), prefix_tree
        )
        if self._ensure_segment_index():
            sizes = {
                a: self.anchor_load_bytes(
                    prefixes[a],
                    after_tok=(shared_tokens[a] if a < len(shared_tokens) else 0),
                )
                for a in stored_active
            }
        else:
            sizes = {a: self.size(names[a]) for a in stored_active}
        effective_lengths = shared_prefix_lengths(lengths, every, set(stored_active))
        cache = getattr(self.source, "cache", None)
        tiers, models = None, None
        if cache is not None:
            cache.note_requests(
                [(names[a], effective_lengths[a]) for a in stored_active]
            )
            models = {"s3": model, "ssd": ssd_model(writing_active=cache.writing_active())}
            tiers = {a: self.source.tier(names[a]) for a in stored_active}
            self.plan_tiers = collections.Counter(tiers.values())
        self.plan_models = models
        assignment = {}
        if not plan_suffix():
            total_suffix_s = 0.0
        elif doc_suffix_s is not None:
            total_suffix_s = sum(doc_suffix_s[a] for a in active)
        else:
            total_suffix_s = sum(
                document_suffix_seconds(effective_lengths[a], suffix_tokens, suffix_squares)
                for a in active
            )
        policy = kv_policy.selector()
        if policy != "native":
            if cache is not None:
                raise ValueError("Explicit KV selectors require a single storage tier")
            # Price all active anchors without consulting the storage mask.
            resident = set(resident_anchors or ())
            if doc_suffix_s is None and plan_suffix():
                total_suffix_s = sum(
                    document_suffix_seconds(lengths[a], suffix_tokens, suffix_squares)
                    for a in active
                )
            active = sorted(active_set - resident)
            stored_active = [a for a in stored_active if a not in resident]
            index = {a: i for i, a in enumerate(active)}
            raw_parents = getattr(prefix_tree, "parent", None)
            raw_shared = getattr(prefix_tree, "shared", None)
            p_tok = int(getattr(self.arena, "page_tokens", 16) or 16)
            parents, sh = storage_tree_parents(
                lengths, raw_parents, raw_shared, page_tokens=p_tok
            )
            if self._ensure_segment_index():
                sizes = {
                    a: self.anchor_load_bytes(
                        prefixes[a],
                        after_tok=(sh[a] if a < len(sh) else 0),
                    )
                    for a in stored_active
                }
            _, estimates = self.estimate_anchor_bytes(lengths, shared_tokens=sh)
            t_dec = decode_us() * 1e-6
            prefills = [incremental_prefill_seconds(lengths[a], sh[a]) for a in active]
            restores = [(lengths[a] - sh[a]) * t_dec + restore_overhead_s(lengths[a])
                        for a in active]
            blocked = set()
            local_parents = None
            if parents is not None:
                local_parents = [index.get(parents[a]) for a in active]
                blocked = {
                    a for a in active if parents[a] is not None
                    and parents[a] not in resident and parents[a] not in index
                }
            batch = kv_policy.Batch.price(
                prefills, restores, [estimates[a] for a in active], local_parents
            )
            actual = {index[a]: sizes[a] for a in stored_active if a not in blocked}
            prior = None
            if policy == "guarded":
                prior = [index[a] for a in cost_plan(
                    lengths, stored_active, sizes, model,
                    suffix_s=total_suffix_s, shared_tokens=sh, active_anchors=active,
                    initial_io_s=initial_io_s, parent=parents,
                    resident_anchors=resident,
                )]
            selected, trace = select_batch(
                batch, actual, total_suffix_s + decode_seconds(), model, actual,
                ids=active, prior=prior, initial_io_s=initial_io_s,
            )
            trace.update(
                scope="stage_before_reads", price_source="estimated_bytes",
                inactive_parents=len(blocked), resident=len(resident),
            )
            self.policy_trace = trace
            if makespan_out is not None:
                makespan_out.update(gpu_s=trace["gpu_s"], io_s=trace["io_s"],
                                    makespan_s=trace["predicted_s"])
            return sorted(active[i] for i in selected)
        chosen = cost_plan(
            effective_lengths,
            stored_active,
            sizes,
            model,
            tiers=tiers,
            models=models,
            assignment=assignment,
            suffix_s=total_suffix_s,
            shared_tokens=shared_tokens,
            active_anchors=active,
            initial_io_s=initial_io_s,
            makespan_out=makespan_out,
            gpu_scale=gpu_scale,
            parent=getattr(prefix_tree, "parent", None) if prefix_tree is not None else None,
            resident_anchors=resident_anchors,
        )
        before_refine = list(chosen)
        if chosen and calibrated() and plan_suffix():
            chosen = self._refine_calibrated_plan(
                chosen=chosen,
                lengths=lengths,
                effective_lengths=effective_lengths,
                shared_tokens=shared_tokens,
                sizes=sizes,
                active=active,
                total_suffix_s=total_suffix_s,
                suffix_tokens=suffix_tokens,
                chunk_budget=chunk_budget,
                decode_passes=decode_passes,
                gpu_scale=gpu_scale,
                model=model,
                models=models,
                assignment=assignment,
                prefix_tree=prefix_tree,
                initial_io_s=initial_io_s,
                makespan_out=makespan_out,
            )
        if overlap_enabled() and calibrated() and stored_active:
            fresh = {
                a: max(0.25, gpu_scale)
                * incremental_prefill_seconds(effective_lengths[a], shared_tokens[a])
                for a in active
            }
            restores = {
                a: max(0, effective_lengths[a] - shared_tokens[a]) * decode_us() * 1e-6
                + restore_overhead_s(effective_lengths[a])
                for a in stored_active
            }
            window = overlap_window(
                self.torch,
                "quail",
                list(sizes.values()),
                model,
                chunk_budget,
                source=self.source,
                initial_io_s=initial_io_s,
                tier_jobs=overlap_tiers(sizes, tiers, models, assignment),
            )
            # Row-level borrowing of a system preamble does not require loading
            # the other document's private body. Only true storage ancestors do.
            storage_parents, _ = storage_tree_parents(
                lengths,
                getattr(prefix_tree, "parent", None),
                shared_tokens,
                getattr(self.arena, "page_tokens", 16),
            )
            chosen, detail = kv_overlap.choose(
                effective_lengths,
                sizes,
                fresh,
                restores,
                chosen,
                max(0.25, gpu_scale) * (decode_seconds() + total_suffix_s),
                window,
                parents=storage_parents,
                resident=resident_anchors or (),
                shared=shared_tokens,
                force_all=kv_overlap.mode() == "all",
            )
            # The executor already owns ancestor admission. Never displace
            # an ancestor by changing the order of a dependent prefetch.
            if not any(shared_tokens):
                self.overlap_order = list(chosen)
            if tiers is not None:
                for a in chosen:
                    assignment.setdefault(a, tiers[a])
            self.policy_trace = dict(
                selector="native",
                scope="stage_before_reads",
                chosen_ids=list(chosen),
                before_refine=before_refine,
                stored_active=stored_active,
                overlap=detail,
            )
            if makespan_out is not None:
                makespan_out.update({k: detail[k] for k in ("gpu_s", "io_s", "makespan_s")})
        elif _env("QUAIL_KV_TRACE_PLAN") == "1":
            self.policy_trace = dict(
                selector="native",
                scope="stage_before_reads",
                stored_active=stored_active,
                before_refine=before_refine,
                chosen_ids=list(chosen),
                fixed_gpu_s=total_suffix_s + decode_seconds(),
                bandwidth_Bps=planned_bps(model),
            )
        if cache is not None:
            chosen_set = set(chosen)
            self.source.prefer = {
                names[a]: t for a, t in assignment.items() if a in chosen_set
            }
        return chosen

    def _refine_calibrated_plan(
        self,
        *,
        chosen,
        lengths,
        effective_lengths,
        shared_tokens,
        sizes,
        active,
        total_suffix_s: float,
        suffix_tokens: int,
        chunk_budget,
        decode_passes: int,
        gpu_scale: float,
        model,
        models,
        assignment,
        prefix_tree,
        initial_io_s: float,
        makespan_out,
    ):
        """O(|chosen|) exact prefix refinement + net-benefit gate on full profiled T_lore.

        `cost_plan()` solves the uncontended lower-bound crossover (`T_lore_lb`), which
        can over-load marginal medium/short documents whose contended restore, H2D,
        pass-launch, and overlap-bubble overheads exceed their prefill savings, or load
        shared-prefix tree nodes whose <5% gain is outweighed by in-HBM parent eviction.
        Evaluates the exact full `predict()` objective across all ROI-ordered prefixes
        `order[:m]` (`0 <= m <= len(chosen)`) in one linear pass and returns the global
        minimizer `order[:m*]`, or `[]` when net gain falls below the tier startup/tree
        safety floor.
        """
        t_dec = decode_us() * 1e-6
        g_scale = max(0.25, float(gpu_scale))
        tier_models = dict(models or {"store": model})
        default_tier = next(iter(tier_models))

        def _tier_of(a):
            t = assignment.get(a) if assignment else None
            return t if t in tier_models else default_tier

        has_seg_store = self._ensure_segment_index()
        par_list = getattr(prefix_tree, "parent", None) if prefix_tree is not None else None
        chosen_set_all = set(chosen)
        has_chosen_tree_edges = bool(
            par_list is not None
            and any(
                a < len(par_list) and par_list[a] is not None and par_list[a] in chosen_set_all
                for a in chosen
            )
        )

        def _restored_tok(a):
            if has_seg_store or has_chosen_tree_edges:
                return max(0, effective_lengths[a] - shared_tokens[a])
            return effective_lengths[a]

        def _density(a):
            p_a = g_scale * incremental_prefill_seconds(
                effective_lengths[a], shared_tokens[a]
            )
            l_a = _restored_tok(a) * t_dec + restore_overhead_s(effective_lengths[a])
            t_io = max(tier_read_seconds(tier_models[_tier_of(a)], sizes[a]), 1e-9)
            return ((p_a - l_a) / t_io, effective_lengths[a])

        if has_chosen_tree_edges:
            # Preserve exact Tree-DP ancestor-before-descendant bundle order from cost_plan()
            # so prefix truncation order[:m] always stays strictly ancestor-closed.
            order = list(chosen)
        else:
            order = sorted(chosen, key=lambda a: (-_density(a)[0], -_density(a)[1]))

        entry = measured() or {}
        is_profiled = bool(entry.get("profiled") and not _env("QUAIL_KV_A1_MS"))
        host_pass_s = (pass_host_s() or 0.0) if is_profiled else 0.0
        extra_rest_rate = (
            max(0.0, restore_contended_us() - decode_us()) * 1e-6
            if is_profiled
            else 0.0
        )
        h2d_bps = (
            float(entry["h2d_Bps"]) if (is_profiled and entry.get("h2d_Bps")) else 0.0
        )
        host_min_s = restore_overhead_s()
        dec_p = max(0, int(decode_passes or 0))
        n_active = len(active)
        total_sfx_tok = n_active * max(0, int(suffix_tokens or 0))

        # m = 0 (pure recompute over active horizon)
        gpu_recomp_part = sum(
            g_scale * incremental_prefill_seconds(effective_lengths[a], shared_tokens[a])
            for a in active
        )
        base_fixed_gpu = g_scale * (decode_seconds() + total_suffix_s)
        gpu_lore_raw = base_fixed_gpu + gpu_recomp_part
        prefill_tok_lore = sum(
            max(0, effective_lengths[a] - shared_tokens[a]) for a in active
        )
        base_io = max(0.0, float(initial_io_s))

        def _eval_passes(pf_tok: int) -> tuple[int, float]:
            if chunk_budget and chunk_budget > 0 and host_pass_s > 0.0:
                n_rec_p = (
                    max(1, math.ceil((pf_tok + total_sfx_tok) / float(chunk_budget)))
                    if pf_tok > 0
                    else 1
                )
                return n_rec_p, (n_rec_p + dec_p) * host_pass_s
            if host_pass_s > 0.0:
                return 1, (1 + dec_p) * host_pass_s
            return 0, 0.0

        _, pass_launch_0 = _eval_passes(prefill_tok_lore)
        t_zero = max(gpu_lore_raw + pass_launch_0, base_io)

        cs_by_t = dict.fromkeys(tier_models, 0.0)
        tb_by_t = dict.fromkeys(tier_models, 0)
        loaded_tok = 0
        loaded_bytes = 0
        best_m = 0
        best_t = t_zero
        best_gpu_raw = gpu_lore_raw
        best_io_raw = base_io

        for m_idx, a in enumerate(order, start=1):
            p_a = g_scale * incremental_prefill_seconds(
                effective_lengths[a], shared_tokens[a]
            )
            r_tok_a = _restored_tok(a)
            r_a = r_tok_a * t_dec + restore_overhead_s(effective_lengths[a])
            gpu_recomp_part = max(0.0, gpu_recomp_part - p_a)
            gpu_lore_raw += r_a - p_a
            prefill_tok_lore = max(
                0, prefill_tok_lore - max(0, effective_lengths[a] - shared_tokens[a])
            )
            loaded_tok += r_tok_a
            loaded_bytes += sizes[a]
            t_name = _tier_of(a)
            tm = tier_models[t_name]
            cs_by_t[t_name] += read_seconds(tm, sizes[a])
            tb_by_t[t_name] += sizes[a]

            max_tier_busy = 0.0
            for u_name, um in tier_models.items():
                tb_u = tb_by_t[u_name]
                if tb_u > 0:
                    b_u = um["alpha_s"] + max(
                        cs_by_t[u_name] / um["connections"], tb_u / um["agg_Bps"]
                    )
                    if b_u > max_tier_busy:
                        max_tier_busy = b_u
            io_lore_raw = base_io + max_tier_busy

            n_rec_p, pass_launch_s = _eval_passes(prefill_tok_lore)
            restore_extra_s = loaded_tok * extra_rest_rate
            h2d_s = (0.5 * loaded_bytes / h2d_bps) if h2d_bps > 0.0 else 0.0
            tail_s = (
                (
                    ((loaded_bytes / m_idx) / h2d_bps if h2d_bps > 0.0 else 0.0)
                    + (loaded_tok / m_idx) * t_dec
                    + host_pass_s
                )
                if is_profiled
                else 0.0
            )
            gpu_eff = gpu_lore_raw + pass_launch_s + restore_extra_s + h2d_s
            io_eff = io_lore_raw + tail_s

            bubble_s = 0.0
            if (
                is_profiled
                and m_idx < n_active
                and gpu_eff > 0.0
                and io_eff > 0.0
            ):
                balance = math.exp(
                    -abs(gpu_eff - io_eff) / (0.25 * max(gpu_eff, io_eff, 1e-6))
                )
                mean_pass_s = (
                    gpu_recomp_part / max(1, n_rec_p) if gpu_recomp_part > 0.0 else 0.0
                )
                pass_quant_s = 0.5 * min(mean_pass_s, 0.08 * io_eff)
                dispatch_s = max(0, m_idx - 32) * host_min_s * 5.0
                bubble_s = balance * min(0.18 * io_eff, pass_quant_s + dispatch_s)

            t_m = max(gpu_eff, io_eff) + bubble_s
            if t_m < best_t - 1e-9:
                best_t = t_m
                best_m = m_idx
                best_gpu_raw = gpu_lore_raw
                best_io_raw = io_lore_raw

        if best_m <= 0:
            if makespan_out is not None:
                makespan_out.update(
                    gpu_s=base_fixed_gpu + sum(
                        g_scale
                        * incremental_prefill_seconds(
                            effective_lengths[a], shared_tokens[a]
                        )
                        for a in active
                    ),
                    io_s=base_io,
                    makespan_s=t_zero,
                )
            return []

        gain = t_zero - best_t
        used_tiers = {_tier_of(a) for a in order[:best_m]}
        max_alpha = max(
            float(tier_models[t].get("alpha_s", 0.0)) for t in used_tiers
        )
        is_remote = max_alpha > 0.002 or any(
            int(tier_models[t].get("connections", 1)) > 1 for t in used_tiers
        )
        if initial_io_s > 0.0:
            # Online replanning already has Prefetcher running; small positive floor.
            min_gain = max(0.05, 1.5 * max_alpha)
        elif is_remote:
            min_gain = max(0.12, 3.0 * max_alpha, 0.025 * t_zero)
        else:
            min_gain = max(0.03, 0.012 * t_zero)

        total_active_tok = sum(effective_lengths[a] for a in active)
        total_shared_tok = sum(shared_tokens[a] for a in active)
        has_shared_tree = (
            prefix_tree is not None
            and total_active_tok > 0
            and total_shared_tok >= 0.05 * total_active_tok
        )
        if has_shared_tree:
            # Withholding external tree ancestors disrupts topological HBM parent
            # retention in JoinAdmission; require >=5% net query speedup.
            min_gain = max(min_gain, 0.35, 0.05 * t_zero)

        if gain < min_gain:
            if makespan_out is not None:
                makespan_out.update(
                    gpu_s=t_zero - pass_launch_0,
                    io_s=base_io,
                    makespan_s=t_zero,
                )
            return []

        if makespan_out is not None:
            makespan_out.update(
                gpu_s=best_gpu_raw,
                io_s=best_io_raw,
                makespan_s=max(best_gpu_raw, best_io_raw),
            )
        return sorted(order[:best_m])


    def _columnar_io_seconds(
        self, model: dict, num_layers: int, total_bytes: int
    ) -> float:
        """Exact wall-clock storage read time across `num_layers` coalesced slabs."""
        if total_bytes <= 0 or num_layers <= 0:
            return 0.0
        rate = max(planned_bps(model), 1.0)
        alpha = float(model.get("alpha_s", 0.0))
        conns = max(1, int(model.get("connections", 1)))
        chunk = max(1 << 20, int(model.get("chunk", 16 << 20)))
        conn_bps = max(1.0, float(model.get("conn_Bps", rate)))
        per_layer_b = max(1.0, total_bytes / max(1, num_layers))
        if alpha <= 0.0 or conns <= 1:
            return total_bytes / rate
        reqs_per_layer = max(1, math.ceil(per_layer_b / chunk))
        total_reqs = num_layers * reqs_per_layer
        waves = math.ceil(total_reqs / conns)
        conn_time = waves * alpha + (total_bytes / min(rate, conns * conn_bps))
        return max(waves * alpha, conn_time, total_bytes / rate)

    def _columnar_rg_storage_breakdown(
        self, index, rg_id: int
    ) -> tuple[int, int, int]:
        """Classify Row Group `rg_id`'s bytes into `(hbm_bytes, ssd_bytes, s3_bytes)`.

        Inspects `HBMLayerSlabCache` (0 storage I/O!) and `TieredSource` (`SSDCache`
        local NVMe hits vs remote S3 misses) across all `L` layers.
        """
        hbm_b = 0
        ssd_b = 0
        s3_b = 0
        hbm_cache = None
        try:
            from lore.core import kv_columnar

            hbm_cache = kv_columnar.lookup_hbm_slab_cache(index)
        except Exception:
            hbm_cache = None

        src = self.source
        has_range_fn = getattr(src, "has_range", None)
        cache_obj = getattr(src, "cache", None) if src is not None else None
        for l_i in range(index.layers):
            off, sz = int(index.offsets[l_i, rg_id, 0]), int(index.offsets[l_i, rg_id, 1])
            if hbm_cache is not None and hbm_cache.has(l_i, rg_id):
                hbm_b += sz
            elif cache_obj is not None and callable(has_range_fn) and has_range_fn(
                index.layer_paths[l_i], off, sz
            ):
                ssd_b += sz
            else:
                s3_b += sz
        return hbm_b, ssd_b, s3_b

    def predict_columnar(
        self,
        index,
        lengths,
        prefixes,
        stored,
        suffix_tokens,
        suffix_squares=None,
        prefix_tree=None,
        doc_suffix_s=None,
        active_anchors=None,
        chunk_budget=None,
        decode_passes=0,
        chosen_override=None,
        gpu_scale=1.0,
        encoder_s=None,
        *,
        gpus: int | None = None,
        encoder_seconds: list[float] | None = None,
    ):
        """CLORE-aware query runtime prediction (`T_col_load_all`, `T_clore`, `T_recompute_all`).

        Incorporates LORE's early-stop horizon (`active_anchors`), per-document stage-
        weighted operator pricing (`doc_suffix_s`), shared-prefix incremental prefill,
        multimodal encoder skip savings (`encoder_s` / `encoder_seconds`), multi-GPU
        shared-I/O scaling (`gpus`), two-tier NVMe SSD (`gamma_rw`) + S3 parallel
        Row-Group I/O, and opportunistic HBM compressed slab cache hits!
        """
        base = self.predict(
            lengths,
            prefixes,
            stored,
            suffix_tokens,
            suffix_squares,
            prefix_tree=prefix_tree,
            doc_suffix_s=doc_suffix_s,
            active_anchors=active_anchors,
            chunk_budget=chunk_budget,
            decode_passes=decode_passes,
            chosen_override=chosen_override,
            gpu_scale=gpu_scale,
        )
        model = read_model(self.load_dir)
        g_scale = max(0.25, float(gpu_scale))
        num_gpus = max(1, int(multigpu_gpus() if gpus is None else gpus))
        enc_src = encoder_seconds if encoder_seconds is not None else encoder_s
        if enc_src is None:
            enc_of = [0.0] * len(lengths)
        elif isinstance(enc_src, dict):
            enc_of = [max(0.0, float(enc_src.get(a, 0.0))) for a in range(len(lengths))]
        else:
            enc_of = [max(0.0, float(x)) for x in enc_src]

        active = (
            list(range(len(lengths)))
            if active_anchors is None
            else list(active_anchors)
        )
        active_set = set(active)
        stored_set = set(stored) & active_set
        every = [self.name(p) for p in prefixes]
        shared_load = tree_shared_lengths(lengths, every, stored_set, prefix_tree)

        needed_rgs = {
            int(index.doc_rg[index.doc_index(self.key_hex(prefixes[a]))])
            for a in stored_set
            if index.has_key(self.key_hex(prefixes[a]))
        }
        cache_obj = getattr(self.source, "cache", None) if self.source is not None else None
        s_mod = ssd_model(
            writing_active=bool(cache_obj and cache_obj.writing_active())
        )
        ssd_rate = max(planned_bps(s_mod), 1.0)

        hbm_bytes = 0
        ssd_bytes = 0
        s3_bytes = 0
        for g_id in needed_rgs:
            hb, sb, rb = self._columnar_rg_storage_breakdown(index, g_id)
            hbm_bytes += hb
            ssd_bytes += sb
            s3_bytes += rb
        col_bytes = ssd_bytes + s3_bytes
        io_s3 = self._columnar_io_seconds(model, index.layers, s3_bytes)
        io_ssd = ssd_bytes / ssd_rate if ssd_bytes > 0 else 0.0
        io_s = max(io_s3, io_ssd)

        entry = measured() or {}
        col_dec_rate = float(
            entry.get("col_restore_rate_min") or (decode_us() * 1e-6 * 0.45)
        )
        sm_cont = float(entry.get("sm_contention", 0.15))
        if index.codec_id == CODECS["bf16zc"]:
            raw_b = (
                sum(lengths[a] for a in stored_set)
                * index.layers
                * 2
                * index.heads
                * index.dim
                * 2
            )
            dec_s = raw_b / pcie_h2d_bps()
            sm_cont = 0.0
        else:
            total_b = max(1, hbm_bytes + col_bytes)
            hbm_frac = hbm_bytes / total_b
            eff_rate = col_dec_rate * (1.0 - 0.65 * hbm_frac)
            dec_s = sum(lengths[a] for a in stored_set) * eff_rate

        def _sfx_of(a: int) -> float:
            if doc_suffix_s is not None:
                return g_scale * float(doc_suffix_s[a])
            if suffix_squares is not None:
                return g_scale * rows_seconds(lengths[a], suffix_tokens, suffix_squares)
            return g_scale * document_suffix_seconds(
                lengths[a], suffix_tokens, suffix_squares
            )

        sfx_loaded = sum(_sfx_of(a) for a in stored_set)
        recomp_rest = sum(
            g_scale * incremental_prefill_seconds(lengths[a], shared_load[a])
            + enc_of[a]
            + _sfx_of(a)
            for a in active
            if a not in stored_set
        )
        gpu_macro = max(sfx_loaded + sm_cont * dec_s, dec_s)
        gpu_col_total = (recomp_rest + gpu_macro) / float(num_gpus)
        start = startup_seconds(len(active))

        clore_ms: dict[str, Any] = {}
        if chosen_override is None:
            self.plan_columnar(
                index,
                lengths,
                prefixes,
                sorted(stored_set),
                suffix_tokens=suffix_tokens,
                suffix_squares=suffix_squares,
                prefix_tree=prefix_tree,
                doc_suffix_s=doc_suffix_s,
                active_anchors=active,
                makespan_out=clore_ms,
                chunk_budget=chunk_budget,
                decode_passes=decode_passes,
                gpu_scale=g_scale,
                encoder_s=enc_of,
                gpus=num_gpus,
            )
        base.update(
            gpus=num_gpus,
            col_mode=columnar_execution_mode(),
            col_read_GB=round(col_bytes / 1e9, 3),
            col_hbm_cached_GB=round(hbm_bytes / 1e9, 3),
            col_ssd_cached_GB=round(ssd_bytes / 1e9, 3),
            col_tier_bytes={"hbm": int(hbm_bytes), "ssd": int(ssd_bytes), "s3": int(s3_bytes)},
            col_read_s=round(io_s, 4),
            col_gpu_load_all=round(gpu_col_total, 4),
            T_col_load_all=round(start + max(io_s, gpu_col_total), 4),
        )
        if clore_ms:
            base.update(
                col_planned=clore_ms.get("planned", base.get("planned")),
                gpu_clore=round(float(clore_ms.get("gpu_s", 0.0)), 4),
                io_clore=round(float(clore_ms.get("io_s", 0.0)), 4),
                T_clore=round(start + float(clore_ms.get("makespan_s", 0.0)), 4),
            )
        return base

    def predict_columnar_decode(
        self,
        index,
        prefix_lengths: list[int],
        *,
        suffix_tokens: int = 32,
        expected_answer_tokens: float = 16.0,
        arena_budget_bytes: int = 0,
        self_spec_gamma: int = 4,
        expected_accept_len: float = 2.5,
        self_spec_draft_frac: float = 1.0 / 3.0,
        pin_layers_hbm: int = 0,
    ) -> dict:
        """Calibrated decode cost model comparing Col-AR, Self-Speculative, Doc-Major, and Recompute.

        Quantifies:
          1. Sweep 0 storage transfer + `(K - 1)` Host DRAM -> HBM PCIe sweeps
          2. Per-layer PCIe vs. compute overlap for `Col-AR` (`W = 1`) and Lossless
             Self-Speculative Double Early-Exit (`0..l_draft` draft + `l_draft..L` parallel verify)
          3. Analytical crossover output lengths `T_star_ar` and `T_star_self_spec`
             where escalating DRAM->HBM transfers cross over Document-Major HBM decode.
        """
        B = len(prefix_lengths)
        total_p = sum(int(p) for p in prefix_lengths)
        if B == 0 or total_p == 0:
            return {
                "chosen": "recompute",
                "t_col_ar": 0.0,
                "t_self_spec": 0.0,
                "t_doc_major": 0.0,
                "t_recompute": 0.0,
                "T_star_ar": 0.0,
                "T_star_self_spec": 0.0,
            }

        L = index.layers
        raw_tok_bytes = L * 2 * index.heads * index.dim * 2
        comp_ratio = 1.50 if index.codec_id in (CODECS["bf16z"], CODECS["bf16zc"]) else 1.0
        comp_total_bytes = (total_p * raw_tok_bytes) / comp_ratio
        h2d_bps = pcie_h2d_bps()
        model = read_model(self.load_dir) if self.load_dir else {
            "alpha_s": 0.0, "agg_Bps": h2d_bps * 0.45, "conn_Bps": h2d_bps * 0.45,
            "connections": 8, "chunk": 16 << 20,
        }
        # Local tmpfs/NVMe uncalibrated fallback should not assume 500 MB/s slow HDD
        if (self.load_dir and not self.load_dir.startswith("s3://")
                and float(model.get("agg_Bps", 0.0)) < 1e9):
            model = dict(model, agg_Bps=max(20e9, h2d_bps * 0.45), conn_Bps=max(20e9, h2d_bps * 0.45))
        sweep0_io_s = self._columnar_io_seconds(model, L, comp_total_bytes)

        entry = measured() or {}
        col_dec_rate = float(entry.get("col_restore_rate_min") or (decode_us() * 1e-6 * 0.45))
        base_pcie_s = max(
            comp_total_bytes / max(h2d_bps, 1e9),
            total_p * col_dec_rate,
        )
        pinned_l = min(L, max(0, int(pin_layers_hbm)))
        stream_frac = max(0.0, (L - pinned_l) / max(1, L))
        dram_pcie_per_sweep_s = stream_frac * base_pcie_s

        # Estimate per-sweep compute for `B * W` query rows + attention over `total_p`
        coeffs = prefill_coefficients()
        row_s = (coeffs[0] * 1e-3) if coeffs else 3.8e-5  # calibrated H100 Qwen3-8B prefill (~38 us/tok)
        # Weight sweep + eager launch floor for 1 decode step (~15 ms on H100 Qwen3-8B)
        weight_sweep_s = 0.015
        # Extra wave-switching & per-wave restore overhead when Doc-Major splits into multiple waves
        wave_setup_s = 0.22
        hbm_attn_read_s = (total_p * raw_tok_bytes) / 2.6e12  # H100 HBM KV read per sweep

        def _sweep_compute_s(w_tok: int) -> float:
            # Linear + LMHead scales with B*W; HBM Doc-KV read is amortized across W!
            return max(weight_sweep_s, B * w_tok * row_s) + hbm_attn_read_s

        T_exp = max(1.0, float(expected_answer_tokens))
        sweep0_comp_s = _sweep_compute_s(max(1, suffix_tokens))
        t_sweep0 = max(sweep0_io_s, sweep0_comp_s)

        # Col-AR (W = 1): T - 1 DRAM sweeps
        t_ar_per_sweep = max(dram_pcie_per_sweep_s, _sweep_compute_s(1))
        t_col_ar = t_sweep0 + max(0.0, T_exp - 1.0) * t_ar_per_sweep

        # Self-Speculative Double Early-Exit: `0..draft_l` draft + `draft_l..L` parallel verify
        draft_l = max(1, min(L - 1, int(round(L * float(self_spec_draft_frac))))) if L >= 2 else L
        draft_stream_frac = max(0.0, (draft_l - min(draft_l, pinned_l)) / max(1, L))
        upper_stream_frac = max(0.0, ((L - draft_l) - max(0, pinned_l - draft_l)) / max(1, L))
        gamma = max(2, int(self_spec_gamma))
        tau = max(1.0, min(float(gamma), float(expected_accept_len)))
        k_ss_sweeps = max(1.0, math.ceil(T_exp / tau))
        t_ss_draft = gamma * max(
            draft_stream_frac * base_pcie_s,
            (draft_l / max(1, L)) * _sweep_compute_s(1),
        )
        t_ss_verify = max(
            upper_stream_frac * base_pcie_s,
            ((L - draft_l) / max(1, L)) * _sweep_compute_s(gamma),
        )
        t_self_spec_per_sweep = t_ss_draft + t_ss_verify
        t_self_spec = (
            t_sweep0 + max(0.0, k_ss_sweeps - 1.0) * t_self_spec_per_sweep
            if L >= 2
            else t_col_ar
        )

        # Doc-Major HBM-resident decode & Recompute Paged AR both require a single doc to fit in HBM!
        total_raw_bytes = total_p * raw_tok_bytes
        max_doc_bytes = max(prefix_lengths) * raw_tok_bytes
        if arena_budget_bytes > 0 and max_doc_bytes > arena_budget_bytes:
            # Single document OOM in Paged KVArena (both Doc-Major and Recompute fail!)
            t_doc_major = float("inf")
            t_recompute = float("inf")
            doc_passes = -1
        else:
            doc_passes = (
                max(1, math.ceil(total_raw_bytes / max(1, arena_budget_bytes)))
                if arena_budget_bytes > 0
                else 1
            )
            # Each sub-batch runs T AR steps sweeping model weights independently + wave overhead
            doc_decode_s = (
                doc_passes * T_exp * weight_sweep_s
                + max(0, doc_passes - 1) * wave_setup_s
                + T_exp * hbm_attn_read_s
            )
            # Doc-Major storage load pays per-doc overhead (~1.35x columnar coalesced read)
            t_doc_major = 1.35 * sweep0_io_s + doc_decode_s

            # Recompute + Paged AR decode
            recomp_prefill_s = (
                sum(prefill_seconds(p) for p in prefix_lengths)
                if coeffs is not None
                else sum(p * row_s for p in prefix_lengths)
            )
            recomp_decode_s = (
                doc_passes * T_exp * weight_sweep_s
                + max(0, doc_passes - 1) * (wave_setup_s * 0.5)
                + T_exp * hbm_attn_read_s
            )
            t_recompute = recomp_prefill_s + recomp_decode_s

        # Analytical crossover lengths T* where Columnar crosses Doc-Major
        doc_slope = (
            (doc_passes * weight_sweep_s + hbm_attn_read_s) if doc_passes > 0 else float("inf")
        )
        init_advantage = max(0.0, (1.35 * sweep0_io_s + max(0, doc_passes - 1) * wave_setup_s) - t_sweep0)
        ar_excess = t_ar_per_sweep - doc_slope
        ss_excess = (t_self_spec_per_sweep / tau) - doc_slope
        t_star_ar = (
            float("inf") if ar_excess <= 0 else (1.0 + init_advantage / ar_excess)
        )
        t_star_self_spec = (
            float("inf") if ss_excess <= 0 else (tau * (1.0 + init_advantage / max(ss_excess * tau, 1e-9)))
        )

        candidates = {
            "self_spec": t_self_spec,
            "col_ar": t_col_ar,
            "doc_major": t_doc_major,
            "recompute": t_recompute,
        }
        chosen = min(candidates, key=candidates.get)
        return {
            "chosen": chosen,
            "t_col_ar": round(t_col_ar, 4),
            "t_self_spec": round(t_self_spec, 4),
            "t_doc_major": round(t_doc_major, 4) if math.isfinite(t_doc_major) else None,
            "t_recompute": round(t_recompute, 4) if math.isfinite(t_recompute) else None,
            "t_sweep0": round(t_sweep0, 4),
            "t_ar_per_sweep_ms": round(t_ar_per_sweep * 1e3, 2),
            "t_self_spec_per_sweep_ms": round(t_self_spec_per_sweep * 1e3, 2),
            "dram_pcie_per_sweep_ms": round(dram_pcie_per_sweep_s * 1e3, 2),
            "doc_passes": doc_passes,
            "T_star_ar": round(t_star_ar, 2) if math.isfinite(t_star_ar) else None,
            "T_star_self_spec": round(t_star_self_spec, 2) if math.isfinite(t_star_self_spec) else None,
        }

    def choose_columnar_decode_mode(
        self,
        index,
        prefix_lengths: list[int],
        *,
        suffix_tokens: int = 32,
        expected_answer_tokens: float = 16.0,
        arena_budget_bytes: int = 0,
    ) -> dict:
        """Select optimal decode execution path for `QUAIL_KV_COL_DECODE=auto`."""
        return self.predict_columnar_decode(
            index,
            prefix_lengths,
            suffix_tokens=suffix_tokens,
            expected_answer_tokens=expected_answer_tokens,
            arena_budget_bytes=arena_budget_bytes,
        )

    def decide_columnar_early_exit(
        self,
        index,
        *,
        num_docs: int,
        pilot_docs: int,
        touched_rg_ids: list[int] | set[int],
        total_prefix_tokens: int,
        total_suffix_tokens: int,
        natural_waves: int,
        split_waves: int,
        num_checkpoints: int = 2,
        io_model: dict | None = None,
    ) -> dict:
        """Bandwidth- & wave-aware cost-model gate for `QUAIL_KV_COL_EARLY_EXIT=auto`."""
        return decide_columnar_early_exit(
            index,
            store_dir=self.load_dir or getattr(index, "root", ""),
            num_docs=num_docs,
            pilot_docs=pilot_docs,
            touched_rg_ids=touched_rg_ids,
            total_prefix_tokens=total_prefix_tokens,
            total_suffix_tokens=total_suffix_tokens,
            natural_waves=natural_waves,
            split_waves=split_waves,
            num_checkpoints=num_checkpoints,
            io_model=io_model,
        )

    def plan_columnar(
        self,
        index,
        lengths,
        prefixes,
        stored,
        suffix_tokens=0,
        suffix_squares=None,
        prefix_tree=None,
        doc_suffix_s=None,
        active_anchors=None,
        initial_io_s=0.0,
        makespan_out=None,
        chunk_budget=None,
        decode_passes=0,
        gpu_scale=1.0,
        encoder_s=None,
        *,
        gpus: int | None = None,
        encoder_seconds: list[float] | None = None,
        io_bps_override: float | None = None,
    ):
        """CLORE Row-Group + Multi-GPU Shared-I/O + Two-Tier (NVMe SSD + S3) + HBM-Cache Planner."""
        if not stored:
            if makespan_out is not None:
                makespan_out.update(gpu_s=0.0, io_s=0.0, makespan_s=0.0, planned=0)
            return []
        model = dict(read_model(self.load_dir))
        if io_bps_override is not None and io_bps_override > 0:
            model["agg_Bps"] = float(io_bps_override)
            model["reader_Bps"] = float(io_bps_override)
        self.plan_model = model
        g_scale = max(0.25, float(gpu_scale))
        num_gpus = max(1, int(multigpu_gpus() if gpus is None else gpus))
        active = (
            list(range(len(lengths)))
            if active_anchors is None
            else list(active_anchors)
        )
        active_set = set(active)
        stored_active = [
            a
            for a in stored
            if a in active_set and index.has_key(self.key_hex(prefixes[a]))
        ]
        if not stored_active:
            if makespan_out is not None:
                makespan_out.update(gpu_s=0.0, io_s=0.0, makespan_s=0.0, planned=0)
            return []

        every = [self.name(p) for p in prefixes]
        shared_tokens = tree_shared_lengths(
            lengths, every, set(stored_active), prefix_tree
        )
        eff_lengths = shared_prefix_lengths(lengths, every, set(stored_active))
        enc_src = encoder_seconds if encoder_seconds is not None else encoder_s
        if enc_src is None:
            enc_of = [0.0] * len(lengths)
        elif isinstance(enc_src, dict):
            enc_of = [max(0.0, float(enc_src.get(a, 0.0))) for a in range(len(lengths))]
        else:
            enc_of = [max(0.0, float(x)) for x in enc_src]

        entry = measured() or {}
        col_dec_rate = float(
            entry.get("col_restore_rate_min") or (decode_us() * 1e-6 * 0.45)
        )
        sm_cont = (
            0.0
            if index.codec_id == CODECS["bf16zc"]
            else float(entry.get("sm_contention", 0.15))
        )
        raw_tok_bytes = index.layers * 2 * index.heads * index.dim * 2
        h2d_bps = pcie_h2d_bps()

        def _dec_cost(toks: int, hbm_frac: float = 0.0) -> float:
            if index.codec_id == CODECS["bf16zc"]:
                return (toks * raw_tok_bytes * (1.0 - hbm_frac)) / h2d_bps
            return toks * col_dec_rate * (1.0 - 0.65 * hbm_frac)

        def _sfx_cost(a: int) -> float:
            if not plan_suffix():
                return 0.0
            if doc_suffix_s is not None:
                return g_scale * float(doc_suffix_s[a])
            if suffix_tokens <= 0:
                return 0.0
            n = eff_lengths[a]
            if suffix_squares is not None:
                return g_scale * rows_seconds(n, suffix_tokens, suffix_squares)
            return g_scale * document_suffix_seconds(n, suffix_tokens, suffix_squares)

        def _prefill_cost(a: int) -> float:
            return (
                g_scale * incremental_prefill_seconds(eff_lengths[a], shared_tokens[a])
                + enc_of[a]
            )

        child_saved_of: dict[int, float] = {}
        if prefix_tree is not None:
            stored_set = set(stored_active)
            t_parent = list(prefix_tree.parent)
            t_shared = list(prefix_tree.shared)
            for c in active:
                if c in stored_set:
                    continue
                cur = c
                sh = lengths[c]
                hops = 0
                while t_parent[cur] is not None and hops <= len(lengths):
                    sh = min(sh, int(t_shared[cur]))
                    par = t_parent[cur]
                    if par in stored_set and sh > 0:
                        saved_c = g_scale * max(
                            0.0,
                            prefill_seconds(lengths[c])
                            - prefill_seconds(lengths[c] - sh),
                        )
                        child_saved_of[par] = child_saved_of.get(par, 0.0) + saved_c
                        break
                    cur = par
                    hops += 1

        avg_rg_docs = max(1, len(index.keys) // max(1, index.num_rgs))
        rg_to_anchors: dict[int, list[int]] = {}
        for a in stored_active:
            if not worth_loading_columnar(
                lengths[a],
                suffix_tokens,
                suffix_squares,
                shared=shared_tokens[a],
                encoder_s=enc_of[a],
                batch_docs=avg_rg_docs,
            ):
                continue
            d_idx = index.doc_index(self.key_hex(prefixes[a]))
            g_id = int(index.doc_rg[d_idx])
            rg_to_anchors.setdefault(g_id, []).append(a)

        total_recomp_gpu = sum(_prefill_cost(a) for a in active) + g_scale * decode_seconds()
        total_sfx_all = sum(_sfx_cost(a) for a in active)
        if not rg_to_anchors:
            if makespan_out is not None:
                tot = (total_recomp_gpu + total_sfx_all) / float(num_gpus)
                makespan_out.update(
                    gpu_s=tot,
                    io_s=float(initial_io_s),
                    makespan_s=max(tot, float(initial_io_s)),
                    planned=0,
                )
            return []

        cache_obj = getattr(self.source, "cache", None) if self.source is not None else None
        s_mod = ssd_model(
            writing_active=bool(cache_obj and cache_obj.writing_active())
        )
        ssd_rate = max(planned_bps(s_mod), 1.0)
        s3_rate = max(planned_bps(model), 1.0)
        if cache_obj is not None:
            note_items = []
            for g_id, ancs in rg_to_anchors.items():
                rg_tok = int(index.rg_tokens[g_id])
                per_layer_tok = max(1, rg_tok // max(1, index.layers))
                for l_i in range(index.layers):
                    off = int(index.offsets[l_i, g_id, 0])
                    sz = int(index.offsets[l_i, g_id, 1])
                    rkey = TieredSource.range_cache_key(index.layer_paths[l_i], off, sz)
                    note_items.append((rkey, per_layer_tok))
            cache_obj.note_requests(note_items)
            self.plan_models = {"s3": model, "ssd": s_mod}

        rg_breakdown: dict[int, tuple[int, int, int]] = {
            g_id: self._columnar_rg_storage_breakdown(index, g_id)
            for g_id in rg_to_anchors
        }

        def _rg_gain_and_time(g_id: int) -> tuple[float, float]:
            ancs = rg_to_anchors[g_id]
            toks = sum(eff_lengths[a] for a in ancs)
            hb, sb, rb = rg_breakdown[g_id]
            tot_b = max(1, hb + sb + rb)
            hbm_frac = hb / tot_b
            saved = sum(_prefill_cost(a) + child_saved_of.get(a, 0.0) for a in ancs)
            dec = _dec_cost(toks, hbm_frac)
            net_saved = saved - sm_cont * dec
            eff_read_s = max(rb / s3_rate, sb / ssd_rate)
            return net_saved, max(eff_read_s, 1e-9)

        ordered_rgs = sorted(
            rg_to_anchors.keys(),
            key=lambda g: (-_rg_gain_and_time(g)[0] / _rg_gain_and_time(g)[1], g),
        )

        recomp_left = total_recomp_gpu
        loaded_sfx = 0.0
        unloaded_sfx = total_sfx_all
        loaded_dec = 0.0
        loaded_s3_bytes = 0
        loaded_ssd_bytes = 0
        base_io = max(0.0, float(initial_io_s))
        chosen: list[int] = []
        prefer_ranges: dict[str, str] = {}

        ee_cfg = (_env("QUAIL_KV_COL_EARLY_EXIT") or "off").strip().lower()
        ee_active_hint = (
            ee_cfg not in ("", "0", "off", "false", "none")
            and index.layers >= 4
            and max(s3_rate, ssd_rate) < 18.0e9
        )
        ee_io_discount = 0.88 if ee_active_hint else 1.0
        eff_tier_rate = s3_rate if any(rb > 0 for _, _, rb in rg_breakdown.values()) else ssd_rate
        ee_overlap_frac = (
            (0.08 if eff_tier_rate >= 1.8e9 else 0.32)
            if ee_active_hint
            else 1.0
        )

        def _io_time(s3_b: int, ssd_b: int) -> float:
            t_s3 = (
                self._columnar_io_seconds(model, index.layers, s3_b) * ee_io_discount
                if s3_b > 0
                else 0.0
            )
            t_ssd = ((ssd_b / ssd_rate) * ee_io_discount) if ssd_b > 0 else 0.0
            return base_io + max(t_s3, t_ssd)

        def _gpu_time(r_left: float, u_sfx: float, l_sfx: float, l_dec: float) -> float:
            gpu_macro = max(l_sfx + sm_cont * l_dec, l_dec)
            return (r_left + u_sfx + gpu_macro) / float(num_gpus)

        def _makespan(io_val: float, r_left: float, gpu_val: float) -> float:
            if not ee_active_hint:
                return max(io_val, gpu_val)
            # Checkpoint `_pause_steps` gate prefetcher lookahead, so recompute work
            # exceeding the pre-barrier prefetch window (`ee_overlap_frac * io_val`)
            # cannot hide behind storage reads and adds serially to wall-clock time.
            serial_spill = max(0.0, (r_left / float(num_gpus)) - ee_overlap_frac * io_val)
            return max(io_val + serial_spill, gpu_val)

        cur_io = _io_time(0, 0)
        cur_gpu = _gpu_time(recomp_left, unloaded_sfx, 0.0, 0.0)
        cur_obj = _makespan(cur_io, recomp_left, cur_gpu)

        for g_id in ordered_rgs:
            ancs = rg_to_anchors[g_id]
            hb, sb, rb = rg_breakdown[g_id]
            tot_b = max(1, hb + sb + rb)
            hbm_frac = hb / tot_b
            rg_recomp_saved = sum(
                _prefill_cost(a) + child_saved_of.get(a, 0.0) for a in ancs
            )
            if rg_recomp_saved <= 0.0:
                continue
            rg_sfx = sum(_sfx_cost(a) for a in ancs)
            rg_dec = _dec_cost(sum(eff_lengths[a] for a in ancs), hbm_frac)

            cand_ssd_a = loaded_ssd_bytes + sb
            cand_s3_a = loaded_s3_bytes + rb
            io_keep_ssd = _io_time(cand_s3_a, cand_ssd_a)
            if sb > 0:
                io_spill_s3 = _io_time(loaded_s3_bytes + rb + sb, loaded_ssd_bytes)
                if io_spill_s3 < io_keep_ssd:
                    next_s3_b = loaded_s3_bytes + rb + sb
                    next_ssd_b = loaded_ssd_bytes
                    next_io = io_spill_s3
                    spill_to_s3 = True
                else:
                    next_s3_b, next_ssd_b, next_io = cand_s3_a, cand_ssd_a, io_keep_ssd
                    spill_to_s3 = False
            else:
                next_s3_b, next_ssd_b, next_io = cand_s3_a, cand_ssd_a, io_keep_ssd
                spill_to_s3 = False

            next_r = max(0.0, recomp_left - rg_recomp_saved)
            next_u_sfx = max(0.0, unloaded_sfx - rg_sfx)
            next_l_sfx = loaded_sfx + rg_sfx
            next_l_dec = loaded_dec + rg_dec
            next_gpu = _gpu_time(next_r, next_u_sfx, next_l_sfx, next_l_dec)
            next_obj = _makespan(next_io, next_r, next_gpu)

            if (next_io <= next_gpu or (ee_active_hint and next_obj < cur_obj)) and next_obj <= cur_obj:
                chosen.extend(ancs)
                loaded_s3_bytes = next_s3_b
                loaded_ssd_bytes = next_ssd_b
                recomp_left = next_r
                unloaded_sfx = next_u_sfx
                loaded_sfx = next_l_sfx
                loaded_dec = next_l_dec
                cur_io = next_io
                cur_gpu = next_gpu
                cur_obj = next_obj
                if sb > 0 and cache_obj is not None:
                    tier_choice = "s3" if spill_to_s3 else "ssd"
                    for l_i in range(index.layers):
                        off = int(index.offsets[l_i, g_id, 0])
                        sz = int(index.offsets[l_i, g_id, 1])
                        rkey = TieredSource.range_cache_key(
                            index.layer_paths[l_i], off, sz
                        )
                        prefer_ranges[rkey] = tier_choice
            else:
                if not chosen and len(ordered_rgs) == 1 and len(ancs) > 1:
                    sub_ancs = sorted(
                        ancs,
                        key=lambda a: -(_prefill_cost(a) / max(1, eff_lengths[a])),
                    )
                    prop_s3 = 0
                    prop_ssd = 0
                    ssd_share = sb / max(1, sb + rb)
                    for a in sub_ancs:
                        a_b = int(
                            index.doc_bytes[index.doc_index(self.key_hex(prefixes[a]))]
                        )
                        cand_r = max(
                            0.0,
                            recomp_left - _prefill_cost(a) - child_saved_of.get(a, 0.0),
                        )
                        s_a = _sfx_cost(a)
                        cand_u_sfx = max(0.0, unloaded_sfx - s_a)
                        cand_l_sfx = loaded_sfx + s_a
                        cand_l_dec = loaded_dec + _dec_cost(eff_lengths[a], hbm_frac)
                        eff_ab = int(a_b * (1.0 - hbm_frac))
                        add_ssd = int(eff_ab * ssd_share)
                        add_s3 = max(0, eff_ab - add_ssd)
                        cand_io = _io_time(prop_s3 + add_s3, prop_ssd + add_ssd)
                        cand_gpu = _gpu_time(
                            cand_r, cand_u_sfx, cand_l_sfx, cand_l_dec
                        )
                        if cand_io <= cand_gpu:
                            chosen.append(a)
                            prop_s3 += add_s3
                            prop_ssd += add_ssd
                            recomp_left = cand_r
                            unloaded_sfx = cand_u_sfx
                            loaded_sfx = cand_l_sfx
                            loaded_dec = cand_l_dec
                    if chosen:
                        loaded_s3_bytes = rb
                        loaded_ssd_bytes = sb
                        cur_io = _io_time(loaded_s3_bytes, loaded_ssd_bytes)
                        cur_gpu = _gpu_time(
                            recomp_left, unloaded_sfx, loaded_sfx, loaded_dec
                        )
                        cur_obj = max(cur_io, cur_gpu)
                elif next_obj < cur_obj - 1e-12:
                    chosen.extend(ancs)
                    loaded_s3_bytes = next_s3_b
                    loaded_ssd_bytes = next_ssd_b
                    recomp_left = next_r
                    unloaded_sfx = next_u_sfx
                    loaded_sfx = next_l_sfx
                    loaded_dec = next_l_dec
                    cur_io = next_io
                    cur_gpu = next_gpu
                    cur_obj = next_obj
                    if sb > 0 and cache_obj is not None:
                        tier_choice = "s3" if spill_to_s3 else "ssd"
                        for l_i in range(index.layers):
                            off = int(index.offsets[l_i, g_id, 0])
                            sz = int(index.offsets[l_i, g_id, 1])
                            rkey = TieredSource.range_cache_key(
                                index.layer_paths[l_i], off, sz
                            )
                            prefer_ranges[rkey] = tier_choice
                break

        if cache_obj is not None and hasattr(self.source, "prefer"):
            self.source.prefer.update(prefer_ranges)
        if makespan_out is not None:
            makespan_out.update(
                gpu_s=cur_gpu,
                io_s=cur_io,
                makespan_s=cur_obj,
                planned=len(chosen),
            )
        return sorted(chosen)

    def expected_read_s(self, prefix_ids):
        """Expected seconds to read one document by its tier's read model."""
        name = self.name(prefix_ids)
        model = (self.plan_models or {}).get(self.source.tier(name)) or (
            self.plan_model or read_model(self.load_dir)
        )
        return model["alpha_s"] + tier_read_seconds(model, self.source.size(name))

    # ---- shapes -------------------------------------------------------
    def _geometry(self):
        shapes = getattr(self.arena, "shapes", None)
        if shapes:
            sliding = getattr(self.arena, "sliding_layers", frozenset()) or frozenset()
            attn_layers = sum(1 for hh, dd in shapes if int(hh) > 0 and int(dd) > 0)
            # Prefer the first full-attention layer when sliding & full shapes differ
            for idx, (h, d) in enumerate(shapes):
                if int(h) > 0 and int(d) > 0 and idx not in sliding:
                    return attn_layers, int(h), int(d)
            for h, d in shapes:
                if int(h) > 0 and int(d) > 0:
                    return attn_layers, int(h), int(d)
        k0, _ = self.arena.layer_kv(0)
        return len(self.arena.k), int(k0.shape[-2]), int(k0.shape[-1])

    def estimate_anchor_bytes(
        self,
        lengths: list[int],
        shared_tokens: list[int] | None = None,
    ) -> tuple[float, list[float]]:
        """Estimate `(beta_full_bytes_per_tok, per_anchor_bytes)` across all dtypes,
        sliding-window layers, and hybrid GDN/conv recurrent state slots."""
        from lore.core import kv_codec

        t = self.torch
        arena_dt = getattr(self.arena, "dtype", None)
        if arena_dt is None and getattr(self.arena, "k", None):
            arena_dt = self.arena.k[0].dtype
        kv_dt_id = (
            kv_codec.torch_dtype_to_id(t, arena_dt)
            if arena_dt is not None
            else kv_codec.DTypeId.BF16
        )
        elem_b = (
            0.5625
            if kv_dt_id in (kv_codec.DTypeId.NVFP4_PACKED, kv_codec.DTypeId.INT4_PACKED)
            else float(kv_codec.DTYPE_ELEMENT_BYTES.get(kv_dt_id, 2))
        )

        shapes = getattr(self.arena, "shapes", None)
        sliding = set(getattr(self.arena, "sliding_layers", ()) or ())
        sliding_window = int(
            getattr(self.arena, "window", 0)
            or getattr(self.arena, "sliding_window", 0)
            or 0
        )
        has_sliding = bool(
            sliding
            and sliding_window > 0
            and (
                getattr(self.arena, "has_sliding", False)
                or getattr(self.arena, "sliding", None) is not None
            )
        )
        kappa_full_raw = 0.0
        kappa_slide_raw = 0.0
        if shapes:
            for idx, (hh, dd) in enumerate(shapes):
                h_i, d_i = int(hh), int(dd)
                if h_i <= 0 or d_i <= 0:
                    continue
                layer_raw = 2.0 * h_i * d_i * elem_b
                if has_sliding and idx in sliding:
                    kappa_slide_raw += layer_raw
                else:
                    kappa_full_raw += layer_raw
        else:
            L_g, H_g, D_g = self._geometry()
            kappa_full_raw = 2.0 * L_g * H_g * D_g * elem_b

        gdn_raw = 0
        conv_raw = 0
        conv_dt_id = kv_codec.DTypeId.BF16
        if getattr(self.arena, "num_state_slots", 0) > 0:
            gdn_t = getattr(self.arena, "gdn_state", None)
            if gdn_t is not None and gdn_t.numel() > 0 and gdn_t.shape[0] > 0:
                gdn_raw = int(gdn_t[0].numel() * gdn_t.element_size())
            conv_t = getattr(self.arena, "conv_state", None)
            if conv_t is not None and conv_t.numel() > 0 and conv_t.shape[0] > 0:
                conv_raw = int(conv_t[0].numel() * conv_t.element_size())
                conv_dt_id = kv_codec.torch_dtype_to_id(t, conv_t.dtype)

        c_name = "bf16" if backend_mode() == "lmcache" else self.codec
        is_raw = c_name in ("bf16", "raw")
        if is_raw:
            kv_ratio = 1.0
            fp32_ratio = 1.0
            conv_ratio = 1.0
        elif c_name == "fp8":
            kv_ratio = 1.0 / 0.52
            fp32_ratio = 1.0
            conv_ratio = 1.0
        elif c_name == "int4":
            kv_ratio = 1.0 / 0.28
            fp32_ratio = 1.0
            conv_ratio = 1.0
        elif c_name in ("bf16z", "bf16zc") and kv_dt_id == kv_codec.DTypeId.BF16:
            kv_ratio = 1.44
            fp32_ratio = kv_codec.EXPECTED_COMPRESSION_RATIO[kv_codec.DTypeId.FP32]
            conv_ratio = 1.44
        elif c_name == "fp8ans":
            kv_ratio = 1.14
            fp32_ratio = kv_codec.EXPECTED_COMPRESSION_RATIO[kv_codec.DTypeId.FP32]
            conv_ratio = kv_codec.EXPECTED_COMPRESSION_RATIO.get(conv_dt_id, 1.0)
        else:
            kv_ratio = kv_codec.EXPECTED_COMPRESSION_RATIO.get(kv_dt_id, 1.0)
            fp32_ratio = kv_codec.EXPECTED_COMPRESSION_RATIO[kv_codec.DTypeId.FP32]
            conv_ratio = kv_codec.EXPECTED_COMPRESSION_RATIO.get(conv_dt_id, 1.0)

        beta_full = (kappa_full_raw + (0.0 if has_sliding else kappa_slide_raw)) / max(
            kv_ratio, 1e-6
        )
        beta_slide = (kappa_slide_raw / max(kv_ratio, 1e-6)) if has_sliding else 0.0
        b_state = (gdn_raw / max(fp32_ratio, 1e-6)) + (conv_raw / max(conv_ratio, 1e-6))

        sh = [0] * len(lengths) if shared_tokens is None else [int(x) for x in shared_tokens]
        per_anchor: list[float] = []
        for i, raw_len in enumerate(lengths):
            l_i = max(0, int(raw_len))
            delta_tok = max(0, l_i - min(l_i, max(0, sh[i])))
            if delta_tok <= 0:
                per_anchor.append(0.0)
                continue
            slide_tok = min(delta_tok, sliding_window) if has_sliding else 0
            b_i = (
                float(HEADER_BYTES)
                + b_state
                + beta_full * delta_tok
                + beta_slide * slide_tok
            )
            per_anchor.append(b_i)
        return max(1.0, beta_full + beta_slide), per_anchor

    def _validate_qkv3(self, qmeta) -> bool:
        """Verify every KV group in `qmeta` matches `self.arena`'s per-layer shapes."""
        from lore.core import kv_codec

        shapes = getattr(self.arena, "shapes", None)
        for grp in qmeta.groups:
            if grp.kind in (kv_codec.GroupKind.FULL_KV, kv_codec.GroupKind.SLIDING_KV):
                if shapes is not None:
                    for phys_l in grp.layer_indices:
                        if phys_l >= len(shapes) or tuple(shapes[phys_l]) != (grp.heads, grp.dim):
                            return False
        return True

    def _needs_qkv3(self) -> bool:
        """Whether this arena/codec requires the multi-dtype / multi-plane `QKV3` format."""
        if self.codec in TBP_CODEC_NAMES:
            return True
        arena_dt = getattr(self.arena, "dtype", self.arena.k[0].dtype)
        if arena_dt != self.torch.bfloat16:
            return True
        if getattr(self.arena, "has_sliding", False):
            return True
        if getattr(self.arena, "num_state_slots", 0) > 0:
            return True
        shapes = getattr(self.arena, "shapes", None)
        if shapes and len(set(shapes)) > 1:
            return True
        return False

    def _wait_direct_copy(self):
        # The private staging buffer can be refilled after its DMA completes.
        # GPU decode and scatter continue in stream order.
        ev = getattr(self, "_direct_copy", None)
        if ev is not None:
            started = time.perf_counter()
            ev.synchronize()
            self.copy_s += time.perf_counter() - started
            self._direct_copy = None

    def _release_direct_buffer(self):
        # A finished executor may outlive its stage. Keep the private scratch
        # reusable between reads, then drop our reference after the last DMA.
        self._wait_direct_copy()
        self._pinned = None

    def _buffer(self, nbytes):
        t = self.torch
        pin = _cuda_ready(t)
        if self._pinned is None or self._pinned.numel() < nbytes:
            cap = max(nbytes, 1 << 30) if pin else max(nbytes, 8 << 20)
            self._pinned = t.empty(cap, dtype=t.uint8, pin_memory=pin)
        return self._pinned[:nbytes]

    def can_prefetch_qkv(self, prefixes, anchors):
        """Whether doc-major .qkv files or rolling doc source exist for `anchors`."""
        if not anchors:
            return False
        if self.columnar_index is None:
            return True
        if isinstance(self.source, QcolRollingDocSource):
            return all(
                self.columnar_index.has_key(self.key_hex(prefixes[a]))
                for a in anchors
            )
        return all(
            self.source.exists(self.source.name(self.key_hex(prefixes[a])))
            for a in anchors
        )

    def enable_qcol_rolling_source(self) -> bool:
        """Wrap `self.source` in `QcolRollingDocSource` for continuous per-doc restore."""
        if self.columnar_index is None or self.source is None:
            return False
        if isinstance(self.source, QcolRollingDocSource):
            return True
        if not self.columnar_index.can_rolling_doc_restore():
            return False
        self.source = QcolRollingDocSource(self.columnar_index, self.source)
        return True

    # ---- load ---------------------------------------------------------
    def start_prefetch(
        self,
        plan,
        planned=None,
        limits=None,
        keep_alive=False,
        shared_offsets: dict[int, int] | None = None,
    ):
        """Read the anchors' files in background; plan = [(anchor, prefix_ids)]."""
        self._anchor_sub_plan: dict[int, list[tuple[int, str, int, int]]] = {}
        if getattr(self, "overlap_order", None) and limits is None and self.columnar_index is None:
            from lore.quail.scheduling import order_reads

            plan = order_reads(self, plan, planned, shared_offsets)
        if self.columnar_index is not None:
            self.prefetcher = Prefetcher(
                self.torch,
                [(a, self.source.name(self.key_hex(ids))) for a, ids in plan],
                self.source,
                planned,
                limits=limits,
                keep_alive=keep_alive,
            )
            return
        if not self._ensure_segment_index():
            self.prefetcher = Prefetcher(
                self.torch,
                [(a, self.name(ids)) for a, ids in plan],
                self.source,
                planned,
                limits=limits,
                keep_alive=keep_alive,
            )
            return
        pf_items: list[tuple[int, str]] = []
        pf_planned = 0
        next_syn = 1 << 20
        n_plan_anchors = len(plan) if planned is None else int(planned)
        for idx_p, (a, ids) in enumerate(plan):
            sh_off = int((shared_offsets or {}).get(a, 0) or 0)
            chain = self.resolve_segment_chain(ids, after_tok=sh_off)
            if not chain:
                qname = self.name(ids)
                sub_list = [(a, qname, 0, len(ids))]
                pf_items.append((a, qname))
                if idx_p < n_plan_anchors:
                    pf_planned += 1
            elif len(chain) == 1:
                qname, s_tok, e_tok, _sz = chain[0]
                sub_list = [(a, qname, s_tok, e_tok)]
                pf_items.append((a, qname))
                if idx_p < n_plan_anchors:
                    pf_planned += 1
            else:
                sub_list = []
                for j, (qname, s_tok, e_tok, _sz) in enumerate(chain):
                    sid = a if j == len(chain) - 1 else next_syn
                    if j < len(chain) - 1:
                        next_syn += 1
                    sub_list.append((sid, qname, s_tok, e_tok))
                    pf_items.append((sid, qname))
                    if idx_p < n_plan_anchors:
                        pf_planned += 1
            self._anchor_sub_plan[a] = sub_list
        self.prefetcher = Prefetcher(
            self.torch,
            pf_items,
            self.source,
            pf_planned if planned is not None else None,
            parent_links=parent_record_links(
                getattr(self, "_seg_by_b16", {}), getattr(self, "_seg_by_full_sha", {})
            ),
            limits=limits,
            keep_alive=keep_alive,
        )

        # The final segment has the document ID. Earlier IDs are unique to
        # this document even when another document reads the same file.
        self.prefetcher._anchor_parts = {
            a: tuple(part[0] for part in segments[:-1])
            for a, segments in self._anchor_sub_plan.items() if len(segments) > 1
        }

    def anchor_sub_ids(self, anchor: int) -> list[int]:
        subs = getattr(self, "_anchor_sub_plan", {}).get(anchor)
        return [s[0] for s in subs] if subs else [anchor]

    def anchor_is_ready(self, anchor: int) -> bool:
        if self.prefetcher is None:
            return False
        return all(
            sid in self.prefetcher.ready or sid in self.prefetcher.uploaded
            for sid in self.anchor_sub_ids(anchor)
        )

    def claim_anchor(self, anchor: int) -> None:
        if self.prefetcher is None:
            return
        for sid in self.anchor_sub_ids(anchor):
            self.prefetcher.claim(sid)

    @staticmethod
    def _valid_restore_length(start, length, end):
        """Each stored segment must reach its planned exclusive end."""
        return 0 <= start < end and length > 0 and (
            start + length == end or (
                start == 0 and length < end and backend_mode() == "lmcache"
            )
        )

    def _restore_rows(self, key, start, length):
        """Keep physical source offsets and mask destination pages owned by a parent."""
        rows = self.arena.capacity_rows(key)[start : start + length]
        if len(rows) != length:
            raise ValueError("stored KV exceeds the reserved rows")
        accounting = getattr(self.arena, "accounting", None)
        borrowed = getattr(accounting, "borrowed_tokens", None)
        skip = min(length, max(0, int(borrowed(key)) - start)) if borrowed else 0
        if skip:
            # Keep the arena's page table intact. The fused kernels skip -1.
            rows = rows.clone()
            rows[:skip] = -1
        return rows, skip

    def _restore(self, buf, hdr, n, key, prefix_ids, began=None, start_off: int = 0):
        """H2D, decode and scatter a payload that sits after the header in `buf`."""
        magic, P, layers, heads, dim, cid, ext = hdr
        L, H, D = self._geometry()
        s_off = int(start_off or 0)
        length_ok = self._valid_restore_length(s_off, P, len(prefix_ids))
        if magic == MAGIC3:
            if not length_ok:
                raise ValueError("stored QKV3 KV does not match prefix length")
            from lore.core import kv_codec

            qhdr = kv_codec.parse_qkv3_header(bytes(buf[:HEADER_BYTES].numpy()))
            m_b = bytes(
                buf[HEADER_BYTES : HEADER_BYTES + qhdr.meta_bytes].numpy()
            )
            qmeta = kv_codec.parse_qkv3_meta(m_b, qhdr)
            if not self._validate_qkv3(qmeta):
                raise ValueError("stored QKV3 layer geometry does not match model arena")
            dev = self.arena.k[0].device
            g = buf[HEADER_BYTES : HEADER_BYTES + n].to(dev, non_blocking=True)
            if began is not None:
                began.record()
            return kv_codec.restore_qkv3_to_arena(
                self.torch,
                self.arena,
                key,
                g,
                qhdr,
                qmeta,
                use_fused_triton=fused_scatter(),
            )
        if (
            magic not in (MAGIC, MAGIC2, MAGIC_QCOL_DOC)
            or (layers, heads, dim) != (L, H, D)
            or not length_ok
        ):
            raise ValueError("stored KV does not match model or prefix")
        dev = self.arena.k[0].device
        if magic == MAGIC2:
            return self._restore_chunks(buf, hdr, n, key, began)
        if magic == MAGIC_QCOL_DOC and cid != CODECS["bf16"]:
            return self._restore_qcol_doc(
                buf[HEADER_BYTES : HEADER_BYTES + n],
                hdr,
                n,
                key,
                prefix_ids,
                began=began,
            )
        rows, skip = self._restore_rows(key, s_off, P)
        rows = rows.to(dev, non_blocking=True)
        pieces = None
        if cid in PIECE_TABLE_CODECS:
            pieces = piece_table(
                buf[HEADER_BYTES : HEADER_BYTES + 4 + 8 * 4096].numpy().tobytes()
            )
        t = self.torch
        if cid in GPU_ANS_CODECS and sync_free():
            # the decode reads no header back: copy and decode in stream order
            g = buf[HEADER_BYTES : HEADER_BYTES + n].to(dev, non_blocking=True)
            if magic == MAGIC and cid == CODECS["bf16e8"] and dev.type == "cuda":
                self._direct_copy = t.cuda.Event()
                self._direct_copy.record(t.cuda.current_stream(dev))
        elif cid in GPU_ANS_CODECS:
            # nvCOMP reads the compressed headers outside torch's stream order, so the
            # copy must have landed first: copy on a side stream and wait for it alone
            # (not for the compute already queued on the current stream).
            if self._copy_stream is None:
                self._copy_stream = t.cuda.Stream(dev)
            with t.cuda.stream(self._copy_stream):
                g = buf[HEADER_BYTES : HEADER_BYTES + n].to(dev, non_blocking=True)
            self._copy_stream.synchronize()
            t.cuda.current_stream(dev).wait_stream(self._copy_stream)
            g.record_stream(t.cuda.current_stream(dev))
        else:
            g = buf[HEADER_BYTES : HEADER_BYTES + n].to(dev, non_blocking=True)
        if began is not None:
            began.record()
        whole = getattr(self.arena, "kv_all", None)
        if (cid in GPU_ANS_CODECS and sync_free() and fused_scatter()
                and whole is not None and whole.is_contiguous()):
            from lore.core.kv_scatter import join_scatter
            lo, hi = decode_planes(t, g, ext, pieces)
            join_scatter(t, lo, hi, rows, whole, P, e8=(cid == CODECS["bf16e8"]))
            return P
        kv = decode(t, g, cid, L, H, D, P, ext, pieces)
        self._scatter(kv[:, :, skip:], rows[skip:])
        return P

    def _restore_chunks(self, buf, hdr, n, key, began, arena_ready=None):
        """Restore every whole chunk the read holds; returns the tokens restored."""
        if not sync_free():
            raise ValueError("chunked stored KV needs the sync-free decode")
        _, P, L, H, D, cid, (_, count) = hdr
        t = self.torch
        dev = self.arena.k[0].device
        index = parse_index(bytes(buf[:HEADER_BYTES + count * _SEG.size].numpy()),
                            count)
        held = HEADER_BYTES + n
        capacity = self.arena.capacity_rows(key)
        restored = 0
        if began is not None:
            began.record()
        for start, end, offset, size, ext in index:
            if offset + size > held:
                break
            pieces = piece_table(buf[offset : offset + 4 + 8 * 4096].numpy().tobytes())
            g = buf[offset : offset + size].to(dev, non_blocking=True)
            kv = decode(t, g, cid, L, H, D, end - start, ext, pieces)
            if arena_ready is not None:
                t.cuda.current_stream().wait_event(arena_ready)
                arena_ready = None
            self._scatter(kv, capacity[start:end].to(dev, non_blocking=True))
            restored = end
        return restored

    def _scatter(self, kv, rows):
        """Write decoded KV [L, 2, P, H, D] into the arena rows `rows`.

        One index_copy_ over the arena's [L, 2, rows, H, D] view when it has one and
        the sync-free path is on, instead of 2 x L launches: 748 restores of IMDB-1
        launched 54k kernels from Python while the GPU had nothing else queued.
        """
        whole = getattr(self.arena, "kv_all", None)
        if whole is not None and sync_free():
            whole.index_copy_(2, rows, kv)
            return
        for layer in range(kv.shape[0]):
            k, v = self.arena.layer_kv(layer)
            k.index_copy_(0, rows, kv[layer, 0])
            v.index_copy_(0, rows, kv[layer, 1])

    def _restore_qcol_doc(
        self,
        payload,
        hdr,
        n,
        key,
        prefix_ids,
        *,
        parsed=None,
        began=None,
        arena_ready=None,
    ):
        """Restore a `MAGIC_QCOL_DOC` payload (CPU pinned or GPU `DeviceUploadPool`)."""
        _, P, L, H, D, cid, (total_hi, total_lo) = hdr
        t = self.torch
        dev = self.arena.k[0].device
        rows = self.arena.capacity_rows(key)[:P].to(dev, non_blocking=True)
        if (
            parsed is None
            and isinstance(self.source, QcolRollingDocSource)
            and self.columnar_index is not None
        ):
            khex = self.key_hex(prefix_ids)
            if self.columnar_index.has_key(khex):
                g_id = int(
                    self.columnar_index.doc_rg[self.columnar_index.doc_index(khex)]
                )
                parsed = self.source._parsed_cache.get(g_id)
        if parsed is None:
            parsed = _parse_qcol_doc_headers(
                payload.cpu().numpy(), 0, L, total_lo, cid
            )
        src_offs, src_sizes, dst_offs, uncomp_sizes = parsed

        if cid == CODECS["bf16z"] and str(dev).startswith("cuda"):
            if getattr(payload, "is_cuda", False):
                g = payload[:n]
            else:
                g_stage = getattr(self, "_roll_g_stage", None)
                if g_stage is None or g_stage.numel() < n:
                    alloc_g = max(n + (n >> 3), 1 << 20)
                    g_stage = t.empty(alloc_g, dtype=t.uint8, device=dev)
                    self._roll_g_stage = g_stage
                g = g_stage[:n]
                g.copy_(payload[:n], non_blocking=True)
            if began is not None:
                began.record()
            hi_stage = getattr(self, "_roll_hi_stage", None)
            if hi_stage is None or hi_stage.numel() < total_lo:
                alloc_hi = max(total_lo + (total_lo >> 3), 1 << 20)
                hi_stage = t.empty(alloc_hi, dtype=t.uint8, device=dev)
                self._roll_hi_stage = hi_stage
                self._roll_dst_ba = {}
            hi = hi_stage[:total_lo]
            nv, c = _nvcomp_codec(t)
            if sync_free() and hasattr(nv, "as_arrays") and len(src_offs) >= 2:
                rs = t.cuda.current_stream(dev).cuda_stream
                src_ba = nv.as_arrays(g, src_offs, src_sizes, cuda_stream=rs)
                ba_cache = self.__dict__.setdefault("_roll_dst_ba", {})
                dkey = (rs, hi_stage.data_ptr(), L, total_lo)
                dst_ba = ba_cache.get(dkey)
                if dst_ba is None:
                    dst_ba = nv.as_arrays(hi, dst_offs, uncomp_sizes, cuda_stream=rs)
                    ba_cache[dkey] = dst_ba
                dcfg = _decompress_config_batch(c, uncomp_sizes)
                c.decode(src_ba, decompression_config=dcfg, out=dst_ba)
                if hasattr(self.source, "batched_nvcomp_docs"):
                    self.source.batched_nvcomp_docs += 1
            else:
                for so, ss, do, us in zip(src_offs, src_sizes, dst_offs, uncomp_sizes):
                    c.decode(
                        nv.as_array(g[so : so + ss]),
                        decompression_config=_decompress_config(c, us),
                        out=hi[do : do + us],
                    )
            lo = g[total_hi : total_hi + total_lo]
            whole = getattr(self.arena, "kv_all", None)
            if arena_ready is not None:
                t.cuda.current_stream(dev).wait_event(arena_ready)
            if (
                sync_free()
                and fused_scatter()
                and whole is not None
                and whole.is_contiguous()
            ):
                from lore.core.kv_scatter import join_scatter

                join_scatter(t, lo, hi, rows, whole, P)
                return P
            kv = t.stack((lo, hi), dim=-1).view(t.bfloat16).view(L, 2, P, H, D)
            self._scatter(kv, rows)
            return P

        if began is not None:
            began.record()
        kv = _decode_qcol_doc_cpu(
            t,
            payload[:n],
            cid,
            L,
            H,
            D,
            P,
            (total_hi, total_lo),
            parsed=(src_offs, src_sizes, dst_offs, uncomp_sizes),
        ).to(dev, non_blocking=True)
        if arena_ready is not None:
            t.cuda.current_stream(dev).wait_event(arena_ready)
        self._scatter(kv, rows)
        return P

    def _restore_stream(self):
        if _env("QUAIL_KV_RESTORE_STREAM") == "0":
            return None
        if getattr(self, "_rstream", None) is None:
            self._rstream = restore_stream(self.torch, self.arena.k[0].device)
        return self._rstream

    def _restore_payload(
        self,
        payload,
        hdr,
        n,
        key,
        prefix_ids,
        pieces=None,
        began=None,
        arena_ready=None,
        start_off: int = 0,
    ):
        """Restore a payload slice (CPU pinned or already GPU-staged) into `key`."""
        magic, P, layers, heads, dim, cid, ext = hdr
        L, H, D = self._geometry()
        s_off = int(start_off or 0)
        length_ok = self._valid_restore_length(s_off, P, len(prefix_ids))
        if magic == MAGIC3:
            if not length_ok:
                raise ValueError("stored QKV3 KV does not match prefix length")
            from lore.core import kv_codec

            dev = self.arena.k[0].device
            t = self.torch
            if isinstance(pieces, tuple) and len(pieces) == 2:
                qhdr, qmeta = pieces
            else:
                raise ValueError("prefetched QKV3 payload requires pre-parsed (qhdr, qmeta)")
            if not self._validate_qkv3(qmeta):
                raise ValueError("stored QKV3 layer geometry does not match model arena")
            g = payload[:n] if getattr(payload, "is_cuda", False) else payload[:n].to(dev, non_blocking=True)
            if began is not None:
                began.record()
            if arena_ready is not None:
                t.cuda.current_stream().wait_event(arena_ready)
            return kv_codec.restore_qkv3_to_arena(
                t,
                self.arena,
                key,
                g,
                qhdr,
                qmeta,
                use_fused_triton=fused_scatter(),
            )
        if (
            magic not in (MAGIC, MAGIC_QCOL_DOC)
            or (layers, heads, dim) != (L, H, D)
            or not length_ok
        ):
            raise ValueError("stored KV does not match model or prefix")
        if magic == MAGIC_QCOL_DOC and cid != CODECS["bf16"]:
            return self._restore_qcol_doc(
                payload,
                hdr,
                n,
                key,
                prefix_ids,
                parsed=pieces,
                began=began,
                arena_ready=arena_ready,
            )
        dev = self.arena.k[0].device
        rows, skip = self._restore_rows(key, s_off, P)
        rows = rows.to(dev, non_blocking=True)
        if pieces is None and cid in PIECE_TABLE_CODECS:
            head = payload[: min(n, 4 + 8 * 4096)]
            pieces = piece_table(head.cpu().numpy().tobytes())
        t = self.torch
        if getattr(payload, "is_cuda", False):
            g = payload[:n]
        elif cid in GPU_ANS_CODECS and sync_free():
            g = payload[:n].to(dev, non_blocking=True)
        elif cid in GPU_ANS_CODECS:
            if self._copy_stream is None:
                self._copy_stream = t.cuda.Stream(dev)
            with t.cuda.stream(self._copy_stream):
                g = payload[:n].to(dev, non_blocking=True)
            self._copy_stream.synchronize()
            t.cuda.current_stream(dev).wait_stream(self._copy_stream)
            g.record_stream(t.cuda.current_stream(dev))
        else:
            g = payload[:n].to(dev, non_blocking=True)
        if began is not None:
            began.record()
        whole = getattr(self.arena, "kv_all", None)
        if (cid in GPU_ANS_CODECS and sync_free() and fused_scatter()
                and whole is not None and whole.is_contiguous()):
            from lore.core.kv_scatter import join_scatter
            lo, hi = decode_planes(t, g, ext, pieces)
            if arena_ready is not None:
                t.cuda.current_stream().wait_event(arena_ready)
            join_scatter(t, lo, hi, rows, whole, P, e8=(cid == CODECS["bf16e8"]))
            return P
        kv = decode(t, g, cid, L, H, D, P, ext, pieces)
        if arena_ready is not None:
            t.cuda.current_stream().wait_event(arena_ready)
        self._scatter(kv[:, :, skip:], rows[skip:])
        return P

    def _load_prefetched(self, key, prefix_ids, anchor, start_off: int = 0, *, cached=None):
        t = self.torch
        t0 = time.perf_counter()
        payload, hdr, n, pieces, handle = (
            self.prefetcher.take_payload(anchor) if cached is None else cached
        )
        t1 = time.perf_counter()
        use_cuda_events = (
            getattr(self, "_rstream", None) is not None
            or (self.arena.k[0].device.type == "cuda" and _cuda_ready(t))
        )
        stream = self._restore_stream() if use_cuda_events else None
        prev_compute = prior_compute_event(t, stream)
        began = t.cuda.Event(enable_timing=True) if use_cuda_events else None
        event = t.cuda.Event(enable_timing=True) if use_cuda_events else None
        h2d_ev = handle[2]
        if hdr[0] == MAGIC2:
            # Chunked QKV2 files carry their index in the 64-byte header prefix
            slot = handle[1]
            buf = self.prefetcher.slots[slot]
            if stream is None:
                P = self._restore_chunks(buf, hdr, n, key, began)
                if event is not None:
                    event.record()
            else:
                with t.cuda.stream(stream):
                    P = self._restore_chunks(
                        buf, hdr, n, key, began, arena_ready=prev_compute
                    )
                    event.record()
                t.cuda.current_stream().wait_event(event)
        elif stream is None:
            if h2d_ev is not None and use_cuda_events:
                t.cuda.current_stream().wait_event(h2d_ev)
            P = self._restore_payload(
                payload, hdr, n, key, prefix_ids, pieces, began, start_off=start_off
            )
            if event is not None:
                event.record()
        else:
            with t.cuda.stream(stream):
                if h2d_ev is not None:
                    stream.wait_event(h2d_ev)
                P = self._restore_payload(
                    payload,
                    hdr,
                    n,
                    key,
                    prefix_ids,
                    pieces,
                    began,
                    arena_ready=prev_compute,
                    start_off=start_off,
                )
                event.record()
            t.cuda.current_stream().wait_event(event)
        host_s = time.perf_counter() - t1
        if use_cuda_events:
            self._restores.append((P, began, event, host_s, 1))
        self.prefetcher.release(handle, event)
        self.wait_s += t1 - t0
        self.copy_s += host_s
        if cached is None:
            self.prefetched_documents += 1
        self.loaded_documents += 1
        self.loaded_lengths.append(P)
        self.loaded_tokens += P
        self.loaded_bytes += n + HEADER_BYTES
        return P

    def queue_load(self, key, prefix_ids, anchor, shared_off: int = 0):
        """Load a prefetched document with the pass's others (flush_loads)."""
        whole = getattr(self.arena, "kv_all", None)
        sub_plan = getattr(self, "_anchor_sub_plan", {}).get(anchor)
        if sub_plan:
            first_sub_s = min(
                (s_tok for _sid, _qn, s_tok, e_tok in sub_plan if e_tok > shared_off),
                default=shared_off,
            )
            if (
                first_sub_s > shared_off
                or self.prefetcher is None
                or whole is None
                or not whole.is_contiguous()
                or not sync_free()
                or anchor in self._consumed
            ):
                return self.load_into(key, prefix_ids, anchor, shared_off=shared_off)
            self._consumed.add(anchor)
            qlist = self.__dict__.setdefault("_queued", [])
            for sid, _qname, s_tok, e_tok in sub_plan:
                if e_tok <= shared_off:
                    self.prefetcher.claim(sid)
                    continue
                self._consumed.add(sid)
                qlist.append((key, prefix_ids[:e_tok], sid, s_tok))
            return len(prefix_ids)
        if (self.prefetcher is None or whole is None or not whole.is_contiguous()
                or not sync_free() or anchor in self._consumed
                or anchor in self.prefetcher.claimed
                or not any(a == anchor for a, _ in self.prefetcher.plan)):
            return self.load_into(key, prefix_ids, anchor, shared_off=shared_off)
        self._consumed.add(anchor)
        self.__dict__.setdefault("_queued", []).append((key, prefix_ids, anchor, 0))
        return len(prefix_ids)

    def _copy_pinned_int64(self, cpu_tensor, dev, *, slot: str):
        """Stage small int64 metadata via an event-guarded pinned ring (zero sync)."""
        t = self.torch
        flat = cpu_tensor.reshape(-1)
        need = int(flat.numel())
        ring = _POOL.setdefault("meta_ring", {}).setdefault(slot, [])
        chosen = None
        for entry in ring:
            buf, ev = entry
            if buf.numel() >= need and (ev is None or ev.query()):
                chosen = entry
                break
        if chosen is None:
            if len(ring) >= 16:
                chosen = ring.pop(0)
                if chosen[1] is not None:
                    chosen[1].synchronize()
                if chosen[0].numel() < need:
                    chosen[0] = t.empty(
                        max(need, 1 << 16), dtype=t.int64, pin_memory=True
                    )
                ring.append(chosen)
            else:
                chosen = [
                    t.empty(max(need, 1 << 16), dtype=t.int64, pin_memory=True),
                    None,
                ]
                ring.append(chosen)
        view = chosen[0][:need]
        view.copy_(flat)
        out = view.view(cpu_tensor.shape).to(dev, non_blocking=True)
        ev = t.cuda.Event()
        ev.record()
        chosen[1] = ev
        return out

    def flush_loads(self, gpu_rem_s: float = 0.0):
        """Restore queued documents in memory-bounded waves on the restore stream."""
        queued = self.__dict__.get("_queued")
        if not queued:
            return
        self._queued = []
        if len(queued) == 1:
            q0 = queued[0]
            key, prefix_ids, anchor = q0[0], q0[1], q0[2]
            s_off = q0[3] if len(q0) > 3 else 0
            self._load_prefetched(key, prefix_ids, anchor, start_off=s_off)
            return
        pool = getattr(self.prefetcher, "pool", None)
        pool_cap = int(getattr(pool, "capacity", 0) or 0)
        hold_cap = max(256 << 20, pool_cap // 2) if pool_cap > 0 else (1 << 62)
        items = []
        held_cpu = 0
        wait_s = 0.0
        for q_entry in queued:
            key, prefix_ids, anchor = q_entry[0], q_entry[1], q_entry[2]
            s_off = q_entry[3] if len(q_entry) > 3 else 0
            # Release held pinned slots before exceeding half the pool or waiting on
            # an unread document, preventing ABBA deadlock with reader threads.
            if items and (
                held_cpu >= hold_cap or not self.prefetcher.is_ready(anchor)
            ):
                self._flush_items(items, wait_s, gpu_rem_s)
                items, held_cpu, wait_s = [], 0, 0.0
            t0 = time.perf_counter()
            payload, hdr, n, pieces, handle = self.prefetcher.take_payload(anchor)
            wait_s += time.perf_counter() - t0
            items.append((key, prefix_ids, payload, hdr, n, pieces, handle, s_off))
            if not (isinstance(handle, tuple) and handle[0] == "gpu"):
                held_cpu += n + HEADER_BYTES
        if items:
            self._flush_items(items, wait_s, gpu_rem_s)

    def _flush_items(self, items, wait_s: float, gpu_rem_s: float = 0.0):
        """Restore one wave of already-taken payloads on the restore stream."""
        t = self.torch
        from lore.core.kv_scatter import join_scatter_batch
        t1 = time.perf_counter()
        L, H, D = self._geometry()
        dev = self.arena.k[0].device
        whole = self.arena.kv_all
        preuploaded = bool(items) and all(it[2].is_cuda for it in items)
        queued_bytes = sum(it[4] for it in items)
        min_batch_tokens, max_batch_bytes = restore_batch_bounds(
            t,
            stage_bytes=getattr(self.prefetcher, "upload_capacity", 0),
            gpu_rem_s=gpu_rem_s,
            preuploaded=preuploaded,
            queued_bytes=queued_bytes,
        )
        self._last_restore_bounds = (min_batch_tokens, max_batch_bytes)
        batch, single = [], []
        for item in items:
            _, prefix_ids, payload, hdr, n, pieces, _ = item[:7]
            s_off = item[7] if len(item) > 7 else 0
            magic, P, layers, heads, dim, cid, _ = hdr
            # Pre-uploaded large documents or single outliers decode zero-copy directly
            if (
                magic == MAGIC
                and cid in GPU_ANS_CODECS
                and (layers, heads, dim) == (L, H, D)
                and self._valid_restore_length(s_off, P, len(prefix_ids))
                and pieces is not None
                and n <= max_batch_bytes
            ):
                batch.append(item)
            else:
                single.append(item)
        if sum(it[3][1] for it in batch) < min_batch_tokens and len(batch) < 2:
            single.extend(batch)
            batch = []
        # Partition `batch` into sub-batches bounded by `max_batch_bytes`
        sub_batches, cur, cur_bytes = [], [], 0
        for item in batch:
            n = item[4]
            if cur and cur_bytes + _pad16(n) > max_batch_bytes:
                sub_batches.append(cur)
                cur, cur_bytes = [], 0
            cur.append(item)
            cur_bytes += _pad16(n)
        if cur:
            sub_batches.append(cur)
        stream = self._restore_stream()
        # Capture the compute stream's progress before entering `_restore_stream`:
        # freed/temporary KV pages are recycled LIFO on the host while the prior
        # forward pass is still reading them on stream 0. H2D copy and nvCOMP ANS
        # decode overlap freely with stream 0, and `_restore_stream` waits on
        # `prev_compute` right before writing into `arena.kv_all`.
        prev_compute = prior_compute_event(t, stream)
        began = t.cuda.Event(enable_timing=True)
        event = t.cuda.Event(enable_timing=True)
        ctx = t.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        released = set()
        with ctx:
            for item_h in items:
                handle = item_h[6]
                if handle[2] is not None:
                    (stream or t.cuda.current_stream()).wait_event(handle[2])
            began.record()
            for s_item in single:
                key, prefix_ids, payload, hdr, n, pieces, handle = s_item[:7]
                s_off = s_item[7] if len(s_item) > 7 else 0
                if hdr[0] == MAGIC2:
                    self._restore_chunks(
                        self.prefetcher.slots[handle[1]],
                        hdr,
                        n,
                        key,
                        None,
                        arena_ready=prev_compute,
                    )
                else:
                    self._restore_payload(
                        payload,
                        hdr,
                        n,
                        key,
                        prefix_ids,
                        pieces,
                        arena_ready=prev_compute,
                        start_off=s_off,
                    )
                prev_compute = None
                s_ev = t.cuda.Event(enable_timing=False)
                s_ev.record()
                self.prefetcher.release(handle, s_ev)
                released.add(id(handle))
            nv, c = (_nvcomp_codec(t) if sub_batches else (None, None))
            multi_subs = [s for s in sub_batches if len(s) > 1]
            max_g_at = max(
                (sum(_pad16(it[4]) for it in s) for s in multi_subs),
                default=0,
            )
            max_hi_at = max(
                (sum(_pad16(it[3][6][1]) for it in s) for s in multi_subs),
                default=0,
            )
            g_buf = (
                t.empty(max_g_at, dtype=t.uint8, device=dev)
                if max_g_at > 0
                else None
            )
            hi_buf = (
                t.empty(max_hi_at, dtype=t.uint8, device=dev)
                if max_hi_at > 0
                else None
            )
            for sub in sub_batches:
                if len(sub) == 1:
                    key, prefix_ids, payload, hdr, n, pieces, handle = sub[0][:7]
                    s_off = sub[0][7] if len(sub[0]) > 7 else 0
                    self._restore_payload(
                        payload,
                        hdr,
                        n,
                        key,
                        prefix_ids,
                        pieces,
                        arena_ready=prev_compute,
                        start_off=s_off,
                    )
                    prev_compute = None
                    s_ev = t.cuda.Event(enable_timing=False)
                    s_ev.record()
                    self.prefetcher.release(handle, s_ev)
                    released.add(id(handle))
                    continue
                rows, table, g_at, hi_at, row_at = [], [], 0, 0, 0
                for sub_it in sub:
                    key, _, _, hdr, n, _, _ = sub_it[:7]
                    s_off = sub_it[7] if len(sub_it) > 7 else 0
                    P, cid_sub, (hi_bytes, lo_bytes) = hdr[1], hdr[5], hdr[6]
                    rows.append(self._restore_rows(key, s_off, P)[0])
                    table.append((g_at + hi_bytes, hi_at, P, row_at, 1 if cid_sub == CODECS["bf16e8"] else 0))
                    g_at += _pad16(n)
                    hi_at += _pad16(lo_bytes)
                    row_at += P
                g = g_buf[:g_at]
                hi = hi_buf[:hi_at]
                rows_cat = t.cat(rows)
                if not rows_cat.is_cuda and _cuda_ready(t):
                    rows_d = self._copy_pinned_int64(rows_cat, dev, slot="rows")
                else:
                    rows_d = rows_cat.to(dev, non_blocking=True)
                table_t = t.tensor(table, dtype=t.int64).t().contiguous()
                if _cuda_ready(t):
                    table_d = self._copy_pinned_int64(table_t, dev, slot="table")
                else:
                    table_d = table_t.to(dev, non_blocking=True)
                for item, entry in zip(sub, table):
                    _, _, payload, hdr, n, pieces, _ = item[:7]
                    lo_at, h_at = entry[0], entry[1]
                    hi_bytes, lo_bytes = hdr[6]
                    at = lo_at - hi_bytes
                    g[at : at + n].copy_(payload[:n], non_blocking=True)
                    offset, done = at + _pad16(4 + 8 * len(pieces)), 0
                    for m in pieces:
                        size = min(PIECE_BYTES, lo_bytes - done)
                        c.decode(nv.as_array(g[offset : offset + m]),
                                 decompression_config=_decompress_config(c, size),
                                 out=hi[h_at + done : h_at + done + size])
                        done += size
                        offset += _pad16(m)
                if prev_compute is not None:
                    stream.wait_event(prev_compute)
                    prev_compute = None
                join_scatter_batch(t, g, hi, rows_d, table_d, whole,
                                   max(e[2] for e in table))
                sub_ev = t.cuda.Event(enable_timing=False)
                sub_ev.record()
                for sub_it2 in sub:
                    handle = sub_it2[6]
                    self.prefetcher.release(handle, sub_ev)
                    released.add(id(handle))
            event.record()
        if stream is not None:
            t.cuda.current_stream().wait_event(event)
        host_s = time.perf_counter() - t1
        tokens = sum(it[3][1] for it in items)
        self._restores.append((tokens, began, event, host_s, max(1, len(items))))
        for it_rel in items:
            handle = it_rel[6]
            if id(handle) not in released:
                self.prefetcher.release(handle, event)
        self.wait_s += wait_s
        self.copy_s += host_s
        for it_st in items:
            hdr, n = it_st[3], it_st[4]
            self.prefetched_documents += 1
            self.loaded_documents += 1
            self.loaded_lengths.append(hdr[1])
            self.loaded_tokens += hdr[1]
            self.loaded_bytes += n + HEADER_BYTES

    def _record_direct_read(self, reason, size, seconds):
        """Separate synchronous reads from time spent waiting for prefetch."""
        stats = self.direct_read_stats.setdefault(reason, {"records": 0, "bytes": 0, "seconds": 0.0})
        stats["records"] += 1
        stats["bytes"] += size
        stats["seconds"] += seconds
        self.read_s += seconds

    def load_into(self, key, prefix_ids, anchor=None, shared_off: int = 0) -> int:
        """Copy a stored prefix KV into the key's arena rows; returns tokens restored."""
        sub_plan = getattr(self, "_anchor_sub_plan", {}).get(anchor) if anchor is not None else None
        if sub_plan and self.prefetcher is not None and anchor not in self._consumed:
            covered_end = shared_off
            first_sub_s = min(
                (s_tok for _sid, _qn, s_tok, e_tok in sub_plan if e_tok > shared_off),
                default=shared_off,
            )
            if first_sub_s > shared_off:
                gap_chain = self.resolve_segment_chain(
                    prefix_ids[:first_sub_s], after_tok=shared_off
                )
                if not gap_chain:
                    raise ValueError("missing stored prefix before a prefetched segment")
                take = getattr(self.prefetcher, "take_parents", None)
                cached = take((item[0] for item in gap_chain), "prefix_gap") if take else None
                for i, (qname, s_tok, e_tok, _sz) in enumerate(gap_chain):
                    P = self._load_record(
                        qname, key, prefix_ids[:e_tok], s_tok, "prefix_gap",
                        cached=cached[i] if cached else None, terminal=i + 1 == len(gap_chain),
                    )
                    covered_end = max(covered_end, s_tok + P)
            self._consumed.add(anchor)
            for sid, _qname, s_tok, e_tok in sub_plan:
                if e_tok <= shared_off:
                    self.prefetcher.claim(sid)
                    continue
                self._consumed.add(sid)
                p_seg = self._load_prefetched(key, prefix_ids[:e_tok], sid, start_off=s_tok)
                covered_end = max(covered_end, s_tok + p_seg)
            return covered_end
        if (
            self.prefetcher is not None
            and anchor is not None
            and anchor not in self.prefetcher.claimed
            and any(a == anchor for a, _ in self.prefetcher.plan)
            and anchor not in self._consumed
        ):
            self._consumed.add(anchor)
            return self._load_prefetched(key, prefix_ids, anchor)
        t = self.torch
        if self.prefetcher is None:
            reason = "no_prefetcher"
        elif anchor in self._consumed:
            reason = "already_consumed"
        elif anchor in self.prefetcher.claimed:
            reason = "claimed"
        else:
            reason = "unplanned"
        if self.columnar_index is not None:
            khex = self.key_hex(prefix_ids)
            if self.columnar_index.has_key(khex):
                t0 = time.perf_counter()
                dev = self.arena.k[0].device
                kv = self.columnar_index.read_single_doc_kv(t, khex, device=dev)
                P = int(kv.shape[2])
                rows = self.arena.capacity_rows(key)[:P].to(dev)
                self._scatter(kv, rows)
                if str(dev).startswith("cuda"):
                    t.cuda.synchronize(dev)
                dt = time.perf_counter() - t0
                size = self.columnar_index.total_bytes(khex)
                self._record_direct_read("columnar", size, dt)
                self.copy_s += 0.0
                self.loaded_documents += 1
                self.loaded_lengths.append(P)
                self.loaded_tokens += P
                self.loaded_bytes += size
                return P
        chain = self.resolve_segment_chain(prefix_ids, after_tok=shared_off) if self._ensure_segment_index() else None
        if chain:
            covered_end = shared_off
            for qname, s_tok, e_tok, _sz in chain:
                P = self._load_record(qname, key, prefix_ids[:e_tok], s_tok, reason)
                covered_end = max(covered_end, s_tok + P)
            return covered_end
        return self._load_record(self.name(prefix_ids), key, prefix_ids, 0, reason)

    def _load_tiled_gap(self, name, key, prefix_ids, start, slot, size, t0, *, whole):
        """Stream an evicted QKV1 record into the usual device decode buffer.

        An intact reservation can be shared after all ranges arrive. With a
        partial reservation, alternate two tiles and never publish the slot.
        """
        t, pf = self.torch, self.prefetcher
        dev = self.arena.k[0].device
        io_s = direct_bytes = fence_s = 0
        try:
            host = pf.slots[slot]
            width = 4 * DIRECT_PIECE if whole else host.numel() // 2
            fences = [t.cuda.Event()] if whole else [t.cuda.Event(), t.cuda.Event()]
            stream = self._restore_stream()
            previous = prior_compute_event(t, stream)
            with t.cuda.stream(stream):
                payload = t.empty(size - HEADER_BYTES, dtype=t.uint8, device=dev)
                buffer_s = time.perf_counter() - t0
                for i, offset in enumerate(range(0, size, width)):
                    pos = offset if whole else (i % 2) * width
                    buf = host[pos : pos + width]
                    fence = fences[0 if whole else i % 2]
                    if not whole and i >= 2:
                        waiting = time.perf_counter()
                        fence.synchronize()
                        fence_s += time.perf_counter() - waiting
                    length = min(width, size - offset)
                    began = time.perf_counter()
                    got = self.source.read_range_into(name, offset, length, memoryview(buf.numpy()))
                    io_s += time.perf_counter() - began
                    if got != length:
                        raise IOError(f"Short KV range: expected {length}, got {got}")
                    if self.source._delivery.direct:
                        direct_bytes += got
                    if i == 0:
                        hdr = parse_header(bytes(buf[:HEADER_BYTES].numpy()))
                        if hdr[0] != MAGIC or hdr[5] != CODECS["bf16e8"]:
                            raise ValueError("Expected a complete BF16 QKV1 parent")
                        pieces = piece_table(buf[HEADER_BYTES : HEADER_BYTES + 4 + 8 * 4096].numpy())
                    lo = HEADER_BYTES if i == 0 else 0
                    at = offset + lo - HEADER_BYTES
                    payload[at : at + length - lo].copy_(buf[lo:length], non_blocking=True)
                    if not whole or offset + length == size:
                        fence.record()
                received = time.perf_counter()
                count = self._restore_payload(
                    payload, hdr, size - HEADER_BYTES, key, prefix_ids, pieces,
                    arena_ready=previous, start_off=start,
                )
                done = t.cuda.Event()
                done.record()
            t.cuda.current_stream(dev).wait_event(done)
        except BaseException:
            t.cuda.synchronize(dev)
            pf.release(slot, None)
            raise
        if whole:
            pf.finish_parent_slot(name, slot, hdr, size - HEADER_BYTES, fence)
        else:
            pf.release(slot, fence)
        self._record_direct_read("prefix_gap", size, received - t0)
        stats = self.direct_read_stats["prefix_gap"]
        mode = "o_direct" if direct_bytes == size else "buffered"
        if 0 < direct_bytes < size:
            mode = "mixed"
        label = "streamed" if whole else "tiled"
        for field, value in (
            (label + "_records", 1), (label + "_bytes", size), (label + "_ranges", i + 1),
            (label + "_fence_s", fence_s), (label + "_reserved_bytes", host.numel()),
            (mode + "_records", 1), ("o_direct_bytes", direct_bytes), ("private_buffer_s", 0.0),
            ("buffered_bytes", size - direct_bytes), ("io_s", io_s), ("buffer_s", buffer_s),
        ):
            stats[field] = stats.get(field, 0) + value
        self.copy_s += time.perf_counter() - received
        self.loaded_documents += 1
        self.loaded_lengths.append(count)
        self.loaded_tokens += count
        self.loaded_bytes += size
        return count

    def _load_record(
        self, name, key, prefix_ids, start, reason, *, cached=None, terminal=True,
    ):
        """Try a retained parent before falling back to a blocking device read."""
        take = getattr(self.prefetcher, "take_parent", None)
        if cached is None and take is not None:
            cached = take(name, reason)
        if cached is not None:
            return self._load_prefetched(key, prefix_ids, None, start, cached=cached)
        self._wait_direct_copy()
        t0 = time.perf_counter()
        expected = self.source.size(name)
        pf = self.prefetcher
        reserve = getattr(pf, "try_parent_slot", None)
        slot = reserve(name, expected) if reserve is not None and reason == "prefix_gap" else None
        direct = (
            isinstance(self.source, LocalSource)
            and not self.source.emulated
            and _env("QUAIL_KV_DIRECT") == "1"
        )
        dev = self.arena.k[0].device
        gpu = dev.type == "cuda" and _cuda_ready(self.torch)
        if (reason == "prefix_gap" and gpu and direct and sync_free()
                and name in getattr(pf, "_bf16e8_parents", ())):
            if slot is None:
                tiles = pf.try_gap_tiles(name, expected)
                if tiles is not None:
                    return self._load_tiled_gap(
                        name, key, prefix_ids, start, tiles, expected, t0, whole=False,
                    )
            elif terminal and pf.pool.ranges and expected >= 32 * DIRECT_PIECE:
                # Earlier segments can already overlap DMA with the following
                # record read. Split the last one only if at least eight full
                # 64 MiB transfers amortize the additional range setup.
                return self._load_tiled_gap(
                    name, key, prefix_ids, start, slot, expected, t0, whole=True,
                )
        try:
            # Give the device room for the last aligned sector, just like
            # prefetch. Never extend a view beyond the reserved pool slot.
            if direct:
                rounded = -(-expected // DIRECT_ALIGN) * DIRECT_ALIGN
                if slot is not None:
                    # Published aliases read the header at the slot's origin.
                    buf = pf.slots[slot][:rounded]
                else:
                    buf = self._buffer(rounded + DIRECT_ALIGN - 1)
                    offset = -buf.data_ptr() % DIRECT_ALIGN
                    buf = buf[offset : offset + rounded]
            else:
                buf = pf.slots[slot][:expected] if slot is not None else self._buffer(expected)
            prepared = time.perf_counter()
            size = self.source.read_into(name, memoryview(buf.numpy()))
            received = time.perf_counter()
            if direct:
                mode = "o_direct" if self.source._delivery.direct else "buffered"
            if size != expected and not isinstance(self.source, LMCacheSource):
                raise IOError(f"Short KV record: expected {expected}, got {size}")
            # Only the logical record belongs to the decoder and byte counters.
            buf = buf[:size]
            hdr = parse_header(bytes(buf[:HEADER_BYTES].numpy()))
            t1 = time.perf_counter()
            P = self._restore(buf, hdr, size - HEADER_BYTES, key, prefix_ids, start_off=start)
            if gpu and getattr(self, "_direct_copy", None) is None:
                self.torch.cuda.synchronize(dev)
        except BaseException:
            if slot is not None:
                # A failing decoder may already have scheduled an asynchronous copy.
                if gpu:
                    self.torch.cuda.synchronize(dev)
                pf.finish_parent_slot(name, slot, None, 0, None)
            raise
        if slot is not None:
            event = getattr(self, "_direct_copy", None)
            pf.finish_parent_slot(name, slot, hdr, size - HEADER_BYTES, event)
            self._direct_copy = None
        self._record_direct_read(reason, size, t1 - t0)
        if direct:
            stats = self.direct_read_stats[reason]
            for field, value in (
                (mode + "_records", 1), (mode + "_bytes", size),
                ("buffer_s", prepared - t0), ("io_s", received - prepared),
                ("private_buffer_s", prepared - t0 if slot is None else 0.0),
            ):
                stats[field] = stats.get(field, 0) + value
        self.copy_s += time.perf_counter() - t1
        self.loaded_documents += 1
        self.loaded_lengths.append(P)
        self.loaded_tokens += P
        self.loaded_bytes += size
        return P

    # ---- dump ---------------------------------------------------------
    def flush_dumps(self) -> None:
        """Wait for all background host writes, SHA-256 digests, QCOL2 slabs, and S3 uploads."""
        from lore.core import kv_columnar

        if self.dump_to is not None and kv_columnar.columnar_dump_enabled(self.dump_to):
            col_snap = kv_columnar.flush_columnar_write_through(self.dump_to)
            if col_snap["dumped_bytes"] > 0:
                # Replace raw pre-compression byte estimate with exact padded QCOL2 slab bytes
                self.dumped_bytes = col_snap["dumped_bytes"]
            self.dump_async_write_s += float(col_snap["async_write_s"])
            self.dump_wait_s += float(col_snap["wait_s"])
            self.s3_uploaded_documents += int(col_snap["s3_uploaded_documents"])
            self.s3_uploaded_bytes += int(col_snap["s3_uploaded_bytes"])
            self.s3_upload_s += float(col_snap["s3_upload_s"])
            self.s3_put_requests = getattr(self, "s3_put_requests", 0) + int(
                col_snap.get("s3_put_requests", 0)
            )

        _ASYNC_DUMP_POOL.flush(self._async_dump_sink)
        snap = self._async_dump_sink.consume()
        self.dump_async_write_s += float(snap["async_write_s"])
        self.dump_wait_s += float(snap["wait_s"])
        self.s3_uploaded_documents += int(snap["s3_uploaded_documents"])
        self.s3_uploaded_bytes += int(snap["s3_uploaded_bytes"])
        self.s3_upload_s += float(snap["s3_upload_s"])

    def close(self) -> None:
        self._release_direct_buffer()
        self.flush_dumps()
        if self.prefetcher is not None:
            self.prefetcher.close()
        if self.source is not None:
            self.source.close()

    def _check_dump_budget(self, local_dir: str | None) -> bool:
        if self.dump_budget is None:
            return True
        used = self.__dict__.get("_dump_used")
        if used is None:
            if local_dir is not None and os.path.isdir(local_dir):
                used = sum(
                    e.stat().st_size
                    for e in os.scandir(local_dir)
                    if e.is_file() and not e.name.endswith(".tmp")
                )
            else:
                used = 0
            self._dump_used = used
        return used < self.dump_budget

    def dump(self, key, prefix_ids, *, start_tok: int = 0) -> None:
        if self.dump_to is None or not self.arena.is_resident(key):
            return
        if backend_mode() == "lmcache":
            self._dump_lmcache(key, prefix_ids)
            return
        from lore.core import kv_columnar

        if kv_columnar.columnar_dump_enabled(self.dump_to):
            local_dir, _s3_u, _tid = _resolve_dump_targets(self.dump_to)
            if not self._check_dump_budget(local_dir):
                return
            t0_col = time.perf_counter()
            n_sub, raw_b, wait_s = kv_columnar.submit_columnar_write_through(
                self, key, prefix_ids
            )
            if n_sub > 0:
                if "_dump_used" in self.__dict__:
                    self._dump_used += raw_b
                self.dumped_documents += n_sub
                self.dumped_bytes += raw_b
                self.dump_wait_s += wait_s
            self.dump_s += time.perf_counter() - t0_col
            return
        s_tok = max(0, int(start_tok or 0))
        if s_tok > 0 and self._needs_qkv3():
            s_tok = 0
        end_tok = len(prefix_ids)
        if end_tok <= s_tok:
            return
        local_dir, s3_url, target_id = _resolve_dump_targets(self.dump_to)
        stem = seg_key_of(prefix_ids, s_tok, self.model)
        qkv_name = stem + ".qkv"
        if local_dir is not None:
            os.makedirs(local_dir, exist_ok=True)
            path = os.path.join(local_dir, qkv_name)
            meta_path = os.path.join(local_dir, stem + ".meta")
            if os.path.exists(path) and os.path.exists(meta_path):
                return
        if not self._check_dump_budget(local_dir):
            return
        if not _ASYNC_DUMP_POOL.try_claim(target_id, qkv_name):
            return

        t = self.torch
        t0 = time.perf_counter()
        try:
            P = end_tok - s_tok
            L, H, D = self._geometry()
            if self._needs_qkv3():
                from lore.core import kv_codec

                groups, s_orig, s_win = kv_codec.extract_arena_groups(
                    t, self.arena, key, end_tok
                )
                arena_dt = getattr(self.arena, "dtype", self.arena.k[0].dtype)
                raw_only = self.codec == "raw" or (
                    self.codec == "bf16" and arena_dt != t.bfloat16
                )
                fp16_compact = (
                    True
                    if self.codec == "fp16p8"
                    else (False if self.codec == "fp16e5" else None)
                )
                hdr, payload = kv_codec.encode_qkv3_groups(
                    t,
                    groups,
                    end_tok,
                    cid=CODECS["raw" if raw_only else "tbp"],
                    raw_only=raw_only,
                    fp16_compact=fp16_compact,
                    sliding_origin=s_orig,
                    sliding_window=s_win,
                    total_layers=L,
                )
                data, size = [hdr, payload], len(hdr) + len(payload)
            else:
                dev = self.arena.k[0].device
                rows = self.arena.capacity_rows(key)[s_tok:end_tok].to(dev)
                raw_bytes = L * 2 * P * H * D * 2
                gather_cpu = False
                if dev.type == "cuda" and _cuda_ready(t):
                    try:
                        gather_cpu = t.cuda.mem_get_info(dev)[0] < raw_bytes + (1 << 30)
                    except Exception:
                        gather_cpu = False
                if gather_cpu:
                    kv = t.empty(
                        (L, 2, P, H, D), dtype=self.arena.k[0].dtype, device="cpu"
                    )
                    for layer in range(L):
                        lk, lv = self.arena.layer_kv(layer)
                        kv[layer, 0].copy_(lk.index_select(0, rows), non_blocking=False)
                        kv[layer, 1].copy_(lv.index_select(0, rows), non_blocking=False)
                else:
                    kv = t.stack(
                        [
                            t.stack(
                                (
                                    self.arena.layer_kv(layer)[0].index_select(0, rows),
                                    self.arena.layer_kv(layer)[1].index_select(0, rows),
                                )
                            )
                            for layer in range(L)
                        ]
                    )  # [L, 2, P, H, D] bf16
                C = chunk_tokens()
                if C and P > C and s_tok == 0:
                    data, size = self._chunked_file(kv, P, L, H, D, C)
                else:
                    payload, ext = encode(t, kv, self.codec)
                    hdr = (
                        _HDR.pack(MAGIC, P, L, H, D, CODECS[self.codec]) + _EXT.pack(*ext)
                    ).ljust(HEADER_BYTES, b"\0")
                    data, size = [hdr, payload], len(hdr) + len(payload)
                del kv
            token_arr = _snapshot_int32_tokens(prefix_ids, end_tok)
        except BaseException:
            _ASYNC_DUMP_POOL.release_claims(target_id, (qkv_name,))
            raise

        in_ram = bool(local_dir and local_dir.startswith("/dev/shm"))
        if "_dump_used" in self.__dict__:
            self._dump_used += size
        self.dumped_documents += 1
        self.dumped_bytes += size

        if async_dump_enabled():
            _ASYNC_DUMP_POOL.submit(
                size,
                target_id,
                (qkv_name,),
                _build_and_persist_lore_dump,
                local_dir,
                s3_url,
                stem,
                data,
                size,
                token_arr,
                P,
                self.model,
                in_ram,
                False,
                start_tok=s_tok,
                full_tokens=end_tok,
                stats_sink=self._async_dump_sink,
            )
        else:
            try:
                host_w_s, s3_docs, s3_bytes, s3_s = _build_and_persist_lore_dump(
                    local_dir,
                    s3_url,
                    stem,
                    data,
                    size,
                    token_arr,
                    P,
                    self.model,
                    in_ram,
                    False,
                    start_tok=s_tok,
                    full_tokens=end_tok,
                )
                self.dump_async_write_s += host_w_s
                self.s3_uploaded_documents += s3_docs
                self.s3_uploaded_bytes += s3_bytes
                self.s3_upload_s += s3_s
            finally:
                _ASYNC_DUMP_POOL.release_claims(target_id, (qkv_name,))
        self.dump_s += time.perf_counter() - t0

    def _dump_lmcache(self, key, prefix_ids) -> None:
        """Write complete 256-token uncompressed bf16 chunks."""
        local_dir, s3_url, target_id = _resolve_dump_targets(self.dump_to)
        if local_dir is not None:
            os.makedirs(local_dir, exist_ok=True)
        digests = rolling_block_digests(prefix_ids, LMCACHE_CHUNK, self.model)
        if not digests:
            return
        missing = [
            (idx, digest)
            for idx, digest in enumerate(digests)
            if local_dir is None
            or not os.path.exists(os.path.join(local_dir, f"{digest}.lmc"))
        ]
        if not missing:
            return
        if not self._check_dump_budget(local_dir):
            return
        claimed_names = _ASYNC_DUMP_POOL.try_claim_many(
            target_id, [f"{d}.lmc" for _, d in missing]
        )
        if not claimed_names:
            return
        claimed_set = set(claimed_names)

        t = self.torch
        t0 = time.perf_counter()
        try:
            L, H, D = self._geometry()
            dev = self.arena.k[0].device
            total = len(digests) * LMCACHE_CHUNK
            rows = self.arena.capacity_rows(key)[:total].to(dev)
            kv = t.stack(
                [
                    t.stack(
                        (
                            self.arena.layer_kv(layer)[0].index_select(0, rows),
                            self.arena.layer_kv(layer)[1].index_select(0, rows),
                        )
                    )
                    for layer in range(L)
                ]
            )  # [L, 2, total, H, D]
            token_major = kv.permute(2, 0, 1, 3, 4).contiguous()
            del kv
            chunk_items: list[tuple[str, bytes]] = []
            unclaimed_tail: list[str] = []
            written = 0
            for idx, digest in missing:
                cname = f"{digest}.lmc"
                if cname not in claimed_set:
                    continue
                if (
                    self.dump_budget is not None
                    and self.__dict__.get("_dump_used", 0) >= self.dump_budget
                ):
                    unclaimed_tail.append(cname)
                    continue
                chunk = token_major[idx * LMCACHE_CHUNK : (idx + 1) * LMCACHE_CHUNK]
                raw = _host_bytes(t, chunk.contiguous().view(t.uint8).view(-1))
                chunk_items.append((digest, raw))
                written += len(raw)
                if "_dump_used" in self.__dict__:
                    self._dump_used += len(raw)
            del token_major
        except BaseException:
            _ASYNC_DUMP_POOL.release_claims(target_id, claimed_names)
            raise

        if unclaimed_tail:
            _ASYNC_DUMP_POOL.release_claims(target_id, unclaimed_tail)
            claimed_names = [c for c in claimed_names if c not in set(unclaimed_tail)]

        if written <= 0:
            _ASYNC_DUMP_POOL.release_claims(target_id, claimed_names)
            return

        in_ram = bool(local_dir and local_dir.startswith("/dev/shm"))
        self.dumped_documents += 1
        self.dumped_bytes += written
        if async_dump_enabled():
            _ASYNC_DUMP_POOL.submit(
                written,
                target_id,
                claimed_names,
                _persist_lmcache_chunks,
                local_dir,
                s3_url,
                chunk_items,
                in_ram,
                stats_sink=self._async_dump_sink,
            )
        else:
            try:
                host_w_s, s3_docs, s3_bytes, s3_s = _persist_lmcache_chunks(
                    local_dir, s3_url, chunk_items, in_ram
                )
                self.dump_async_write_s += host_w_s
                self.s3_uploaded_documents += s3_docs
                self.s3_uploaded_bytes += s3_bytes
                self.s3_upload_s += s3_s
            finally:
                _ASYNC_DUMP_POOL.release_claims(target_id, claimed_names)
        self.dump_s += time.perf_counter() - t0

    def _chunked_file(self, kv, P, L, H, D, C):
        """The parts of a QKV2 file: header, chunk table, each chunk's payload."""
        payloads = [encode(self.torch, kv[:, :, a:min(P, a + C)].contiguous(),
                           self.codec) for a in range(0, P, C)]
        layout = chunk_layout(P, C, [len(b) for b, _ in payloads])
        hdr = (_HDR.pack(MAGIC2, P, L, H, D, CODECS[self.codec])
               + _EXT.pack(C, len(payloads))).ljust(HEADER_BYTES, b"\0")
        table = b"".join(_SEG.pack(start, end, offset, len(b), *ext)
                         for (start, end, offset), (b, ext) in zip(layout, payloads))
        parts, at = [hdr, table], HEADER_BYTES + len(table)
        for (_, _, offset), (b, _) in zip(layout, payloads):
            parts.append(b"\0" * (offset - at))
            parts.append(b)
            at = offset + len(b)
        return parts, at

    def chunk_index(self, prefix_ids):
        """A stored prefix's chunk table, or None for a whole-file one."""
        name = self.name(prefix_ids)
        cache = self.__dict__.setdefault("_indexes", {})
        if name not in cache:
            head = getattr(self.source, "read_head", None)
            raw = head(name, HEADER_BYTES) if head else None
            hdr = parse_header(raw) if raw else None
            if hdr is None or hdr[0] != MAGIC2:
                cache[name] = None
            else:
                n = hdr[6][1]
                cache[name] = parse_index(head(name, HEADER_BYTES + n * _SEG.size), n)
        return cache[name]

    # ---- stats --------------------------------------------------------
    def timed_restores(self):
        """Per-document (tokens, GPU seconds, host seconds) per restore since the last call."""
        restores, self._restores = self._restores, []
        out = []
        for item in restores:
            if len(item) == 5:
                tokens, began, event, host_s, n_docs = item
            else:
                tokens, began, event, host_s = item
                n_docs = 1
            k = max(1, int(n_docs))
            gpu_s = began.elapsed_time(event) * 1e-3
            out.extend([(tokens / k, gpu_s / k, host_s / k)] * k)
        return out

    def predict_hybrid_execution(
        self,
        index,
        doc_indices: list[int],
        *,
        expected_answer_tokens: int = 1,
        suffix_tokens: int = 32,
        arena_budget_bytes: int = 0,
        rate_bps_override: float | None = None,
        alpha_s_override: float | None = None,
    ) -> dict:
        """Joint storage-layout + execution-strategy cost model for single-format QCOL2."""
        from lore.core import kv_columnar

        B = len(doc_indices)
        if B == 0:
            return {"chosen": "recompute", "read_amp": 1.0, "waves": 0}

        L = index.layers
        raw_tok_bytes = L * 2 * index.heads * index.dim * 2
        prefix_lengths = [int(index.tokens[d]) for d in doc_indices]
        total_p = sum(prefix_lengths)
        useful_bytes = sum(int(index.doc_bytes[d]) for d in doc_indices)

        is_s3 = bool(self.load_dir and self.load_dir.startswith("s3://")) or (
            _env("QUAIL_KV_EMULATE_S3") is not None
        )
        rm = (
            read_model(self.load_dir)
            if self.load_dir
            else {
                "alpha_s": 0.0,
                "agg_Bps": 20e9,
                "conn_Bps": 20e9,
                "connections": 8,
                "chunk": 16 << 20,
            }
        )
        rate_bps = (
            float(rate_bps_override)
            if rate_bps_override is not None
            else (
                max(20e9, pcie_h2d_bps() * 0.45)
                if (not is_s3 and float(rm.get("agg_Bps", 0.0)) < 1e9)
                else float(planned_bps(rm))
            )
        )
        alpha_s = (
            float(alpha_s_override)
            if alpha_s_override is not None
            else float(rm.get("alpha_s", 0.015 if is_s3 else 0.0))
        )
        gap_bytes = kv_columnar.columnar_coalesce_gap_bytes(
            is_s3=is_s3,
            rate_bps=rate_bps,
            alpha_s=alpha_s,
            per_conn_bps=rm.get("conn_Bps"),
        )

        plan0 = kv_columnar.build_layer_read_plan(index, 0, doc_indices, gap_bytes)
        total_read_bytes = plan0.total_read_bytes * L
        total_payload_bytes = plan0.total_payload_bytes * L
        io_requests = len(plan0.spans) * L
        read_amp = total_read_bytes / max(1, useful_bytes)
        decode_amp = total_payload_bytes / max(1, useful_bytes)

        hbm_cache = kv_columnar.lookup_hbm_slab_cache(index)
        hbm_hit_frac = 0.0
        if hbm_cache is not None and plan0.rg_entries:
            hits = sum(
                1
                for l_i in range(L)
                for rg in plan0.rg_entries
                if hbm_cache.has(l_i, rg.rg_id)
            )
            hbm_hit_frac = hits / max(1, L * len(plan0.rg_entries))

        eff_read_bytes = total_read_bytes * (1.0 - hbm_hit_frac)
        eff_payload_bytes = total_payload_bytes * (1.0 - hbm_hit_frac)
        eff_io_reqs = io_requests * (1.0 - hbm_hit_frac)

        conns = max(1, int(rm.get("connections", 8)))
        io_s = (eff_io_reqs / conns) * alpha_s + eff_read_bytes / max(rate_bps, 1e6)

        h2d_bps = max(pcie_h2d_bps(), 45e9)
        pcie_s = eff_payload_bytes / h2d_bps
        nvcomp_s = (total_p * raw_tok_bytes * decode_amp) / 850e9

        coeffs = prefill_coefficients()
        row_s = (coeffs[0] * 1e-3) if coeffs else 3.8e-5
        weight_step_s = 0.015
        hbm_attn_s = (total_p * raw_tok_bytes) / 2.6e12

        T_exp = max(1, int(expected_answer_tokens))
        total_raw_bytes = total_p * raw_tok_bytes
        max_doc_bytes = max(prefix_lengths) * raw_tok_bytes

        if arena_budget_bytes > 0 and max_doc_bytes > arena_budget_bytes:
            t_recompute = float("inf")
            waves = -1
        else:
            waves = (
                max(1, math.ceil(total_raw_bytes / max(1, arena_budget_bytes)))
                if arena_budget_bytes > 0
                else 1
            )
            recomp_prefill_s = (
                sum(prefill_seconds(p) for p in prefix_lengths)
                if coeffs is not None
                else total_p * row_s
            )
            t_recompute = (
                recomp_prefill_s
                + waves * max(0, T_exp - 1) * weight_step_s
                + T_exp * hbm_attn_s
            )

        t_col_prefill = max(
            io_s, pcie_s + nvcomp_s, B * suffix_tokens * row_s + hbm_attn_s
        )

        if waves < 0:
            t_qcol_paged = float("inf")
        else:
            wave_io = io_s / waves
            wave_pcie = pcie_s / waves
            wave_dec_comp = (
                max(0, T_exp - 1) * weight_step_s
                + T_exp * (hbm_attn_s / waves)
                + (B / waves) * suffix_tokens * row_s
            )
            wave0_s = max(wave_io, wave_pcie) + wave_dec_comp
            sub_wave_s = max(wave_io, wave_dec_comp) + wave_pcie * 0.35
            t_qcol_paged = wave0_s + max(0, waves - 1) * sub_wave_s

        t_qcol_rolling = float("inf")
        if (
            waves >= 1
            and not is_s3
            and hasattr(index, "can_rolling_doc_restore")
            and index.can_rolling_doc_restore()
        ):
            roll_io = (useful_bytes * (1.0 - hbm_hit_frac)) / max(rate_bps, 1e6)
            roll_pcie = (useful_bytes * (1.0 - hbm_hit_frac)) / h2d_bps
            roll_nvcomp = (
                (total_p * raw_tok_bytes) / 850e9 if index.codec != "bf16" else 0.0
            )
            eff_sweeps = 1.0 + max(0, waves - 1) * 0.68
            roll_gpu = (
                eff_sweeps * max(0, T_exp - 1) * weight_step_s
                + T_exp * hbm_attn_s
                + B * suffix_tokens * row_s
                + roll_pcie * 0.25
                + roll_nvcomp * 0.5
            )
            t_qcol_rolling = max(roll_io, roll_gpu)

        if T_exp == 1:
            chosen = (
                "columnar_transient" if t_col_prefill <= t_recompute else "recompute"
            )
        elif waves >= 2 and t_qcol_rolling < min(t_qcol_paged, t_recompute):
            chosen = "qcol_paged_rolling"
        else:
            chosen = (
                "qcol_paged_async" if t_qcol_paged <= t_recompute else "recompute"
            )

        return {
            "chosen": chosen,
            "T": T_exp,
            "B": B,
            "waves": waves,
            "read_amp": round(read_amp, 3),
            "decode_amp": round(decode_amp, 3),
            "hbm_cached_fraction": round(hbm_hit_frac, 3),
            "io_requests": int(round(eff_io_reqs)),
            "total_read_MB": round(eff_read_bytes / (1 << 20), 2),
            "useful_MB": round(useful_bytes / (1 << 20), 2),
            "t_col_prefill_s": round(t_col_prefill, 4),
            "t_qcol_paged_s": (
                round(t_qcol_paged, 4) if math.isfinite(t_qcol_paged) else None
            ),
            "t_qcol_rolling_s": (
                round(t_qcol_rolling, 4) if math.isfinite(t_qcol_rolling) else None
            ),
            "t_recompute_s": (
                round(t_recompute, 4) if math.isfinite(t_recompute) else None
            ),
            "io_s": round(io_s, 4),
            "pcie_s": round(pcie_s, 4),
            "nvcomp_s": round(nvcomp_s, 4),
        }

    def write_stats(self, label, fresh_tokens):
        self._release_direct_buffer()
        if async_dump_detach():
            dump_flush_wait_s = 0.0
        else:
            t_fl = time.perf_counter()
            self.flush_dumps()
            dump_flush_wait_s = time.perf_counter() - t_fl
        if str(self.arena.k[0].device).startswith("cuda") and getattr(
            self, "_roll_dst_ba", None
        ):
            rstream = getattr(self, "_rstream", None)
            if rstream is not None:
                rstream.synchronize()
        self._roll_dst_ba = None
        self._roll_g_stage = None
        self._roll_hi_stage = None
        if (
            isinstance(self.source, QcolRollingDocSource)
            and getattr(self, "qcol_paged_stats", None) is None
        ):
            src = self.source
            pcie_b = max(0, self.loaded_bytes - HEADER_BYTES * self.loaded_documents)
            self.qcol_paged_stats = {
                "mode": "rolling",
                "waves": 0,
                "restored_docs": self.loaded_documents,
                "restored_tokens": self.loaded_tokens,
                "total_read_MB": round(src.total_read_bytes / (1 << 20), 2),
                "total_payload_MB": round(src.total_read_bytes / (1 << 20), 2),
                "useful_MB": round(src.useful_bytes / (1 << 20), 2),
                "read_amplification": round(
                    src.total_read_bytes / max(1, src.useful_bytes), 3
                ),
                "decode_amplification": 1.0,
                "io_requests": src.io_requests,
                "pcie_MB": round(pcie_b / (1 << 20), 2),
                "wait_io_s": round(self.wait_s, 4),
                "h2d_scatter_s": round(self.copy_s, 4),
                "total_restore_s": round(self.wait_s + self.copy_s, 4),
                "peak_staging_hbm_MB": round(
                    (self.prefetcher.upload_capacity / (1 << 20))
                    if (self.prefetcher and self.prefetcher.upload_capacity)
                    else 0.0,
                    2,
                ),
                "nvcomp_batched_layers": src.batched_nvcomp_docs * src.index.layers,
                "per_wave": [],
            }
        # Load-only calibration waits for KV before its first pass. The read
        # model already charges this interval. Fit startup on prefill runs.
        if self.load_dir is None and getattr(self, "startup_s", None) is not None:
            pts = getattr(self, "startup_documents", None)
            if pts is None:
                pts = getattr(self, "startup_docs", 0)
            record_startup(pts, self.startup_s)
        p = self.prefetcher
        if (p is not None and p.rate is None and not _env("QUAIL_KV_EMULATE_S3")
                and p.tier_span):
            start = min(a for a, _, _ in p.tier_span.values())
            end = max(b for _, b, _ in p.tier_span.values())
            blk_s = sum(b - a for a, b in getattr(p, "blocked", ()))
            eff_s = max(
                end - start - blk_s,
                p.read_s / max(len(p.threads), 1),
                1e-6,
            )
            record_reader_rate(sum(n for _, _, n in p.tier_span.values()), eff_s)
        if p is not None and self.load_dir is not None:
            save_rate(
                self.load_dir,
                p.read_tokens,
                sum(n for _, _, n in p.tier_span.values()),
                p.read_s / max(len(p.threads), 1),
            )
        if self.source is not None:
            self.source.close()
        remote = getattr(self.source, "remote", self.source)
        spans = (
            {}
            if p is None
            else {
                t: dict(
                    seconds=end - start, bytes=n, GBps=n / max(end - start, 1e-9) / 1e9
                )
                for t, (start, end, n) in p.tier_span.items()
            }
        )
        if "s3" in spans and isinstance(remote, S3Source):
            blocked_s = (
                sum(b - a for a, b in p.blocked) if p is not None else 0.0
            )
            save_s3_rate(
                spans["s3"]["bytes"], spans["s3"]["seconds"], blocked_s=blocked_s
            )
        cache = getattr(self.source, "cache", None)
        ssd_drain_wait_s = 0.0
        if cache is not None and _env("QUAIL_KV_SSD_DRAIN_AFTER_QUERY") == "1":
            t_sd = time.perf_counter()
            cache.drain()
            ssd_drain_wait_s = time.perf_counter() - t_sd
        served = getattr(self.source, "served", {})
        path = _env("QUAIL_KV_STATS")
        rec = dict(
            label=label,
            calibration=calibration_evidence(),
            fresh_tokens=int(fresh_tokens),
            loaded_documents=self.loaded_documents,
            loaded_tokens=self.loaded_tokens,
            loaded_bytes=self.loaded_bytes,
            read_s=self.read_s,
            copy_s=self.copy_s,
            missing=self.missing,
            dumped_documents=self.dumped_documents,
            dumped_bytes=self.dumped_bytes,
            dump_s=self.dump_s,
            dump_async_write_s=self.dump_async_write_s,
            dump_wait_s=self.dump_wait_s,
            dump_flush_wait_s=dump_flush_wait_s,
            s3_uploaded_documents=self.s3_uploaded_documents,
            s3_uploaded_bytes=self.s3_uploaded_bytes,
            s3_upload_s=self.s3_upload_s,
            write_through_s3=write_through_s3_url(),
            codec=self.codec,
            store=self.load_dir,
            dump=self.dump_to,
            wait_s=self.wait_s,
            prefetched_documents=self.prefetched_documents,
            direct_reads=self.direct_read_stats,
            parent_reuse=dict(getattr(p, "parent_reuse", {})),
            split=getattr(self, "split", None),
            prediction=getattr(self, "prediction", None),
            stage_wall_s=getattr(self, "stage_wall_s", None),
            initial_prediction=getattr(self, "initial_prediction", None),
            initial_selection=getattr(self, "initial_selection", None),
            last_selection=getattr(self, "policy_trace", None),
            startup_s=getattr(self, "startup_s", None),
            pass_cap=getattr(self, "pass_cap", None),
            coalesce_tokens=getattr(self, "coalesce_tokens", None),
            prefetch_read_s=(p.read_s if p else 0.0),
            prefetch_wasted=(p.wasted if p else 0),
            cancelled_reads=(p.cancelled_reads if p else 0),
            close_wait_s=(p.close_wait_s if p else 0.0),
            slot_wait_s=(p.slot_wait_s if p else 0.0),
            uploaded_documents=(p.uploaded_documents if p else 0),
            read_gap_s=(p.read_gap_seconds() if p else 0.),
            overlap_read_order=getattr(self, "overlap_read_order", None),
            overlap_caps=getattr(p, "overlap_caps", 0),
            pinned_capacity=(p.pool.capacity if p else 0),
            upload_capacity_gb=(
                round(p.upload_capacity / 1e9, 3) if p and p.upload_capacity else 0.0
            ),
            num_readers=(p.num_readers if p else 0),
            read_split=read_split(),
            s3_connections=(
                self.plan_model.get("connections")
                if isinstance(self.plan_model, dict)
                else None
            ),
            first_ready_s=(p.first_ready_s if p else None),
            slots=int(lore_env("QUAIL_KV_SLOTS", "8")),
            pinned_gb=(
                round(p.pool.capacity / 1e9, 3)
                if p is not None
                else _env("QUAIL_KV_PINNED_GB")
            ),
            knee_tokens=knee_tokens(),
            h2d_gbps=round(pcie_h2d_bps() / 1e9, 2),
            restore_busy_ratio=restore_busy_ratio(),
            pass_host_ms=(
                round(pass_host_s() * 1e3, 3) if pass_host_s() is not None else None
            ),
            restore_bounds=getattr(self, "_last_restore_bounds", None),
            cpu_decode_s=(p.decode_s if p else 0.0),
            plan=plan_mode(),
            decode_at=lore_env("QUAIL_KV_DECODE", "gpu"),
            emulate_gbps=_env("QUAIL_KV_EMULATE_GBPS"),
            emulate_s3=_env("QUAIL_KV_EMULATE_S3"),
            emulate_stall=_env("QUAIL_KV_EMULATE_STALL"),
            emulate_ssd=_env("QUAIL_KV_EMULATE_SSD"),
            read_model=self.plan_model,
            fallback=fallback_enabled(),
            hardware=_HARDWARE["key"],
            calibrated=calibrated(),
            prefill_ms=prefill_coefficients(),
            restore_us=decode_us(),
            fallback_documents=self.fallback_documents,
            early_fallback_documents=self.early_fallback_documents,
            loaded_lengths=self.loaded_lengths,
            s3_requests=getattr(remote, "requests", 0),
            s3_bytes=getattr(remote, "bytes_read", 0),
            s3_slabs=bool(getattr(remote, "slabs", None)),
            s3_coalesced_batches=getattr(remote, "coalesced_batches", 0),
            s3_coalesced_docs=getattr(remote, "coalesced_docs", 0),
            s3_client=(
                "crt"
                if getattr(remote, "crt", None) is not None
                else "boto3"
                if isinstance(remote, S3Source)
                else None
            ),
            plan_models=self.plan_models,
            plan_tiers=dict(self.plan_tiers) if self.plan_tiers else None,
            replan=getattr(self, "replan_info", None),
            served_tiers=dict(collections.Counter(served.values())),
            ssd_cache=cache.snapshot() if cache is not None else None,
            ssd_drain_wait_s=ssd_drain_wait_s,
            tier_reads=spans,
            forward_passes=getattr(self, "forward_passes", 0),
            num_evictions=getattr(self, "num_evictions", 0),
            arena_pages=getattr(self, "arena_pages", None),
            arena_gb_cap=_env("QUAIL_KV_ARENA_GB"),
            col_mode=columnar_execution_mode(),
            columnar=getattr(self, "columnar_stats", None),
            columnar_decode=getattr(self, "columnar_decode_stats", None),
            columnar_decode_plan=getattr(self, "columnar_decode_plan", None),
            qcol_paged=getattr(self, "qcol_paged_stats", None),
            time=time.time(),
        )
        if path:
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec
