"""Zero-GIL multi-threaded C/OpenMP + AVX2/AVX-512 CPU KV decompression and plane join.

Provides L2-cache-resident piece-parallel `bf16zc` (Zstd + fused `lo | (hi << 8)` plane
interleaving) and parallel `bf16` slice unpacking directly into pinned host `[total_P, H, D]`
buffers so CPU decompression offloading runs without GIL contention, heap allocations, or
extra DRAM round-trips while the GPU Compute Stream saturates 100% of SMs.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import threading
from typing import Any

import numpy as np

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, Any] = {}

_C_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

typedef size_t (*zstd_decompress_fn)(void* dst, size_t dstCapacity,
                                     const void* src, size_t compressedSize);
typedef unsigned (*zstd_is_error_fn)(size_t code);

static zstd_decompress_fn g_zstd_decompress = NULL;
static zstd_is_error_fn g_zstd_is_error = NULL;
static int g_zstd_checked = 0;

int init_zstd(const char* explicit_path) {
    if (g_zstd_checked && g_zstd_decompress != NULL) {
        return 1;
    }
    g_zstd_checked = 1;
    void* handle = NULL;
    if (explicit_path && explicit_path[0]) {
        handle = dlopen(explicit_path, RTLD_LAZY | RTLD_LOCAL);
    }
    if (!handle) handle = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) handle = dlopen("libzstd.so", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) handle = dlopen(NULL, RTLD_LAZY);
    if (handle) {
        g_zstd_decompress = (zstd_decompress_fn)dlsym(handle, "ZSTD_decompress");
        g_zstd_is_error = (zstd_is_error_fn)dlsym(handle, "ZSTD_isError");
    }
    return (g_zstd_decompress != NULL) ? 1 : 0;
}

static inline void simd_interleave_u8_to_u16(
    const uint8_t* __restrict__ lo,
    const uint8_t* __restrict__ hi,
    uint16_t* __restrict__ dst,
    size_t n
) {
    size_t i = 0;
#if defined(__AVX512BW__)
    for (; i + 64 <= n; i += 64) {
        __m512i vl = _mm512_loadu_si512((const void*)(lo + i));
        __m512i vh = _mm512_loadu_si512((const void*)(hi + i));
        __m512i u_lo = _mm512_unpacklo_epi8(vl, vh);
        __m512i u_hi = _mm512_unpackhi_epi8(vl, vh);
        const __m512i perm_a = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        const __m512i perm_b = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        __m512i out0 = _mm512_permutex2var_epi64(u_lo, perm_a, u_hi);
        __m512i out1 = _mm512_permutex2var_epi64(u_lo, perm_b, u_hi);
        _mm512_storeu_si512((void*)(dst + i), out0);
        _mm512_storeu_si512((void*)(dst + i + 32), out1);
    }
#endif
#if defined(__AVX2__)
    for (; i + 32 <= n; i += 32) {
        __m256i vl = _mm256_loadu_si256((const __m256i*)(lo + i));
        __m256i vh = _mm256_loadu_si256((const __m256i*)(hi + i));
        __m256i lo16 = _mm256_unpacklo_epi8(vl, vh);
        __m256i hi16 = _mm256_unpackhi_epi8(vl, vh);
        __m256i p0 = _mm256_permute2x128_si256(lo16, hi16, 0x20);
        __m256i p1 = _mm256_permute2x128_si256(lo16, hi16, 0x31);
        _mm256_storeu_si256((__m256i*)(dst + i), p0);
        _mm256_storeu_si256((__m256i*)(dst + i + 16), p1);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (uint16_t)lo[i] | ((uint16_t)hi[i] << 8);
    }
}

/*
 * pieces: int64 [n_pieces, 5] -> (comp_off, comp_len, uncomp_start, uncomp_len, rg_idx)
 * rg_meta: int64 [n_rgs, 4]   -> (lo_off, rg_row_elems, slice_begin, slice_end)
 *   where rg_row_elems = rg_tokens * row_elems (size of K plane in elements/bytes for this RG)
 * slices: int64 [n_slices, 3] -> (src_elem_off, dst_elem_off, elem_len)
 */
int zstd_decode_join_layer(
    const uint8_t* __restrict__ host_buf,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    const int64_t* __restrict__ pieces,
    int64_t n_pieces,
    const int64_t* __restrict__ rg_meta,
    const int64_t* __restrict__ slices,
    int64_t max_piece_uncomp,
    int n_threads
) {
    if (!g_zstd_decompress) return -1;
    if (n_pieces <= 0) return 0;
    if (n_threads < 1) n_threads = 1;

    int err_flag = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        uint8_t* hi_scratch = (uint8_t*)aligned_alloc(64, ((size_t)max_piece_uncomp + 63) & ~(size_t)63);
        if (!hi_scratch) {
            #pragma omp atomic write
            err_flag = -2;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int64_t p = 0; p < n_pieces; ++p) {
                int cur_err = 0;
                #pragma omp atomic read
                cur_err = err_flag;
                if (cur_err != 0) continue;

                const int64_t comp_off = pieces[p * 5 + 0];
                const int64_t comp_len = pieces[p * 5 + 1];
                const int64_t u_start  = pieces[p * 5 + 2];
                const int64_t u_len    = pieces[p * 5 + 3];
                const int64_t rg_idx   = pieces[p * 5 + 4];
                const int64_t u_end    = u_start + u_len;

                size_t got = g_zstd_decompress(
                    hi_scratch, (size_t)u_len,
                    host_buf + comp_off, (size_t)comp_len
                );
                if ((g_zstd_is_error && g_zstd_is_error(got)) || got != (size_t)u_len) {
                    #pragma omp atomic write
                    err_flag = -3;
                    continue;
                }

                const int64_t lo_base   = rg_meta[rg_idx * 4 + 0];
                const int64_t half_elem = rg_meta[rg_idx * 4 + 1];
                const int64_t sl_begin  = rg_meta[rg_idx * 4 + 2];
                const int64_t sl_end    = rg_meta[rg_idx * 4 + 3];

                for (int64_t s = sl_begin; s < sl_end; ++s) {
                    const int64_t src_e0 = slices[s * 3 + 0];
                    const int64_t dst_e0 = slices[s * 3 + 1];
                    const int64_t e_len  = slices[s * 3 + 2];

                    // Check overlap with K plane [src_e0, src_e0 + e_len)
                    int64_t k_a = (u_start > src_e0) ? u_start : src_e0;
                    int64_t k_b = (u_end < (src_e0 + e_len)) ? u_end : (src_e0 + e_len);
                    if (k_b > k_a) {
                        simd_interleave_u8_to_u16(
                            host_buf + lo_base + k_a,
                            hi_scratch + (k_a - u_start),
                            k_out + dst_e0 + (k_a - src_e0),
                            (size_t)(k_b - k_a)
                        );
                    }

                    // Check overlap with V plane [half_elem + src_e0, half_elem + src_e0 + e_len)
                    const int64_t v_src0 = half_elem + src_e0;
                    int64_t v_a = (u_start > v_src0) ? u_start : v_src0;
                    int64_t v_b = (u_end < (v_src0 + e_len)) ? u_end : (v_src0 + e_len);
                    if (v_b > v_a) {
                        simd_interleave_u8_to_u16(
                            host_buf + lo_base + v_a,
                            hi_scratch + (v_a - u_start),
                            v_out + dst_e0 + (v_a - v_src0),
                            (size_t)(v_b - v_a)
                        );
                    }
                }
            }
            free(hi_scratch);
        }
    }
    return err_flag;
}

/*
 * Fast parallel plane join when high-plane bytes are already decompressed into `hi_buf`.
 * jobs: int64 [n_jobs, 5] -> (lo_byte_off, hi_byte_off, dst_elem_off, elem_len, is_v)
 */
void join_planes_batch(
    const uint8_t* __restrict__ lo_buf,
    const uint8_t* __restrict__ hi_buf,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    const int64_t* __restrict__ jobs,
    int64_t n_jobs,
    int n_threads
) {
    if (n_jobs <= 0) return;
    if (n_threads < 1) n_threads = 1;
    const int64_t chunk = 262144; // 256K elements = 512 KB output per task
    int64_t total_tasks = 0;
    for (int64_t j = 0; j < n_jobs; ++j) {
        total_tasks += (jobs[j * 5 + 3] + chunk - 1) / chunk;
    }

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t j = 0; j < n_jobs; ++j) {
        const int64_t lo_off  = jobs[j * 5 + 0];
        const int64_t hi_off  = jobs[j * 5 + 1];
        const int64_t dst_off = jobs[j * 5 + 2];
        const int64_t len     = jobs[j * 5 + 3];
        const int64_t is_v    = jobs[j * 5 + 4];
        uint16_t* dst = is_v ? (v_out + dst_off) : (k_out + dst_off);
        simd_interleave_u8_to_u16(lo_buf + lo_off, hi_buf + hi_off, dst, (size_t)len);
    }
    (void)total_tasks;
}
"""


def _find_libzstd_path() -> str:
    for candidate in (
        "/lib/x86_64-linux-gnu/libzstd.so.1",
        "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
        "/usr/lib64/libzstd.so.1",
        "/usr/local/lib/libzstd.so",
    ):
        if os.path.exists(candidate):
            return candidate
    try:
        import zstandard as zstd
        # If Python zstandard exposes a shared C backend, dlopen(NULL) may resolve symbols
        _ = zstd.ZstdDecompressor()
    except Exception:
        pass
    return ""


_NATIVE_FLAGS = ("-O3", "-march=native", "-fopenmp", "-fPIC")


def _native_tag() -> str:
    """Key the shared object by the compiler's effective target as well as its source.

    A shared home directory may serve both AVX2 and AVX-512 hosts. Loading
    the wrong object can terminate the process with SIGILL before a fallback.
    """
    macros = subprocess.check_output(
        ["gcc", *_NATIVE_FLAGS, "-dM", "-E", "-x", "c", "-"],
        input=b"", stderr=subprocess.DEVNULL,
    )
    if not macros.strip():
        raise RuntimeError("Compiler did not report its native target")
    target = b"\n".join(sorted(macros.splitlines()))
    key = _C_SOURCE.encode() + b"\0" + " ".join(_NATIVE_FLAGS).encode() + b"\0" + target
    return hashlib.sha256(key).hexdigest()[:20]


def get_fast_lib() -> tuple[Any | None, bool]:
    """Compile/load the native C+OpenMP+SIMD helper; returns (cdll_or_None, has_native_zstd)."""
    with _LIB_LOCK:
        if "lib" in _LIB_CACHE:
            return _LIB_CACHE["lib"], _LIB_CACHE["has_zstd"]
        cache_root = os.path.join(
            os.environ.get("QUAIL_CACHE_DIR") or os.path.expanduser("~/.cache/quail"),
            "native_kv_cpu",
        )
        try:
            os.makedirs(cache_root, exist_ok=True)
            tag = _native_tag()
            so_path = os.path.join(cache_root, f"kv_cpu_fast_{tag}.so")
            if not os.path.exists(so_path):
                c_path = os.path.join(cache_root, f"kv_cpu_fast_{tag}.{os.getpid()}.c")
                tmp_so = f"{so_path}.{os.getpid()}.tmp"
                with open(c_path, "w", encoding="utf-8") as f:
                    f.write(_C_SOURCE)
                try:
                    subprocess.run(
                        [
                            "gcc", *_NATIVE_FLAGS, "-shared", c_path, "-ldl", "-o", tmp_so,
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    os.replace(tmp_so, so_path)
                finally:
                    for p in (c_path, tmp_so):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
            lib = ctypes.CDLL(so_path)
            lib.init_zstd.argtypes = [ctypes.c_char_p]
            lib.init_zstd.restype = ctypes.c_int
            lib.zstd_decode_join_layer.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int,
            ]
            lib.zstd_decode_join_layer.restype = ctypes.c_int
            lib.join_planes_batch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
            ]
            lib.join_planes_batch.restype = None
            zpath = _find_libzstd_path().encode("utf-8")
            has_zstd = bool(lib.init_zstd(zpath))
            _LIB_CACHE["lib"] = lib
            _LIB_CACHE["has_zstd"] = has_zstd
            return lib, has_zstd
        except Exception:
            _LIB_CACHE["lib"] = None
            _LIB_CACHE["has_zstd"] = False
            return None, False


def cpu_decode_bf16zc_layer(
    host_buf_t: Any,
    rg_entries: list[Any],
    slices: list[Any],
    pieces_of: list[list[int]],
    piece_bytes: int,
    row_elems: int,
    k_dst_t: Any,
    v_dst_t: Any,
    n_threads: int = 8,
    rg_filter: set[int] | None = None,
) -> None:
    """Decode selected `bf16zc` Row Groups on CPU straight into `(k_dst_t, v_dst_t)` bf16 tensors.

    Uses zero-GIL C+OpenMP+AVX2/AVX-512 piece-parallel `ZSTD_decompress` + plane-interleave
    when `libzstd` is available; falls back cleanly to ThreadPool `zstandard` + SIMD/NumPy.
    """
    if not rg_entries or not slices:
        return

    by_rg: dict[int, list[Any]] = {}
    for s in slices:
        if rg_filter is not None and s.rg_plan_idx not in rg_filter:
            continue
        by_rg.setdefault(s.rg_plan_idx, []).append(s)
    if not by_rg:
        return

    lib, has_native_zstd = get_fast_lib()
    host_np = host_buf_t.numpy()

    if lib is not None and has_native_zstd:
        rg_meta_list = []
        slice_rows = []
        piece_rows = []
        max_uncomp = 0
        for rg_idx, rg in enumerate(rg_entries):
            sl_list = by_rg.get(rg_idx)
            sl_begin = len(slice_rows)
            if sl_list:
                for s in sl_list:
                    slice_rows.append((
                        s.src_tok_off * row_elems,
                        s.dst_tok_off * row_elems,
                        s.tokens * row_elems,
                    ))
                pieces = pieces_of[rg_idx]
                comp_cur = rg.buf_offset + ((4 + 8 * len(pieces) + 15) // 16 * 16)
                u_done = 0
                for comp_len in pieces:
                    u_len = min(piece_bytes, rg.lo_bytes - u_done)
                    if u_len > max_uncomp:
                        max_uncomp = u_len
                    piece_rows.append((comp_cur, comp_len, u_done, u_len, rg_idx))
                    u_done += u_len
                    comp_cur += (comp_len + 15) // 16 * 16
            sl_end = len(slice_rows)
            rg_meta_list.append((
                rg.buf_offset + rg.hi_bytes,
                rg.rg_tokens * row_elems,
                sl_begin,
                sl_end,
            ))

        if not piece_rows:
            return
        pieces_arr = np.asarray(piece_rows, dtype=np.int64)
        rg_meta_arr = np.asarray(rg_meta_list, dtype=np.int64)
        slices_arr = np.asarray(slice_rows, dtype=np.int64)
        rc = lib.zstd_decode_join_layer(
            host_np.ctypes.data,
            k_dst_t.data_ptr(),
            v_dst_t.data_ptr(),
            pieces_arr.ctypes.data,
            pieces_arr.shape[0],
            rg_meta_arr.ctypes.data,
            slices_arr.ctypes.data,
            max(max_uncomp, 64),
            max(1, int(n_threads)),
        )
        if rc == 0:
            return

    # Fallback: Python zstandard (releases GIL inside C decompress) + SIMD/NumPy join
    import concurrent.futures

    zstandard = get_zstandard_compat()

    def _decode_one_rg(rg_idx: int) -> None:
        rg = rg_entries[rg_idx]
        sl_list = by_rg[rg_idx]
        pieces = pieces_of[rg_idx]
        comp_cur = rg.buf_offset + ((4 + 8 * len(pieces) + 15) // 16 * 16)
        z = zstandard.ZstdDecompressor()
        hi_parts = []
        u_done = 0
        for comp_len in pieces:
            u_len = min(piece_bytes, rg.lo_bytes - u_done)
            raw_piece = z.decompress(
                memoryview(host_np)[comp_cur : comp_cur + comp_len],
                max_output_size=u_len,
            )
            hi_parts.append(np.frombuffer(raw_piece, dtype=np.uint8))
            u_done += u_len
            comp_cur += (comp_len + 15) // 16 * 16
        hi_full = hi_parts[0] if len(hi_parts) == 1 else np.concatenate(hi_parts)
        lo_full = host_np[rg.buf_offset + rg.hi_bytes : rg.buf_offset + rg.hi_bytes + rg.lo_bytes]
        half_elem = rg.rg_tokens * row_elems
        if lib is not None:
            jobs = []
            for s in sl_list:
                e0 = s.src_tok_off * row_elems
                d0 = s.dst_tok_off * row_elems
                el = s.tokens * row_elems
                jobs.append((e0, e0, d0, el, 0))
                jobs.append((half_elem + e0, half_elem + e0, d0, el, 1))
            jobs_arr = np.asarray(jobs, dtype=np.int64)
            lib.join_planes_batch(
                lo_full.ctypes.data, hi_full.ctypes.data,
                k_dst_t.data_ptr(), v_dst_t.data_ptr(),
                jobs_arr.ctypes.data, jobs_arr.shape[0], 1,
            )
        else:
            # Safe torch uint8 view fallback
            import torch
            pair = np.empty((rg.lo_bytes, 2), dtype=np.uint8)
            pair[:, 0] = lo_full
            pair[:, 1] = hi_full
            kv = torch.from_numpy(pair).view(torch.bfloat16).view(2, rg.rg_tokens, k_dst_t.shape[1], k_dst_t.shape[2])
            for s in sl_list:
                k_dst_t[s.dst_tok_off : s.dst_tok_off + s.tokens].copy_(
                    kv[0, s.src_tok_off : s.src_tok_off + s.tokens])
                v_dst_t[s.dst_tok_off : s.dst_tok_off + s.tokens].copy_(
                    kv[1, s.src_tok_off : s.src_tok_off + s.tokens])

    active_rgs = sorted(by_rg.keys())
    if len(active_rgs) <= 1 or n_threads <= 1:
        for g in active_rgs:
            _decode_one_rg(g)
    else:
        with concurrent.futures.ThreadPoolExecutor(min(len(active_rgs), n_threads)) as ex:
            list(ex.map(_decode_one_rg, active_rgs))


# ---------------------------------------------------------------- ctypes libzstd fallback
_ZSTD_COMPAT_MOD: Any = None


def get_zstandard_compat() -> Any:
    """Return `zstandard` Python module if installed, else a zero-dep ctypes `libzstd` shim."""
    global _ZSTD_COMPAT_MOD
    if _ZSTD_COMPAT_MOD is not None:
        return _ZSTD_COMPAT_MOD
    try:
        import zstandard as _zmod  # type: ignore

        _ZSTD_COMPAT_MOD = _zmod
        return _ZSTD_COMPAT_MOD
    except Exception:
        pass

    import ctypes
    import ctypes.util

    zpath = _find_libzstd_path() or ctypes.util.find_library("zstd") or "libzstd.so.1"
    zlib = ctypes.CDLL(zpath)
    zlib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    zlib.ZSTD_compressBound.restype = ctypes.c_size_t
    zlib.ZSTD_compress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    zlib.ZSTD_compress.restype = ctypes.c_size_t
    zlib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    zlib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    zlib.ZSTD_decompress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    zlib.ZSTD_decompress.restype = ctypes.c_size_t
    zlib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    zlib.ZSTD_isError.restype = ctypes.c_uint

    class _CtypesZstdCompressor:
        def __init__(self, level: int = 1, **_kwargs: Any) -> None:
            self.level = int(level)

        def compress(self, data: bytes | bytearray | memoryview) -> bytes:
            raw = bytes(data) if not isinstance(data, bytes) else data
            n = len(raw)
            cap = int(zlib.ZSTD_compressBound(n))
            out = ctypes.create_string_buffer(cap)
            written = zlib.ZSTD_compress(out, cap, raw, n, self.level)
            if zlib.ZSTD_isError(written):
                raise RuntimeError(f"libzstd ZSTD_compress failed (code={written})")
            return out.raw[: int(written)]

    class _CtypesZstdDecompressor:
        def decompress(self, data: bytes | bytearray | memoryview, max_output_size: int = 0) -> bytes:
            raw = bytes(data) if not isinstance(data, bytes) else data
            n = len(raw)
            orig = int(zlib.ZSTD_getFrameContentSize(raw, n))
            if orig >= (1 << 62) or orig < 0:
                cap = max(max_output_size, n * 8, 65536)
            else:
                cap = orig
            out = ctypes.create_string_buffer(max(1, cap))
            written = zlib.ZSTD_decompress(out, max(1, cap), raw, n)
            if zlib.ZSTD_isError(written):
                raise RuntimeError(f"libzstd ZSTD_decompress failed (code={written})")
            return out.raw[: int(written)]

    class _ZstdCompatNamespace:
        ZstdCompressor = _CtypesZstdCompressor
        ZstdDecompressor = _CtypesZstdDecompressor

    _ZSTD_COMPAT_MOD = _ZstdCompatNamespace()
    return _ZSTD_COMPAT_MOD
