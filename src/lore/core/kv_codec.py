"""Generalized lossless Type-Aware Bit-Plane ANS (`TBP-ANS`) codec and `QKV3`
multi-plane container for all KV cache and recurrent/convolutional state types.

Supports every scalar dtype and heterogeneous layer/state topology across Quail
and QUAIL-B models and vLLM backends:
  - Scalar dtypes:
      * `bf16`       (1S+8E+7M, 2 B): 1-bit sign rotation (`E8_ROT16`)
      * `fp16`       (1S+5E+10M, 2 B): high-byte split (`E5_HI16`) or 8-elem
                     symbol-concentrated pack (`E5_PACK8` for short segments)
      * `fp8_e4m3fn` (1S+4E+3M, 1 B): pairwise exponent nibble pack (`E4X2_PAIR`),
                     halving ANS bytes while capturing 2nd-order channel correlation
      * `fp8_e5m2`   (1S+5E+2M, 1 B): direct 256-symbol byte ANS (`DIRECT_ANS8`)
      * `fp32`       (1S+8E+23M, 4 B): 1-bit top-word rotation (`E8_ROT32`, 25% ANS,
                     75% coalesced 3-plane raw bypass) for GDN `gdn_state` & scales
      * `int8`       (1 B): ZigZag magnitude folding (`ZIGZAG8`) + ANS
      * `ue8m0`      (8E, 1 B): pure-exponent MX/DeepGEMM scales (`DIRECT_ANS8`)
      * `nvfp4` / `int4` (packed 2x 4b/B + typed scale plane): scale-plane exponent
                     ANS + per-64KiB-chunk entropy-gated payload ANS/raw bypass
  - Heterogeneous model topologies in one self-describing zero-sync `QKV3` record:
      * Uniform or multi-geometry `FULL_KV` (`Qwen3`, `DiffusionGemma` full layers)
      * Window-trimmed `SLIDING_KV` (`DiffusionGemma` 25 sliding layers)
      * Fixed-size `GDN_STATE` (`fp32`) + `CONV_STATE` (`bf16`) (`Qwen3.5/3.6/3.8`, `LFM2`)
      * Companion `KV_SCALE` tensors (`fp32`, `bf16`, `fp16`, `fp8_e4m3`, `ue8m0`)
"""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any, Sequence

import numpy as np


MAGIC3 = b"QKV3"
MAGIC_QBS2 = b"QBS2"
HEADER_BYTES = 64
ANS_CHUNK_BYTES = 65536
RAW_CHUNK_FLAG = 0x80000000
CHUNK_SIZE_MASK = 0x7FFFFFFF
ENTROPY_GATE_RATIO = 0.985  # bypass ANS on chunks saving <1.5% to prevent expansion

# Compatible with kv_store._HDR (<4sIIIII) + _EXT (<QQ) in the first 40 bytes,
# followed by 24 bytes of QKV3 extension metadata (<IIIIII) = 64 bytes total.
_QKV3_HDR = struct.Struct("<4sIIIIIQQIIIIII")
assert _QKV3_HDR.size == HEADER_BYTES

# 64-byte PlaneGroupDesc (16B-aligned):
#   kind(B), dtype_id(B), transform_id(B), flags(B),
#   n_layers(I), n_tokens(I), heads(I), dim(I), row_elems(I),
#   uncomp_c_bytes(Q), comp_c_off(Q), raw_r_off(Q), raw_r_bytes(Q),
#   chunk_start(I), chunk_count(I)
_GROUP_DESC = struct.Struct("<BBBBIIIIIQQQQII")
assert _GROUP_DESC.size == 64

# 24-byte QBS2 branch-segment header:
#   magic(4s="QBS2"), p_tokens(I), num_chunks(I), dtype_id(B), transform_id(B),
#   backend_id(B), flags(B), row_elems(I), raw_r_bytes(I)
_QBS2_HDR = struct.Struct("<4sIIBBBBII")
assert _QBS2_HDR.size == 24


class GroupKind:
    FULL_KV = 0
    SLIDING_KV = 1
    GDN_STATE = 2
    CONV_STATE = 3
    KV_SCALE = 4


class DTypeId:
    BF16 = 0
    FP16 = 1
    FP8_E4M3 = 2
    FP8_E5M2 = 3
    FP32 = 4
    INT8 = 5
    UINT8 = 6
    UE8M0 = 7
    NVFP4_PACKED = 8
    INT4_PACKED = 9


class TransformId:
    RAW_BYPASS = 0
    DIRECT_ANS8 = 1
    E8_ROT16 = 2
    E5_HI16 = 3
    E5_PACK8 = 4
    E8_ROT32 = 5
    E4X2_PAIR = 6
    ZIGZAG8 = 7


class BackendId:
    NVCOMP_ANS = 0
    CPU_RANS = 1
    ZLIB_FALLBACK = 2


DTYPE_ELEMENT_BYTES: dict[int, int] = {
    DTypeId.BF16: 2,
    DTypeId.FP16: 2,
    DTypeId.FP8_E4M3: 1,
    DTypeId.FP8_E5M2: 1,
    DTypeId.FP32: 4,
    DTypeId.INT8: 1,
    DTypeId.UINT8: 1,
    DTypeId.UE8M0: 1,
    DTypeId.NVFP4_PACKED: 1,  # 1 byte per packed pair of 4-bit elements
    DTypeId.INT4_PACKED: 1,   # 1 byte per packed pair of 4-bit elements
}

DTYPE_NAMES: dict[int, str] = {
    DTypeId.BF16: "bf16",
    DTypeId.FP16: "fp16",
    DTypeId.FP8_E4M3: "fp8_e4m3fn",
    DTypeId.FP8_E5M2: "fp8_e5m2",
    DTypeId.FP32: "fp32",
    DTypeId.INT8: "int8",
    DTypeId.UINT8: "uint8",
    DTypeId.UE8M0: "ue8m0",
    DTypeId.NVFP4_PACKED: "nvfp4",
    DTypeId.INT4_PACKED: "int4",
}

NAME_TO_DTYPE_ID: dict[str, int] = {
    "bf16": DTypeId.BF16,
    "bfloat16": DTypeId.BF16,
    "torch.bfloat16": DTypeId.BF16,
    "fp16": DTypeId.FP16,
    "float16": DTypeId.FP16,
    "half": DTypeId.FP16,
    "torch.float16": DTypeId.FP16,
    "fp8": DTypeId.FP8_E4M3,
    "fp8_e4m3": DTypeId.FP8_E4M3,
    "fp8_e4m3fn": DTypeId.FP8_E4M3,
    "float8_e4m3fn": DTypeId.FP8_E4M3,
    "torch.float8_e4m3fn": DTypeId.FP8_E4M3,
    "fp8_e5m2": DTypeId.FP8_E5M2,
    "float8_e5m2": DTypeId.FP8_E5M2,
    "torch.float8_e5m2": DTypeId.FP8_E5M2,
    "fp32": DTypeId.FP32,
    "float32": DTypeId.FP32,
    "float": DTypeId.FP32,
    "torch.float32": DTypeId.FP32,
    "int8": DTypeId.INT8,
    "torch.int8": DTypeId.INT8,
    "uint8": DTypeId.UINT8,
    "torch.uint8": DTypeId.UINT8,
    "ue8m0": DTypeId.UE8M0,
    "float8_e8m0fnu": DTypeId.UE8M0,
    "torch.float8_e8m0fnu": DTypeId.UE8M0,
    "nvfp4": DTypeId.NVFP4_PACKED,
    "fp4": DTypeId.NVFP4_PACKED,
    "mxfp4": DTypeId.NVFP4_PACKED,
    "int4": DTypeId.INT4_PACKED,
}


def pad16(n: int) -> int:
    return (int(n) + 15) & ~15


def torch_dtype_to_id(torch, dtype, logical_hint: str | None = None) -> int:
    """Map a `torch.dtype` (plus optional logical hint like 'nvfp4'/'ue8m0') to `DTypeId`."""
    if logical_hint:
        key = logical_hint.lower().strip()
        if key in NAME_TO_DTYPE_ID:
            return NAME_TO_DTYPE_ID[key]
    s = str(dtype)
    if s in NAME_TO_DTYPE_ID:
        return NAME_TO_DTYPE_ID[s]
    short = s.replace("torch.", "")
    if short in NAME_TO_DTYPE_ID:
        return NAME_TO_DTYPE_ID[short]
    raise ValueError(f"Unsupported KV/state tensor dtype: {dtype!r} (hint={logical_hint!r})")


def id_to_torch_dtype(torch, dtype_id: int):
    """Return the native `torch.dtype` backing `dtype_id`."""
    if dtype_id == DTypeId.BF16:
        return torch.bfloat16
    if dtype_id == DTypeId.FP16:
        return torch.float16
    if dtype_id == DTypeId.FP8_E4M3:
        return torch.float8_e4m3fn
    if dtype_id == DTypeId.FP8_E5M2:
        return torch.float8_e5m2
    if dtype_id == DTypeId.FP32:
        return torch.float32
    if dtype_id == DTypeId.INT8:
        return torch.int8
    if dtype_id == DTypeId.UE8M0 and hasattr(torch, "float8_e8m0fnu"):
        return torch.float8_e8m0fnu
    if dtype_id in (
        DTypeId.UINT8,
        DTypeId.UE8M0,
        DTypeId.NVFP4_PACKED,
        DTypeId.INT4_PACKED,
    ):
        return torch.uint8
    raise ValueError(f"Unknown DTypeId: {dtype_id}")


def default_transform_for_dtype(
    dtype_id: int,
    num_storage_elems: int,
    *,
    raw_only: bool = False,
    fp16_compact: bool | None = None,
) -> int:
    """Select the canonical reversible bit-plane transform `Phi_tau` for `dtype_id`."""
    if raw_only:
        return TransformId.RAW_BYPASS
    if dtype_id == DTypeId.BF16:
        return TransformId.E8_ROT16
    if dtype_id == DTypeId.FP16:
        # Use 8-element symbol-concentrated E5_PACK8 on short segments (<16K scalars)
        # when explicitly enabled or auto-selected on tiny chunks; E5_HI16 otherwise.
        use_pack8 = (
            (num_storage_elems % 8 == 0 and num_storage_elems <= 16384)
            if fp16_compact is None
            else bool(fp16_compact and num_storage_elems % 8 == 0)
        )
        return TransformId.E5_PACK8 if use_pack8 else TransformId.E5_HI16
    if dtype_id == DTypeId.FP8_E4M3:
        return (
            TransformId.E4X2_PAIR
            if (num_storage_elems % 2 == 0)
            else TransformId.DIRECT_ANS8
        )
    if dtype_id in (DTypeId.FP8_E5M2, DTypeId.UE8M0, DTypeId.NVFP4_PACKED):
        return TransformId.DIRECT_ANS8
    if dtype_id == DTypeId.FP32:
        return TransformId.E8_ROT32
    if dtype_id == DTypeId.INT8:
        return TransformId.ZIGZAG8
    if dtype_id in (DTypeId.INT4_PACKED, DTypeId.UINT8):
        # Entropy gate automatically converts incompressible 64 KiB chunks to raw bypass.
        return TransformId.DIRECT_ANS8
    raise ValueError(f"Unsupported dtype_id={dtype_id}")


# =============================================================================
# 1. Reversible Bit-Plane Split (`Phi_tau`) & Recombine (`Phi_tau^-1`)
# =============================================================================

def view_as_uint8(torch, tensor):
    """Bitcast any PyTorch tensor (including fp8_e4m3fn/e5m2/bf16/fp32) to 1-D uint8."""
    c = tensor.contiguous()
    elem_b = c.element_size()
    if elem_b == 1:
        return c.view(torch.uint8).reshape(-1)
    if elem_b == 2:
        return c.view(torch.int16).view(torch.uint8).reshape(-1)
    if elem_b == 4:
        return c.view(torch.int32).view(torch.uint8).reshape(-1)
    return c.view(torch.uint8).reshape(-1)


def split_bitplanes(
    torch,
    tensor,
    dtype_id: int | None = None,
    transform_id: int | None = None,
    *,
    logical_hint: str | None = None,
    raw_only: bool = False,
    fp16_compact: bool | None = None,
    c_out=None,
    r_out=None,
) -> tuple[Any, Any, int, int]:
    """Decompose `tensor` into `(c_u8, r_u8, dtype_id, transform_id)` on `tensor.device`.

    `c_u8` is the 1-D `uint8` compressible byte stream for 64 KiB framed ANS;
    `r_u8` is the 1-D `uint8` residual stream bypassed verbatim.
    """
    if dtype_id is None:
        dtype_id = torch_dtype_to_id(torch, tensor.dtype, logical_hint)
    n_elems = int(tensor.numel())
    if transform_id is None:
        transform_id = default_transform_for_dtype(
            dtype_id, n_elems, raw_only=raw_only, fp16_compact=fp16_compact
        )

    raw_u8 = view_as_uint8(torch, tensor)
    dev = raw_u8.device
    empty_u8 = torch.empty(0, dtype=torch.uint8, device=dev)

    if n_elems == 0 or transform_id == TransformId.RAW_BYPASS:
        return empty_u8, raw_u8.contiguous(), dtype_id, TransformId.RAW_BYPASS

    if transform_id == TransformId.DIRECT_ANS8:
        return raw_u8.contiguous(), empty_u8, dtype_id, TransformId.DIRECT_ANS8

    if (
        getattr(raw_u8, "is_cuda", False)
        and transform_id in (
            TransformId.E8_ROT16,
            TransformId.E5_HI16,
            TransformId.E8_ROT32,
            TransformId.E4X2_PAIR,
            TransformId.ZIGZAG8,
        )
        and not (transform_id == TransformId.E4X2_PAIR and raw_u8.numel() % 2 != 0)
    ):
        try:
            from lore.core import kv_scatter

            c_u8, r_u8 = kv_scatter.typed_split_bitplanes_cuda(
                torch, raw_u8, transform_id, c_out=c_out, r_out=r_out
            )
            return c_u8, r_u8, dtype_id, transform_id
        except Exception:
            pass

    if transform_id == TransformId.E8_ROT16:
        pairs = raw_u8.view(-1, 2)
        b0, b1 = pairs[:, 0], pairs[:, 1]
        c_u8 = ((b1 << 1) | (b0 >> 7)).contiguous()
        r_u8 = ((b1 & 0x80) | (b0 & 0x7F)).contiguous()
        return c_u8, r_u8, dtype_id, TransformId.E8_ROT16

    if transform_id == TransformId.E5_HI16:
        pairs = raw_u8.view(-1, 2)
        c_u8 = pairs[:, 1].contiguous()
        r_u8 = pairs[:, 0].contiguous()
        return c_u8, r_u8, dtype_id, TransformId.E5_HI16

    if transform_id == TransformId.E5_PACK8:
        if n_elems % 8 != 0:
            return split_bitplanes(
                torch, tensor, dtype_id, TransformId.E5_HI16
            )
        pairs = raw_u8.view(-1, 8, 2)  # [G, 8, 2]
        b0 = pairs[:, :, 0].contiguous().view(-1)  # [N] M[7:0], zero shift
        b1 = pairs[:, :, 1]                        # [G, 8] S || E[4:0] || M[9:8]
        c_u8 = ((b1 >> 2) & 0x1F).contiguous().view(-1)  # [N] 000 || E[4:0]
        top3 = (((b1 >> 5) & 0x04) | (b1 & 0x03)).to(torch.int32)  # [G, 8] in 0..7
        shifts = torch.arange(0, 24, 3, dtype=torch.int32, device=dev).view(1, 8)
        pack24 = (top3 << shifts).sum(dim=1)  # [G] 24-bit packed S||M[9:8]
        p0 = (pack24 & 0xFF).to(torch.uint8)
        p1 = ((pack24 >> 8) & 0xFF).to(torch.uint8)
        p2 = ((pack24 >> 16) & 0xFF).to(torch.uint8)
        packed_top = torch.stack((p0, p1, p2), dim=1).reshape(-1)  # [3 * G]
        r_u8 = torch.cat((b0, packed_top), dim=0).contiguous()     # [11 * G]
        return c_u8, r_u8, dtype_id, TransformId.E5_PACK8

    if transform_id == TransformId.E8_ROT32:
        quads = raw_u8.view(-1, 4)
        b0, b1, b2, b3 = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
        c_u8 = ((b3 << 1) | (b2 >> 7)).contiguous()
        r2 = (b3 & 0x80) | (b2 & 0x7F)
        # Planar [R0, R1, R2] layout keeps stride-1 coalesced vector loads on GPU
        r_u8 = torch.cat((b0.contiguous(), b1.contiguous(), r2.contiguous()), dim=0)
        return c_u8, r_u8, dtype_id, TransformId.E8_ROT32

    if transform_id == TransformId.E4X2_PAIR:
        if raw_u8.numel() % 2 != 0:
            return raw_u8.contiguous(), empty_u8, dtype_id, TransformId.DIRECT_ANS8
        pairs = raw_u8.view(-1, 2)
        b0, b1 = pairs[:, 0], pairs[:, 1]
        c_u8 = (((b0 & 0x78) << 1) | ((b1 & 0x78) >> 3)).contiguous()
        r_u8 = (
            (b0 & 0x80) | ((b0 & 0x07) << 4) | ((b1 & 0x80) >> 4) | (b1 & 0x07)
        ).contiguous()
        return c_u8, r_u8, dtype_id, TransformId.E4X2_PAIR

    if transform_id == TransformId.ZIGZAG8:
        # Arithmetic right-shift on int8 maps q in [-128,127] -> z in [0,255]
        s8 = raw_u8.view(torch.int8)
        zz = ((s8 << 1) ^ (s8 >> 7)).view(torch.uint8).contiguous()
        return zz, empty_u8, dtype_id, TransformId.ZIGZAG8

    raise ValueError(f"Unknown transform_id={transform_id}")


def recombine_bitplanes(
    torch,
    c_u8,
    r_u8,
    dtype_id: int,
    transform_id: int,
    shape: Sequence[int],
):
    """Inverse transform `Phi_tau^-1(c_u8, r_u8)` reconstructing exact `shape` & dtype."""
    out_dtype = id_to_torch_dtype(torch, dtype_id)
    n_elems = int(math.prod(shape))
    if n_elems == 0:
        return torch.empty(tuple(shape), dtype=out_dtype, device=r_u8.device)

    if transform_id == TransformId.RAW_BYPASS:
        raw = r_u8
    elif transform_id == TransformId.DIRECT_ANS8:
        raw = c_u8
    elif transform_id == TransformId.E8_ROT16:
        lo_b = ((r_u8 & 0x7F) | ((c_u8 & 0x01) << 7)).to(torch.uint8)
        hi_b = ((r_u8 & 0x80) | (c_u8 >> 1)).to(torch.uint8)
        raw = torch.stack((lo_b, hi_b), dim=-1).reshape(-1)
    elif transform_id == TransformId.E5_HI16:
        raw = torch.stack((r_u8, c_u8), dim=-1).reshape(-1)
    elif transform_id == TransformId.E5_PACK8:
        g = n_elems // 8
        b0 = r_u8[:n_elems].view(g, 8)
        pt = r_u8[n_elems : n_elems + 3 * g].view(g, 3).to(torch.int32)
        pack24 = pt[:, 0] | (pt[:, 1] << 8) | (pt[:, 2] << 16)
        shifts = torch.arange(0, 24, 3, dtype=torch.int32, device=c_u8.device).view(1, 8)
        top3 = ((pack24.unsqueeze(1) >> shifts) & 0x07).to(torch.uint8)
        e5 = c_u8.view(g, 8) & 0x1F
        b1 = ((top3 & 0x04) << 5) | (e5 << 2) | (top3 & 0x03)
        raw = torch.stack((b0, b1), dim=-1).reshape(-1)
    elif transform_id == TransformId.E8_ROT32:
        b0 = r_u8[:n_elems]
        b1 = r_u8[n_elems : 2 * n_elems]
        r2 = r_u8[2 * n_elems : 3 * n_elems]
        b2 = ((r2 & 0x7F) | ((c_u8 & 0x01) << 7)).to(torch.uint8)
        b3 = ((r2 & 0x80) | (c_u8 >> 1)).to(torch.uint8)
        raw = torch.stack((b0, b1, b2, b3), dim=-1).reshape(-1)
    elif transform_id == TransformId.E4X2_PAIR:
        b0 = ((r_u8 & 0x80) | ((c_u8 & 0xF0) >> 1) | ((r_u8 >> 4) & 0x07)).to(torch.uint8)
        b1 = (((r_u8 & 0x08) << 4) | ((c_u8 & 0x0F) << 3) | (r_u8 & 0x07)).to(torch.uint8)
        raw = torch.stack((b0, b1), dim=-1).reshape(-1)
    elif transform_id == TransformId.ZIGZAG8:
        odd_mask = torch.where(
            (c_u8 & 1) != 0,
            torch.tensor(0xFF, dtype=torch.uint8, device=c_u8.device),
            torch.tensor(0x00, dtype=torch.uint8, device=c_u8.device),
        )
        raw = ((c_u8 >> 1) ^ odd_mask).to(torch.uint8)
    else:
        raise ValueError(f"Unknown transform_id={transform_id}")

    elem_b = DTYPE_ELEMENT_BYTES[dtype_id]
    raw = raw[: n_elems * elem_b].contiguous()
    if elem_b == 1:
        return raw.view(out_dtype).view(*shape)
    if elem_b == 2:
        return raw.view(torch.int16).view(out_dtype).view(*shape)
    if elem_b == 4:
        return raw.view(torch.int32).view(out_dtype).view(*shape)
    raise ValueError(f"Unsupported element byte width {elem_b}")


# =============================================================================
# 2. Framed 64 KiB ANS Backends: GPU `nvcompBatchedANS` + CPU C++ Byte-rANS
# =============================================================================

_NVCOMP_LOCK = threading.Lock()
_LIBNVCOMP_API: dict[str, Any] | None = None


class _NvcompANSOptions(C.Structure):
    _fields_ = [("mode", C.c_int), ("dtype", C.c_int), ("tail", C.c_ubyte * 56)]


def get_nvcomp_ans_api() -> dict[str, Any] | None:
    """Load `libnvcomp.so.6` batched ANS C API if available, else return None."""
    global _LIBNVCOMP_API
    if _LIBNVCOMP_API is not None:
        return _LIBNVCOMP_API
    with _NVCOMP_LOCK:
        if _LIBNVCOMP_API is not None:
            return _LIBNVCOMP_API
        env_lib = (
            os.environ.get("LORE_NVCOMP_LIB", "").strip()
            or os.environ.get("QUAIL_NVCOMP_LIB", "").strip()
        )
        candidates: list[Path] = []
        if env_lib:
            candidates.append(Path(env_lib))
        for base_p in (Path(sys.prefix), Path(sys.base_prefix)):
            for pyver in ("python3.12", "python3.11", "python3.10", "python3.13"):
                for sub in ("lib64/libnvcomp.so.6", "lib/libnvcomp.so.6", "lib64/libnvcomp.so", "lib/libnvcomp.so"):
                    candidates.append(base_p / "lib" / pyver / "site-packages/nvidia/libnvcomp" / sub)
                    candidates.append(base_p / "lib" / pyver / "site-packages/nvidia/nvcomp" / sub)
        for cache_root in (Path.home() / ".cache/uv/archive-v0", Path("/mydata/uv-cache/archive-v0")):
            if cache_root.exists():
                uv_glob = sorted(
                    cache_root.glob("*/nvidia/*nvcomp*/lib*/libnvcomp.so*"),
                    key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
                    reverse=True,
                )
                candidates.extend(uv_glob)
        lib_path = next((str(p) for p in candidates if p.is_file()), "libnvcomp.so.6")
        try:
            lib = C.CDLL(lib_path)
        except OSError:
            return None
        Z, V = C.c_size_t, C.c_void_p

        def _bind(name, *argtypes):
            fn = getattr(lib, "nvcompBatchedANS" + name)
            fn.argtypes = argtypes
            fn.restype = C.c_int

            def _checked(*args):
                rc = fn(*args)
                if rc != 0:
                    raise RuntimeError(f"nvcompBatchedANS{name} failed with code {rc}")

            return _checked

        enc_opt = _NvcompANSOptions()
        dec_opt = _NvcompANSOptions()
        dec_opt.dtype = 255  # uint8
        _LIBNVCOMP_API = dict(
            enc_opt=enc_opt,
            dec_opt=dec_opt,
            max_bytes=_bind("CompressGetMaxOutputChunkSize", Z, _NvcompANSOptions, V),
            comp_temp=_bind("CompressGetTempSize", Z, Z, _NvcompANSOptions, V, Z, V),
            decomp_temp=_bind("DecompressGetTempSize", Z, Z, _NvcompANSOptions, V, Z, V),
            compress=_bind("CompressAsync", V, V, Z, Z, V, Z, V, V, _NvcompANSOptions, V, V),
            decompress=_bind("DecompressAsync", V, V, V, V, Z, V, Z, V, _NvcompANSOptions, V, V),
        )
        return _LIBNVCOMP_API


_CPU_RANS_SRC = r"""
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>

namespace {
constexpr unsigned R = 12, M = 1u << R, L = 1u << 23;

inline void put_le(std::vector<uint8_t>& b, uint32_t v, int n) {
    while (n--) { b.push_back(static_cast<uint8_t>(v & 0xFFu)); v >>= 8; }
}

inline uint32_t get_le(const uint8_t*& p, const uint8_t* end, int n, bool& ok) {
    if (end - p < n) { ok = false; return 0; }
    uint32_t v = 0;
    for (int i = 0; i < n; ++i) v |= static_cast<uint32_t>(*p++) << (8 * i);
    return v;
}

std::vector<uint8_t> rans_encode_chunk(const uint8_t* in, uint32_t n) {
    std::array<uint32_t, 256> count{}, freq{}, start{};
    for (uint32_t i = 0; i < n; ++i) count[in[i]]++;
    uint32_t k = 0;
    int last_sym = 0;
    for (int i = 0; i < 256; ++i) {
        if (count[i]) { k++; last_sym = i; }
    }
    std::vector<uint8_t> out;
    if (k == 0) return out;
    if (k == 1) {
        // Constant chunk fast-path: k=1 + 1 symbol byte (total 3 bytes!)
        put_le(out, 1, 2);
        out.push_back(static_cast<uint8_t>(last_sym));
        return out;
    }
    for (int i = 0; i < 256; ++i) {
        if (count[i]) {
            freq[i] = std::max(1u, static_cast<uint32_t>((uint64_t(count[i]) * M) / n));
        }
    }
    int sum = 0;
    for (uint32_t f : freq) sum += static_cast<int>(f);
    while (sum != static_cast<int>(M)) {
        int best = -1;
        for (int i = 0; i < 256; ++i) {
            if (!freq[i]) continue;
            if (sum < static_cast<int>(M)) {
                if (best < 0 || uint64_t(count[i]) * (2 * freq[best] + 1) >
                                uint64_t(count[best]) * (2 * freq[i] + 1)) best = i;
            } else if (freq[i] > 1) {
                if (best < 0 || uint64_t(count[i]) * (2 * freq[best] - 1) <
                                uint64_t(count[best]) * (2 * freq[i] - 1)) best = i;
            }
        }
        if (best < 0) break;
        if (sum < static_cast<int>(M)) { freq[best]++; sum++; }
        else { freq[best]--; sum--; }
    }
    out.reserve(n + 1024);
    put_le(out, k, 2);
    uint32_t acc = 0;
    for (int i = 0; i < 256; ++i) {
        if (freq[i]) {
            out.push_back(static_cast<uint8_t>(i));
            put_le(out, freq[i], 2);
            start[i] = acc;
            acc += freq[i];
        }
    }
    uint32_t x = L;
    std::vector<uint8_t> tail;
    tail.reserve(n);
    for (uint32_t i = n; i-- > 0;) {
        uint8_t c = in[i];
        uint32_t f = freq[c];
        uint32_t x_max = ((L >> R) << 8) * f;
        while (x >= x_max) {
            tail.push_back(static_cast<uint8_t>(x & 0xFFu));
            x >>= 8;
        }
        x = ((x / f) << R) + (x % f) + start[c];
    }
    put_le(out, x, 4);
    out.insert(out.end(), tail.rbegin(), tail.rend());
    return out;
}

bool rans_decode_chunk(const uint8_t* in, uint32_t in_len, uint8_t* dst, uint32_t n) {
    if (n == 0) return true;
    const uint8_t* p = in;
    const uint8_t* end = in + in_len;
    bool ok = true;
    uint32_t k = get_le(p, end, 2, ok);
    if (!ok || k == 0 || k > 256) return false;
    if (k == 1) {
        if (p >= end) return false;
        std::memset(dst, *p, n);
        return true;
    }
    std::array<uint32_t, 256> freq{}, start{};
    std::array<uint8_t, M> sym_table{};
    uint32_t acc = 0;
    for (uint32_t i = 0; i < k; ++i) {
        uint32_t c = get_le(p, end, 1, ok);
        uint32_t f = get_le(p, end, 2, ok);
        if (!ok || f == 0 || acc + f > M) return false;
        start[c] = acc;
        freq[c] = f;
        std::fill_n(sym_table.begin() + acc, f, static_cast<uint8_t>(c));
        acc += f;
    }
    if (acc != M) return false;
    uint32_t x = get_le(p, end, 4, ok);
    if (!ok) return false;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t m = x & (M - 1);
        uint8_t c = sym_table[m];
        dst[i] = c;
        x = freq[c] * (x >> R) + m - start[c];
        while (x < L) {
            if (p >= end) return false;
            x = (x << 8) | *p++;
        }
    }
    return x == L && p == end;
}
}  // namespace

extern "C" {
int quail_rans_encode_batch(
    const uint8_t* src,
    uint64_t total_len,
    uint32_t chunk_bytes,
    uint32_t gate_permille,
    uint8_t* dst,
    uint64_t dst_cap,
    uint32_t* out_entries,
    uint64_t* out_offsets,
    uint32_t num_chunks
) {
    uint64_t cursor = 0;
    for (uint32_t idx = 0; idx < num_chunks; ++idx) {
        uint64_t s_off = uint64_t(idx) * chunk_bytes;
        uint32_t u_len = static_cast<uint32_t>(
            std::min<uint64_t>(chunk_bytes, total_len - s_off)
        );
        auto comp = rans_encode_chunk(src + s_off, u_len);
        uint32_t threshold = static_cast<uint32_t>((uint64_t(u_len) * gate_permille) / 1000u);
        bool use_raw = comp.empty() || comp.size() >= threshold || comp.size() >= u_len;
        uint32_t stored = use_raw ? u_len : static_cast<uint32_t>(comp.size());
        uint64_t padded = (uint64_t(stored) + 15ull) & ~15ull;
        if (cursor + padded > dst_cap) return -1;
        out_offsets[idx] = cursor;
        if (use_raw) {
            std::memcpy(dst + cursor, src + s_off, u_len);
            out_entries[idx] = u_len | 0x80000000u;
        } else {
            std::memcpy(dst + cursor, comp.data(), stored);
            out_entries[idx] = stored;
        }
        if (padded > stored) {
            std::memset(dst + cursor + stored, 0, padded - stored);
        }
        cursor += padded;
    }
    return 0;
}

int quail_rans_decode_batch(
    const uint8_t* src,
    const uint64_t* chunk_offs,
    const uint32_t* chunk_entries,
    const uint64_t* out_offs,
    const uint32_t* uncomp_lens,
    uint8_t* dst,
    uint32_t num_chunks
) {
    #pragma omp parallel for schedule(static) if(num_chunks >= 8)
    for (uint32_t idx = 0; idx < num_chunks; ++idx) {
        uint32_t entry = chunk_entries[idx];
        uint32_t c_len = entry & 0x7FFFFFFFu;
        uint32_t u_len = uncomp_lens[idx];
        const uint8_t* c_ptr = src + chunk_offs[idx];
        uint8_t* u_ptr = dst + out_offs[idx];
        if (entry & 0x80000000u) {
            std::memcpy(u_ptr, c_ptr, u_len);
        } else {
            rans_decode_chunk(c_ptr, c_len, u_ptr, u_len);
        }
    }
    return 0;
}
}
"""

_CPU_RANS_LOCK = threading.Lock()
_CPU_RANS_LIB: Any = False


def get_cpu_rans_lib():
    """Compile and load the fast C++17 12-bit static byte-rANS shared library."""
    global _CPU_RANS_LIB
    if _CPU_RANS_LIB is not False:
        return _CPU_RANS_LIB
    with _CPU_RANS_LOCK:
        if _CPU_RANS_LIB is not False:
            return _CPU_RANS_LIB
        digest = hashlib.sha256(_CPU_RANS_SRC.encode("utf-8")).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / f"quail_kv_codec_{os.getuid()}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"librans_cpu_{digest}.so"
        if not so_path.is_file():
            src_path = cache_dir / f"rans_cpu_{digest}.cpp"
            tmp_so = cache_dir / f"librans_cpu_{digest}.{os.getpid()}.so"
            src_path.write_text(_CPU_RANS_SRC, encoding="utf-8")
            cmd = [
                "g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
                str(src_path), "-o", str(tmp_so),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                cmd_no_omp = [
                    "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                    str(src_path), "-o", str(tmp_so),
                ]
                res = subprocess.run(cmd_no_omp, capture_output=True, text=True)
                if res.returncode != 0:
                    _CPU_RANS_LIB = None
                    return None
            os.replace(tmp_so, so_path)
        lib = C.CDLL(str(so_path))
        lib.quail_rans_encode_batch.argtypes = [
            C.c_void_p, C.c_uint64, C.c_uint32, C.c_uint32,
            C.c_void_p, C.c_uint64, C.c_void_p, C.c_void_p, C.c_uint32,
        ]
        lib.quail_rans_encode_batch.restype = C.c_int
        lib.quail_rans_decode_batch.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_void_p, C.c_void_p, C.c_uint32,
        ]
        lib.quail_rans_decode_batch.restype = C.c_int
        _CPU_RANS_LIB = lib
        return lib


def select_ans_backend(torch, is_cuda: bool, requested: int | None = None) -> int:
    if requested is not None:
        return requested
    if is_cuda and get_nvcomp_ans_api() is not None:
        return BackendId.NVCOMP_ANS
    if get_cpu_rans_lib() is not None:
        return BackendId.CPU_RANS
    return BackendId.ZLIB_FALLBACK


def encode_ans_chunks(
    torch,
    c_u8,
    *,
    chunk_bytes: int = ANS_CHUNK_BYTES,
    backend_id: int | None = None,
    entropy_gate_ratio: float | None = None,
) -> tuple[bytes, list[int], int]:
    """Encode a 1-D `uint8` compressible stream into 16B-aligned `<= 64 KiB` frames
    with per-chunk entropy gating.

    Returns `(padded_chunks_blob, chunk_entries_u32, backend_id)` where bit 31 of
    `chunk_entries_u32[j]` (`RAW_CHUNK_FLAG`) indicates a raw bypassed chunk.
    """
    n = int(c_u8.numel())
    is_cuda = bool(getattr(c_u8, "is_cuda", False))
    b_id = select_ans_backend(torch, is_cuda, backend_id)
    if n == 0:
        return b"", [], b_id

    eff_gate = ENTROPY_GATE_RATIO if entropy_gate_ratio is None else float(entropy_gate_ratio)
    num_chunks = (n + chunk_bytes - 1) // chunk_bytes
    gate_permille = max(1, int(round(eff_gate * 1000.0)))

    if b_id == BackendId.NVCOMP_ANS:
        api = get_nvcomp_ans_api()
        if api is None or not is_cuda:
            b_id = select_ans_backend(torch, False, None)
        else:
            dev = c_u8.device
            c_contig = c_u8.contiguous()
            lengths = [min(n - j, chunk_bytes) for j in range(0, n, chunk_bytes)]
            stream = torch.cuda.current_stream(dev).cuda_stream
            lens_gpu = torch.tensor(lengths, dtype=torch.int64, device=dev)
            offs_gpu = lens_gpu.cumsum(0) - lens_gpu

            max_sz = C.c_size_t()
            api["max_bytes"](chunk_bytes, api["enc_opt"], C.byref(max_sz))
            pitch = pad16(max_sz.value)
            dest = torch.empty(num_chunks * pitch, dtype=torch.uint8, device=dev)
            src_ptrs = offs_gpu + c_contig.data_ptr()
            dst_ptrs = (
                torch.arange(num_chunks, dtype=torch.int64, device=dev) * pitch
                + dest.data_ptr()
            )
            sizes_gpu = torch.empty(num_chunks, dtype=torch.int64, device=dev)
            status_gpu = torch.empty(num_chunks, dtype=torch.int32, device=dev)

            tmp_sz = C.c_size_t()
            api["comp_temp"](
                num_chunks, chunk_bytes, api["enc_opt"], C.byref(tmp_sz), n, stream
            )
            work = torch.empty(max(1, tmp_sz.value), dtype=torch.uint8, device=dev)
            api["compress"](
                src_ptrs.data_ptr(),
                lens_gpu.data_ptr(),
                chunk_bytes,
                num_chunks,
                work.data_ptr(),
                work.numel(),
                dst_ptrs.data_ptr(),
                sizes_gpu.data_ptr(),
                api["enc_opt"],
                status_gpu.data_ptr(),
                stream,
            )
            if not bool((status_gpu == 0).all().item()):
                raise RuntimeError("nvcompBatchedANSCompressAsync non-zero status")
            comp_sizes = [int(x) for x in sizes_gpu.cpu().tolist()]
            dest_cpu = dest.view(num_chunks, pitch).cpu().numpy()
            need_raw = any(
                c_sz >= int(u_sz * gate_permille // 1000)
                or (eff_gate <= 1.0 and c_sz >= u_sz)
                for c_sz, u_sz in zip(comp_sizes, lengths)
            )
            src_cpu = c_contig.cpu().numpy() if need_raw else None
            blobs: list[bytes] = []
            entries: list[int] = []
            at = 0
            for idx, (c_sz, u_sz) in enumerate(zip(comp_sizes, lengths)):
                if c_sz >= int(u_sz * gate_permille // 1000) or (
                    eff_gate <= 1.0 and c_sz >= u_sz
                ):
                    assert src_cpu is not None
                    raw_part = src_cpu[at : at + u_sz].tobytes()
                    blobs.append(raw_part.ljust(pad16(u_sz), b"\0"))
                    entries.append(int(u_sz) | RAW_CHUNK_FLAG)
                else:
                    raw_c = dest_cpu[idx, :c_sz].tobytes()
                    blobs.append(raw_c.ljust(pad16(c_sz), b"\0"))
                    entries.append(int(c_sz))
                at += u_sz
            return b"".join(blobs), entries, BackendId.NVCOMP_ANS

    host_np = np.ascontiguousarray(c_u8.detach().cpu().numpy(), dtype=np.uint8)
    if b_id == BackendId.CPU_RANS:
        lib = get_cpu_rans_lib()
        assert lib is not None
        dst_cap = num_chunks * pad16(chunk_bytes + 1024)
        dst_buf = np.empty(dst_cap, dtype=np.uint8)
        out_entries = np.empty(num_chunks, dtype=np.uint32)
        out_offsets = np.empty(num_chunks, dtype=np.uint64)
        rc = lib.quail_rans_encode_batch(
            host_np.ctypes.data,
            n,
            chunk_bytes,
            gate_permille,
            dst_buf.ctypes.data,
            dst_cap,
            out_entries.ctypes.data,
            out_offsets.ctypes.data,
            num_chunks,
        )
        if rc != 0:
            raise RuntimeError(f"quail_rans_encode_batch failed: rc={rc}")
        last_entry = int(out_entries[-1])
        last_padded = pad16(last_entry & CHUNK_SIZE_MASK)
        total_written = int(out_offsets[-1]) + last_padded
        return (
            dst_buf[:total_written].tobytes(),
            [int(x) for x in out_entries.tolist()],
            BackendId.CPU_RANS,
        )

    import zlib

    blobs = []
    entries = []
    for o in range(0, n, chunk_bytes):
        u_sz = min(chunk_bytes, n - o)
        raw_part = host_np[o : o + u_sz].tobytes()
        comp_part = zlib.compress(raw_part, level=1)
        if len(comp_part) >= int(u_sz * gate_permille // 1000) or len(comp_part) >= u_sz:
            blobs.append(raw_part.ljust(pad16(u_sz), b"\0"))
            entries.append(int(u_sz) | RAW_CHUNK_FLAG)
        else:
            blobs.append(comp_part.ljust(pad16(len(comp_part)), b"\0"))
            entries.append(len(comp_part))
    return b"".join(blobs), entries, BackendId.ZLIB_FALLBACK


def encode_ans_chunks_gpu_fast(
    torch,
    c_u8,
    *,
    chunk_bytes: int = ANS_CHUNK_BYTES,
    state_cache: dict[str, Any] | None = None,
):
    """Pure GPU `nvcompBatchedANSCompressAsync` execution without D2H sync.

    Used by online async write-through staging and GPU encode throughput (`Enc`)
    benchmarking where workspace and chunk-offset pointer arrays are pre-allocated
    on the GPU stream.
    """
    api = get_nvcomp_ans_api()
    if api is None or not getattr(c_u8, "is_cuda", False):
        raise RuntimeError("encode_ans_chunks_gpu_fast requires CUDA + libnvcomp.so.6")
    n = int(c_u8.numel())
    if n == 0:
        return None
    dev = c_u8.device
    c_contig = c_u8.contiguous()
    num_chunks = (n + chunk_bytes - 1) // chunk_bytes
    stream = torch.cuda.current_stream(dev).cuda_stream

    cache = state_cache if state_cache is not None else {}
    key = (dev.index, n, chunk_bytes)
    plan = cache.get(key)
    if plan is None:
        lengths = [min(n - j, chunk_bytes) for j in range(0, n, chunk_bytes)]
        lens_gpu = torch.tensor(lengths, dtype=torch.int64, device=dev)
        offs_gpu = lens_gpu.cumsum(0) - lens_gpu
        max_sz = C.c_size_t()
        api["max_bytes"](chunk_bytes, api["enc_opt"], C.byref(max_sz))
        pitch = pad16(max_sz.value)
        dest = torch.empty(num_chunks * pitch, dtype=torch.uint8, device=dev)
        dst_ptrs = (
            torch.arange(num_chunks, dtype=torch.int64, device=dev) * pitch
            + dest.data_ptr()
        )
        sizes_gpu = torch.empty(num_chunks, dtype=torch.int64, device=dev)
        status_gpu = torch.empty(num_chunks, dtype=torch.int32, device=dev)
        tmp_sz = C.c_size_t()
        api["comp_temp"](
            num_chunks, chunk_bytes, api["enc_opt"], C.byref(tmp_sz), n, stream
        )
        work = torch.empty(max(1, tmp_sz.value), dtype=torch.uint8, device=dev)
        src_ptrs = torch.empty(num_chunks, dtype=torch.int64, device=dev)
        plan = dict(
            lens_gpu=lens_gpu,
            offs_gpu=offs_gpu,
            pitch=pitch,
            dest=dest,
            dst_ptrs=dst_ptrs,
            src_ptrs=src_ptrs,
            sizes_gpu=sizes_gpu,
            status_gpu=status_gpu,
            work=work,
        )
        if state_cache is not None:
            cache[key] = plan

    torch.add(plan["offs_gpu"], c_contig.data_ptr(), out=plan["src_ptrs"])
    api["compress"](
        plan["src_ptrs"].data_ptr(),
        plan["lens_gpu"].data_ptr(),
        chunk_bytes,
        num_chunks,
        plan["work"].data_ptr(),
        plan["work"].numel(),
        plan["dst_ptrs"].data_ptr(),
        plan["sizes_gpu"].data_ptr(),
        api["enc_opt"],
        plan["status_gpu"].data_ptr(),
        stream,
    )
    return plan


def prepare_ans_decode_plan(
    torch,
    device,
    chunk_rel_offs: Sequence[int],
    chunk_entries: Sequence[int],
    out_rel_offs: Sequence[int],
    uncomp_sizes: Sequence[int],
) -> dict[str, Any]:
    """Pre-build reusable GPU offset/length buffers for zero-sync batched ANS decode."""
    api = get_nvcomp_ans_api()
    if api is None:
        raise RuntimeError("libnvcomp.so.6 unavailable")
    ans_in_offs: list[int] = []
    ans_in_lens: list[int] = []
    ans_out_offs: list[int] = []
    ans_out_lens: list[int] = []
    raw_copies: list[tuple[int, int, int]] = []
    for c_off, entry, u_off, u_len in zip(
        chunk_rel_offs, chunk_entries, out_rel_offs, uncomp_sizes
    ):
        c_len = int(entry) & CHUNK_SIZE_MASK
        if int(entry) & RAW_CHUNK_FLAG:
            raw_copies.append((int(c_off), int(u_off), int(u_len)))
        else:
            ans_in_offs.append(int(c_off))
            ans_in_lens.append(c_len)
            ans_out_offs.append(int(u_off))
            ans_out_lens.append(int(u_len))

    count = len(ans_in_offs)
    raw_src_gpu = (
        torch.tensor([x[0] for x in raw_copies], dtype=torch.int64, device=device)
        if raw_copies
        else None
    )
    raw_dst_gpu = (
        torch.tensor([x[1] for x in raw_copies], dtype=torch.int64, device=device)
        if raw_copies
        else None
    )
    raw_len_gpu = (
        torch.tensor([x[2] for x in raw_copies], dtype=torch.int64, device=device)
        if raw_copies
        else None
    )
    if count == 0:
        return dict(
            count=0,
            raw_copies=raw_copies,
            raw_src_gpu=raw_src_gpu,
            raw_dst_gpu=raw_dst_gpu,
            raw_len_gpu=raw_len_gpu,
        )

    stream = torch.cuda.current_stream(device).cuda_stream
    in_offs_gpu = torch.tensor(ans_in_offs, dtype=torch.int64, device=device)
    ins_gpu = torch.tensor(ans_in_lens, dtype=torch.int64, device=device)
    outs_gpu = torch.tensor(ans_out_lens, dtype=torch.int64, device=device)
    out_offs_gpu = torch.tensor(ans_out_offs, dtype=torch.int64, device=device)
    comp_ptrs = torch.empty(count, dtype=torch.int64, device=device)
    out_ptrs = torch.empty(count, dtype=torch.int64, device=device)
    actual_gpu = torch.empty(count, dtype=torch.int64, device=device)
    status_gpu = torch.empty(count, dtype=torch.int32, device=device)
    tmp_sz = C.c_size_t()
    api["decomp_temp"](
        count, ANS_CHUNK_BYTES, api["dec_opt"], C.byref(tmp_sz), sum(ans_out_lens), stream
    )
    scratch = torch.empty(max(1, tmp_sz.value), dtype=torch.uint8, device=device)
    return dict(
        count=count,
        raw_copies=raw_copies,
        raw_src_gpu=raw_src_gpu,
        raw_dst_gpu=raw_dst_gpu,
        raw_len_gpu=raw_len_gpu,
        in_offs_gpu=in_offs_gpu,
        ins_gpu=ins_gpu,
        outs_gpu=outs_gpu,
        out_offs_gpu=out_offs_gpu,
        comp_ptrs=comp_ptrs,
        out_ptrs=out_ptrs,
        actual_gpu=actual_gpu,
        status_gpu=status_gpu,
        scratch=scratch,
    )


def decode_ans_chunks_batch(
    torch,
    payload_u8,
    chunk_rel_offs: Sequence[int],
    chunk_entries: Sequence[int],
    out_rel_offs: Sequence[int],
    uncomp_sizes: Sequence[int],
    total_out_bytes: int,
    backend_id: int,
    *,
    out_buf=None,
    scratch_buf=None,
    decode_plan: dict[str, Any] | None = None,
):
    """Batch-decode an arbitrary collection of `<= 64 KiB` chunks (across multiple
    plane groups and/or multiple wave documents) into one `uint8` output buffer
    with ZERO implicit host-stream syncs on GPU.
    """
    dev = payload_u8.device
    out = (
        out_buf[:total_out_bytes]
        if (out_buf is not None and out_buf.numel() >= total_out_bytes)
        else torch.empty(total_out_bytes, dtype=torch.uint8, device=dev)
    )
    if total_out_bytes == 0 or not chunk_entries:
        return out

    if backend_id == BackendId.NVCOMP_ANS:
        api = get_nvcomp_ans_api()
        if api is None:
            raise RuntimeError("Stored QKV3 payload requires libnvcomp.so.6 ANS decoder")
        if not getattr(payload_u8, "is_cuda", False):
            raise RuntimeError("NVCOMP_ANS payload must reside on CUDA device for decode")

        if decode_plan is not None:
            count = int(decode_plan["count"])
            if count > 0:
                stream = torch.cuda.current_stream(dev).cuda_stream
                torch.add(
                    decode_plan["in_offs_gpu"],
                    payload_u8.data_ptr(),
                    out=decode_plan["comp_ptrs"],
                )
                torch.add(
                    decode_plan["out_offs_gpu"],
                    out.data_ptr(),
                    out=decode_plan["out_ptrs"],
                )
                api["decompress"](
                    decode_plan["comp_ptrs"].data_ptr(),
                    decode_plan["ins_gpu"].data_ptr(),
                    decode_plan["outs_gpu"].data_ptr(),
                    decode_plan["actual_gpu"].data_ptr(),
                    count,
                    decode_plan["scratch"].data_ptr(),
                    decode_plan["scratch"].numel(),
                    decode_plan["out_ptrs"].data_ptr(),
                    api["dec_opt"],
                    decode_plan["status_gpu"].data_ptr(),
                    stream,
                )
            if decode_plan.get("raw_src_gpu") is not None:
                from lore.core import kv_scatter

                kv_scatter.batched_copy_raw_chunks_cuda(
                    payload_u8,
                    out,
                    decode_plan["raw_src_gpu"],
                    decode_plan["raw_dst_gpu"],
                    decode_plan["raw_len_gpu"],
                    ANS_CHUNK_BYTES,
                )
            return out

        ans_in_offs = []
        ans_in_lens = []
        ans_out_offs = []
        ans_out_lens = []
        raw_copies = []
        for c_off, entry, u_off, u_len in zip(
            chunk_rel_offs, chunk_entries, out_rel_offs, uncomp_sizes
        ):
            c_len = int(entry) & CHUNK_SIZE_MASK
            if int(entry) & RAW_CHUNK_FLAG:
                raw_copies.append((int(c_off), int(u_off), int(u_len)))
            else:
                ans_in_offs.append(int(c_off))
                ans_in_lens.append(c_len)
                ans_out_offs.append(int(u_off))
                ans_out_lens.append(int(u_len))

        if ans_in_offs:
            count = len(ans_in_offs)
            stream = torch.cuda.current_stream(dev).cuda_stream
            # Pack all 4 metadata vectors into a single pinned host tensor and issue
            # ONE async non_blocking H2D copy on the active restore stream (0 syncs).
            meta_cpu = torch.empty((4, count), dtype=torch.int64, pin_memory=True)
            meta_np = meta_cpu.numpy()
            meta_np[0, :] = ans_in_offs
            meta_np[1, :] = ans_in_lens
            meta_np[2, :] = ans_out_lens
            meta_np[3, :] = ans_out_offs
            meta_gpu = torch.empty((4, count), dtype=torch.int64, device=dev)
            meta_gpu.copy_(meta_cpu, non_blocking=True)
            comp_ptrs = meta_gpu[0] + payload_u8.data_ptr()
            ins_gpu = meta_gpu[1]
            outs_gpu = meta_gpu[2]
            out_ptrs = meta_gpu[3] + out.data_ptr()
            actual_gpu = torch.empty(count, dtype=torch.int64, device=dev)
            status_gpu = torch.empty(count, dtype=torch.int32, device=dev)
            tmp_sz = C.c_size_t()
            api["decomp_temp"](
                count,
                ANS_CHUNK_BYTES,
                api["dec_opt"],
                C.byref(tmp_sz),
                sum(ans_out_lens),
                stream,
            )
            need_tmp = max(1, tmp_sz.value)
            scratch = (
                scratch_buf[:need_tmp]
                if (scratch_buf is not None and scratch_buf.numel() >= need_tmp)
                else torch.empty(need_tmp, dtype=torch.uint8, device=dev)
            )
            api["decompress"](
                comp_ptrs.data_ptr(),
                ins_gpu.data_ptr(),
                outs_gpu.data_ptr(),
                actual_gpu.data_ptr(),
                count,
                scratch.data_ptr(),
                scratch.numel(),
                out_ptrs.data_ptr(),
                api["dec_opt"],
                status_gpu.data_ptr(),
                stream,
            )
        if len(raw_copies) > 4:
            from lore.core import kv_scatter

            rc_cpu = torch.empty((3, len(raw_copies)), dtype=torch.int64, pin_memory=True)
            rc_np = rc_cpu.numpy()
            rc_np[0, :] = [x[0] for x in raw_copies]
            rc_np[1, :] = [x[1] for x in raw_copies]
            rc_np[2, :] = [x[2] for x in raw_copies]
            rc_gpu = torch.empty((3, len(raw_copies)), dtype=torch.int64, device=dev)
            rc_gpu.copy_(rc_cpu, non_blocking=True)
            kv_scatter.batched_copy_raw_chunks_cuda(
                payload_u8, out, rc_gpu[0], rc_gpu[1], rc_gpu[2], ANS_CHUNK_BYTES
            )
        else:
            for c_off, u_off, u_len in raw_copies:
                out[u_off : u_off + u_len].copy_(
                    payload_u8[c_off : c_off + u_len], non_blocking=True
                )
        return out

    host_src = np.ascontiguousarray(payload_u8.detach().cpu().numpy(), dtype=np.uint8)
    host_dst = np.empty(total_out_bytes, dtype=np.uint8)
    if backend_id == BackendId.CPU_RANS:
        lib = get_cpu_rans_lib()
        if lib is None:
            raise RuntimeError("CPU rANS shared library unavailable")
        c_offs_np = np.asarray(chunk_rel_offs, dtype=np.uint64)
        entries_np = np.asarray(chunk_entries, dtype=np.uint32)
        u_offs_np = np.asarray(out_rel_offs, dtype=np.uint64)
        u_lens_np = np.asarray(uncomp_sizes, dtype=np.uint32)
        lib.quail_rans_decode_batch(
            host_src.ctypes.data,
            c_offs_np.ctypes.data,
            entries_np.ctypes.data,
            u_offs_np.ctypes.data,
            u_lens_np.ctypes.data,
            host_dst.ctypes.data,
            len(chunk_entries),
        )
    else:
        import zlib

        for c_off, entry, u_off, u_len in zip(
            chunk_rel_offs, chunk_entries, out_rel_offs, uncomp_sizes
        ):
            c_len = int(entry) & CHUNK_SIZE_MASK
            if int(entry) & RAW_CHUNK_FLAG:
                host_dst[u_off : u_off + u_len] = host_src[c_off : c_off + u_len]
            else:
                dec = zlib.decompress(host_src[c_off : c_off + c_len].tobytes())
                host_dst[u_off : u_off + u_len] = np.frombuffer(dec, dtype=np.uint8)
    decoded_t = torch.from_numpy(host_dst)
    if str(dev) != "cpu":
        out.copy_(decoded_t, non_blocking=True)
        return out
    if out_buf is not None and out_buf.numel() >= total_out_bytes:
        out.copy_(decoded_t)
        return out
    return decoded_t


# =============================================================================
# 3. `QKV3` Multi-Plane Self-Describing Container & `QBS2` Branch Wire Format
# =============================================================================

@dataclass(frozen=True)
class PlaneGroupInput:
    """One logical tensor group to pack into a `QKV3` container."""

    kind: int
    tensor: Any
    layer_indices: tuple[int, ...] = ()
    n_tokens: int = 0
    heads: int = 0
    dim: int = 0
    dtype_id: int | None = None
    transform_id: int | None = None
    logical_hint: str | None = None
    flags: int = 0


@dataclass(frozen=True)
class PlaneGroupMeta:
    """Parsed metadata of one `PlaneGroupDesc` inside a `QKV3` payload."""

    kind: int
    dtype_id: int
    transform_id: int
    flags: int
    n_layers: int
    n_tokens: int
    heads: int
    dim: int
    row_elems: int
    uncomp_c_bytes: int
    comp_c_off: int
    raw_r_off: int
    raw_r_bytes: int
    chunk_start: int
    chunk_count: int
    layer_indices: tuple[int, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        if self.kind in (GroupKind.FULL_KV, GroupKind.SLIDING_KV):
            return (self.n_layers, 2, self.n_tokens, self.heads, self.dim)
        if self.kind == GroupKind.GDN_STATE:
            # [L_gdn, H_v, D_v, D_k] where row_elems = H_v * D_v * D_k
            if self.heads > 0 and self.dim > 0 and self.row_elems % (self.heads * self.dim) == 0:
                d_k = self.row_elems // (self.heads * self.dim)
                return (self.n_layers, self.heads, self.dim, d_k)
            return (self.n_layers, self.row_elems)
        if self.kind == GroupKind.CONV_STATE:
            if self.heads > 0 and self.dim > 0 and self.heads * self.dim == self.row_elems:
                return (self.n_layers, self.heads, self.dim)
            return (self.n_layers, self.row_elems)
        # KV_SCALE or generic auxiliary tensor
        if self.n_tokens > 0 and self.heads > 0 and self.dim > 0:
            if self.row_elems == 2 * self.heads * self.dim:
                return (self.n_layers, 2, self.n_tokens, self.heads, self.dim)
        if self.n_layers > 0 and self.n_tokens > 0:
            return (self.n_layers, self.n_tokens, self.row_elems)
        return (self.row_elems,)


@dataclass(frozen=True)
class QKV3Header:
    magic: bytes
    P: int
    num_groups: int
    meta_bytes: int
    backend_id: int
    primary_dtype_id: int
    flags: int
    cid: int
    total_c_bytes: int
    total_r_bytes: int
    total_chunks: int
    sliding_origin: int
    sliding_window: int
    total_layers: int
    primary_heads: int
    primary_dim: int


@dataclass(frozen=True)
class QKV3Meta:
    groups: tuple[PlaneGroupMeta, ...]
    chunk_entries: tuple[int, ...]
    chunk_rel_offs: tuple[int, ...]
    chunk_uncomp_sizes: tuple[int, ...]
    chunk_out_offs: tuple[int, ...]
    total_uncomp_c_bytes: int


def parse_qkv3_header(raw64: bytes) -> QKV3Header:
    (
        magic,
        P,
        num_groups,
        meta_bytes,
        bf_word,
        cid,
        tot_c,
        tot_r,
        tot_chunks,
        s_orig,
        s_win,
        tot_layers,
        p_heads,
        p_dim,
    ) = _QKV3_HDR.unpack_from(raw64, 0)
    if magic != MAGIC3:
        raise ValueError(f"Expected QKV3 magic, got {magic!r}")
    backend_id = bf_word & 0xFF
    primary_dtype_id = (bf_word >> 8) & 0xFF
    flags = (bf_word >> 16) & 0xFFFF
    return QKV3Header(
        magic=magic,
        P=int(P),
        num_groups=int(num_groups),
        meta_bytes=int(meta_bytes),
        backend_id=int(backend_id),
        primary_dtype_id=int(primary_dtype_id),
        flags=int(flags),
        cid=int(cid),
        total_c_bytes=int(tot_c),
        total_r_bytes=int(tot_r),
        total_chunks=int(tot_chunks),
        sliding_origin=int(s_orig),
        sliding_window=int(s_win),
        total_layers=int(tot_layers),
        primary_heads=int(p_heads),
        primary_dim=int(p_dim),
    )


def parse_qkv3_meta(meta_buf: bytes | memoryview, qhdr: QKV3Header) -> QKV3Meta:
    """Parse `PlaneGroupDesc` table, layer map, and chunk-size table on the host (0 GPU sync)."""
    mv = memoryview(meta_buf)
    at = 0
    raw_groups = []
    total_layer_refs = 0
    for _ in range(qhdr.num_groups):
        fields = _GROUP_DESC.unpack_from(mv, at)
        at += _GROUP_DESC.size
        raw_groups.append(fields)
        total_layer_refs += int(fields[4])

    layer_all = (
        struct.unpack_from(f"<{total_layer_refs}H", mv, at)
        if total_layer_refs > 0
        else ()
    )
    at += 2 * total_layer_refs
    if at % 4 != 0:
        at += 4 - (at % 4)
    chunk_entries = (
        struct.unpack_from(f"<{qhdr.total_chunks}I", mv, at)
        if qhdr.total_chunks > 0
        else ()
    )

    groups: list[PlaneGroupMeta] = []
    l_cur = 0
    chunk_rel_offs: list[int] = []
    chunk_uncomp_sizes: list[int] = []
    chunk_out_offs: list[int] = []
    out_cursor = 0

    for fields in raw_groups:
        (
            kind,
            dtype_id,
            transform_id,
            gflags,
            n_layers,
            n_tokens,
            heads,
            dim,
            row_elems,
            uncomp_c_bytes,
            comp_c_off,
            raw_r_off,
            raw_r_bytes,
            chunk_start,
            chunk_count,
        ) = fields
        l_idx = tuple(int(x) for x in layer_all[l_cur : l_cur + n_layers])
        l_cur += n_layers
        groups.append(
            PlaneGroupMeta(
                kind=int(kind),
                dtype_id=int(dtype_id),
                transform_id=int(transform_id),
                flags=int(gflags),
                n_layers=int(n_layers),
                n_tokens=int(n_tokens),
                heads=int(heads),
                dim=int(dim),
                row_elems=int(row_elems),
                uncomp_c_bytes=int(uncomp_c_bytes),
                comp_c_off=int(comp_c_off),
                raw_r_off=int(raw_r_off),
                raw_r_bytes=int(raw_r_bytes),
                chunk_start=int(chunk_start),
                chunk_count=int(chunk_count),
                layer_indices=l_idx,
            )
        )
        c_cursor = int(comp_c_off)
        rem = int(uncomp_c_bytes)
        for c_idx in range(int(chunk_start), int(chunk_start) + int(chunk_count)):
            entry = int(chunk_entries[c_idx])
            c_len = entry & CHUNK_SIZE_MASK
            u_len = min(rem, ANS_CHUNK_BYTES)
            chunk_rel_offs.append(c_cursor)
            chunk_uncomp_sizes.append(u_len)
            chunk_out_offs.append(out_cursor)
            c_cursor += pad16(c_len)
            out_cursor += u_len
            rem -= u_len
        if rem != 0:
            raise ValueError(f"Corrupt QKV3 group uncomp_c_bytes remainder={rem}")

    return QKV3Meta(
        groups=tuple(groups),
        chunk_entries=tuple(int(x) for x in chunk_entries),
        chunk_rel_offs=tuple(chunk_rel_offs),
        chunk_uncomp_sizes=tuple(chunk_uncomp_sizes),
        chunk_out_offs=tuple(chunk_out_offs),
        total_uncomp_c_bytes=out_cursor,
    )


def _tensor_host_bytes(torch, u8_tensor) -> bytes:
    n = int(u8_tensor.numel())
    if n == 0:
        return b""
    return u8_tensor.detach().cpu().numpy().tobytes()


def encode_qkv3_groups(
    torch,
    groups: Sequence[PlaneGroupInput],
    P: int,
    *,
    cid: int = 6,
    raw_only: bool = False,
    fp16_compact: bool | None = None,
    backend_id: int | None = None,
    sliding_origin: int = 0,
    sliding_window: int = 0,
    total_layers: int = 0,
    flags: int = 0,
) -> tuple[bytes, bytes]:
    """Encode one or more typed tensor groups into `(header_64B, payload_bytes)`."""
    if not groups:
        raise ValueError("encode_qkv3_groups requires at least one PlaneGroupInput")

    first_cuda = any(getattr(g.tensor, "is_cuda", False) for g in groups)
    b_id = select_ans_backend(torch, first_cuda, backend_id)

    c_blobs: list[bytes] = []
    r_blobs: list[bytes] = []
    all_chunk_entries: list[int] = []
    all_layer_indices: list[int] = []
    staged_specs: list[tuple[Any, ...]] = []

    for g in groups:
        t_in = g.tensor
        c_u8, r_u8, dt_id, tf_id = split_bitplanes(
            torch,
            t_in,
            g.dtype_id,
            g.transform_id,
            logical_hint=g.logical_hint,
            raw_only=raw_only,
            fp16_compact=fp16_compact,
        )
        c_blob, entries, used_b = encode_ans_chunks(
            torch, c_u8, backend_id=b_id
        )
        b_id = used_b
        r_raw = _tensor_host_bytes(torch, r_u8)
        r_pad = r_raw.ljust(pad16(len(r_raw)), b"\0") if r_raw else b""

        if g.kind in (GroupKind.FULL_KV, GroupKind.SLIDING_KV):
            # Expected shape [L_g, 2, P_g, H_g, D_g]
            n_layers = int(t_in.shape[0])
            n_tokens = int(g.n_tokens or t_in.shape[2])
            heads = int(g.heads or t_in.shape[3])
            dim = int(g.dim or t_in.shape[4])
            row_elems = 2 * heads * dim
        elif g.kind == GroupKind.GDN_STATE:
            n_layers = int(t_in.shape[0])
            n_tokens = 1
            heads = int(g.heads or (t_in.shape[1] if t_in.ndim >= 4 else 0))
            dim = int(g.dim or (t_in.shape[2] if t_in.ndim >= 4 else 0))
            row_elems = int(t_in.numel()) // max(1, n_layers)
        elif g.kind == GroupKind.CONV_STATE:
            n_layers = int(t_in.shape[0])
            n_tokens = 1
            heads = int(g.heads or (t_in.shape[1] if t_in.ndim == 3 else 0))
            dim = int(g.dim or (t_in.shape[2] if t_in.ndim == 3 else 0))
            row_elems = int(t_in.numel()) // max(1, n_layers)
        else:
            n_layers = int(len(g.layer_indices) or (t_in.shape[0] if t_in.ndim >= 2 else 1))
            n_tokens = int(g.n_tokens or (t_in.shape[2] if t_in.ndim == 5 else 1))
            heads = int(g.heads or (t_in.shape[3] if t_in.ndim == 5 else 0))
            dim = int(g.dim or (t_in.shape[4] if t_in.ndim == 5 else 0))
            row_elems = int(t_in.numel()) // max(1, n_layers * max(1, n_tokens))

        l_indices = (
            tuple(int(x) for x in g.layer_indices)
            if g.layer_indices
            else tuple(range(n_layers))
        )
        if len(l_indices) != n_layers:
            raise ValueError(f"layer_indices len {len(l_indices)} != n_layers {n_layers}")

        ch_start = len(all_chunk_entries)
        ch_count = len(entries)
        all_chunk_entries.extend(entries)
        all_layer_indices.extend(l_indices)
        c_blobs.append(c_blob)
        r_blobs.append(r_pad)
        staged_specs.append(
            (
                g.kind,
                dt_id,
                tf_id,
                g.flags,
                n_layers,
                n_tokens,
                heads,
                dim,
                row_elems,
                int(c_u8.numel()),
                len(c_blob),
                len(r_raw),
                len(r_pad),
                ch_start,
                ch_count,
            )
        )

    layer_bytes = (
        struct.pack(f"<{len(all_layer_indices)}H", *all_layer_indices)
        if all_layer_indices
        else b""
    )
    if len(layer_bytes) % 4 != 0:
        layer_bytes += b"\0" * (4 - (len(layer_bytes) % 4))
    chunk_tbl_bytes = (
        struct.pack(f"<{len(all_chunk_entries)}I", *all_chunk_entries)
        if all_chunk_entries
        else b""
    )
    raw_meta_len = (
        len(groups) * _GROUP_DESC.size + len(layer_bytes) + len(chunk_tbl_bytes)
    )
    meta_bytes = pad16(raw_meta_len)

    total_c_bytes = sum(len(b) for b in c_blobs)
    total_r_bytes = sum(len(b) for b in r_blobs)
    c_cursor = meta_bytes
    r_cursor = meta_bytes + total_c_bytes

    desc_parts = []
    for spec in staged_specs:
        (
            kind,
            dt_id,
            tf_id,
            gflags,
            n_layers,
            n_tokens,
            heads,
            dim,
            row_elems,
            uncomp_c,
            comp_c_len,
            raw_r_len,
            raw_r_pad_len,
            ch_start,
            ch_count,
        ) = spec
        desc_parts.append(
            _GROUP_DESC.pack(
                kind,
                dt_id,
                tf_id,
                gflags,
                n_layers,
                n_tokens,
                heads,
                dim,
                row_elems,
                uncomp_c,
                c_cursor,
                r_cursor,
                raw_r_len,
                ch_start,
                ch_count,
            )
        )
        c_cursor += comp_c_len
        r_cursor += raw_r_pad_len

    meta_blob = (b"".join(desc_parts) + layer_bytes + chunk_tbl_bytes).ljust(
        meta_bytes, b"\0"
    )
    payload = meta_blob + b"".join(c_blobs) + b"".join(r_blobs)

    p_dt = staged_specs[0][1]
    p_heads = staged_specs[0][6]
    p_dim = staged_specs[0][7]
    tot_L = total_layers or sum(
        s[4] for s in staged_specs if s[0] in (GroupKind.FULL_KV, GroupKind.SLIDING_KV)
    ) or staged_specs[0][4]
    bf_word = (b_id & 0xFF) | ((p_dt & 0xFF) << 8) | ((flags & 0xFFFF) << 16)
    hdr64 = _QKV3_HDR.pack(
        MAGIC3,
        int(P),
        len(groups),
        meta_bytes,
        bf_word,
        int(cid),
        total_c_bytes,
        total_r_bytes,
        len(all_chunk_entries),
        int(sliding_origin),
        int(sliding_window),
        int(tot_L),
        int(p_heads),
        int(p_dim),
    )
    return hdr64, payload


def decode_qkv3_groups(
    torch,
    payload_u8,
    qhdr: QKV3Header,
    qmeta: QKV3Meta | None = None,
) -> list[tuple[PlaneGroupMeta, Any]]:
    """Decode all `PlaneGroupMeta` tensors in one batched ANS call + plane recombine."""
    if qmeta is None:
        head_bytes = payload_u8[: qhdr.meta_bytes].detach().cpu().numpy().tobytes()
        qmeta = parse_qkv3_meta(head_bytes, qhdr)

    decoded_c = decode_ans_chunks_batch(
        torch,
        payload_u8,
        qmeta.chunk_rel_offs,
        qmeta.chunk_entries,
        qmeta.chunk_out_offs,
        qmeta.chunk_uncomp_sizes,
        qmeta.total_uncomp_c_bytes,
        qhdr.backend_id,
    )

    results: list[tuple[PlaneGroupMeta, Any]] = []
    c_at = 0
    for grp in qmeta.groups:
        c_slice = decoded_c[c_at : c_at + grp.uncomp_c_bytes]
        c_at += grp.uncomp_c_bytes
        r_slice = payload_u8[grp.raw_r_off : grp.raw_r_off + grp.raw_r_bytes]
        tensor = recombine_bitplanes(
            torch, c_slice, r_slice, grp.dtype_id, grp.transform_id, grp.shape
        )
        results.append((grp, tensor))
    return results


def encode_qbs2_segment_wire(
    torch,
    seg_tensor,
    *,
    p_tokens: int,
    dtype_id: int | None = None,
    transform_id: int | None = None,
    logical_hint: str | None = None,
    backend_id: int | None = None,
) -> bytes:
    """Encode one multi-dtype `[C_layers, P_seg, D_row]` branch segment into a
    self-describing `QBS2` wire record with `<= 64 KiB` entropy-gated ANS chunks.
    """
    c_u8, r_u8, dt_id, tf_id = split_bitplanes(
        torch,
        seg_tensor,
        dtype_id,
        transform_id,
        logical_hint=logical_hint,
    )
    c_blob, entries, b_id = encode_ans_chunks(torch, c_u8, backend_id=backend_id)
    r_bytes = _tensor_host_bytes(torch, r_u8)
    row_elems = int(seg_tensor.numel()) // max(1, int(p_tokens))
    hdr = _QBS2_HDR.pack(
        MAGIC_QBS2,
        int(p_tokens),
        len(entries),
        int(dt_id),
        int(tf_id),
        int(b_id),
        0,
        int(row_elems),
        len(r_bytes),
    )
    tbl_raw = struct.pack(f"<{len(entries)}I", *entries) if entries else b""
    hdr_and_tbl = (hdr + tbl_raw).ljust(pad16(len(hdr) + len(tbl_raw)), b"\0")
    return hdr_and_tbl + c_blob + r_bytes


def decode_qbs2_segment_wire(
    torch,
    wire_bytes: bytes | Any,
    shape: Sequence[int],
    *,
    device: str | Any = "cpu",
):
    """Decode a `QBS2` branch segment wire record back to its exact `shape` & dtype."""
    if isinstance(wire_bytes, (bytes, bytearray, memoryview)):
        mv = memoryview(wire_bytes)
        (
            magic,
            p_tok,
            n_chunks,
            dt_id,
            tf_id,
            b_id,
            _flags,
            _row_elems,
            raw_r_len,
        ) = _QBS2_HDR.unpack_from(mv, 0)
        if magic != MAGIC_QBS2:
            raise ValueError(f"Expected QBS2 magic, got {magic!r}")
        entries = (
            struct.unpack_from(f"<{n_chunks}I", mv, _QBS2_HDR.size)
            if n_chunks > 0
            else ()
        )
        wire_u8 = torch.frombuffer(bytearray(mv), dtype=torch.uint8).to(device)
    else:
        wire_u8 = wire_bytes
        head_b = wire_u8[: 24 + 4 * 4096].detach().cpu().numpy().tobytes()
        (
            magic,
            p_tok,
            n_chunks,
            dt_id,
            tf_id,
            b_id,
            _flags,
            _row_elems,
            raw_r_len,
        ) = _QBS2_HDR.unpack_from(head_b, 0)
        if magic != MAGIC_QBS2:
            raise ValueError(f"Expected QBS2 magic, got {magic!r}")
        if 24 + 4 * n_chunks > len(head_b):
            head_b = wire_u8[: 24 + 4 * n_chunks].detach().cpu().numpy().tobytes()
        entries = (
            struct.unpack_from(f"<{n_chunks}I", head_b, _QBS2_HDR.size)
            if n_chunks > 0
            else ()
        )

    del p_tok
    n_elems = int(math.prod(shape))
    elem_b = DTYPE_ELEMENT_BYTES[dt_id]
    if tf_id == TransformId.RAW_BYPASS:
        uncomp_c = 0
    elif tf_id in (TransformId.E8_ROT16, TransformId.E5_HI16, TransformId.E5_PACK8, TransformId.E8_ROT32):
        uncomp_c = n_elems
    elif tf_id == TransformId.E4X2_PAIR:
        uncomp_c = (n_elems * elem_b) // 2
    else:
        uncomp_c = n_elems * elem_b

    c_cursor = pad16(_QBS2_HDR.size + 4 * n_chunks)
    c_offs, u_sizes, u_offs = [], [], []
    rem = uncomp_c
    u_at = 0
    for entry in entries:
        c_len = int(entry) & CHUNK_SIZE_MASK
        u_len = min(rem, ANS_CHUNK_BYTES)
        c_offs.append(c_cursor)
        u_sizes.append(u_len)
        u_offs.append(u_at)
        c_cursor += pad16(c_len)
        u_at += u_len
        rem -= u_len
    decoded_c = decode_ans_chunks_batch(
        torch, wire_u8, c_offs, entries, u_offs, u_sizes, uncomp_c, b_id
    )
    r_slice = wire_u8[c_cursor : c_cursor + raw_r_len]
    return recombine_bitplanes(torch, decoded_c, r_slice, dt_id, tf_id, shape)


# =============================================================================
# 4. Heterogeneous `KVArena` Snapshot, Restore, and Affine Cost-Model Profile
# =============================================================================

def extract_arena_groups(
    torch,
    arena,
    key,
    P: int,
) -> tuple[list[PlaneGroupInput], int, int]:
    """Snapshot all KV & recurrent/conv state groups of `key` from `KVArena`.

    Handles uniform `Qwen3`, sliding+heterogeneous `DiffusionGemma`, and hybrid
    `bf16/fp8` KV + `fp32` `gdn_state` + `bf16` `conv_state` (`Qwen3.5/3.6/3.8`, `LFM2`).
    Returns `(groups, sliding_origin, sliding_window)`.
    """
    dev = arena.k[0].device
    full_rows = arena.capacity_rows(key)[:P].to(dev)
    sliding_layers = getattr(arena, "sliding_layers", frozenset()) or frozenset()
    window = int(getattr(arena, "window", 0) or 0)
    sliding_origin = 0
    sliding_rows = None
    p_slide = 0
    if sliding_layers and getattr(arena, "sliding", None) is not None:
        s_start = int(arena.sliding_start(key))
        # Determine retained sliding origin for length P
        sliding_origin = max(s_start, arena.origin(P))
        rel_start = sliding_origin - s_start
        p_slide = max(0, P - sliding_origin)
        cap_s = arena.capacity_rows_sliding(key)
        sliding_rows = cap_s[rel_start : rel_start + p_slide].to(dev)

    # Group full-attention and sliding-attention layers by (kind, heads, dim)
    full_by_shape: dict[tuple[int, int], list[int]] = {}
    slide_by_shape: dict[tuple[int, int], list[int]] = {}
    for layer_idx, (h, d) in enumerate(arena.shapes):
        if h <= 0 or d <= 0:
            continue  # GDN or short_conv layer keeps state, not KV
        if layer_idx in sliding_layers and sliding_rows is not None:
            slide_by_shape.setdefault((int(h), int(d)), []).append(layer_idx)
        else:
            full_by_shape.setdefault((int(h), int(d)), []).append(layer_idx)

    groups: list[PlaneGroupInput] = []
    kv_dt_id = torch_dtype_to_id(torch, arena.dtype)

    for (h, d), l_idxs in full_by_shape.items():
        kv_t = torch.stack(
            [
                torch.stack(
                    (
                        arena.layer_kv(l)[0].index_select(0, full_rows),
                        arena.layer_kv(l)[1].index_select(0, full_rows),
                    ),
                    dim=0,
                )
                for l in l_idxs
            ],
            dim=0,
        )  # [L_g, 2, P, H, D]
        groups.append(
            PlaneGroupInput(
                kind=GroupKind.FULL_KV,
                tensor=kv_t,
                layer_indices=tuple(l_idxs),
                n_tokens=P,
                heads=h,
                dim=d,
                dtype_id=kv_dt_id,
            )
        )

    if sliding_rows is not None and p_slide > 0:
        for (h, d), l_idxs in slide_by_shape.items():
            kv_s = torch.stack(
                [
                    torch.stack(
                        (
                            arena.layer_kv(l)[0].index_select(0, sliding_rows),
                            arena.layer_kv(l)[1].index_select(0, sliding_rows),
                        ),
                        dim=0,
                    )
                    for l in l_idxs
                ],
                dim=0,
            )  # [L_s, 2, p_slide, H, D]
            groups.append(
                PlaneGroupInput(
                    kind=GroupKind.SLIDING_KV,
                    tensor=kv_s,
                    layer_indices=tuple(l_idxs),
                    n_tokens=p_slide,
                    heads=h,
                    dim=d,
                    dtype_id=kv_dt_id,
                )
            )

    # Snapshot GDN fp32 recurrent state & bf16 conv_state if resident
    if getattr(arena, "num_state_slots", 0) > 0:
        slot = arena.shared_state(key, P)
        if slot is None:
            slot = arena.accounting.slots.get(key)
        if slot is not None:
            if getattr(arena, "gdn_state", None) is not None and arena.gdn_state.numel() > 0:
                gdn_t = arena.gdn_state[slot].contiguous()
                groups.append(
                    PlaneGroupInput(
                        kind=GroupKind.GDN_STATE,
                        tensor=gdn_t,
                        n_tokens=1,
                        heads=int(gdn_t.shape[1]) if gdn_t.ndim >= 4 else 0,
                        dim=int(gdn_t.shape[2]) if gdn_t.ndim >= 4 else 0,
                        dtype_id=torch_dtype_to_id(torch, gdn_t.dtype),
                    )
                )
            if getattr(arena, "conv_state", None) is not None and arena.conv_state.numel() > 0:
                conv_t = arena.conv_state[slot].contiguous()
                groups.append(
                    PlaneGroupInput(
                        kind=GroupKind.CONV_STATE,
                        tensor=conv_t,
                        n_tokens=1,
                        heads=int(conv_t.shape[1]) if conv_t.ndim == 3 else 0,
                        dim=int(conv_t.shape[2]) if conv_t.ndim == 3 else 0,
                        dtype_id=torch_dtype_to_id(torch, conv_t.dtype),
                    )
                )

    return groups, sliding_origin, window


def restore_qkv3_to_arena(
    torch,
    arena,
    key,
    payload_u8,
    qhdr: QKV3Header,
    qmeta: QKV3Meta | None = None,
    *,
    use_fused_triton: bool = True,
) -> int:
    """Restore a `QKV3` multi-plane payload into `arena` for `key` (including sliding
    pools and GDN/conv checkpoint slots), using fused Triton unpack+scatter on CUDA
    whenever eligible.
    """
    dev = arena.k[0].device
    if qmeta is None:
        head_b = payload_u8[: qhdr.meta_bytes].detach().cpu().numpy().tobytes()
        qmeta = parse_qkv3_meta(head_b, qhdr)

    P = qhdr.P
    if qhdr.backend_id == BackendId.NVCOMP_ANS:
        dec_dev = dev if str(dev).startswith("cuda") else torch.device("cuda:0")
        payload_dec = (
            payload_u8
            if getattr(payload_u8, "device", None) == dec_dev
            else payload_u8.to(dec_dev, non_blocking=True)
        )
    else:
        payload_dec = (
            payload_u8
            if getattr(payload_u8, "device", None) == dev
            else payload_u8.to(dev, non_blocking=str(dev).startswith("cuda"))
        )

    decoded_c = decode_ans_chunks_batch(
        torch,
        payload_dec,
        qmeta.chunk_rel_offs,
        qmeta.chunk_entries,
        qmeta.chunk_out_offs,
        qmeta.chunk_uncomp_sizes,
        qmeta.total_uncomp_c_bytes,
        qhdr.backend_id,
    )
    if getattr(decoded_c, "device", None) != dev:
        decoded_c = decoded_c.to(dev, non_blocking=str(dev).startswith("cuda"))
    payload_dev = (
        payload_dec
        if getattr(payload_dec, "device", None) == dev
        else payload_dec.to(dev, non_blocking=str(dev).startswith("cuda"))
    )

    full_rows = arena.capacity_rows(key)[:P].to(dev, non_blocking=True)
    sliding_rows = None
    if getattr(arena, "has_sliding", False):
        # Trim the key's preallocated sliding pages down to the stored window origin
        if hasattr(arena, "trim_window"):
            arena.trim_window(key)
        s_start = int(arena.sliding_start(key))
        rel = max(0, qhdr.sliding_origin - s_start)
        p_slide = max(0, P - max(s_start, qhdr.sliding_origin))
        sliding_rows = arena.capacity_rows_sliding(key)[rel : rel + p_slide].to(
            dev, non_blocking=True
        )

    can_triton = bool(
        use_fused_triton
        and str(dev).startswith("cuda")
        and getattr(torch.cuda, "is_available", lambda: False)()
    )
    scatter_mod = None
    if can_triton:
        try:
            from lore.core import kv_scatter as scatter_mod
        except Exception:
            scatter_mod = None

    c_at = 0
    restored_state = False
    for grp in qmeta.groups:
        c_slice = decoded_c[c_at : c_at + grp.uncomp_c_bytes]
        c_at += grp.uncomp_c_bytes
        r_slice = payload_dev[grp.raw_r_off : grp.raw_r_off + grp.raw_r_bytes]

        if grp.kind in (GroupKind.FULL_KV, GroupKind.SLIDING_KV):
            rows_use = (
                full_rows[: grp.n_tokens]
                if grp.kind == GroupKind.FULL_KV
                else sliding_rows[: grp.n_tokens]
            )
            if (
                scatter_mod is not None
                and hasattr(scatter_mod, "typed_join_scatter_layers")
                and grp.transform_id != TransformId.E5_PACK8
            ):
                k_tensors = [arena.layer_kv(l)[0] for l in grp.layer_indices]
                v_tensors = [arena.layer_kv(l)[1] for l in grp.layer_indices]
                scatter_mod.typed_join_scatter_layers(
                    torch,
                    c_slice,
                    r_slice,
                    rows_use,
                    k_tensors,
                    v_tensors,
                    grp.n_tokens,
                    grp.dtype_id,
                    grp.transform_id,
                )
            else:
                kv_t = recombine_bitplanes(
                    torch, c_slice, r_slice, grp.dtype_id, grp.transform_id, grp.shape
                )
                whole = getattr(arena, "kv_all", None)
                is_1b = kv_t.element_size() == 1
                if (
                    whole is not None
                    and grp.kind == GroupKind.FULL_KV
                    and grp.n_layers == whole.shape[0]
                    and tuple(grp.layer_indices) == tuple(range(whole.shape[0]))
                ):
                    if is_1b:
                        whole.view(torch.uint8).index_copy_(2, rows_use, kv_t.view(torch.uint8))
                    else:
                        whole.index_copy_(2, rows_use, kv_t)
                else:
                    for local_i, phys_l in enumerate(grp.layer_indices):
                        k_dst, v_dst = arena.layer_kv(phys_l)
                        if is_1b:
                            k_dst.view(torch.uint8).index_copy_(0, rows_use, kv_t[local_i, 0].view(torch.uint8))
                            v_dst.view(torch.uint8).index_copy_(0, rows_use, kv_t[local_i, 1].view(torch.uint8))
                        else:
                            k_dst.index_copy_(0, rows_use, kv_t[local_i, 0])
                            v_dst.index_copy_(0, rows_use, kv_t[local_i, 1])
        elif grp.kind == GroupKind.GDN_STATE:
            slot = arena.checkpoint_slot(key)
            if slot is None:
                raise RuntimeError(f"No free GDN checkpoint slot to restore {key!r}")
            st_t = recombine_bitplanes(
                torch, c_slice, r_slice, grp.dtype_id, grp.transform_id, grp.shape
            )
            arena.gdn_state[slot].copy_(st_t.view_as(arena.gdn_state[slot]))
            restored_state = True
        elif grp.kind == GroupKind.CONV_STATE:
            slot = arena.checkpoint_slot(key)
            if slot is None:
                raise RuntimeError(f"No free conv checkpoint slot to restore {key!r}")
            cv_t = recombine_bitplanes(
                torch, c_slice, r_slice, grp.dtype_id, grp.transform_id, grp.shape
            )
            arena.conv_state[slot].copy_(cv_t.view_as(arena.conv_state[slot]))
            restored_state = True

    if restored_state:
        arena.record_checkpoint(key, P)
    return P


EXPECTED_COMPRESSION_RATIO: dict[int, float] = {
    DTypeId.BF16: 1.452,
    DTypeId.FP16: 1.188,
    DTypeId.FP8_E4M3: 1.255,
    DTypeId.FP8_E5M2: 1.445,
    DTypeId.FP32: 1.185,
    DTypeId.INT8: 1.380,
    DTypeId.UE8M0: 2.800,
    DTypeId.NVFP4_PACKED: 1.100,
    DTypeId.INT4_PACKED: 1.000,
    DTypeId.UINT8: 1.000,
}


def estimate_segment_compressed_bytes(
    *,
    num_tokens: int,
    kappa_full_raw: float,
    kappa_sliding_raw: float = 0.0,
    sliding_window: int = 0,
    gdn_state_raw_bytes: int = 0,
    conv_state_raw_bytes: int = 0,
    kv_dtype_id: int = DTypeId.BF16,
    conv_dtype_id: int = DTypeId.BF16,
    include_state: bool = True,
    compressed: bool = True,
) -> int:
    """Affine + sliding-window segment byte estimator `b_v` for planner & Tree-DP:

      b_v = b_state(tau_st) + beta_full(tau_kv) * ell_v + beta_slide(tau_kv) * min(ell_v, W)

    Reduces to `beta * ell_v` for pure full-attention models (`kappa_sliding_raw = 0`,
    `gdn_state_raw_bytes = conv_state_raw_bytes = 0`).
    """
    kv_ratio = EXPECTED_COMPRESSION_RATIO.get(kv_dtype_id, 1.0) if compressed else 1.0
    fp32_ratio = EXPECTED_COMPRESSION_RATIO[DTypeId.FP32] if compressed else 1.0
    conv_ratio = EXPECTED_COMPRESSION_RATIO.get(conv_dtype_id, 1.0) if compressed else 1.0

    win_tokens = (
        min(num_tokens, sliding_window)
        if (sliding_window > 0 and kappa_sliding_raw > 0)
        else num_tokens
    )
    b_full = (kappa_full_raw * num_tokens) / kv_ratio
    b_slide = (kappa_sliding_raw * win_tokens) / kv_ratio
    b_state = 0.0
    if include_state:
        b_state = (gdn_state_raw_bytes / fp32_ratio) + (conv_state_raw_bytes / conv_ratio)
    return int(math.ceil(HEADER_BYTES + b_state + b_full + b_slide))


def model_spec_byte_profile(spec, *, kv_dtype: str | None = None, compressed: bool = True) -> dict[str, Any]:
    """Derive exact `(kappa_full, kappa_sliding, gdn_bytes, conv_bytes, beta_full, b_state)`
    from any Quail `ModelSpec` (`Qwen3`, `Qwen3.5/3.6/3.8`, `DiffusionGemma`, `LFM2`, `d1`).
    """
    dt_name = kv_dtype or getattr(spec, "attention_precision", "bf16") or "bf16"
    kv_dt_id = NAME_TO_DTYPE_ID.get(str(dt_name).lower(), DTypeId.BF16)
    elem_b = (
        0.5
        if kv_dt_id in (DTypeId.NVFP4_PACKED, DTypeId.INT4_PACKED)
        else float(DTYPE_ELEMENT_BYTES[kv_dt_id])
    )
    scale = elem_b / max(float(getattr(spec, "kv_bytes", 2.0) or 2.0), 0.5)
    kappa_full = float(spec.kappa_full) * scale
    kappa_sliding = float(spec.kappa_sliding) * scale
    n_gdn = len(getattr(spec, "gdn_layers", ()))
    n_sconv = len(getattr(spec, "short_conv_layers", ()))
    gdn_bytes = int(n_gdn * int(getattr(spec, "gdn_state_bytes", 0) or 0))
    conv_bytes = int(
        n_gdn * int(getattr(spec, "conv_state_bytes", 0) or 0)
        + n_sconv * int(spec.hidden) * max(0, int(spec.conv_width) - 1) * 2
    )
    kv_ratio = EXPECTED_COMPRESSION_RATIO.get(kv_dt_id, 1.0) if compressed else 1.0
    fp32_ratio = EXPECTED_COMPRESSION_RATIO[DTypeId.FP32] if compressed else 1.0
    bf16_ratio = EXPECTED_COMPRESSION_RATIO[DTypeId.BF16] if compressed else 1.0
    return dict(
        reuses_kv=bool(getattr(spec, "reuses_kv", True)),
        kv_dtype_id=kv_dt_id,
        kv_dtype_name=DTYPE_NAMES[kv_dt_id],
        kappa_full_raw=kappa_full,
        kappa_sliding_raw=kappa_sliding,
        sliding_window=int(getattr(spec, "sliding_window", 0) or 0),
        gdn_state_raw_bytes=gdn_bytes,
        conv_state_raw_bytes=conv_bytes,
        beta_full_compressed=kappa_full / kv_ratio,
        beta_sliding_compressed=kappa_sliding / kv_ratio,
        b_state_compressed=int(math.ceil(gdn_bytes / fp32_ratio + conv_bytes / bf16_ratio)),
    )
