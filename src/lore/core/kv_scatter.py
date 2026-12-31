"""One kernel that joins bf16z / bf16e8 byte planes and writes them into paged arena rows.

The unfused restore stacks the low and high byte planes into a bf16 tensor
[L, 2, P, H, D] and then index_copy_s it into the arena: two kernels and two extra
passes over the KV in HBM. This kernel reads both planes once and writes each
token's bf16 row where the arena keeps it.
"""
from typing import Any as _Any
try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only environment without Triton
    class _TritonStub:
        @staticmethod
        def jit(fn=None, **_kwargs):
            if fn is None:
                return lambda f: f
            return fn

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

        @staticmethod
        def next_power_of_2(n: int) -> int:
            return 1 if n <= 1 else 1 << (n - 1).bit_length()

    class _TLStub:
        constexpr = _Any

    triton = _TritonStub()  # type: ignore[assignment]
    tl = _TLStub()  # type: ignore[assignment]


@triton.jit
def _join_scatter(lo_ptr, hi_ptr, rows_ptr, out_ptr, P, out_lk_stride,
                  ROW: tl.constexpr, E8: tl.constexpr = False):
    pid = tl.program_id(0)  # one (layer x K/V, token) pair per program
    lk = pid // P
    p = pid % P
    offs = tl.arange(0, ROW)
    src = pid.to(tl.int64) * ROW + offs
    lo = tl.load(lo_ptr + src).to(tl.uint16)
    hi = tl.load(hi_ptr + src).to(tl.uint16)
    row = tl.load(rows_ptr + p)
    dst = lk.to(tl.int64) * out_lk_stride + row * ROW + offs
    if E8:
        val = (((lo & 0x80) << 8) | (hi << 7) | (lo & 0x7F)).to(tl.int16, bitcast=True)
    else:
        val = (lo | (hi << 8)).to(tl.int16, bitcast=True)
    tl.store(out_ptr + dst, val, mask=row >= 0)


@triton.jit
def _join_scatter_batch(g_ptr, hi_ptr, rows_ptr, lo_off_ptr, hi_off_ptr, tokens_ptr,
                        row_off_ptr, e8_flag_ptr, out_ptr, out_lk_stride, ROW: tl.constexpr,
                        TB: tl.constexpr):
    d = tl.program_id(0)  # document
    lk = tl.program_id(1)  # layer x K/V
    tb = tl.program_id(2)  # block of TB tokens
    P = tl.load(tokens_ptr + d)
    lo_base = tl.load(lo_off_ptr + d)
    hi_base = tl.load(hi_off_ptr + d)
    row_base = tl.load(row_off_ptr + d)
    is_e8 = tl.load(e8_flag_ptr + d) != 0
    t = tb * TB + tl.arange(0, TB)
    keep = t < P
    offs = tl.arange(0, ROW)
    src = (lk.to(tl.int64) * P + t[:, None]) * ROW + offs[None, :]
    mask = keep[:, None]
    lo = tl.load(g_ptr + lo_base + src, mask=mask).to(tl.uint16)
    hi = tl.load(hi_ptr + hi_base + src, mask=mask).to(tl.uint16)
    row = tl.load(rows_ptr + row_base + t, mask=keep, other=0).to(tl.int64)
    dst = lk.to(tl.int64) * out_lk_stride + row[:, None] * ROW + offs[None, :]
    val = tl.where(
        is_e8,
        ((lo & 0x80) << 8) | (hi << 7) | (lo & 0x7F),
        lo | (hi << 8),
    ).to(tl.int16, bitcast=True)
    tl.store(out_ptr + dst, val, mask=mask & (row[:, None] >= 0))


def join_scatter_batch(torch, g, hi, rows, table, whole, max_tokens, e8_flags=None):
    """Join and scatter several documents' planes in one launch.

    Args:
        torch: The torch module.
        g: uint8 buffer holding every document's payload (its low/sm plane inside).
        hi: uint8 buffer holding every document's decoded high/e8 plane.
        rows: int64 arena rows of every document's tokens, concatenated.
        table: int64 [4, D] (or [5, D] with e8_flags in table[4]) on the GPU:
            low-plane offsets into g, high-plane offsets into hi, tokens, and
            offsets into rows, per document.
        whole: The arena's contiguous [L, 2, R, H, D] bf16 tensor.
        max_tokens: The longest document's tokens.
        e8_flags: Optional int64/int32 [D] GPU tensor (1 for E8-ANS, 0 for BP-ANS).
    """
    TB = 4
    L2 = whole.shape[0] * whole.shape[1]
    row = whole.shape[3] * whole.shape[4]
    if e8_flags is None:
        if table.shape[0] >= 5:
            e8_flags = table[4]
        else:
            e8_flags = torch.zeros(table.shape[1], dtype=torch.int64, device=table.device)
    grid = (table.shape[1], L2, triton.cdiv(max_tokens, TB))
    _join_scatter_batch[grid](g, hi, rows, table[0], table[1], table[2], table[3],
                              e8_flags, whole.view(torch.int16), whole.shape[2] * row,
                              ROW=row, TB=TB, num_warps=4)


def join_scatter(torch, lo, hi, rows, whole, P, e8: bool = False):
    """Write planes lo, hi (uint8, [L, 2, P, H, D] order) into whole[:, :, rows].

    Args:
        torch: The torch module.
        lo: Low bytes (BP-ANS) or packed S||M[6:0] bytes (E8-ANS).
        hi: High bytes (BP-ANS) or full 8-bit exponent E[7:0] bytes (E8-ANS).
        rows: int64 arena rows on the GPU, with -1 for read-only tokens.
        whole: The arena's contiguous [L, 2, R, H, D] bf16 tensor.
        P: Tokens.
        e8: True for E8-ANS bit layout, False for legacy BP-ANS (`bf16z`).
    """
    L2 = whole.shape[0] * whole.shape[1]
    row = whole.shape[3] * whole.shape[4]
    out = whole.view(torch.int16)
    _join_scatter[(L2 * P,)](lo, hi, rows, out, P, whole.shape[2] * row, ROW=row,
                             E8=bool(e8), num_warps=4)


# =============================================================================
# Generalized Multi-Dtype & Heterogeneous-Layer Fused Unpack + Paged Scatter
# =============================================================================

@triton.jit
def _typed_scatter_layers_kernel(
    c_ptr,
    r_ptr,
    rows_ptr,
    k_ptrs,
    v_ptrs,
    P,
    total_elems,
    WORK_ITEMS,
    WORK_PAD: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    TRANSFORM: tl.constexpr,
):
    """Fused register inverse bit-plane transform `Phi_tau^-1` + multi-layer paged
    scatter across arbitrary per-layer K/V device pointers (`k_ptrs[l]`, `v_ptrs[l]`).

    Works both when `arena.kv_all` is contiguous AND when layers have heterogeneous
    geometries or separate full/sliding pools (`DiffusionGemma`, `Qwen3.5`, `LFM2`).
    """
    p = tl.program_id(0).to(tl.int64)
    lk = tl.program_id(1).to(tl.int64)
    l = lk // 2
    is_v = (lk % 2) != 0
    row = tl.load(rows_ptr + p).to(tl.int64)
    base_ptr = tl.where(is_v, tl.load(v_ptrs + l), tl.load(k_ptrs + l))

    offs = tl.arange(0, WORK_PAD).to(tl.int64)
    mask = offs < WORK_ITEMS
    src = (lk * P + p) * WORK_ITEMS + offs
    dst = row * WORK_ITEMS + offs

    # TRANSFORM ids match kv_codec.TransformId:
    #   0 = RAW_BYPASS, 1 = DIRECT_ANS8, 2 = E8_ROT16, 3 = E5_HI16,
    #   5 = E8_ROT32,   6 = E4X2_PAIR,   7 = ZIGZAG8
    if TRANSFORM == 6:
        # E4X2_PAIR (`fp8_e4m3fn`): 1 byte `c` + 1 byte `r` -> 2 `fp8` bytes stored as int16
        c = tl.load(c_ptr + src, mask=mask, other=0).to(tl.uint16)
        r = tl.load(r_ptr + src, mask=mask, other=0).to(tl.uint16)
        b0 = (r & 0x80) | ((c & 0xF0) >> 1) | ((r >> 4) & 0x07)
        b1 = ((r & 0x08) << 4) | ((c & 0x0F) << 3) | (r & 0x07)
        pair16 = (b0 | (b1 << 8)).to(tl.int16, bitcast=True)
        dst_p16 = base_ptr.to(tl.pointer_type(tl.int16))
        tl.store(dst_p16 + dst, pair16, mask=mask)
    elif ELEM_BYTES == 1:
        dst_p8 = base_ptr.to(tl.pointer_type(tl.uint8))
        if TRANSFORM == 0:
            val8 = tl.load(r_ptr + src, mask=mask, other=0).to(tl.uint8)
        elif TRANSFORM == 7:
            c = tl.load(c_ptr + src, mask=mask, other=0).to(tl.int32)
            odd = tl.where((c & 1) != 0, 0xFF, 0)
            val8 = ((c >> 1) ^ odd).to(tl.uint8)
        else:
            val8 = tl.load(c_ptr + src, mask=mask, other=0).to(tl.uint8)
        tl.store(dst_p8 + dst, val8, mask=mask)
    elif ELEM_BYTES == 2:
        dst_p16 = base_ptr.to(tl.pointer_type(tl.int16))
        if TRANSFORM == 0:
            r16_ptr = r_ptr.to(tl.pointer_type(tl.int16))
            val16 = tl.load(r16_ptr + src, mask=mask, other=0)
        else:
            c = tl.load(c_ptr + src, mask=mask, other=0).to(tl.uint16)
            r = tl.load(r_ptr + src, mask=mask, other=0).to(tl.uint16)
            if TRANSFORM == 2:
                u16 = ((r & 0x80) << 8) | (c << 7) | (r & 0x7F)
            else:
                u16 = r | (c << 8)
            val16 = u16.to(tl.int16, bitcast=True)
        tl.store(dst_p16 + dst, val16, mask=mask)
    elif ELEM_BYTES == 4:
        dst_p32 = base_ptr.to(tl.pointer_type(tl.int32))
        if TRANSFORM == 0:
            r32_ptr = r_ptr.to(tl.pointer_type(tl.int32))
            val32 = tl.load(r32_ptr + src, mask=mask, other=0)
        else:
            # E8_ROT32: planar [R0, R1, R2] coalesced 1-byte loads + 1-byte `c`
            c = tl.load(c_ptr + src, mask=mask, other=0).to(tl.uint32)
            r0 = tl.load(r_ptr + src, mask=mask, other=0).to(tl.uint32)
            r1 = tl.load(r_ptr + total_elems + src, mask=mask, other=0).to(tl.uint32)
            r2 = tl.load(r_ptr + 2 * total_elems + src, mask=mask, other=0).to(tl.uint32)
            u32 = (
                r0
                | (r1 << 8)
                | ((r2 & 0x7F) << 16)
                | (c << 23)
                | ((r2 & 0x80) << 24)
            )
            val32 = u32.to(tl.int32, bitcast=True)
        tl.store(dst_p32 + dst, val32, mask=mask)


_LAYER_PTR_CACHE: dict[tuple, tuple] = {}
_EMPTY_U8_CACHE: dict[int, object] = {}


def typed_join_scatter_layers(
    torch,
    c_u8,
    r_u8,
    rows,
    k_tensors,
    v_tensors,
    P: int,
    dtype_id: int,
    transform_id: int,
    *,
    k_ptrs_gpu=None,
    v_ptrs_gpu=None,
):
    """Fused multi-dtype plane recombine & paged scatter into `k_tensors`, `v_tensors`."""
    from lore.core.kv_codec import DTYPE_ELEMENT_BYTES, TransformId

    n_layers = len(k_tensors)
    if n_layers == 0 or P <= 0:
        return
    dev = k_tensors[0].device
    elem_bytes = DTYPE_ELEMENT_BYTES[dtype_id]
    row_elems = int(k_tensors[0].shape[-2]) * int(k_tensors[0].shape[-1])
    work_items = row_elems // 2 if transform_id == TransformId.E4X2_PAIR else row_elems
    work_pad = max(16, triton.next_power_of_2(work_items))
    total_elems = n_layers * 2 * P * row_elems

    if k_ptrs_gpu is not None and v_ptrs_gpu is not None:
        k_ptrs, v_ptrs = k_ptrs_gpu, v_ptrs_gpu
    else:
        cache_key = (
            dev.index,
            tuple(int(t.data_ptr()) for t in k_tensors),
            tuple(int(t.data_ptr()) for t in v_tensors),
        )
        cached = _LAYER_PTR_CACHE.get(cache_key)
        if cached is None:
            if len(_LAYER_PTR_CACHE) >= 64:
                _LAYER_PTR_CACHE.clear()
            kp_cpu = torch.empty((2, n_layers), dtype=torch.int64, pin_memory=True)
            kp_cpu[0] = torch.tensor(cache_key[1], dtype=torch.int64)
            kp_cpu[1] = torch.tensor(cache_key[2], dtype=torch.int64)
            kp_gpu = torch.empty((2, n_layers), dtype=torch.int64, device=dev)
            kp_gpu.copy_(kp_cpu, non_blocking=True)
            cached = (kp_gpu[0], kp_gpu[1])
            _LAYER_PTR_CACHE[cache_key] = cached
        k_ptrs, v_ptrs = cached

    dev_idx = -1 if dev.index is None else int(dev.index)
    if c_u8.numel() > 0:
        c_use = c_u8
    else:
        c_use = _EMPTY_U8_CACHE.get(dev_idx)
        if c_use is None:
            c_use = torch.empty(1, dtype=torch.uint8, device=dev)
            _EMPTY_U8_CACHE[dev_idx] = c_use
    if r_u8.numel() > 0:
        r_use = r_u8
    else:
        r_use = _EMPTY_U8_CACHE.get(dev_idx)
        if r_use is None:
            r_use = torch.empty(1, dtype=torch.uint8, device=dev)
            _EMPTY_U8_CACHE[dev_idx] = r_use

    _typed_scatter_layers_kernel[(P, n_layers * 2)](
        c_use,
        r_use,
        rows,
        k_ptrs,
        v_ptrs,
        int(P),
        int(total_elems),
        int(work_items),
        WORK_PAD=work_pad,
        ELEM_BYTES=elem_bytes,
        TRANSFORM=int(transform_id),
        num_warps=4 if work_pad <= 1024 else 8,
    )


@triton.jit
def _typed_split_planes_kernel(
    src_ptr,
    c_ptr,
    r_ptr,
    n_items,
    BLOCK: tl.constexpr,
    TRANSFORM: tl.constexpr,
):
    """Single-pass fused forward bit-plane splitter `Phi_tau(x) -> (C_tau, R_tau)`."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < n_items

    if TRANSFORM == 2:
        # BF16 E8_ROT16: 16-bit load -> 8-bit E[7:0] + 8-bit S||M[6:0]
        p16 = src_ptr.to(tl.pointer_type(tl.uint16))
        w = tl.load(p16 + idx, mask=mask, other=0).to(tl.uint32)
        b0 = w & 0xFF
        b1 = (w >> 8) & 0xFF
        c = (((b1 << 1) | (b0 >> 7)) & 0xFF).to(tl.uint8)
        r = ((b1 & 0x80) | (b0 & 0x7F)).to(tl.uint8)
        tl.store(c_ptr + idx, c, mask=mask)
        tl.store(r_ptr + idx, r, mask=mask)
    elif TRANSFORM == 3:
        # FP16 E5_HI16: 16-bit load -> high byte + low byte
        p16 = src_ptr.to(tl.pointer_type(tl.uint16))
        w = tl.load(p16 + idx, mask=mask, other=0).to(tl.uint32)
        tl.store(c_ptr + idx, ((w >> 8) & 0xFF).to(tl.uint8), mask=mask)
        tl.store(r_ptr + idx, (w & 0xFF).to(tl.uint8), mask=mask)
    elif TRANSFORM == 5:
        # FP32 E8_ROT32: 32-bit load -> 8-bit E[7:0] + 3 planar coalesced R bytes
        p32 = src_ptr.to(tl.pointer_type(tl.uint32))
        w = tl.load(p32 + idx, mask=mask, other=0)
        b0 = (w & 0xFF).to(tl.uint8)
        b1 = ((w >> 8) & 0xFF).to(tl.uint8)
        b2 = (w >> 16) & 0xFF
        b3 = (w >> 24) & 0xFF
        c = (((b3 << 1) | (b2 >> 7)) & 0xFF).to(tl.uint8)
        r2 = ((b3 & 0x80) | (b2 & 0x7F)).to(tl.uint8)
        tl.store(c_ptr + idx, c, mask=mask)
        tl.store(r_ptr + idx, b0, mask=mask)
        tl.store(r_ptr + n_items + idx, b1, mask=mask)
        tl.store(r_ptr + 2 * n_items + idx, r2, mask=mask)
    elif TRANSFORM == 6:
        # FP8_E4M3 E4X2_PAIR: 16-bit paired load -> packed exponent nibbles + S||M nibbles
        p16 = src_ptr.to(tl.pointer_type(tl.uint16))
        w = tl.load(p16 + idx, mask=mask, other=0).to(tl.uint32)
        b0 = w & 0xFF
        b1 = (w >> 8) & 0xFF
        c = (((b0 & 0x78) << 1) | ((b1 & 0x78) >> 3)).to(tl.uint8)
        r = ((b0 & 0x80) | ((b0 & 0x07) << 4) | ((b1 & 0x80) >> 4) | (b1 & 0x07)).to(tl.uint8)
        tl.store(c_ptr + idx, c, mask=mask)
        tl.store(r_ptr + idx, r, mask=mask)
    elif TRANSFORM == 7:
        # INT8 ZIGZAG8: signed 8-bit load -> folded unsigned magnitude
        pi8 = src_ptr.to(tl.pointer_type(tl.int8))
        q = tl.load(pi8 + idx, mask=mask, other=0).to(tl.int32)
        c = (((q << 1) ^ (q >> 7)) & 0xFF).to(tl.uint8)
        tl.store(c_ptr + idx, c, mask=mask)


def typed_split_bitplanes_cuda(
    torch,
    raw_u8,
    transform_id: int,
    *,
    c_out=None,
    r_out=None,
):
    """Single-pass Triton forward plane split on CUDA for transforms {2, 3, 5, 6, 7}."""
    dev = raw_u8.device
    n_bytes = int(raw_u8.numel())
    if transform_id in (2, 3, 6):
        n_items = n_bytes // 2
        c_len, r_len = n_items, n_items
    elif transform_id == 5:
        n_items = n_bytes // 4
        c_len, r_len = n_items, 3 * n_items
    elif transform_id == 7:
        n_items = n_bytes
        c_len, r_len = n_items, 0
    else:
        raise ValueError(f"Unsupported Triton split transform_id={transform_id}")

    c_buf = (
        c_out[:c_len]
        if (c_out is not None and c_out.numel() >= c_len)
        else torch.empty(c_len, dtype=torch.uint8, device=dev)
    )
    if r_len > 0:
        r_buf = (
            r_out[:r_len]
            if (r_out is not None and r_out.numel() >= r_len)
            else torch.empty(r_len, dtype=torch.uint8, device=dev)
        )
        r_kern = r_buf
    else:
        r_buf = torch.empty(0, dtype=torch.uint8, device=dev)
        r_kern = c_buf

    BLOCK = 2048
    grid = (triton.cdiv(n_items, BLOCK),)
    _typed_split_planes_kernel[grid](
        raw_u8,
        c_buf,
        r_kern,
        n_items,
        BLOCK=BLOCK,
        TRANSFORM=int(transform_id),
        num_warps=8,
    )
    return c_buf, r_buf


@triton.jit
def _batched_raw_chunk_copy_kernel(
    src_ptr,
    dst_ptr,
    src_offs_ptr,
    dst_offs_ptr,
    lens_ptr,
    BLOCK: tl.constexpr,
):
    """Copy `num_raw_chunks` entropy-gated raw chunks (<= 64 KiB each) in ONE GPU launch."""
    cid = tl.program_id(0).to(tl.int64)
    bid = tl.program_id(1).to(tl.int64)
    s_off = tl.load(src_offs_ptr + cid).to(tl.int64)
    d_off = tl.load(dst_offs_ptr + cid).to(tl.int64)
    u_len = tl.load(lens_ptr + cid).to(tl.int64)
    offs = bid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < u_len
    val = tl.load(src_ptr + s_off + offs, mask=mask, other=0)
    tl.store(dst_ptr + d_off + offs, val, mask=mask)


def batched_copy_raw_chunks_cuda(
    src_u8,
    dst_u8,
    src_offs_gpu,
    dst_offs_gpu,
    lens_gpu,
    max_chunk_bytes: int = 65536,
):
    """Single-launch GPU gather-copy for all entropy-gated `RAW_CHUNK_FLAG` chunks."""
    n_raw = int(src_offs_gpu.numel())
    if n_raw == 0:
        return
    BLOCK = 2048
    grid = (n_raw, triton.cdiv(max_chunk_bytes, BLOCK))
    _batched_raw_chunk_copy_kernel[grid](
        src_u8,
        dst_u8,
        src_offs_gpu,
        dst_offs_gpu,
        lens_gpu,
        BLOCK=BLOCK,
        num_warps=4,
    )


# ---------------------------------------------------------------- columnar kernels
@triton.jit
def _join_flat_layer_kv(g_ptr, hi_ptr, lo_off_ptr, hi_off_ptr, tokens_ptr,
                        tok_off_ptr, src_tok_off_ptr, rg_tokens_ptr,
                        k_out_ptr, v_out_ptr,
                        ROW: tl.constexpr, ROW_POW2: tl.constexpr,
                        TB: tl.constexpr):
    """Join one layer's bf16z byte planes straight into flat contiguous (K, V).

    Supports both full Row Groups (src_tok_off=0, P=rg_tokens) and sparse
    sub-slices of documents within a Row Group (src_tok_off >= 0, P <= rg_tokens).
    """
    d = tl.program_id(0)       # entry (row group or selected doc slice)
    kv_idx = tl.program_id(1)  # 0 = K, 1 = V
    tb = tl.program_id(2)      # block of TB tokens
    P = tl.load(tokens_ptr + d).to(tl.int64)
    t0 = tb.to(tl.int64) * TB
    if t0 >= P:
        return
    lo_base = tl.load(lo_off_ptr + d).to(tl.int64)
    hi_base = tl.load(hi_off_ptr + d).to(tl.int64)
    tok_base = tl.load(tok_off_ptr + d).to(tl.int64)
    src_tok_base = tl.load(src_tok_off_ptr + d).to(tl.int64)
    rg_P = tl.load(rg_tokens_ptr + d).to(tl.int64)
    t = t0 + tl.arange(0, TB).to(tl.int64)
    keep_t = t < P
    offs = tl.arange(0, ROW_POW2).to(tl.int64)
    keep_c = offs < ROW
    mask = keep_t[:, None] & keep_c[None, :]
    src = (kv_idx.to(tl.int64) * rg_P + src_tok_base + t[:, None]) * ROW + offs[None, :]
    lo = tl.load(g_ptr + lo_base + src, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(hi_ptr + hi_base + src, mask=mask, other=0).to(tl.uint16)
    dst = (tok_base + t[:, None]) * ROW + offs[None, :]
    val = (lo | (hi << 8)).to(tl.int16, bitcast=True)
    if kv_idx == 0:
        tl.store(k_out_ptr + dst, val, mask=mask)
    else:
        tl.store(v_out_ptr + dst, val, mask=mask)


@triton.jit
def _unpack_flat_layer_bf16(g_ptr, byte_off_ptr, tokens_ptr, tok_off_ptr,
                            src_tok_off_ptr, rg_tokens_ptr,
                            k_out_ptr, v_out_ptr,
                            ROW: tl.constexpr, ROW_POW2: tl.constexpr,
                            TB: tl.constexpr):
    """Copy one layer's uncompressed bf16 [2, RG_P, H, D] payloads into flat (K, V)."""
    d = tl.program_id(0)
    kv_idx = tl.program_id(1)
    tb = tl.program_id(2)
    P = tl.load(tokens_ptr + d).to(tl.int64)
    t0 = tb.to(tl.int64) * TB
    if t0 >= P:
        return
    elem_base = tl.load(byte_off_ptr + d).to(tl.int64) // 2
    tok_base = tl.load(tok_off_ptr + d).to(tl.int64)
    src_tok_base = tl.load(src_tok_off_ptr + d).to(tl.int64)
    rg_P = tl.load(rg_tokens_ptr + d).to(tl.int64)
    t = t0 + tl.arange(0, TB).to(tl.int64)
    keep_t = t < P
    offs = tl.arange(0, ROW_POW2).to(tl.int64)
    keep_c = offs < ROW
    mask = keep_t[:, None] & keep_c[None, :]
    src = elem_base + (kv_idx.to(tl.int64) * rg_P + src_tok_base + t[:, None]) * ROW + offs[None, :]
    val = tl.load(g_ptr + src, mask=mask, other=0)
    dst = (tok_base + t[:, None]) * ROW + offs[None, :]
    if kv_idx == 0:
        tl.store(k_out_ptr + dst, val, mask=mask)
    else:
        tl.store(v_out_ptr + dst, val, mask=mask)


@triton.jit
def _broadcast_rope_qkv(base_q_ptr, base_k_ptr, base_v_ptr, cs_ptr, pos_ptr,
                        idx_ptr, q_out_ptr, k_out_ptr, v_out_ptr,
                        S, stride_bq, stride_bk, stride_bv,
                        stride_qo, stride_ko, stride_vo,
                        QH: tl.constexpr, QH_POW2: tl.constexpr,
                        KH: tl.constexpr, KH_POW2: tl.constexpr,
                        HD: tl.constexpr, HALF: tl.constexpr,
                        HAS_IDX: tl.constexpr = False):
    """Apply per-document offset RoPE to pre-normed shared-suffix Layer-0 Q, K and copy V."""
    t = tl.program_id(0).to(tl.int64)
    if HAS_IDX:
        s = tl.load(idx_ptr + t).to(tl.int64)
    else:
        s = t % S
    position = tl.load(pos_ptr + t).to(tl.int64)
    half_offs = tl.arange(0, HALF).to(tl.int64)
    cos = tl.load(cs_ptr + position * HD + half_offs).to(tl.float32)
    sin = tl.load(cs_ptr + position * HD + HALF + half_offs).to(tl.float32)

    q_heads = tl.arange(0, QH_POW2).to(tl.int64)
    q_mask = q_heads[:, None] < QH
    qa_offs = q_heads[:, None] * HD + half_offs[None, :]
    qb_offs = qa_offs + HALF
    qa = tl.load(base_q_ptr + s * stride_bq + qa_offs, mask=q_mask, other=0.0).to(tl.float32)
    qb = tl.load(base_q_ptr + s * stride_bq + qb_offs, mask=q_mask, other=0.0).to(tl.float32)
    tl.store(q_out_ptr + t * stride_qo + qa_offs,
             (qa * cos[None, :] - qb * sin[None, :]).to(q_out_ptr.dtype.element_ty),
             mask=q_mask)
    tl.store(q_out_ptr + t * stride_qo + qb_offs,
             (qb * cos[None, :] + qa * sin[None, :]).to(q_out_ptr.dtype.element_ty),
             mask=q_mask)

    k_heads = tl.arange(0, KH_POW2).to(tl.int64)
    k_mask = k_heads[:, None] < KH
    ka_offs = k_heads[:, None] * HD + half_offs[None, :]
    kb_offs = ka_offs + HALF
    ka = tl.load(base_k_ptr + s * stride_bk + ka_offs, mask=k_mask, other=0.0).to(tl.float32)
    kb = tl.load(base_k_ptr + s * stride_bk + kb_offs, mask=k_mask, other=0.0).to(tl.float32)
    tl.store(k_out_ptr + t * stride_ko + ka_offs,
             (ka * cos[None, :] - kb * sin[None, :]).to(k_out_ptr.dtype.element_ty),
             mask=k_mask)
    tl.store(k_out_ptr + t * stride_ko + kb_offs,
             (kb * cos[None, :] + ka * sin[None, :]).to(k_out_ptr.dtype.element_ty),
             mask=k_mask)

    va = tl.load(base_v_ptr + s * stride_bv + ka_offs, mask=k_mask, other=0.0)
    vb = tl.load(base_v_ptr + s * stride_bv + kb_offs, mask=k_mask, other=0.0)
    tl.store(v_out_ptr + t * stride_vo + ka_offs, va, mask=k_mask)
    tl.store(v_out_ptr + t * stride_vo + kb_offs, vb, mask=k_mask)


@triton.jit
def _join_scatter_layer_kv(g_ptr, hi_ptr, rows_ptr, lo_off_ptr, hi_off_ptr,
                           tokens_ptr, tok_off_ptr, src_tok_off_ptr,
                           rg_tokens_ptr, k_out_ptr, v_out_ptr,
                           ROW: tl.constexpr, ROW_POW2: tl.constexpr,
                           TB: tl.constexpr):
    """Join one layer's bf16z byte planes and scatter directly into paged KVArena rows.

    Zero intermediate dense [L, 2, rg_P, H, D] buffer: writes each selected token's
    reconstructed bf16 row directly to `k_out[rows[tok_off + t]]` and
    `v_out[rows[tok_off + t]]` in one GPU kernel launch per layer.
    """
    d = tl.program_id(0)       # slice entry (doc or contiguous doc run inside RG)
    kv_idx = tl.program_id(1)  # 0 = K, 1 = V
    tb = tl.program_id(2)      # block of TB tokens
    P = tl.load(tokens_ptr + d).to(tl.int64)
    t0 = tb.to(tl.int64) * TB
    if t0 >= P:
        return
    lo_base = tl.load(lo_off_ptr + d).to(tl.int64)
    hi_base = tl.load(hi_off_ptr + d).to(tl.int64)
    tok_base = tl.load(tok_off_ptr + d).to(tl.int64)
    src_tok_base = tl.load(src_tok_off_ptr + d).to(tl.int64)
    rg_P = tl.load(rg_tokens_ptr + d).to(tl.int64)
    t = t0 + tl.arange(0, TB).to(tl.int64)
    keep_t = t < P
    offs = tl.arange(0, ROW_POW2).to(tl.int64)
    keep_c = offs < ROW
    mask = keep_t[:, None] & keep_c[None, :]
    src = (kv_idx.to(tl.int64) * rg_P + src_tok_base + t[:, None]) * ROW + offs[None, :]
    lo = tl.load(g_ptr + lo_base + src, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(hi_ptr + hi_base + src, mask=mask, other=0).to(tl.uint16)
    row = tl.load(rows_ptr + tok_base + t, mask=keep_t, other=0).to(tl.int64)
    dst = row[:, None] * ROW + offs[None, :]
    val = (lo | (hi << 8)).to(tl.int16, bitcast=True)
    if kv_idx == 0:
        tl.store(k_out_ptr + dst, val, mask=mask)
    else:
        tl.store(v_out_ptr + dst, val, mask=mask)


@triton.jit
def _unpack_scatter_layer_bf16(g_ptr, rows_ptr, byte_off_ptr, tokens_ptr,
                               tok_off_ptr, src_tok_off_ptr, rg_tokens_ptr,
                               k_out_ptr, v_out_ptr,
                               ROW: tl.constexpr, ROW_POW2: tl.constexpr,
                               TB: tl.constexpr):
    """Unpack one layer's raw bf16 [2, RG_P, H, D] directly into paged KVArena rows."""
    d = tl.program_id(0)
    kv_idx = tl.program_id(1)
    tb = tl.program_id(2)
    P = tl.load(tokens_ptr + d).to(tl.int64)
    t0 = tb.to(tl.int64) * TB
    if t0 >= P:
        return
    elem_base = tl.load(byte_off_ptr + d).to(tl.int64) // 2
    tok_base = tl.load(tok_off_ptr + d).to(tl.int64)
    src_tok_base = tl.load(src_tok_off_ptr + d).to(tl.int64)
    rg_P = tl.load(rg_tokens_ptr + d).to(tl.int64)
    t = t0 + tl.arange(0, TB).to(tl.int64)
    keep_t = t < P
    offs = tl.arange(0, ROW_POW2).to(tl.int64)
    keep_c = offs < ROW
    mask = keep_t[:, None] & keep_c[None, :]
    src = elem_base + (kv_idx.to(tl.int64) * rg_P + src_tok_base + t[:, None]) * ROW + offs[None, :]
    val = tl.load(g_ptr + src, mask=mask, other=0)
    row = tl.load(rows_ptr + tok_base + t, mask=keep_t, other=0).to(tl.int64)
    dst = row[:, None] * ROW + offs[None, :]
    if kv_idx == 0:
        tl.store(k_out_ptr + dst, val, mask=mask)
    else:
        tl.store(v_out_ptr + dst, val, mask=mask)


def join_scatter_layer_kv(torch, g, hi, rows, table, k_layer, v_layer, max_tokens):
    """Join one layer's bf16z planes directly into paged KVArena `(k_layer, v_layer)` rows.

    Args:
        torch: The torch module.
        g: uint8 GPU buffer holding the layer's compressed payloads (low planes inside).
        hi: uint8 GPU buffer holding the decoded high-byte planes.
        rows: int64 [total_P] GPU arena row indices concatenated across wave docs.
        table: int64 [6, E] on GPU: (lo_off, hi_off, P, tok_off, src_tok_off, rg_P).
        k_layer: Contiguous [R, H, D] bf16 K slice of `KVArena` for one layer.
        v_layer: Contiguous [R, H, D] bf16 V slice of `KVArena` for one layer.
        max_tokens: Maximum slice length P among entries.
    """
    if max_tokens <= 0 or table.shape[1] == 0:
        return
    TB = 4
    row = k_layer.shape[1] * k_layer.shape[2]
    row_pow2 = 1 << (row - 1).bit_length()
    grid = (table.shape[1], 2, triton.cdiv(max_tokens, TB))
    _join_scatter_layer_kv[grid](
        g, hi, rows, table[0], table[1], table[2], table[3], table[4], table[5],
        k_layer.view(torch.int16), v_layer.view(torch.int16),
        ROW=row, ROW_POW2=row_pow2, TB=TB, num_warps=4,
    )


def unpack_scatter_layer_bf16(torch, g, rows, table, k_layer, v_layer, max_tokens):
    """Unpack one layer's raw bf16 payloads directly into paged KVArena rows.

    Args:
        torch: The torch module.
        g: uint8 GPU buffer holding the layer's raw bf16 payloads.
        rows: int64 [total_P] GPU arena row indices concatenated across wave docs.
        table: int64 [5, E] on GPU: (byte_off, P, tok_off, src_tok_off, rg_P).
        k_layer: Contiguous [R, H, D] bf16 K slice of `KVArena` for one layer.
        v_layer: Contiguous [R, H, D] bf16 V slice of `KVArena` for one layer.
        max_tokens: Maximum slice length P among entries.
    """
    if max_tokens <= 0 or table.shape[1] == 0:
        return
    TB = 4
    row = k_layer.shape[1] * k_layer.shape[2]
    row_pow2 = 1 << (row - 1).bit_length()
    grid = (table.shape[1], 2, triton.cdiv(max_tokens, TB))
    _unpack_scatter_layer_bf16[grid](
        g.view(torch.int16), rows, table[0], table[1], table[2], table[3], table[4],
        k_layer.view(torch.int16), v_layer.view(torch.int16),
        ROW=row, ROW_POW2=row_pow2, TB=TB, num_warps=4,
    )


def join_flat_layer_kv(torch, g, hi, table, k_out, v_out, max_tokens):
    """Join one layer's bf16z planes directly into contiguous flat (k_out, v_out).

    Zero paged scatter: writes sequential [total_P, H, D] buffers in one launch.

    Args:
        torch: The torch module.
        g: uint8 GPU buffer holding the layer's coalesced payloads (low planes inside).
        hi: uint8 GPU buffer holding the decoded high-byte planes.
        table: int64 [6, E] on GPU: (lo_off, hi_off, P, tok_off, src_tok_off, rg_P)
            per contiguous token slice (or [4, E] legacy where src_tok_off=0, rg_P=P).
        k_out: Contiguous [total_P, H, D] bf16 tensor.
        v_out: Contiguous [total_P, H, D] bf16 tensor.
        max_tokens: Maximum slice length P among entries.
    """
    if max_tokens <= 0 or table.shape[1] == 0:
        return
    if table.shape[0] == 4:
        zeros = torch.zeros_like(table[2])
        src_tok_off, rg_p = zeros, table[2]
    else:
        src_tok_off, rg_p = table[4], table[5]
    TB = 4
    row = k_out.shape[1] * k_out.shape[2]
    row_pow2 = 1 << (row - 1).bit_length()
    grid = (table.shape[1], 2, triton.cdiv(max_tokens, TB))
    _join_flat_layer_kv[grid](
        g, hi, table[0], table[1], table[2], table[3], src_tok_off, rg_p,
        k_out.view(torch.int16), v_out.view(torch.int16),
        ROW=row, ROW_POW2=row_pow2, TB=TB, num_warps=4)


def unpack_flat_layer_bf16(torch, g, table, k_out, v_out, max_tokens):
    """Unpack one layer's raw bf16 payloads into contiguous flat (k_out, v_out).

    Args:
        torch: The torch module.
        g: uint8 GPU buffer (2-byte aligned) holding coalesced raw bf16 layer payloads.
        table: int64 [5, E] on GPU: (byte_off, P, tok_off, src_tok_off, rg_P)
            per contiguous token slice (or [3, E] legacy where src_tok_off=0, rg_P=P).
        k_out: Contiguous [total_P, H, D] bf16 tensor.
        v_out: Contiguous [total_P, H, D] bf16 tensor.
        max_tokens: Maximum slice length P among entries.
    """
    if max_tokens <= 0 or table.shape[1] == 0:
        return
    if table.shape[0] == 3:
        zeros = torch.zeros_like(table[1])
        src_tok_off, rg_p = zeros, table[1]
    else:
        src_tok_off, rg_p = table[3], table[4]
    TB = 4
    row = k_out.shape[1] * k_out.shape[2]
    row_pow2 = 1 << (row - 1).bit_length()
    grid = (table.shape[1], 2, triton.cdiv(max_tokens, TB))
    _unpack_flat_layer_bf16[grid](
        g.view(torch.int16), table[0], table[1], table[2], src_tok_off, rg_p,
        k_out.view(torch.int16), v_out.view(torch.int16),
        ROW=row, ROW_POW2=row_pow2, TB=TB, num_warps=4)


def broadcast_rope_qkv(torch, base_q, base_k, base_v, cos_sin_cache, positions,
                       num_q_heads, num_kv_heads, head_dim, row_to_base=None):
    """Apply per-document offset RoPE to pre-normed shared Layer-0 Q/K and broadcast V.

    Args:
        torch: The torch module.
        base_q: [U, QH * HD] bf16, already per-head RMS-normed.
        base_k: [U, KH * HD] bf16, already per-head RMS-normed.
        base_v: [U, KH * HD] bf16.
        cos_sin_cache: Rotary [max_pos, HD] cache (cos in [:HD/2], sin in [HD/2:]).
        positions: [N] int64 positions.
        num_q_heads: Query head count QH.
        num_kv_heads: KV head count KH.
        head_dim: Head dimension HD.
        row_to_base: Optional [N] int32/int64 mapping each row t -> row s in base_q;
            when None, row t maps to `t % U` (uniform-length shared template).

    Returns:
        (q_out, k_out, v_out) of shapes ([N, QH*HD], [N, KH*HD], [N, KH*HD]).
    """
    n = int(positions.shape[0])
    s = int(base_q.shape[0])
    qw = num_q_heads * head_dim
    kw = num_kv_heads * head_dim
    q_out = torch.empty((n, qw), dtype=base_q.dtype, device=positions.device)
    k_out = torch.empty((n, kw), dtype=base_k.dtype, device=positions.device)
    v_out = torch.empty((n, kw), dtype=base_v.dtype, device=positions.device)
    qh_pow2 = 1 << (num_q_heads - 1).bit_length()
    kh_pow2 = 1 << (num_kv_heads - 1).bit_length()
    has_idx = row_to_base is not None
    _broadcast_rope_qkv[(n,)](
        base_q, base_k, base_v, cos_sin_cache, positions,
        positions if not has_idx else row_to_base,
        q_out, k_out, v_out, s,
        base_q.stride(0), base_k.stride(0), base_v.stride(0),
        q_out.stride(0), k_out.stride(0), v_out.stride(0),
        QH=num_q_heads, QH_POW2=qh_pow2,
        KH=num_kv_heads, KH_POW2=kh_pow2,
        HD=head_dim, HALF=head_dim // 2,
        HAS_IDX=has_idx)
    return q_out, k_out, v_out
