"""Read only selected BF16 cells from a local layer-major QKV1 document."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import torch

from lore.core import kv_store


def verify_lore_scatter(caches, block, slots, lo, hi, length, start, e8):
    """Check actual GPU destinations against byte planes with an independent inverse."""
    blocks = slots.long() // block
    positions = slots.long() % block
    for depth, cache in enumerate(caches):
        view = page_view(cache, block)
        shape = (len(caches), 2, length, *view.shape[3:])
        sl = slice(start, start + slots.numel())
        low = lo.view(shape)[depth, :, sl]
        high = hi.view(shape)[depth, :, sl]
        if e8:
            low, high = (low & 127) | ((high & 1) << 7), (low & 128) | (high >> 1)
        expected = torch.stack((low, high), dim=-1).view(torch.int16).squeeze(-1)
        actual = view[:, blocks, positions].view(torch.int16)
        if not torch.equal(actual, expected):
            raise RuntimeError(f"LORE BF16 verification failed at layer {depth}")


def read_kv(path, geometry, begin, end, first, last, *, pin=True):
    """Return [layers, KV, tokens, heads, dim] without reading the other tokens."""
    layers, heads, dim = geometry
    with open(path, "rb", buffering=0) as f:
        magic, tokens, n, h, d, codec, _ = kv_store.parse_header(f.read(kv_store.HEADER_BYTES))
        stride = heads * dim * 2
        size = kv_store.HEADER_BYTES + 2 * layers * tokens * stride
        if (
            magic != kv_store.MAGIC
            or codec != kv_store.CODECS["bf16"]
            or (n, h, d) != geometry
            or not 0 <= begin < end <= tokens
            or not 0 <= first < last <= layers
            or os.fstat(f.fileno()).st_size != size
        ):
            raise ValueError(f"Invalid raw BF16 QKV1 file, geometry or range: {path}")
        buf = torch.empty(
            (last - first, 2, end - begin, h, d), dtype=torch.bfloat16, pin_memory=pin
        )
        target = memoryview(buf.view(torch.uint8).numpy()).cast("B")
        width = stride * (end - begin)
        for i in range(2 * (last - first)):
            offset = kv_store.HEADER_BYTES + ((2 * first + i) * tokens + begin) * stride
            part = target[i * width : (i + 1) * width]
            while part:
                count = os.preadv(f.fileno(), [part], offset)
                if not count:
                    raise EOFError(f"Short KV read from {path}")
                offset += count
                part = part[count:]
    return buf


def scatter(cache, pages, value):
    """Write whole FlashAttention pages. Tensor strides also cover HND storage."""
    block = cache.shape[2]
    if value.shape != (2, len(pages) * block, *cache.shape[3:]) or cache.dtype != value.dtype:
        raise ValueError("Incompatible KV page layout")
    cache.index_copy_(1, pages, value.view(2, len(pages), *cache.shape[2:]))


def page_view(cache, block):
    """Normalize vLLM's packed [pages, heads, block, 2*dim] or split KV by view."""
    if cache.ndim == 4 and cache.shape[2] == block:
        cache = cache.unflatten(-1, (2, -1)).permute(3, 0, 2, 1, 4)
    if (
        cache.ndim != 5
        or cache.shape[0] != 2
        or cache.shape[2] != block
        or cache.dtype != torch.bfloat16
    ):
        raise ValueError("Expected BF16 FlashAttention KV pages")
    return cache


# Each .cake file is an offline permutation of one uncompressed QKV1 file.
# Chunks are aligned to the document *end*, stored in reverse chunk order.
# Within a chunk the layout is [layer, K/V, token, head, feature].

CAKE_HEADER = struct.Struct("<8s5I")
CAKE_MAGIC = b"CAKEBF01"


def cake_path(path):
    return Path(os.path.realpath(path) + ".cake")


def raw_layout(f):
    header = kv_store.parse_header(f.read(kv_store.HEADER_BYTES))
    magic, tokens, layers, heads, dim, codec, _ = header
    size = kv_store.HEADER_BYTES + 4 * tokens * layers * heads * dim
    if (
        magic != kv_store.MAGIC
        or codec != kv_store.CODECS["bf16"]
        or min(tokens, layers, heads, dim) < 1
        or os.fstat(f.fileno()).st_size != size
    ):
        raise ValueError("Invalid uncompressed QKV1 payload")
    return tokens, (layers, heads, dim)


def pack_cake(path, chunk=128):
    """Reshape offline. No model execution, conversion, or duplicate KV in the runtime."""
    if chunk <= 0:
        raise ValueError("Invalid chunk size")
    dest = cake_path(path)
    tmp = dest.with_suffix(f".cake.{os.getpid()}.tmp")
    with open(path, "rb", buffering=0) as f:
        tokens, (layers, heads, dim) = raw_layout(f)
        raw = np.memmap(
            f,
            mode="r",
            dtype=np.uint16,
            offset=kv_store.HEADER_BYTES,
            shape=(layers, 2, tokens, heads, dim),
        )
        try:
            with tmp.open("wb") as out:
                out.write(CAKE_HEADER.pack(CAKE_MAGIC, tokens, layers, heads, dim, chunk))
                end = tokens // 16 * 16
                for hi in range(end, 0, -chunk):
                    block = np.ascontiguousarray(raw[:, :, max(0, hi - chunk) : hi])
                    out.write(memoryview(block).cast("B"))
                if end < tokens:
                    out.write(memoryview(np.ascontiguousarray(raw[:, :, end:])).cast("B"))
                out.flush()
                os.fsync(out.fileno())
            if tmp.stat().st_size != CAKE_HEADER.size + raw.nbytes:
                raise OSError("Incomplete Cake payload")
            os.replace(tmp, dest)
        finally:
            del raw
            tmp.unlink(missing_ok=True)
    return dest.stat().st_size


def pread_into(fd, target, offset):
    buf = memoryview(target.view(torch.uint8).numpy()).cast("B")
    calls = 0
    while buf:
        count = os.preadv(fd, [buf], offset)
        if not count:
            raise EOFError(f"Short KV read at {offset}")
        calls += 1
        offset += count
        buf = buf[count:]
    return calls


class Payload:
    """One validated descriptor per request, shared with preadv readers."""

    def __init__(self, path, geometry, end, fetch=0):
        self.path = path
        self.fetch = fetch
        self.file = open(cake_path(path) if fetch else path, "rb", buffering=0)  # noqa: SIM115  closed when the scheduler step completes
        try:
            self.fd = self.file.fileno()
            self.dev = os.fstat(self.fd).st_dev
            if fetch:
                magic, tokens, l, h, d, chunk = CAKE_HEADER.unpack(self.file.read(CAKE_HEADER.size))
                actual = l, h, d
                if (
                    magic != CAKE_MAGIC
                    or fetch != chunk
                    or os.fstat(self.fd).st_size != CAKE_HEADER.size + 4 * tokens * l * h * d
                ):
                    raise ValueError("Invalid packed Cake payload")
            else:
                tokens, actual = raw_layout(self.file)
            if tokens // 16 * 16 != end or actual != geometry:
                raise ValueError("Mismatched document extent or geometry")
            self.tokens = tokens
            self.end = end
            self.geometry = geometry
        except BaseException:
            self.file.close()
            raise

    def close(self):
        self.file.close()

    def read(self, slot, lo, hi, first, last):
        layers, heads, dim = self.geometry
        stride = heads * dim * 2
        if not 0 <= lo < hi <= self.tokens or not 0 <= first < last <= layers:
            raise ValueError("Invalid restore interval")
        if self.fetch:
            if (self.end - hi) % self.fetch or hi - lo > self.fetch or first or last != layers:
                raise ValueError("Invalid reverse-chunk alignment")
            full_lo = max(0, hi - self.fetch)
            count = 4 * layers * (hi - full_lo) * heads * dim
            data = slot[:count].view(torch.bfloat16).view(layers, 2, hi - full_lo, heads, dim)
            offset = CAKE_HEADER.size + 4 * layers * (self.end - hi) * heads * dim
            calls = pread_into(self.fd, data, offset)
            return data[:, :, lo - full_lo :], calls, count
        count = 4 * (last - first) * (hi - lo) * heads * dim
        data = slot[:count].view(torch.bfloat16).view(last - first, 2, hi - lo, heads, dim)
        base = kv_store.HEADER_BYTES + 2 * first * self.tokens * stride
        if lo == 0 and hi == self.tokens:
            calls = pread_into(self.fd, data, base)
        else:
            calls = 0
            for i, plane in enumerate(data.flatten(0, 1)):
                calls += pread_into(self.fd, plane, base + (i * self.tokens + lo) * stride)
        return data, calls, count
