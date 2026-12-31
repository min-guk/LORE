"""Read only selected BF16 cells from a local layer-major QKV1 document."""

from __future__ import annotations

import os

import torch

from lore.core import kv_store


def _header(stream):
    raw = stream.read(kv_store.HEADER_BYTES)
    if len(raw) != kv_store.HEADER_BYTES:
        raise ValueError(f"Truncated KV header in {stream.name}")
    return kv_store.parse_header(raw)


def read_kv(path, geometry, begin, end, first, last, *, pin=True):
    """Return [layers, KV, tokens, heads, dim] without reading the other tokens."""
    layers, heads, dim = geometry
    with open(path, "rb", buffering=0) as f:
        magic, tokens, n, h, d, codec, _ = _header(f)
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


def raw_layout(f):
    header = _header(f)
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

    def __init__(self, path, geometry, end):
        self.path = path
        self.file = open(path, "rb", buffering=0)  # noqa: SIM115  closed when the scheduler step completes
        try:
            self.fd = self.file.fileno()
            self.dev = os.fstat(self.fd).st_dev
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
