"""Seekable BF16E8 for partial LORE restores on a local, striped QKV store."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

TILE = 512


def tile_path(qkv):
    return Path(os.path.realpath(qkv) + ".tiles")


def pack_tiles(t, kv, path):
    """Materialization only. Make each layer × token tile decodable on its own."""
    from lore.core import kv_store

    t0 = time.perf_counter()
    dst = tile_path(path)
    dst.parent.mkdir(exist_ok=True, parents=True)
    layers, _, tokens, heads, dim = kv.shape
    entries = []
    with dst.with_suffix(".tmp-tiles").open("wb") as out:
        for layer in range(layers):
            row = []
            for lo in range(0, tokens, TILE):
                src = kv[layer : layer + 1, :, lo : lo + TILE].contiguous()
                data, ext = kv_store.encode(t, src, "bf16e8")
                pieces = kv_store.piece_table(data)
                if len(data) != sum(ext) or len(data) % 16:
                    raise ValueError("Unaligned BF16E8 tile")
                if lo == 0 and layer == 0:
                    g = t.frombuffer(bytearray(data), dtype=t.uint8).to(kv.device)
                    recovered = kv_store.decode(
                        t, g, kv_store.CODECS["bf16e8"], 1, heads, dim, src.shape[2], ext, pieces
                    )
                    if not t.equal(recovered.view(t.int16), src.view(t.int16)):
                        raise RuntimeError("BF16E8 tile mismatch")
                row.append((out.tell(), ext, pieces))
                out.write(data)
            entries.append(row)
        size = out.tell()
    dst.with_suffix(".tmp-tiles").replace(dst)
    manifest = {
        "tokens": tokens,
        "heads": heads,
        "dim": dim,
        "entries": entries,
        "size": size,
        "pack_s": time.perf_counter() - t0,
        "tile": TILE,
    }
    dst.with_suffix(".tiles.json.tmp").write_text(json.dumps(manifest))
    dst.with_suffix(".tiles.json.tmp").replace(dst.with_suffix(".tiles.json"))


@dataclass
class Layout:
    tokens: int
    heads: int
    dim: int
    entries: list
    size: int
    pack_s: float
    tile: int

    def __post_init__(self):
        cursor = 0
        for row in self.entries:
            if len(row) != (self.tokens + self.tile - 1) // self.tile:
                raise ValueError("Bad layer width")
            for j, (pos, (hi, lo), pieces) in enumerate(row):
                expected = min(self.tile, self.tokens - j * self.tile) * 2 * self.heads * self.dim
                if pos != cursor or not pieces or lo != expected or sum(pieces) > hi:
                    raise ValueError("Bad tile offsets")
                cursor += hi + lo
        if cursor != self.size or not self.entries:
            raise ValueError("Bad tiled length")
        self.layers = len(self.entries)
        self.by_column = [sum(sum(v[1]) for v in col) for col in zip(*self.entries, strict=True)]

    def tail_bytes(self, start, end):
        return sum(self.by_column[start // self.tile : (end + self.tile - 1) // self.tile])

    def interval(self, layer, start, end):
        if not 0 <= start < end <= self.tokens:
            raise ValueError("Invalid partial restore range")
        first = start // self.tile
        group = self.entries[layer][first : (end + self.tile - 1) // self.tile]
        return group[0][0], group[-1][0] + sum(group[-1][1]), first, group


@lru_cache(maxsize=1024)
def layout(qkv):
    dst = tile_path(qkv)
    result = Layout(**json.loads(dst.with_suffix(".tiles.json").read_text()))
    if dst.stat().st_size != result.size:
        raise ValueError("Incomplete tiled store")
    return result


def pread(fd, buf, start):
    filled = 0
    while filled < len(buf):
        n = os.preadv(fd, [buf[filled:]], start + filled)
        if n <= 0:
            raise EOFError("Short compressed tile")
        filled += n


class PartialRestore:
    """Overlap contiguous layer reads with prefix replay. Fence paged writes before use."""

    def __init__(self, runner, block, hub):
        import torch

        from lore.core import kv_store

        model = runner.get_model()
        decoder = getattr(model, "language_model", model).model
        self.names = [layer.self_attn.attn.layer_name for layer in decoder.layers]
        self.runner = runner
        self.block = block
        self.hub = hub
        self.device = runner.device
        self.stream = kv_store.restore_stream(torch, self.device) or torch.cuda.Stream(
            device=self.device
        )
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="lore-tile")
        self.slots = 8
        self.host = [None] * self.slots
        self.dma = [None] * self.slots
        self.gpu = None

    def _read(self, slot, fd, lo, hi):
        import torch

        if self.dma[slot] is not None:
            self.dma[slot].synchronize()
        if self.host[slot] is None or len(self.host[slot]) < hi - lo:
            capacity = 1 << (hi - lo - 1).bit_length()
            self.host[slot] = torch.empty(capacity, dtype=torch.uint8, pin_memory=True)
        buf = self.host[slot][: hi - lo]
        pread(fd, memoryview(buf.numpy()), lo)
        return buf

    def run(self, context, records):
        import torch

        from lore.vllm.hybrid import groups
        from lore.vllm.hybrid_forward import recompute
        from lore.vllm.hybrid_io import page_view

        hub = self.hub
        if hub.kv_strides is None or len(self.names) != len(hub.layer_caches):
            raise RuntimeError("Expected dense paged BF16 attention")
        cuts = {h.request: row for h, row in records}
        stats = hub.partial_stats
        # vLLM may register packed [pages, heads, block, 2*dim] tensors.
        capacity = page_view(hub.layer_caches[0], self.block).shape[1]
        batches = groups([h for h, _ in records], self.block, capacity, 8192)
        current = torch.cuda.current_stream(self.device)
        for hits in batches:
            files, tasks, slots, pending = [], [], {}, {}

            def issue(i, tasks=tasks, pending=pending):
                if i < len(tasks):
                    fd, _, _, _, _, (lo, hi, _, _) = tasks[i]
                    pending[i] = self.pool.submit(self._read, i % self.slots, fd, lo, hi)

            try:
                for h in hits:
                    idx = layout(h.path)
                    row = cuts[h.request]
                    if idx.layers != len(row) or idx.layers != len(self.names):
                        raise ValueError("Layer count mismatch")
                    fd = os.open(tile_path(h.path), os.O_RDONLY)
                    files.append(fd)
                    pages = torch.tensor(h.pages, device=self.device, dtype=torch.long)
                    slots[h.request] = (
                        pages[:, None] * self.block + torch.arange(self.block, device=self.device)
                    ).flatten()
                    for layer, cut in enumerate(row):
                        if cut < h.end:
                            tasks.append((fd, h, layer, idx, cut, idx.interval(layer, cut, h.end)))
                    stats["requests"] += 1
                    stats["staircases"] += int(len(set(row)) > 1)
                    stats["recomputed_layer_tokens"] += sum(k - h.start for k in row)
                    stats["expected_layer_tokens"] += (h.end - h.start) * len(row)
                for i in range(self.slots):
                    issue(i)
                self.stream.wait_stream(current)
                encoded = {}
                recompute(
                    self.runner,
                    context,
                    self.names,
                    self.block,
                    [(h, h.start) for h in hits],
                    cuts,
                    encoded,
                )
                stats["encoded_media"] += len(encoded)
                with torch.cuda.stream(self.stream):
                    for i, (_, h, layer, idx, cut, interval) in enumerate(tasks):
                        blob = pending.pop(i).result()
                        if self.gpu is None or len(self.gpu) < len(blob):
                            self.gpu = torch.empty(len(blob), dtype=torch.uint8, device=self.device)
                        g = self.gpu[: len(blob)]
                        g.copy_(blob, non_blocking=True)
                        self.dma[i % self.slots] = self.stream.record_event()
                        issue(i + self.slots)
                        self._scatter(g, h, layer, idx, cut, interval, slots[h.request])
                        stats["read_bytes"] += len(blob)
                        stats["reads"] += 1
            finally:
                current.wait_stream(self.stream)
                for job in pending.values():
                    job.result()
                for fd in files:
                    os.close(fd)
        if (
            stats["recomputed_layer_tokens"] + stats["loaded_layer_tokens"]
            != stats["expected_layer_tokens"]
        ):
            raise RuntimeError("Incomplete partial KV coverage")

    def _scatter(self, g, hit, layer, idx, cut, interval, slots):
        import torch

        from lore.core import kv_store
        from lore.vllm.connector import _vllm_join_scatter_kernel

        hub = self.hub
        lo, _, first, tiles = interval
        for j, (offset, ext, pieces) in enumerate(tiles, first):
            pos = offset - lo
            low, high = kv_store.decode_planes(torch, g[pos : pos + sum(ext)], ext, pieces)
            origin = j * idx.tile
            width = min(idx.tile, idx.tokens - origin)
            start, end = max(cut, origin), min(hit.end, origin + width)
            dst = slots[start:end]
            skip = start - origin
            _vllm_join_scatter_kernel[(2, len(dst))](
                low,
                high,
                dst,
                hub.layer_ptrs[layer : layer + 1],
                width,
                skip,
                *hub.kv_strides,
                idx.heads,
                idx.dim,
                BLOCK_SIZE=self.block,
                H_PAD=1 << (idx.heads - 1).bit_length(),
                D_PAD=1 << (idx.dim - 1).bit_length(),
                E8=True,
                num_warps=4,
            )
            hub.partial_stats["loaded_layer_tokens"] += len(dst)
            if getattr(hub, "checked_tokens", None) is not None:
                from lore.vllm.hybrid_io import verify_lore_scatter

                verify_lore_scatter(
                    [hub.layer_caches[layer]], self.block, dst, low, high, width, skip, True
                )
                hub.partial_stats["verified_layer_tokens"] += len(dst)
                hub.checked_tokens += len(dst)
