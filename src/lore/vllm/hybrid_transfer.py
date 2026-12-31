"""Bounded shared NVMe -> pinned host -> asynchronous H2D and paged installation."""

from __future__ import annotations

import threading
import time
from queue import Queue

import torch

from lore.vllm.hybrid_io import Payload, read_kv


class Transfer:
    def __init__(self, c):
        self.c = c
        self.stream = torch.cuda.Stream(device=c.device)
        self.lock = threading.Lock()
        self.local = threading.local()
        self.free = Queue()
        l, h, d = c.geometry
        # One largest possible decoder layer or one Cake chunk. Allocation
        # occurs before timing and is independent of total request lengths.
        self.capacity = max(c.fetch_chunk * l, 32768) * 4 * h * d
        num = min(16, (c.host_budget or (2 << 30)) // self.capacity)
        if not num:
            raise ValueError("Pinned budget cannot hold one layer")
        self.host = torch.empty((num, self.capacity), dtype=torch.uint8, pin_memory=True)
        for i in range(num):
            self.free.put((i, None))
        self.gpu = torch.empty(self.capacity, dtype=torch.uint8, device=c.device)
        views = [c.caches[n] for n in c.names]
        self.strides = views[0].stride()
        if self.strides[-1] != 1 or any(
            v.stride() != self.strides or v.dtype != torch.bfloat16 for v in views
        ):
            raise ValueError("Expected equal BF16 cache strides")
        self.ptrs = torch.tensor([v.data_ptr() for v in views], dtype=torch.int64, device=c.device)
        # JIT on a scratch destination. Never modify vLLM's allocated pages.
        tmp = torch.empty((2, 1, c.block, h, d), dtype=torch.bfloat16, device=c.device)
        ptr = torch.tensor([tmp.data_ptr()], dtype=torch.int64, device=c.device)
        self.kernel(
            self.gpu.view(torch.int16),
            torch.arange(c.block, device=c.device),
            ptr,
            tmp.stride(),
            c.block,
            0,
        )

    def kernel(self, gpu, slots, ptrs, strides, width, skip):
        from lore.vllm.connector import _vllm_bf16_scatter_kernel

        _, h, d = self.c.geometry
        _vllm_bf16_scatter_kernel[(2 * len(ptrs), len(slots))](
            gpu,
            slots,
            ptrs,
            width,
            skip,
            *strides[:4],
            h,
            d,
            BLOCK_SIZE=self.c.block,
            H_PAD=1 << (h - 1).bit_length(),
            D_PAD=1 << (d - 1).bit_length(),
        )

    def start(self, hits):
        c = self.c
        self.ranges = []
        self.events = []
        self.files = {}
        self.slots = {}
        pos = torch.arange(c.block, device=c.device)
        for h in hits:
            self.files[h.request] = Payload(
                h.path, c.geometry, h.end, c.fetch_chunk if c.policy == "cake" else 0
            )
            self.slots[h.request] = (c.pages[h.request][:, None] * c.block + pos).flatten()
        self.stream.wait_stream(torch.cuda.current_stream(c.device))

    def read(self, h, lo, hi, first=0, last=None):
        i, ready = self.free.get()
        try:
            if ready is not None:
                ready.synchronize()
            start = time.perf_counter()
            value, calls, count = self.files[h.request].read(
                self.host[i], lo, hi, first, last if last is not None else self.c.geometry[0]
            )
            self.ranges.append((start, time.perf_counter(), calls, count))
            self.local.index = i
            self.local.done = None
            return value
        except BaseException:
            self.free.put((i, None))
            raise

    def release(self, _):
        self.free.put((self.local.index, self.local.done))

    @torch.inference_mode()
    def install(self, h, lo, hi, value, first=0):
        # A trimmed view still refers to contiguous *full* chunks in the original
        # pinned slot. Copy once and let the kernel apply the in-chunk offset.
        c = self.c
        _, heads, dim = c.geometry
        plane = heads * dim
        width = value.stride(1) // plane
        i = self.local.index
        slot = self.host[i]
        skip = (value.data_ptr() - slot.data_ptr()) // (2 * plane)
        n = len(value)
        count = n * 4 * width * plane
        if not (0 <= skip and skip + hi - lo <= width and count <= self.capacity):
            raise ValueError("Invalid offset in pinned slot")
        with self.lock, torch.cuda.device(c.device), torch.cuda.stream(self.stream):
            gpu = self.gpu[:count]
            gpu.copy_(slot[:count], non_blocking=True)
            dma = self.stream.record_event()
            self.local.done = dma
            self.kernel(
                gpu.view(torch.int16),
                self.slots[h.request][lo:hi],
                self.ptrs[first : first + n],
                self.strides,
                width,
                skip,
            )
            event = self.stream.record_event()
            self.events.append(event)
            if c.verify:
                source = read_kv(h.path, c.geometry, lo, hi, first, first + n, pin=False)
                pages = c.pages[h.request][lo // c.block : hi // c.block]
                for layer in range(first, first + n):
                    cache = c.caches[c.names[layer]]
                    actual = cache.index_select(1, pages).flatten(1, 2).cpu()
                    if not torch.equal(
                        actual.view(torch.int16), source[layer - first].view(torch.int16)
                    ):
                        raise RuntimeError(f"Incorrect restored BF16 bits at layer {layer}")
                    c.record["verified_layer_tokens"] += hi - lo
            c.record["loaded_layer_tokens"] += n * (hi - lo)
            c.record["dma_bytes"] += count
        return event

    def restore(self, h, lo, first, last):
        value = self.read(h, lo, h.end, first, last)
        try:
            return self.install(h, lo, h.end, value, first)
        finally:
            self.release(value)

    def fence(self):
        # The scatter stream has the same submission order as events under lock.
        if self.events:
            torch.cuda.current_stream(self.c.device).wait_event(self.events[-1])

    def finish(self):
        for payload in self.files.values():
            payload.close()
        self.files = {}
        self.slots = {}
        total = 0
        stop = 0.0
        for start, end, _, _ in sorted(self.ranges):
            total += max(0.0, end - max(start, stop))
            stop = max(end, stop)
        self.c.record.update(
            read_union_s=total,
            reads=len(self.ranges),
            preadv_calls=sum(r[2] for r in self.ranges),
            fetched_bytes=sum(r[3] for r in self.ranges),
            scatters=len(self.events),
        )

    def shutdown(self):
        self.stream.synchronize()
        for p in getattr(self, "files", {}).values():
            p.close()
