"""`lore.clore.arena`: Standalone Paged KV Arena (`PageArena` & `KVArena`).

Provides a zero-Quail-dependency paged KV buffer and free-list allocator supporting:
  1. Single-allocation contiguous `kv_all` (`[L, 2, num_pages * page_tokens, H_kv, D]`)
     so:
       - `lore.core.kv_store.KVStore` runs 1-pass `QKV3` / `bf16z` Triton paged scatter
         at 581 GB/s (`Pg`) and sync-free dual-stream `H2P` at 70.5 GB/s;
       - `lore.core.kv_columnar` aliases `FlatPingPongPool` and `HBMLayerSlabCache`
         in-place directly into `arena.kv_all` with **zero `cudaMalloc`**;
       - `lore.core.kv_qcol_paged` runs Async Wave & Continuous Rolling `QCOL2 -> Paged`
         restoration (`QcolPagedWaveController`, `QcolRollingDocSource`);
       - `lore.core.kv_multigpu` runs `CLORE-MG` worker morphing & rolling decode.
  2. Multi-topology heterogeneous models (`sliding_layers` + `gdn_state` / `conv_state`
     checkpoint slots for hybrid GDN `Qwen3.5` and sliding+full `Gemma` models).
  3. Runs identically on both CUDA GPUs and CPU (for deterministic CI testing).
"""

from __future__ import annotations

import heapq
import json
import math
import time
from typing import Any, Callable

import numpy as np
import torch


class PageArena:
    """Pure-Python page free-list, prefix-borrowing, and priority retention accounting."""

    def __init__(self, num_pages: int, page_tokens: int, num_slots: int = 0) -> None:
        self.num_pages = int(num_pages)
        self.page_tokens = int(page_tokens)
        self.num_slots = int(num_slots)
        self.free_slots = list(range(self.num_slots - 1, -1, -1))
        self.slots: dict[Any, int] = {}
        self.slot_tokens: dict[Any, int] = {}
        self.ext_slots: dict[Any, int] = {}
        self.ext_tokens: dict[Any, int] = {}
        self.share_slots: dict[tuple[Any, int], int] = {}
        self.free = list(range(self.num_pages - 1, -1, -1))
        self.owned: dict[Any, list[int]] = {}
        self.borrowed: dict[Any, list[int]] = {}
        self.holds = np.zeros(self.num_pages, dtype=np.int32)
        self.tokens: dict[Any, int] = {}
        self.pinned: set[Any] = set()
        self._retained_sizes: dict[Any, int] = {}
        self._retained_pages = 0
        self.retained: dict[Any, int] = {}
        self._retained_heap: list[Any] = []
        self._retained_versions: dict[Any, int] = {}
        self._retention_version = 0
        self.retention_policy: Any = None
        self.retention_cap_pages: int | None = None

    def pages_needed(self, tokens: int) -> int:
        return -(-int(tokens) // self.page_tokens)

    def alloc(
        self,
        key: Any,
        tokens: int,
        capacity_tokens: int | None = None,
        borrowed: Any = (),
    ) -> list[int] | None:
        if key in self.owned:
            raise KeyError(f"{key!r} already resident")
        cap = tokens if capacity_tokens is None else capacity_tokens
        if cap < tokens:
            raise ValueError("capacity_tokens must cover logical tokens")
        borrowed_list = list(borrowed)
        if len(borrowed_list) * self.page_tokens > tokens:
            raise ValueError("a key cannot borrow past its own tokens")
        need = self.pages_needed(cap) - len(borrowed_list)
        if need > len(self.free):
            return None
        pages = [self.free.pop() for _ in range(need)]
        self.owned[key] = pages
        self.borrowed[key] = borrowed_list
        self.tokens[key] = int(tokens)
        all_p = borrowed_list + pages
        if all_p:
            self.holds[all_p] += 1
        return pages

    def shared_pages(self, parent: Any, shared: int, start: int = 0) -> list[int]:
        if (shared - start) % self.page_tokens or start % self.page_tokens:
            raise ValueError("a borrowed prefix is a whole number of pages")
        if parent not in self.owned:
            raise KeyError(f"borrow parent {parent!r} is not resident")
        if shared > self.tokens[parent]:
            raise ValueError(f"{parent!r} holds fewer tokens than borrowed")
        first = start // self.page_tokens
        return self.table_pages(parent)[first : shared // self.page_tokens]

    def drop_leading(self, key: Any, pages: int) -> int:
        borrowed = self.borrowed[key]
        from_borrowed = min(pages, len(borrowed))
        dropped = borrowed[:from_borrowed] + self.owned[key][: pages - from_borrowed]
        self.borrowed[key] = borrowed[from_borrowed:]
        self.owned[key] = self.owned[key][pages - from_borrowed :]
        return self.release_pages(dropped)

    def table_pages(self, key: Any) -> list[int]:
        return self.borrowed[key] + self.owned[key]

    def borrowed_tokens(self, key: Any) -> int:
        return len(self.borrowed[key]) * self.page_tokens

    def release_pages(self, pages: Any) -> int:
        arr = np.asarray(pages, dtype=np.int64)
        if arr.size == 0:
            return 0
        self.holds[arr] -= 1
        freed = arr[self.holds[arr] == 0]
        self.free.extend(freed.tolist())
        return int(len(freed))

    def alloc_slot(self, key: Any) -> int | None:
        if key not in self.owned:
            raise KeyError(key)
        if key in self.slots:
            return self.slots[key]
        if not self.free_slots:
            return None
        self.slots[key] = self.free_slots.pop()
        return self.slots[key]

    def alloc_extension(self, key: Any) -> int | None:
        if key not in self.owned:
            raise KeyError(key)
        if key in self.ext_slots:
            return self.ext_slots[key]
        if not self.free_slots:
            return None
        self.ext_slots[key] = self.free_slots.pop()
        return self.ext_slots[key]

    def alloc_share(self, key: Any, tokens: int) -> int | None:
        if key not in self.owned:
            raise KeyError(key)
        point = (key, tokens)
        if point in self.share_slots:
            return self.share_slots[point]
        if not self.free_slots:
            return None
        self.share_slots[point] = self.free_slots.pop()
        return self.share_slots[point]

    def drop_extension(self, key: Any) -> None:
        slot = self.ext_slots.pop(key, None)
        self.ext_tokens.pop(key, None)
        if slot is not None:
            self.free_slots.append(slot)

    def free_key(self, key: Any) -> int:
        slot = self.slots.pop(key, None)
        self.slot_tokens.pop(key, None)
        self.drop_extension(key)
        for point in [p for p in self.share_slots if p[0] == key]:
            self.free_slots.append(self.share_slots.pop(point))
        if slot is not None:
            self.free_slots.append(slot)
        pages = self.owned.pop(key)
        borrowed = self.borrowed.pop(key)
        self.tokens.pop(key)
        self.pinned.discard(key)
        self._forget_retained(key)
        return self.release_pages(borrowed + pages)

    def pin(self, key: Any) -> None:
        if key not in self.owned:
            raise KeyError(key)
        self._forget_retained(key)
        self.pinned.add(key)

    def _forget_retained(self, key: Any) -> None:
        self._retained_pages -= self._retained_sizes.pop(key, 0)
        self.retained.pop(key, None)
        self._retained_versions.pop(key, None)

    def retain(self, key: Any, priority: Any = None) -> None:
        if key not in self.owned:
            raise KeyError(key)
        self.pinned.discard(key)
        prefix_tokens = self.tokens[key]
        self._forget_retained(key)
        tpages = self.table_pages(key)
        pages = int((self.holds[tpages] == 1).sum()) if tpages else 0
        self.retained[key] = prefix_tokens
        self._retained_sizes[key] = pages
        self._retained_pages += pages
        self._retention_version += 1
        version = self._retention_version
        self._retained_versions[key] = version
        if priority is None:
            priority = (
                self.retention_policy.priority(key, prefix_tokens, max(1, pages))
                if self.retention_policy
                else (prefix_tokens / max(1, pages),)
            )
        heapq.heappush(self._retained_heap, (priority, version, key, pages, prefix_tokens))

    def configure_retention(self, policy: Any, cap_pages: int) -> None:
        if not 0 <= cap_pages <= self.num_pages:
            raise ValueError("retention capacity must fit inside the arena")
        self.retention_policy = policy
        self.retention_cap_pages = cap_pages
        keys = list(self.retained)
        self._retained_heap.clear()
        for key in keys:
            self.retain(key)

    def pop_retained_victim(self, keep: Any = frozenset()) -> tuple[Any, int, int] | None:
        passed = []
        victim = None
        while self._retained_heap:
            entry = heapq.heappop(self._retained_heap)
            _, version, key, pages, prefix_tokens = entry
            if self._retained_versions.get(key) != version:
                continue
            if key in keep:
                passed.append(entry)
                continue
            self._forget_retained(key)
            victim = (key, pages, prefix_tokens)
            break
        for entry in passed:
            heapq.heappush(self._retained_heap, entry)
        return victim

    def rewind(self, key: Any, tokens: int) -> int:
        if key not in self.owned:
            raise KeyError(key)
        borrowed = self.borrowed_tokens(key)
        capacity = borrowed + len(self.owned[key]) * self.page_tokens
        if tokens < borrowed or tokens > capacity:
            raise ValueError("rewind tokens leave the resident capacity")
        keep = self.pages_needed(tokens) - len(self.borrowed[key])
        released = self.owned[key][keep:]
        self.owned[key] = self.owned[key][:keep]
        self.tokens[key] = tokens
        freed = self.release_pages(released)
        if key in self.retained:
            self.retain(key)
        return freed

    def grow(self, key: Any, capacity_tokens: int) -> int | None:
        if key not in self.owned:
            raise KeyError(key)
        need = self.pages_needed(capacity_tokens) - len(self.borrowed[key]) - len(self.owned[key])
        if need <= 0:
            return 0
        if need > len(self.free):
            return None
        added = [self.free.pop() for _ in range(need)]
        self.owned[key].extend(added)
        self.holds[added] += 1
        return need

    def grow_pages(self, keys: list[Any]) -> list[int] | None:
        if len(keys) > len(self.free):
            return None
        added = self.free[len(self.free) - len(keys) :][::-1]
        del self.free[len(self.free) - len(keys) :]
        for key, page in zip(keys, added):
            self.owned[key].append(page)
        if added:
            self.holds[added] += 1
        return added

    def row_indices(self, key: Any, tokens: int | None = None) -> list[int]:
        rows: list[int] = []
        left = self.tokens[key] if tokens is None else tokens
        for p in self.table_pages(key):
            take = min(left, self.page_tokens)
            base = p * self.page_tokens
            rows.extend(range(base, base + take))
            left -= take
        return rows

    @property
    def free_pages(self) -> int:
        return len(self.free)

    @property
    def resident_tokens(self) -> int:
        return sum(self.tokens.values())

    @property
    def retained_pages(self) -> int:
        return self._retained_pages

    @property
    def retained_prefix_tokens(self) -> int:
        return sum(self.tokens[key] for key in self.retained)


class KVArena:
    """Standalone GPU/CPU paged KV arena backing LORE `KVStore`, `QcolPagedWaveController`,
    `FlatPingPongPool` zero-`cudaMalloc` aliasing, and `CLORE-MG`.
    """

    def __init__(
        self,
        num_layers: int,
        num_pages: int,
        page_tokens: int,
        num_kv_heads: int,
        d_head: int,
        dtype: torch.dtype | None = None,
        device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
        layer_kv: Any = None,
        sliding_layers: Any = (),
        sliding_window: int = 0,
        num_sliding_pages: int = 0,
        num_state_slots: int = 0,
        gdn_state_shape: tuple[int, ...] | None = None,
        conv_state_shape: tuple[int, ...] | None = None,
        evict_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.torch = torch
        self.dtype = dtype or torch.bfloat16
        self.device = torch.device(device)
        self.pinned = self.device.type == "cuda"
        self._evict_callback = evict_callback

        shapes = (
            [(int(num_kv_heads), int(d_head))] * int(num_layers)
            if layer_kv is None
            else [tuple(shape) for shape in layer_kv]
        )
        if len(shapes) != num_layers:
            raise ValueError(f"layer_kv names {len(shapes)} layers, the arena has {num_layers}")
        self.shapes = shapes
        self.sliding_layers = frozenset(sliding_layers) if sliding_window else frozenset()
        self.window = int(sliding_window) if self.sliding_layers else 0
        if self.sliding_layers and num_sliding_pages <= 0:
            raise ValueError("sliding layers need a sliding pool")
        if num_state_slots and not (gdn_state_shape and conv_state_shape):
            raise ValueError("checkpoint slots need the state shapes")
        self.gdn_state_shape = gdn_state_shape
        self.conv_state_shape = conv_state_shape
        self._build(int(num_pages), int(page_tokens), int(num_sliding_pages), int(num_state_slots))
        self.reset_stats()
        self.trace_files: list[tuple[str, Any]] = []

    @classmethod
    def from_gb(
        cls,
        arena_gb: float,
        *,
        num_layers: int,
        num_kv_heads: int,
        d_head: int,
        page_tokens: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
        min_pages: int = 16,
    ) -> "KVArena":
        """Construct a `KVArena` sized to `arena_gb` GiB."""
        elem_b = torch.empty((), dtype=dtype).element_size()
        bytes_per_page = max(1, int(num_layers) * 2 * int(page_tokens) * int(num_kv_heads) * int(d_head) * elem_b)
        num_pages = max(min_pages, int((float(arena_gb) * (1 << 30)) // bytes_per_page))
        return cls(
            num_layers=num_layers,
            num_pages=num_pages,
            page_tokens=page_tokens,
            num_kv_heads=num_kv_heads,
            d_head=d_head,
            dtype=dtype,
            device=device,
        )

    def _build(
        self,
        num_pages: int,
        page_tokens: int,
        num_sliding_pages: int,
        num_state_slots: int = 0,
    ) -> None:
        self.accounting = PageArena(num_pages, page_tokens, num_state_slots)
        self.sliding = PageArena(num_sliding_pages, page_tokens) if self.sliding_layers else None
        shapes = [
            (
                (num_sliding_pages if layer in self.sliding_layers else num_pages) * page_tokens,
                heads,
                dim,
            )
            for layer, (heads, dim) in enumerate(self.shapes)
        ]
        sizes = [math.prod(shape) for shape in shapes]
        storage = torch.empty(2 * sum(sizes), dtype=self.dtype, device=self.device)
        if storage.device.type == "cuda" and storage.device.index is not None:
            self.device = storage.device
        parts = storage.split([size for size in sizes for _ in range(2)])
        self.k = [part.view(shape) for part, shape in zip(parts[::2], shapes)]
        self.v = [part.view(shape) for part, shape in zip(parts[1::2], shapes)]
        self.kv_all = (
            storage.view(len(shapes), 2, *shapes[0]) if len(set(shapes)) == 1 else None
        )
        self.gdn_state = self.gdn_state_rows = self.conv_state = None
        if num_state_slots and self.gdn_state_shape and self.conv_state_shape:
            self.gdn_state_rows = torch.zeros(
                (num_state_slots + 1, *self.gdn_state_shape),
                dtype=torch.float32,
                device=self.device,
            )
            self.gdn_state = self.gdn_state_rows[1:]
            self.conv_state = torch.zeros(
                (num_state_slots, *self.conv_state_shape),
                dtype=self.dtype,
                device=self.device,
            )
        self._rows: dict[Any, torch.Tensor] = {}
        self._capacity_rows: dict[Any, torch.Tensor] = {}
        self._stale_rows: set[Any] = set()
        self._sliding_rows: dict[Any, torch.Tensor] = {}
        self._base: dict[Any, int] = {}
        self._sliding_start: dict[Any, int] = {}
        self._holds: dict[Any, int] = {}
        self._reading: dict[Any, int] = {}
        self._deferred: set[Any] = set()
        self._window_floor: dict[Any, int] = {}
        self._trimmed: set[Any] = set()

    def resize(
        self,
        num_pages: int,
        num_sliding_pages: int = 0,
        *,
        free_resident: bool = False,
        num_state_slots: int = 0,
    ) -> None:
        if free_resident:
            self.drop_holds()
            for key in self.resident_keys():
                self.free_key(key)
        if self.accounting.owned:
            raise RuntimeError("the arena holds keys; free them before resizing")
        if (num_pages, num_sliding_pages, num_state_slots) == (
            self.num_pages,
            self.num_sliding_pages,
            self.num_state_slots,
        ):
            return
        pt = self.page_tokens
        self.k = []
        self.v = []
        self.kv_all = None
        self.gdn_state = self.gdn_state_rows = self.conv_state = None
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        self._build(num_pages, pt, num_sliding_pages, num_state_slots)

    @property
    def num_state_slots(self) -> int:
        return self.accounting.num_slots

    def checkpoint_slot(self, key: Any) -> int | None:
        slot = self.accounting.alloc_slot(key)
        if slot is None:
            self._evict_until(lambda: bool(self.accounting.free_slots))
            slot = self.accounting.alloc_slot(key)
        return slot

    def has_checkpoint(self, key: Any) -> bool:
        return key in self.accounting.slots

    def extension_slot(self, key: Any) -> int | None:
        slot = self.accounting.alloc_extension(key)
        if slot is None:
            self._evict_until(lambda: bool(self.accounting.free_slots))
            slot = self.accounting.alloc_extension(key)
        return slot

    def share_slot(self, key: Any, tokens: int) -> int | None:
        slot = self.accounting.alloc_share(key, tokens)
        if slot is None:
            self._evict_until(lambda: bool(self.accounting.free_slots))
            slot = self.accounting.alloc_share(key, tokens)
        return slot

    def shared_state(self, key: Any, tokens: int) -> int | None:
        slot = self.accounting.share_slots.get((key, tokens))
        if slot is None and self.accounting.slot_tokens.get(key) == tokens:
            slot = self.accounting.slots.get(key)
        return slot

    def record_extension(self, key: Any, tokens: int) -> None:
        self.accounting.ext_tokens[key] = tokens

    def extension(self, key: Any) -> tuple[int, int] | None:
        slot = self.accounting.ext_slots.get(key)
        tokens = self.accounting.ext_tokens.get(key)
        return None if slot is None or tokens is None else (slot, tokens)

    def record_checkpoint(self, key: Any, tokens: int) -> None:
        self.accounting.slot_tokens[key] = tokens

    def checkpoint_tokens(self, key: Any) -> int:
        return self.accounting.slot_tokens.get(key, 0)

    def reset_stats(self) -> None:
        self.memory_trace_started = time.perf_counter()
        self.evicted_keys = 0
        self.evicted_pages = 0
        self.evicted_prefix_tokens = 0
        self.memory_trace: list[Any] = []
        self.events: list[Any] = []

    def write_trace_files(self) -> None:
        for path, payload in self.trace_files:
            with open(path, "w") as f:
                f.write(json.dumps(payload))
        self.trace_files = []

    def log_event(self, kind: str, **detail: Any) -> None:
        self.events.append((round(time.perf_counter(), 4), kind, detail))

    @property
    def has_sliding(self) -> bool:
        return self.sliding is not None

    def origin(self, base_tokens: int) -> int:
        if not self.window or base_tokens <= self.window:
            return 0
        return (base_tokens - self.window) // self.page_tokens * self.page_tokens

    def sliding_start(self, key: Any) -> int:
        return self._sliding_start[key]

    def keep_window(self, key: Any, shared: int) -> None:
        row = self.origin(shared)
        self._window_floor[key] = min(self._window_floor.get(key, row), row)

    def trim_window(self, key: Any) -> int:
        if self.sliding is None:
            return 0
        self._trimmed.add(key)
        origin = min(self.origin(self._base[key]), self._window_floor.get(key, self._base[key]))
        start = self._sliding_start[key]
        if origin <= start:
            return 0
        before = self.free_pages
        drop = (origin - start) // self.page_tokens
        self.sliding.drop_leading(key, drop)
        self.sliding.tokens[key] -= origin - start
        self._sliding_start[key] = origin
        self._refresh_rows(key)
        return self.free_pages - before

    def _lift_floor(self, key: Any) -> None:
        if self._window_floor.pop(key, None) is not None and key in self._trimmed:
            self.trim_window(key)

    def _borrow_plan(self, borrow: tuple[Any, int] | None) -> tuple[list[int], list[int], int]:
        if borrow is None:
            return [], [], 0
        parent, shared = borrow
        borrowed = self.accounting.shared_pages(parent, shared)
        if self.sliding is None:
            return borrowed, [], 0
        start = self.origin(shared)
        parent_start = self._sliding_start[parent]
        if parent_start > start:
            raise ValueError(
                f"{parent!r} trimmed its window past row {start}; a child sharing {shared} tokens needs it"
            )
        borrowed_s = self.sliding.shared_pages(parent, shared - parent_start, start - parent_start)
        return borrowed, borrowed_s, start

    def can_borrow(self, parent: Any, shared: int) -> bool:
        if parent not in self.accounting.owned or shared > self.accounting.tokens[parent]:
            return False
        if self.sliding is None:
            return True
        return self._sliding_start[parent] <= self.origin(shared)

    def _page_rows(self, arena: PageArena, key: Any, tokens: int) -> torch.Tensor:
        pages = np.asarray(arena.table_pages(key), dtype=np.int64)
        if pages.size == 0 or tokens <= 0:
            return torch.empty((0,), dtype=torch.int64)
        rows = pages[:, None] * self.page_tokens + np.arange(self.page_tokens, dtype=np.int64)
        return torch.from_numpy(rows.reshape(-1)[:tokens].copy())

    def _refresh_rows(self, key: Any, logical_tokens: int | None = None) -> None:
        self._stale_rows.discard(key)
        logical = self.accounting.tokens[key] if logical_tokens is None else logical_tokens
        capacity = len(self.accounting.table_pages(key)) * self.page_tokens
        cap = self._capacity_rows.get(key)
        if cap is None or cap.numel() != capacity:
            cap = self._page_rows(self.accounting, key, capacity)
        self._capacity_rows[key] = cap
        self._rows[key] = cap[:logical]
        if self.sliding is not None:
            capacity_s = len(self.sliding.table_pages(key)) * self.page_tokens
            self._sliding_rows[key] = self._page_rows(self.sliding, key, capacity_s)

    def alloc(
        self,
        key: Any,
        tokens: int,
        capacity_tokens: int | None = None,
        base_tokens: int | None = None,
        sliding_tokens: int | None = None,
        borrow: tuple[Any, int] | None = None,
    ) -> list[int] | None:
        capacity = tokens if capacity_tokens is None else capacity_tokens
        borrowed, borrowed_s, start_s = self._borrow_plan(borrow)
        pages = self.accounting.alloc(key, tokens, capacity, borrowed=borrowed)
        if pages is None:
            return None
        if self.sliding is not None:
            want = capacity if sliding_tokens is None else sliding_tokens
            got = self.sliding.alloc(key, min(tokens, want) - start_s, want - start_s, borrowed=borrowed_s)
            if got is None:
                self.accounting.free_key(key)
                return None
        self._base[key] = tokens if base_tokens is None else base_tokens
        self._sliding_start[key] = start_s
        self._refresh_rows(key, tokens)
        return pages

    def pin(self, key: Any) -> None:
        self.accounting.pin(key)

    def retain(self, key: Any, tokens: int, priority: Any = None) -> int:
        if self.sliding is not None and tokens < self._base[key]:
            raise ValueError(
                f"{key!r}: rewinding to {tokens} tokens drops rows of sliding window anchored at {self._base[key]}"
            )
        self.accounting.rewind(key, tokens)
        if self.sliding is not None:
            self.sliding.rewind(key, tokens - self._sliding_start[key])
        self._refresh_rows(key, tokens)
        self.accounting.drop_extension(key)
        self.accounting.retain(key, priority)
        cap = self.accounting.retention_cap_pages
        before = self.free_pages
        if cap is not None:
            self.evict_retained(max(0, self.accounting.retained_pages - cap))
        return self.free_pages - before

    def evict_retained(self, pages_needed: int) -> tuple[Any, ...]:
        start = self.free_pages
        return self._evict_until(lambda: self.free_pages - start >= pages_needed)

    def _evict_until(self, satisfied: Callable[[], bool]) -> tuple[Any, ...]:
        keys = []
        keep = set(self._holds) | set(self._reading)
        while not satisfied():
            victim = self.accounting.pop_retained_victim(keep=keep)
            if victim is None:
                break
            keys.append(victim[0])
            self.evict_key(victim[0])
        return tuple(keys)

    def _evict_for_pages(self, need: int, need_sliding: int) -> None:
        self._evict_until(
            lambda: (
                self.accounting.free_pages >= need
                and (self.sliding is None or self.sliding.free_pages >= need_sliding)
            )
        )

    def evict_key(self, key: Any) -> int:
        prefix_tokens = self.accounting.tokens[key]
        pages = self.free_key(key)
        self.log_event("evict", pages=pages, tokens=prefix_tokens)
        self.evicted_keys += 1
        self.evicted_pages += pages
        self.evicted_prefix_tokens += prefix_tokens
        if self._evict_callback is not None and isinstance(key, tuple) and len(key) == 2:
            self._evict_callback({"kind": "evict", "key": key, "tokens": int(prefix_tokens)})
        return pages

    def activate(
        self,
        key: Any,
        tokens: int,
        capacity_tokens: int | None = None,
        base_tokens: int | None = None,
        borrow: tuple[Any, int] | None = None,
    ) -> list[int] | None:
        capacity = tokens if capacity_tokens is None else capacity_tokens
        if key in self.accounting.owned:
            self.accounting.pin(key)
            need = max(0, self.accounting.pages_needed(capacity) - len(self.accounting.table_pages(key)))
            capacity_s = capacity - self._sliding_start[key]
            need_s = (
                max(0, self.sliding.pages_needed(capacity_s) - len(self.sliding.table_pages(key)))
                if self.sliding is not None
                else 0
            )
            self._evict_for_pages(need, need_s)
            if need > self.accounting.free_pages or (
                self.sliding is not None and need_s > self.sliding.free_pages
            ):
                return None
            self.accounting.grow(key, capacity)
            if self.sliding is not None:
                self.sliding.grow(key, capacity_s)
            self.accounting.tokens[key] = tokens
            if self.sliding is not None:
                self.sliding.tokens[key] = tokens - self._sliding_start[key]
            self._refresh_rows(key, tokens)
            return self.accounting.owned[key]

        borrowed, borrowed_s, start_s = self._borrow_plan(borrow)
        need = self.accounting.pages_needed(capacity) - len(borrowed)
        need_s = (
            self.sliding.pages_needed(capacity - start_s) - len(borrowed_s)
            if self.sliding is not None
            else need
        )
        self._evict_for_pages(need, need_s)
        pages = self.alloc(key, tokens, capacity, base_tokens, borrow=borrow)
        if pages is not None:
            self.accounting.pin(key)
        return pages

    def grow_pages(self, keys: list[Any]) -> list[int] | None:
        need_sliding = len(keys) if self.sliding is not None else 0
        self._evict_for_pages(len(keys), need_sliding)
        if len(keys) > self.accounting.free_pages or (
            self.sliding is not None and need_sliding > self.sliding.free_pages
        ):
            return None
        added = self.accounting.grow_pages(keys)
        if self.sliding is not None:
            self.sliding.grow_pages(keys)
        self._stale_rows.update(keys)
        return added

    def reserve(
        self,
        key: Any,
        tokens: int,
        *,
        capacity_tokens: int | None = None,
        borrow: tuple[Any, int] | None = None,
        extension: bool = False,
        share_points: tuple[int, ...] = (),
    ) -> bool:
        cap = tokens if capacity_tokens is None else capacity_tokens
        accounting = self.accounting
        borrowed, borrowed_s, start_s = self._borrow_plan(borrow)
        if key in accounting.owned:
            held = len(accounting.table_pages(key))
            start_s = self._sliding_start[key]
            held_s = len(self.sliding.table_pages(key)) if self.sliding is not None else 0
        else:
            held, held_s = len(borrowed), len(borrowed_s)
        need = max(0, accounting.pages_needed(cap) - held)
        need_s = (
            max(0, self.sliding.pages_needed(cap - start_s) - held_s)
            if self.sliding is not None
            else 0
        )
        slots = 0
        if self.num_state_slots:
            slots = (
                int(key not in accounting.slots)
                + int(extension and key not in accounting.ext_slots)
                + sum((key, point) not in accounting.share_slots for point in share_points)
            )

        def available() -> bool:
            return (
                accounting.free_pages >= need
                and len(accounting.free_slots) >= slots
                and (self.sliding is None or self.sliding.free_pages >= need_s)
            )

        protected = (key,) if borrow is None else (key, borrow[0])
        self.read_state(protected)
        try:
            self._evict_until(available)
            if not available():
                return False
            self.activate(key, tokens, capacity_tokens=cap, borrow=borrow)
            if self.num_state_slots:
                accounting.alloc_slot(key)
                if extension:
                    accounting.alloc_extension(key)
                for point in share_points:
                    accounting.alloc_share(key, point)
            return True
        finally:
            self.done_reading(protected)

    def alloc_temporary(self, tokens: int, sliding_tokens: int | None = None) -> tuple[Any, list[int]] | None:
        key = object()
        pages = self.alloc(key, tokens, base_tokens=0, sliding_tokens=sliding_tokens)
        return None if pages is None else (key, pages)

    def hold(self, key: Any, borrowers: int) -> None:
        if borrowers:
            self._holds[key] = self._holds.get(key, 0) + borrowers

    def release(self, key: Any) -> None:
        if key not in self._holds:
            return
        self._holds[key] -= 1
        if not self._holds[key]:
            self._release_hold(key)

    def _release_hold(self, key: Any) -> None:
        del self._holds[key]
        if key in self._deferred:
            self._deferred.discard(key)
            self.free_key(key)
        else:
            self._lift_floor(key)

    def read_state(self, keys: Any) -> None:
        for key in keys:
            self._reading[key] = self._reading.get(key, 0) + 1

    def done_reading(self, keys: Any) -> None:
        for key in keys:
            self._reading[key] -= 1
            if not self._reading[key]:
                del self._reading[key]
                if key in self._deferred and key not in self._holds:
                    self._deferred.remove(key)
                    self.free_key(key)

    def drop_holds(self, keys: Any = None) -> bool:
        target = list(self._holds) if keys is None else [k for k in keys if k in self._holds]
        for key in target:
            self._release_hold(key)
        return bool(target)

    def free_key(self, key: Any) -> int:
        if key in self._holds or key in self._reading:
            self._deferred.add(key)
            return 0
        self._window_floor.pop(key, None)
        self._trimmed.discard(key)
        self._rows.pop(key, None)
        self._capacity_rows.pop(key, None)
        self._stale_rows.discard(key)
        self._sliding_rows.pop(key, None)
        self._base.pop(key, None)
        self._sliding_start.pop(key, None)
        if self.sliding is not None:
            self.sliding.free_key(key)
        return self.accounting.free_key(key)

    @property
    def page_tokens(self) -> int:
        return self.accounting.page_tokens

    @property
    def num_pages(self) -> int:
        return self.accounting.num_pages

    @property
    def num_sliding_pages(self) -> int:
        return 0 if self.sliding is None else self.sliding.num_pages

    @property
    def free_pages(self) -> int:
        free = self.accounting.free_pages
        if self.sliding is None:
            return free
        return min(free, self.sliding.free_pages * self.accounting.num_pages // self.sliding.num_pages)

    def page_cost(self, tokens: int, base_tokens: int | None = None) -> int:
        pages = self.accounting.pages_needed(tokens)
        if self.sliding is None:
            return pages
        origin = 0 if base_tokens is None else self.origin(base_tokens)
        pages_s = self.sliding.pages_needed(max(0, tokens - origin))
        return max(pages, self._as_every_token_pages(pages_s))

    def growth_cost(self, key: Any, capacity_tokens: int) -> int:
        need = max(0, self.accounting.pages_needed(capacity_tokens) - len(self.accounting.table_pages(key)))
        if self.sliding is None:
            return need
        need_s = max(
            0,
            self.sliding.pages_needed(capacity_tokens - self._sliding_start[key])
            - len(self.sliding.table_pages(key)),
        )
        return max(need, self._as_every_token_pages(need_s))

    def _as_every_token_pages(self, sliding_pages: int) -> int:
        assert self.sliding is not None
        return -(-sliding_pages * self.accounting.num_pages // self.sliding.num_pages)

    @property
    def retained_pages(self) -> int:
        return self.accounting.retained_pages

    @property
    def retained_prefix_tokens(self) -> int:
        return self.accounting.retained_prefix_tokens

    @property
    def retention_cap_pages(self) -> int | None:
        return self.accounting.retention_cap_pages

    @retention_cap_pages.setter
    def retention_cap_pages(self, pages: int | None) -> None:
        self.accounting.retention_cap_pages = pages

    def pages_needed(self, tokens: int) -> int:
        return self.accounting.pages_needed(tokens)

    def configure_retention(self, policy: Any, cap_pages: int) -> None:
        self.accounting.configure_retention(policy, cap_pages)

    def is_resident(self, key: Any) -> bool:
        return key in self.accounting.owned

    def prefix_tokens(self, key: Any) -> int:
        return self.accounting.tokens[key]

    def resident_keys(self) -> list[Any]:
        return list(self.accounting.owned)

    def retained_keys(self) -> list[Any]:
        return list(self.accounting.retained)

    def page_holds(self) -> np.ndarray:
        return self.accounting.holds

    def owned_pages(self, key: Any) -> list[int]:
        return self.accounting.table_pages(key)

    def owned_sliding_pages(self, key: Any) -> list[int]:
        assert self.sliding is not None
        return self.sliding.table_pages(key)

    def capacity_rows(self, key: Any) -> torch.Tensor:
        if key in self._stale_rows:
            self._refresh_rows(key)
        return self._capacity_rows[key]

    def capacity_rows_sliding(self, key: Any) -> torch.Tensor:
        return self._sliding_rows[key]

    def layer_kv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k[layer], self.v[layer]

    def paged_kv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        num_kv_heads, d = self.k[layer].shape[-2], self.k[layer].shape[-1]
        shape = (-1, self.page_tokens, num_kv_heads, d)
        return self.k[layer].view(shape), self.v[layer].view(shape)

    def block_table(self, keys: list[Any], pad_to: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        pages = [self.accounting.table_pages(k) for k in keys]
        table = self.block_table_rows(pages, pad_to=pad_to)
        used = torch.tensor(
            [self.accounting.tokens[k] for k in keys],
            dtype=torch.int32,
            pin_memory=self.pinned,
        ).to(self.device, non_blocking=self.pinned)
        return table, used

    def block_table_rows(self, pages: list[list[int]], pad_to: int | None = None) -> torch.Tensor:
        width = max((len(p) for p in pages), default=1)
        if pad_to:
            width = max(width, pad_to)
        flat: list[int] = []
        for p in pages:
            flat.extend(p)
            flat.extend([0] * (width - len(p)))
        return (
            torch.tensor(flat, dtype=torch.int32, pin_memory=self.pinned)
            .view(len(pages), width)
            .to(self.device, non_blocking=self.pinned)
        )
