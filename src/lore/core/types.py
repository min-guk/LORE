"""Standalone engine-agnostic types, environment helpers, and lightweight paged KV arena for LORE."""

from __future__ import annotations

import contextlib
import contextvars
import os
import sys
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch

_DEFAULT_GRAPH_LOCK = threading.RLock()
_CUSTOM_GRAPH_LOCK: Any | None = None
_ACTIVE_CONFIG_ENV: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "_ACTIVE_CONFIG_ENV", default=None
)


@contextlib.contextmanager
def scoped_lore_env(overrides: dict[str, str]):
    """Activate thread/task-scoped LORE settings without mutating global `os.environ`."""
    cur = dict(_ACTIVE_CONFIG_ENV.get() or {})
    cur.update({k: str(v) for k, v in overrides.items() if v is not None})
    token = _ACTIVE_CONFIG_ENV.set(cur)
    try:
        yield cur
    finally:
        _ACTIVE_CONFIG_ENV.reset(token)


def lore_env(name: str, default: str | None = None) -> str | None:
    """Read a LORE setting from active `LOREConfig` scope first, then `LORE_*` / `QUAIL_*` env vars."""
    if name.startswith("QUAIL_"):
        lore_name = "LORE_" + name[len("QUAIL_") :]
        quail_name = name
    elif name.startswith("LORE_"):
        lore_name = name
        quail_name = "QUAIL_" + name[len("LORE_") :]
    else:
        scoped = _ACTIVE_CONFIG_ENV.get()
        if scoped:
            sv = scoped.get(name)
            if sv:
                return sv
        val = os.environ.get(name)
        return val if val else default

    scoped = _ACTIVE_CONFIG_ENV.get()
    if scoped:
        sv = scoped.get(lore_name) or scoped.get(quail_name)
        if sv:
            return sv

    val = os.environ.get(lore_name)
    if val:
        return val
    val = os.environ.get(quail_name)
    if val:
        return val
    return default


def set_graph_lock(lock: Any | None) -> None:
    """Register an external CUDA graph capture lock (e.g., from a host serving engine)."""
    global _CUSTOM_GRAPH_LOCK
    _CUSTOM_GRAPH_LOCK = lock


def get_graph_lock() -> Any:
    """Return the active CUDA graph synchronization lock without requiring Quail."""
    if _CUSTOM_GRAPH_LOCK is not None:
        return _CUSTOM_GRAPH_LOCK
    quail_cg = sys.modules.get("quail.backends.quail.executor.cuda_graphs")
    if quail_cg is not None and hasattr(quail_cg, "GRAPH_LOCK"):
        return quail_cg.GRAPH_LOCK
    return _DEFAULT_GRAPH_LOCK


class Stop(Enum):
    """Token-axis early-stopping decision for structured / predicate-constrained decoding."""

    CONTINUE = "continue"
    REJECTED = "rejected"
    ACCEPTED = "accepted"


@dataclass(frozen=True)
class Settlement:
    """Completion record indicating whether an anchor document survived a predicate stage."""

    kind: Any
    anchor: int
    survived: bool


def make_settlement(kind: Any, anchor: int, survived: bool) -> Any:
    """Construct a `Settlement` event, using Quail's class only if Quail is active in-process."""
    quail_adm = sys.modules.get("quail.backends.quail.executor.admission")
    if quail_adm is not None and hasattr(quail_adm, "Settlement"):
        return quail_adm.Settlement(kind, anchor, survived)
    return Settlement(kind=kind, anchor=anchor, survived=survived)


def get_stop_enum() -> Any:
    """Return Quail's `Stop` enum if loaded in-process, otherwise `lore.core.types.Stop`."""
    quail_stops = sys.modules.get("quail.execution.answer_stops")
    if quail_stops is not None and hasattr(quail_stops, "Stop"):
        return quail_stops.Stop
    return Stop


class KVArenaLite:
    """Lightweight standalone paged KV arena compatible with `KVStore` and `QCOL2-to-Paged`.

    Layout:
      `kv_all`: `[layers, 2, num_pages * page_tokens, num_kv_heads, head_dim]`
      `k[l]`:   `[num_pages * page_tokens, num_kv_heads, head_dim]`
      `v[l]`:   `[num_pages * page_tokens, num_kv_heads, head_dim]`
    """

    def __init__(
        self,
        layers: int,
        num_pages: int,
        page_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        sliding_layers: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        self.layers = int(layers)
        self.num_pages = int(num_pages)
        self.page_tokens = int(page_tokens)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)
        self.sliding_layers = frozenset(sliding_layers)

        total_rows = self.num_pages * self.page_tokens
        self.kv_all = torch.zeros(
            (self.layers, 2, total_rows, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.k = [self.kv_all[l, 0] for l in range(self.layers)]
        self.v = [self.kv_all[l, 1] for l in range(self.layers)]
        self._free_pages: list[int] = list(range(self.num_pages - 1, -1, -1))

    @property
    def free_pages(self) -> int:
        return len(self._free_pages)

    def page_cost(self, tokens: int, sliding_window: int | None = None) -> int:
        del sliding_window
        if tokens <= 0:
            return 0
        return (int(tokens) + self.page_tokens - 1) // self.page_tokens

    def alloc_pages(self, n_pages: int) -> list[int]:
        if n_pages <= 0:
            return []
        if n_pages > len(self._free_pages):
            raise MemoryError(
                f"KVArenaLite out of pages: requested {n_pages}, free {len(self._free_pages)}"
            )
        out = [self._free_pages.pop() for _ in range(n_pages)]
        return out

    def free(self, pages: list[int]) -> None:
        for p in reversed(pages):
            self._free_pages.append(int(p))

    def reset(self) -> None:
        self._free_pages = list(range(self.num_pages - 1, -1, -1))

    def rows_for_pages(self, pages: list[int], num_tokens: int) -> torch.Tensor:
        if num_tokens <= 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        page_t = torch.tensor(pages, dtype=torch.int64, device=self.device)
        offs = torch.arange(self.page_tokens, dtype=torch.int64, device=self.device)
        rows = (page_t[:, None] * self.page_tokens + offs[None, :]).reshape(-1)
        return rows[:num_tokens]

    def layer_kv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k[layer], self.v[layer]

    def paged_kv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        kp = self.k[layer].view(
            self.num_pages, self.page_tokens, self.num_kv_heads, self.head_dim
        )
        vp = self.v[layer].view(
            self.num_pages, self.page_tokens, self.num_kv_heads, self.head_dim
        )
        return kp, vp
