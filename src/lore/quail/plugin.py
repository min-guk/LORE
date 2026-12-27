"""`lore.quail.plugin`: Thin `ExternalKVPlugin` adapter for upstream `fsdatalab/quail`.

Connects `lore.core` (`KVStore`, `kv_columnar`, `kv_columnar_decode`, `kv_qcol_paged`) to
upstream Quail via the ~150-line `ExternalKVPlugin` interface (see
`integrations/quail_upstream_pr/0001-feat-executor-add-ExternalKVPlugin-hook.patch`),
activated via `QUAIL_EXTERNAL_KV_PLUGIN="lore.quail:LOREQuailPlugin"` or automatic
`entry_points(group="quail.kv_plugins")` discovery when `LORE_KV_STORE` / `LORE_KV_DUMP`
is set.
"""

from __future__ import annotations

from typing import Any

from lore.core import kv_columnar, kv_qcol_paged, kv_store
from lore.core.types import lore_env


class LOREQuailPlugin:
    """Adapter implementing Quail's `ExternalKVPlugin` protocol on top of `lore.core`."""

    def __init__(self) -> None:
        self._stores: dict[int, kv_store.KVStore] = {}
        self._planned: dict[int, set[int]] = {}

    @classmethod
    def is_enabled(cls) -> bool:
        return any(
            lore_env(k)
            for k in (
                "LORE_KV_STORE",
                "LORE_KV_DUMP",
                "LORE_KV_COLUMNAR",
            )
        )

    def _get_or_create_store(self, executor: Any) -> kv_store.KVStore | None:
        if not self.is_enabled():
            return None
        eid = id(executor)
        store = self._stores.get(eid)
        if store is None:
            spec = getattr(getattr(executor, "pipeline", None), "spec", None)
            model_name = getattr(spec, "name", None)
            store = kv_store.KVStore(executor.torch, executor.arena, model=model_name)
            self._stores[eid] = store
        return store

    def plan_anchors(
        self,
        executor: Any,
        resident: dict[int, int],
        *,
        prefix_tree: Any = None,
    ) -> set[int]:
        """Select stored anchors to restore into `KVArena` via LORE's calibrated cost model."""
        store = self._get_or_create_store(executor)
        if store is None or store.source is None:
            return set()

        stored = [
            a
            for a, p in enumerate(executor.prefixes)
            if a not in resident and store.has(p)
        ]
        if not stored:
            self._planned[id(executor)] = set()
            return set()

        mode = kv_store.plan_mode()
        if mode == "none":
            chosen: list[int] = []
        elif mode == "all":
            chosen = list(stored)
        else:
            sfx_tok = int(
                max(
                    (int(s.lengths.max(initial=0)) for s in getattr(executor, "suffixes", ())),
                    default=0,
                )
            )
            chosen = list(
                store.plan(
                    executor.prefix_lengths,
                    executor.prefixes,
                    stored,
                    suffix_tokens=sfx_tok,
                    prefix_tree=prefix_tree,
                    chunk_budget=getattr(getattr(executor, "sched", None), "chunk_budget", None),
                )
            )

        chosen_set = set(chosen)
        self._planned[id(executor)] = chosen_set
        if chosen:
            store.start_prefetch(
                [(a, executor.prefixes[a]) for a in chosen]
            )
        return chosen_set

    def try_execute(self, executor: Any) -> tuple[Any, list[Any], int] | None:
        """Optionally execute via CLORE O(1) 2-layer columnar slab or `QCOL2-to-Paged` waves."""
        store = self._get_or_create_store(executor)
        if store is None or not kv_columnar.columnar_enabled() or not store.load_dir:
            return None
        col_idx = kv_columnar.open_columnar_index(store.load_dir)
        if col_idx is None:
            return None
        store.columnar_index = col_idx
        can_col = getattr(kv_columnar, "can_execute_columnar", None)
        run_col = getattr(kv_columnar, "execute_columnar", None)
        if callable(can_col) and callable(run_col) and can_col(executor, col_idx):
            return run_col(executor, store, col_idx)
        return None

    def restore_anchor(self, executor: Any, anchor: int, key: Any) -> int:
        """Restore a planned anchor's KV blocks into `executor.arena` on admission."""
        eid = id(executor)
        planned = self._planned.get(eid)
        if not planned or anchor not in planned:
            return 0
        store = self._stores.get(eid)
        if store is None:
            return 0
        planned.discard(anchor)
        return int(store.load(key, executor.prefixes[anchor], anchor=anchor))

    def on_anchor_prefilled(self, executor: Any, anchor: int, key: Any) -> None:
        """Dump newly prefilled anchor KV when `LORE_KV_DUMP` / `QUAIL_KV_DUMP` is configured."""
        store = self._stores.get(id(executor))
        if store is None or not store.dump_to:
            return
        store.dump(key, executor.prefixes[anchor], executor.prefix_lengths[anchor])

    def close(self, executor: Any) -> None:
        """Flush async writes, release prefetchers, and emit LORE stats JSONL."""
        eid = id(executor)
        self._planned.pop(eid, None)
        store = self._stores.pop(eid, None)
        if store is not None:
            store.write_stats(
                getattr(executor, "label", "quail"),
                getattr(executor, "tokens", 0),
            )


def install_into_quail() -> dict[str, str]:
    """Hot-bind `lore.core.*` and `lore.vllm.connector` into an installed `quail` package.

    Enables `QB-Quail` (`Quail` vs `Quail+LORE` / `Quail+CLORE`) baseline evaluations
    inside an existing CMU Quail checkout to execute 100% through the canonical `lore-kv`
    engine without duplicating `kv_*.py` inside Quail.
    """
    import importlib
    import sys

    from lore.core import (
        early_exit,
        kv_branch_store,
        kv_codec,
        kv_columnar,
        kv_columnar_decode,
        kv_cpu_fast,
        kv_multigpu,
        kv_qcol_paged,
        kv_scatter,
        kv_store,
    )

    mappings: dict[str, Any] = {
        "quail.backends.quail.executor.kv_store": kv_store,
        "quail.backends.quail.executor.kv_codec": kv_codec,
        "quail.backends.quail.executor.kv_branch_store": kv_branch_store,
        "quail.backends.quail.executor.kv_columnar": kv_columnar,
        "quail.backends.quail.executor.kv_columnar_decode": kv_columnar_decode,
        "quail.backends.quail.executor.kv_qcol_paged": kv_qcol_paged,
        "quail.backends.quail.executor.kv_multigpu": kv_multigpu,
        "quail.backends.quail.executor.kv_scatter": kv_scatter,
        "quail.backends.quail.executor.kv_cpu_fast": kv_cpu_fast,
        "quail.backends.quail.executor.early_exit": early_exit,
    }
    try:
        from lore.vllm import connector as lore_vllm_conn

        mappings["quail.baselines.lore_vllm_connector"] = lore_vllm_conn
    except Exception:
        pass

    installed: dict[str, str] = {}
    for target_mod, src_obj in mappings.items():
        parent_name, attr_name = target_mod.rsplit(".", 1)
        try:
            parent_mod = importlib.import_module(parent_name)
            setattr(parent_mod, attr_name, src_obj)
        except Exception:
            pass
        sys.modules[target_mod] = src_obj
        installed[target_mod] = src_obj.__name__
    return installed
