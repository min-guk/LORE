"""`lore.quail.plugin`: Thin `ExternalKVPlugin` adapter for upstream `fsdatalab/quail`.

Connects `lore.core` (`KVStore`, `kv_columnar`, `kv_columnar_decode`, `kv_qcol_paged`) to
upstream Quail via the ~150-line `ExternalKVPlugin` interface (see
`integrations/quail_upstream_pr/0001-feat-executor-add-ExternalKVPlugin-hook.patch`),
activated via `QUAIL_EXTERNAL_KV_PLUGIN="lore.quail:LOREQuailPlugin"` or automatic
`entry_points(group="quail.kv_plugins")` discovery when `LORE_KV_STORE` / `LORE_KV_DUMP`
is set.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from lore.core import (
    kv_branch_store,
    kv_columnar,
    kv_policy,
    kv_store,
)
from lore.core.types import lore_env


class LOREQuailPlugin:
    """Adapter implementing Quail's `ExternalKVPlugin` protocol on top of `lore.core`."""

    def __init__(self) -> None:
        self._stores: dict[int, kv_store.KVStore] = {}
        self._planned: dict[int, set[int]] = {}
        self._dump_trees: dict[int, Any] = {}
        self._dumped_segs: dict[int, set[int]] = {}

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
            borrowing = getattr(executor, "borrowing", None)
            t_shared = getattr(borrowing, "tree_shared", ()) if borrowing is not None else ()
            if (
                store.dump_to is not None
                and kv_store.backend_mode() != "lmcache"
                and not store._needs_qkv3()
                and (lore_env("LORE_KV_INC_DUMP", "1") or "1") != "0"
                and any(int(s) >= 64 for s in t_shared)
            ):
                self._dump_trees[eid] = kv_branch_store.build_token_branch_tree(
                    executor.prefixes,
                    model=store.model or "",
                    page_tokens=getattr(executor.arena, "page_tokens", 16),
                )
                self._dumped_segs[eid] = set()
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
        selector = kv_policy.selector()
        if not stored and selector == "native":
            self._planned[id(executor)] = set()
            return set()

        kv_store.require_profile()
        mode = kv_store.plan_mode()
        sfx_tok = int(
            max(
                (int(s.lengths.max(initial=0)) for s in getattr(executor, "suffixes", ())),
                default=0,
            )
        )
        if mode == "none":
            chosen: list[int] = []
        elif mode == "all" and selector == "native":
            chosen = list(stored)
        else:
            chosen = list(
                store.plan(
                    executor.prefix_lengths,
                    executor.prefixes,
                    stored,
                    suffix_tokens=sfx_tok,
                    prefix_tree=prefix_tree,
                    chunk_budget=getattr(getattr(executor, "sched", None), "chunk_budget", None),
                    resident_anchors=set(resident),
                )
            )
        if kv_store.calibrated() and mode != "lmcache":
            try:
                store.prediction = store.predict(
                    executor.prefix_lengths,
                    executor.prefixes,
                    chosen,
                    suffix_tokens=sfx_tok,
                    prefix_tree=prefix_tree,
                    resident_anchors=set(resident),
                )
                store.initial_prediction = deepcopy(store.prediction)
            except Exception as err:
                store.prediction = {"error": repr(err)}

        chosen_set = set(chosen)
        self._planned[id(executor)] = chosen_set
        if chosen:
            t_par = (
                list(prefix_tree.parent)
                if prefix_tree is not None and getattr(prefix_tree, "parent", None) is not None
                else None
            )
            ordered = (
                kv_store.topological_ancestors_first(chosen, t_par)
                if t_par is not None
                else chosen
            )
            t_sh = (
                list(prefix_tree.shared)
                if prefix_tree is not None and getattr(prefix_tree, "shared", None) is not None
                else [0] * len(executor.prefixes)
            )
            sh_offs = {
                a: (
                    int(t_sh[a])
                    if (t_par is not None and a < len(t_par) and t_par[a] in chosen_set)
                    else 0
                )
                for a in ordered
            }
            store.start_prefetch(
                [(a, executor.prefixes[a]) for a in ordered],
                shared_offsets=sh_offs,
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
        count = store.load_into(key, executor.prefixes[anchor], anchor=anchor)
        planned.discard(anchor)
        return int(count)

    def on_anchor_prefilled(self, executor: Any, anchor: int, key: Any) -> None:
        """Dump newly prefilled anchor KV when `LORE_KV_DUMP` / `QUAIL_KV_DUMP` is configured."""
        eid = id(executor)
        store = self._stores.get(eid)
        if store is None or not store.dump_to:
            return
        btree = self._dump_trees.get(eid)
        if btree is not None and anchor < len(btree.doc_paths):
            dumped = self._dumped_segs.setdefault(eid, set())
            for seg_id in btree.doc_paths[anchor]:
                if seg_id not in dumped:
                    dumped.add(seg_id)
                    seg = btree.segments[seg_id]
                    store.dump(
                        key,
                        executor.prefixes[anchor][: seg.end_tok],
                        start_tok=seg.start_tok,
                    )
        else:
            store.dump(key, executor.prefixes[anchor])

    def close(self, executor: Any) -> None:
        """Flush async writes, release prefetchers, and emit LORE stats JSONL."""
        eid = id(executor)
        self._planned.pop(eid, None)
        self._dump_trees.pop(eid, None)
        self._dumped_segs.pop(eid, None)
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
        kv_policy,
        kv_qcol_paged,
        kv_scatter,
        kv_store,
    )

    mappings: dict[str, Any] = {
        "quail.backends.quail.executor.kv_store": kv_store,
        "quail.backends.quail.executor.kv_policy": kv_policy,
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
        from lore.vllm import official_lmcache as lore_off_lmc

        mappings["quail.baselines.lore_vllm_connector"] = lore_vllm_conn
        mappings["quail.baselines.official_lmcache"] = lore_off_lmc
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
