"""Admission controls for Quail's StageExecutor with LORE document storage."""

from lore.core import kv_overlap, kv_store


def order_reads(store, late, tree_first):
    """Use the priced order only when the same independent records are pending."""
    order = getattr(store, "overlap_order", None)
    if (
        not tree_first
        and kv_overlap.mode() == "auto"
        and order is not None
        and set(order) == set(late)
    ):
        store.overlap_read_order = list(order)
        return list(order)
    return late


def prefill_room(executor, room):
    """Limit the next pass by current free staging space, leaving decode intact."""
    if room <= 0 or kv_overlap.mode() != "auto" or not executor.withheld:
        return room
    store = executor.kv_store
    pf = getattr(store, "prefetcher", None)
    per_token = getattr(executor, "_pass_per_token_s", 0.0)
    if pf is None or not per_token or not pf.pool.ranges:
        return room
    with pf.cv:
        space = sum(length for _, length in pf.pool.spans)
        if pf.upload_pool is not None:
            space += sum(length for _, length in pf.upload_pool.spans)
    rate = pf.rate or kv_store.planned_bps(pf.model)
    floor = kv_store.min_pass_cap(per_token, executor.knee_rows)
    cap = kv_overlap.quail_budget(room, space, rate, per_token, floor)
    if cap < room:
        store.overlap_caps = getattr(store, "overlap_caps", 0) + 1
    return cap
