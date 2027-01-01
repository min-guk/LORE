"""Submit independent reads through the existing LORE store interface."""

from lore.core import kv_overlap


def order_reads(store, plan, planned, shared_offsets):
    """Reorder only the priced prefix of a request, preserving speculative work."""
    if kv_overlap.mode() != "auto" or any((shared_offsets or {}).values()):
        return plan
    order = store.overlap_order
    count = len(plan) if planned is None else planned
    if not order or len(order) != count or not 0 < count <= len(plan):
        return plan
    records = {item[0]: item for item in plan[:count]}
    if len(records) != count or records.keys() != set(order):
        return plan
    store.overlap_read_order = list(order)
    return [records[anchor] for anchor in order] + list(plan[count:])
