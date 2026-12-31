"""A canceled multi-file prefix must not starve subsequent reads."""

import time
from types import SimpleNamespace
import pytest
from lore.core import kv_store as k


def test_cancel_drops_entire_prefix_and_unblocks_readers(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    # One slot is enough to reproduce the cycle: an abandoned synthetic part
    # fills it, all readers wait and there is no full document to consume.
    monkeypatch.setenv("QUAIL_KV_POOL", "slots")
    monkeypatch.setenv("QUAIL_KV_READERS", "1")
    monkeypatch.setitem(k._POOL, "slots", [torch.empty(1 << 20, dtype=torch.uint8)])
    hdr = bytearray(k.HEADER_BYTES)
    k._HDR.pack_into(hdr, 0, k.MAGIC, 4, 1, 1, 1, k.CODECS["bf16"])
    paths = [str(tmp_path / f"{i}.qkv") for i in range(3)]
    for i in range(3):
        (tmp_path / f"{i}.qkv").write_bytes(bytes(hdr) + bytes([i]) * 16)
    source = k.LocalSource(str(tmp_path))
    store = SimpleNamespace(columnar_index=None, source=source, torch=torch,
                            _ensure_segment_index=lambda: True,
                            resolve_segment_chain=lambda ids, after_tok: (
                                [(paths[0], 0, 4, 16), (paths[1], 4, 8, 16)]
                                if ids == "shared" else [(paths[2], 0, 4, 16)]))
    k.KVStore.start_prefetch(store, [(7, "shared"), (9, "next")])
    pf = store.prefetcher
    try:
        part = store._anchor_sub_plan[7][0][0]
        assert pf.wait_ready([part], True) == [part]
        pf.claim(7)
        stop = time.monotonic() + 2
        while not pf.is_ready(9) and time.monotonic() < stop:
            time.sleep(0.01)
        assert part in pf.claimed and not pf.is_ready(part)
        assert pf.is_ready(9)
        assert pf.error is None
    finally:
        pf.close()
        source.close()


def test_cancel_segment_leaves_siblings_and_other_users_of_file_alone():
    import threading
    log = []
    pf = k.Prefetcher.__new__(k.Prefetcher)
    pf.cv = threading.Condition()
    pf._anchor_parts = {7: (101, 102), 9: (103,)}
    pf.claimed, pf.ready, pf.uploaded = set(), {}, {}
    pf.source = SimpleNamespace(cancel=log.append)
    pf.plan = [(101, "a"), (102, "b"), (7, "c"), (103, "a"), (9, "d")]
    pf.names = dict(pf.plan)
    pf.claim(101)
    assert pf.claimed == {101} and not log
    pf.claim(7)
    assert pf.claimed == {7, 101, 102} and set(log) == {"b", "c"}
    pf.claim(7)
    assert len(log) == 2
    pf.claim(9)
    assert sorted(log) == ["a", "b", "c", "d"]


def test_distinct_key_cannot_strand_deferred_descendants(monkeypatch):
    from types import SimpleNamespace
    from lore.core import kv_store

    monkeypatch.setenv("LORE_KV_SELECTOR", "native")
    # A hit on 0 would skip withheld 1, whose followers 2 and 3 would
    # otherwise count as skipped without ever entering the pending queue.
    tree = SimpleNamespace(parent=[None, 0, 1, 1, None, 4], order=list(range(6)))
    kw = dict(num_anchors=6, limit=None, survival=0.25, prefix_tree=tree)
    assert kv_store.active_limit_anchors(**kw, stop_groups=[7,7,7,7,8,8]) == [0,4,5]
    assert kv_store.active_limit_anchors(**kw) == list(range(6))
    # If 1 is a mandatory owner of a different key, read-ahead is safe.
    assert 1 in kv_store.active_limit_anchors(**kw, stop_groups=[1,2,2,2,3,3])


def test_shared_stop_key_across_roots_preserves_independent_leaves():
    from lore.core import kv_store

    parents = [None, 0, None, 2, None]
    groups = {i: {7: 1} for i in range(5)}
    assert kv_store._safe_stop_frontier(set(range(5)), parents, groups, set()) == {4}
