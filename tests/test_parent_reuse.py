"""Parent payloads stay immutable across independent consumers and cancellation."""

import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from lore.core import kv_store as kv


@pytest.fixture
def records(tmp_path, monkeypatch):
    t = pytest.importorskip("torch")
    monkeypatch.setenv("LORE_KV_READERS", "1")
    monkeypatch.setenv("LORE_KV_UPLOAD_GB", "0")
    monkeypatch.setenv("LORE_KV_PINNED_GB", "0.000032768")
    monkeypatch.setenv("LORE_KV_POOL", "ranges")
    monkeypatch.setenv("LORE_KV_DIRECT", "0")
    monkeypatch.setenv("LORE_KV_REUSE_PARENTS", "1")
    source = kv.LocalSource(tmp_path)
    names = []
    for i in range(3):
        header = kv._HDR.pack(kv.MAGIC, 16, 1, 1, 8, kv.CODECS["bf16"])
        data = t.full((1, 2, 16, 1, 8), i + 1, dtype=t.bfloat16)
        p = tmp_path / f"seg{i}.qkv"
        p.write_bytes(header.ljust(kv.HEADER_BYTES, b"\0") + data.view(t.uint8).numpy().tobytes())
        names.append(str(p))
    reads = []
    read = source.read_into

    def counted(name, *args):
        reads.append(name)
        return read(name, *args)

    monkeypatch.setattr(source, "read_into", counted)
    yield t, source, names, reads
    source.close()


def wait(pf, a):
    end = time.monotonic() + 4
    while not pf.is_ready(a) and pf.error is None and time.monotonic() < end:
        time.sleep(0.005)
    assert pf.error is None and pf.is_ready(a)


@pytest.mark.parametrize("enabled", [True, False])
def test_shorter_actual_borrow_restores_missing_parent(records, monkeypatch, enabled):
    t, source, (parent, left, right), reads = records
    monkeypatch.setenv("LORE_KV_REUSE_PARENTS", str(int(enabled)))
    whole = t.full((1, 2, 64, 1, 8), -5, dtype=t.bfloat16)
    store = object.__new__(kv.KVStore)
    store.source, store.torch, store.columnar_index = source, t, None
    store.arena = SimpleNamespace(
        k=whole[:, 0],
        kv_all=whole,
        layer_kv=lambda i: (whole[i, 0], whole[i, 1]),
        capacity_rows=lambda key: t.arange(32) + 32 * key,
        accounting=SimpleNamespace(borrowed_tokens=lambda key: 4 if key else 0),
    )
    store._geometry = lambda: (1, 1, 8)
    store._ensure_segment_index = lambda: True
    store._seg_by_b16 = {"p": (parent, 0, 16, 576, ""), "l": (left, 16, 32, 576, "p")}
    store._consumed = set()
    store._pinned = None
    store.direct_read_stats = {}
    store.loaded_documents = store.loaded_tokens = store.loaded_bytes = (
        store.prefetched_documents
    ) = 0
    store.loaded_lengths = []
    store.read_s = store.wait_s = store.copy_s = 0.0

    def chain(ids, after_tok):
        items = [(parent, 0, 16, 576)] if after_tok < 16 else []
        if len(ids) == 32:
            items.append((left if ids[-1] == 31 else right, 16, 32, 576))
        return items

    store.resolve_segment_chain = chain
    a, b = list(range(32)), list(range(31)) + [99]
    store.start_prefetch([(0, a), (1, b)], shared_offsets={1: 16})
    pf = store.prefetcher
    try:
        wait(pf, 1)
        assert store.load_into(0, a, 0) == 32
        assert store.queue_load(1, b, 1, shared_off=4) == 32
        assert reads.count(parent) == (1 if enabled else 2)
        assert bool(store.direct_read_stats) != enabled
        assert pf.parent_reuse["prefix_gap_hits"] == int(enabled)
        assert store.loaded_documents == 4
        for start, end, value in ((0, 16, 1), (16, 32, 2), (32, 36, -5), (36, 48, 1), (48, 64, 3)):
            assert t.all(whole[:, :, start:end] == value)
    finally:
        pf.close()


def test_shared_events_and_cancel_are_independent(records):
    t, source, names, reads = records
    name = names[0]
    pf = kv.Prefetcher(t, [(1, name)], source, persistent=True, parent_names={name})
    try:
        wait(pf, 1)
        pf.append_plan([(2, name), (3, name)])
        wait(pf, 3)
        pf.claim(2)
        original = pf.take_payload(1)
        alias = pf.take_payload(3)
        assert original[0].data_ptr() == alias[0].data_ptr()
        assert original[-1][1] != alias[-1][1]
        assert reads == [name]
        ready = [False]
        pf.release(original[-1], SimpleNamespace(query=lambda: ready[0]))
        pf.release(alias[-1], None)
        with pf.cv:
            pf.pool.clear_parents()
            pf._reap()
            assert pf.pool.free_bytes() < pf.pool.capacity
            ready[0] = True
            pf._reap()
            assert pf.pool.free_bytes() == pf.pool.capacity
    finally:
        pf.close()


def test_pressure_evicts_parent_before_blocking(records):
    t, source, names, _ = records
    pf = kv.Prefetcher(t, [(1, names[0])], source, parent_names={names[0]})
    try:
        wait(pf, 1)
        pf.release(pf.take_payload(1)[-1], None)
        pf.limits[2] = pf.pool.capacity
        slot = pf._take_slot(names[1], 2)
        assert not pf.pool.parents
        assert pf.parent_reuse["evicted"] == 1
        pf.pool.give(slot)
    finally:
        pf.close()


def test_never_publish_a_partial_parent(records):
    t, source, names, _ = records
    pf = kv.Prefetcher(t, [(1, names[0])], source, limits={1: 128}, parent_names={names[0]})
    try:
        wait(pf, 1)
        assert not pf.pool.parents
        assert pf.take_parent(names[0], "prefix_gap") is None
    finally:
        pf.close()


@pytest.mark.parametrize("finish", ["write_stats", "close"])
def test_private_staging_lifetime(monkeypatch, finish):
    t = pytest.importorskip("torch")
    for key in ("STORE", "DUMP", "STATS"):
        for prefix in ("LORE_KV_", "QUAIL_KV_"):
            monkeypatch.delenv(prefix + key, raising=False)
    monkeypatch.setattr(kv, "_cuda_ready", lambda t: False)
    layer = t.empty((1, 1, 8), dtype=t.bfloat16)
    arena = SimpleNamespace(k=[layer], dtype=layer.dtype, layer_kv=lambda i: (layer, layer))
    store = kv.KVStore(t, arena)
    store._buffer(1024)
    scratch = weakref.ref(store._pinned)
    fences = []

    def synchronize():
        assert scratch() is not None and store._pinned is scratch()
        fences.append(True)

    store._direct_copy = SimpleNamespace(synchronize=synchronize)
    store._wait_direct_copy()
    assert store._buffer(512).data_ptr() == scratch().data_ptr()
    store._direct_copy = SimpleNamespace(synchronize=synchronize)
    if finish == "write_stats":
        store.write_stats("stage", 0)
    else:
        store.close()
    assert scratch() is None and store._pinned is None
    store.close()
    assert fences == [True, True]


@pytest.mark.parametrize("stage_miss", [False, True])
def test_bf16e8_replay_and_direct_copy_fences(tmp_path, monkeypatch, stage_miss):
    t = pytest.importorskip("torch")
    if not t.cuda.is_available():
        pytest.skip("requires a CUDA device")
    pytest.importorskip("nvidia.nvcomp")
    for key, value in {
        "READERS": "1",
        "DIRECT": "0",
        "PINNED_GB": "0.032",
        "UPLOAD_GB": "0.016",
        "REUSE_PARENTS": "1",
        "POOL": "ranges",
        "RESTORE_STREAM": "1",
        "SYNC_FREE": "1",
        "CODEC": "bf16e8",
    }.items():
        monkeypatch.setenv("LORE_KV_" + key, value)
    source = kv.LocalSource(tmp_path)
    generator = t.Generator().manual_seed(41)
    samples, paths = [], []
    n = 128
    for i in range(2):
        bits = t.randint(-32768, 32768, (2, 2, n, 8, 128), dtype=t.int16, generator=generator)
        payload, ext = kv.encode(t, bits.cuda().view(t.bfloat16), "bf16e8")
        hdr = kv._HDR.pack(kv.MAGIC, n, 2, 8, 128, kv.CODECS["bf16e8"]) + kv._EXT.pack(*ext)
        p = tmp_path / f"{i}.qkv"
        p.write_bytes(hdr.ljust(kv.HEADER_BYTES, b"\0") + bytes(payload))
        samples.append(bits)
        paths.append(str(p))

    whole = t.full((2, 2, n * 5, 8, 128), -13, dtype=t.bfloat16, device="cuda")
    expected = whole.cpu().view(t.int16)
    table = t.randperm(n * 5, generator=generator)
    store = object.__new__(kv.KVStore)
    store.source, store.torch = source, t
    store.arena = SimpleNamespace(
        k=whole[:, 0],
        kv_all=whole,
        layer_kv=lambda i: (whole[i, 0], whole[i, 1]),
        capacity_rows=lambda key: table[key * n : (key + 1) * n],
        accounting=SimpleNamespace(borrowed_tokens=lambda key: 16 if key == 1 else 0),
    )
    store._pinned = t.empty(4 << 20, dtype=t.uint8, pin_memory=True)
    store._restores, store.loaded_lengths = [], []
    store.direct_read_stats = {}
    store.loaded_documents = store.loaded_tokens = store.loaded_bytes = (
        store.prefetched_documents
    ) = 0
    store.read_s = store.wait_s = store.copy_s = 0.0
    parents = set(paths) if stage_miss else {paths[0]}
    store.prefetcher = pf = kv.Prefetcher(t, [(0, paths[0])], source, parent_names=parents)
    try:
        ids = list(range(n))
        assert store._load_prefetched(0, ids, 0) == n
        for key, i in enumerate([0, 0, 1, 1, 1]):
            if key:
                assert store._load_record(paths[i], key, ids, 0, "prefix_gap") == n
            skip = 16 if key == 1 else 0
            expected[:, :, table[key * n + skip : (key + 1) * n]] = samples[i][:, :, skip:]
        store._wait_direct_copy()
        assert t.equal(whole.cpu().view(t.int16), expected)
        assert pf.parent_reuse["prefix_gap_hits"] == (3 if stage_miss else 1)
        assert pf.parent_reuse["demand_staged"] == int(stage_miss)
        assert store.direct_read_stats["prefix_gap"]["records"] == (1 if stage_miss else 3)
    finally:
        pf.close()
        source.close()


@pytest.mark.parametrize("cancel_first", [False, True])
def test_coalesced_slab_replay_skips_cancelled_ranges(records, monkeypatch, cancel_first):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO

    t, _, names, _ = records
    src = object.__new__(kv.S3Source)
    src.reset_counters()
    src.bucket, src.prefix, src.crt = "test", "", None
    src.chunk = 1 << 20
    src.lock = threading.Lock()
    src._active_crt_reqs = []
    src.index = {n: Path(n).stat().st_size for n in names}
    src.slabs = {n: ("pack", i * 576, 576, None) for i, n in enumerate(names)}
    monkeypatch.setattr(kv, "read_model", lambda store: {"connections": 1})
    blob = b"".join(Path(n).read_bytes() for n in names)
    requests = []

    def get(**params):
        requests.append(params["Range"])
        start, end = map(int, params["Range"][6:].split("-"))
        if cancel_first:
            src.cancel(names[0])
        return {"Body": BytesIO(blob[start : end + 1])}

    src.client = SimpleNamespace(get_object=get)
    with ThreadPoolExecutor(1) as src.pool:
        plan = list(enumerate([*names, names[1]]))
        pf = kv.Prefetcher(t, plan, src, parent_names=set(names), persistent=True)
        try:
            wait(pf, 2)
            wait(pf, 3)
            assert src.coalesced_docs == 3
            pf.append_plan([(4, names[1])])
            wait(pf, 4)
            assert pf.is_ready(0) != cancel_first
            assert requests == ["bytes=0-1727"]
            assert pf.parent_reuse["prefetch_hits"] == 2
            assert pf.take_payload(3)[0].view(t.bfloat16).eq(2).all()
            if cancel_first:
                assert pf.take_parent(names[0], "prefix_gap") is None
        finally:
            pf.close()


@pytest.mark.parametrize("ranges", [True, False])
def test_live_parents_survive_pressure_and_reuse_idle_handle(records, monkeypatch, ranges):
    """Retaining speculative data may never block a new read or break a live DMA."""
    t, _, names, _ = records
    monkeypatch.setattr(kv, "slot_pool", lambda t: [t.empty(4096, dtype=t.uint8) for _ in range(3)])
    monkeypatch.setenv("LORE_KV_PINNED_GB", "0.000012288")
    monkeypatch.setenv("LORE_KV_POOL", "ranges" if ranges else "slots")
    pool = kv.PinnedPool(t)
    a, b, c = [pool.take(4096) for _ in names]
    for name, slot in zip(names, (a, b, c)):
        pool.remember_parent(name, slot, (), 4032)
    assert pool.free_bytes() == 0
    assert pool.take(4096) is None
    assert set(pool.parents) == set(names)
    # A second independent DMA can outlive the original.
    more = pool.alias(a)
    pool.give(a)
    pool.give(b)
    pool.give(c)
    assert pool.free_bytes() == 8192
    assert set(pool.parents) == {names[0], names[2]}
    extra = pool.take(4096)
    idle = pool.alias(c)
    assert pool.take(4096) is None
    pool.give(idle)
    reclaim = pool.take(4096)
    assert set(pool.parents) == {names[0]}
    assert pool.parent_reuse["evicted"] == 2
    assert pool.parent_reuse["peak_pinned_bytes"] == 4096
    pool.give(more)
    pool.give(extra)
    pool.give(reclaim)
    pool.clear_parents()
    assert pool.free_bytes() == pool.capacity
    assert not (pool._refs or pool.parents or pool._aliases)


def test_branch_survives_linear_deltas_until_pool_needs_it(records, monkeypatch):
    t, source, names, reads = records
    root, first, second = names
    # The vLLM index additionally stores the aligned token count.
    edges = {
        "root": (root, 0, 16, 16, 576, ""),
        "one": (first, 16, 32, 32, 576, "root"),
        "two": (second, 16, 32, 32, 576, "root"),
        "three": ("next", 32, 48, 48, 576, "one"),
    }
    parents = kv.parent_record_counts(edges)
    assert parents == {root: 2, first: 1}
    monkeypatch.setenv("LORE_KV_PINNED_GB", "0.000012288")
    pf = kv.Prefetcher(t, [(0, root), (1, first)], source, parent_names=parents)
    try:
        wait(pf, 1)
        for a in (0, 1):
            pf.release(pf.take_payload(a)[-1], None)
            with pf.cv:
                pf._reap()
        assert pf.pool.free_bytes() == pf.pool.capacity
        assert list(pf.pool.parents) == [root]
        chain = pf.take_parents([root, first, root], "prefix_gap")
        assert chain[1] is None
        assert chain[0][-1] != chain[2][-1]
        assert pf.parent_reuse["prefix_gap_bytes"] == 2 * 576
        assert pf.read_tokens == 32
        assert reads == [root, first]
        with pf.cv:
            assert pf.pool.take(pf.pool.capacity) is None
        for item in (chain[2], chain[0]):
            pf.release(item[-1], None)
        with pf.cv:
            pf._reap()
            slot = pf.pool.take(pf.pool.capacity)
            assert slot is not None
            pf.pool.give(slot)
            assert not pf.pool.parents
    finally:
        pf.close()


def test_short_file_is_never_served_by_another_anchor(records, monkeypatch):
    t, source, names, _ = records
    read = source.read_into
    monkeypatch.setattr(source, "read_into", lambda *a: read(*a) - 1)
    pf = kv.Prefetcher(t, [(0, names[0])], source, parent_names=names)
    try:
        with pytest.raises(IOError, match="Short parent KV"):
            pf.take_payload(0)
        assert pf.take_parent(names[0], "prefix_gap") is None
    finally:
        pf.close()


def test_idle_chain_survives_until_target_revisit_without_reserving_another_pool(
    records, monkeypatch
):
    """Reproduce a long delta chain followed by a shorter sibling in one pool."""
    t, _, _, _ = records
    # Meta tensors exercise the actual allocator and alignment without allocating 6 GB in CI.
    monkeypatch.setenv("LORE_KV_PINNED_GB", "6")
    monkeypatch.setattr(kv, "pinned_buffer", lambda t, n: t.empty(n, dtype=t.uint8, device="meta"))
    pool = kv.PinnedPool(t)
    pool.branch_names = {"0", "1"}
    lengths = (
        6521952,
        312568736,
        406576976,
        179935872,
        231848976,
        260918304,
        220476224,
        236709600,
        187991616,
        171852704,
        353447552,
    )
    for i, n in enumerate(lengths):
        slot = pool.take(n)
        pool.remember_parent(str(i), slot, (), n - kv.HEADER_BYTES)
        pool.give(slot)
    assert "2" in pool.parents
    assert pool.parent_reuse["peak_pinned_bytes"] == 2568867840
    for i in range(12, 25):
        store = pool.take(lengths[2])
        pool.remember_parent(str(i), store, (), lengths[2] - kv.HEADER_BYTES)
        pool.give(store)
        assert pool._idle_bytes <= pool.capacity // 2
    assert "2" not in pool.parents
    assert "0" in pool.parents and "1" in pool.parents
    reclaim = pool.take(pool.capacity)
    assert reclaim is not None and not pool.parents
    pool.give(reclaim)
    assert pool.free_bytes() == pool.capacity


def _page_pool(t, monkeypatch, pages):
    monkeypatch.setenv("LORE_KV_PINNED_GB", str(pages * 4096 / 1e9))
    pool = kv.PinnedPool(t)
    assert pool.capacity == pages * 4096
    return pool


def test_pressure_reclaims_only_a_useful_contiguous_window(records, monkeypatch):
    """A live DMA between two holes prevents both holes from satisfying one read."""
    t, _, names, _ = records
    pool = _page_pool(t, monkeypatch, 6)
    a, live, b, space, c, end = [pool.take(4096) for _ in range(6)]
    for name, slot in zip(names, (a, b, c)):
        pool.remember_parent(name, slot, (), 4032)
        pool.give(slot)
    pool.give(space)
    pool.adjust_demand(names[1], 1, {})
    assert pool.free_bytes() == 4 * 4096
    assert pool.take(3 * 4096 + 1) is None
    assert set(pool.parents) == set(names)
    assert pool.parent_reuse["evicted"] == 0
    picked = pool.take(4097)
    assert pool.held[picked] == (3 * 4096, 8192)
    assert set(pool.parents) == set(names[:2])
    assert pool.parent_reuse["evicted_pressure"] == 1
    assert pool.parent_reuse["evicted_pending"] == 0
    for slot in (picked, live, end):
        pool.give(slot)
    # Demand is a hint. A full-size read must still be able to make progress.
    whole = pool.take(pool.capacity)
    assert whole is not None and not pool.parents
    assert pool.parent_reuse["evicted_pending"] == 1
    pool.give(whole)
    pool.clear_parents()
    assert pool.spans == [(0, pool.capacity)]


@pytest.mark.parametrize("fixed", [False, True])
def test_budget_keeps_pending_linear_parent_ahead_of_unused_branch(records, monkeypatch, fixed):
    t, _, (a, b, c), _ = records
    if fixed:
        monkeypatch.setenv("LORE_KV_POOL", "slots")
        monkeypatch.setattr(kv, "slot_pool", lambda t: [t.empty(4096, dtype=t.uint8) for _ in range(3)])
    pool = _page_pool(t, monkeypatch, 3)
    pool.branch_names = {b}
    for name in (a, b, c):
        slot = pool.take(4096)
        pool.remember_parent(name, slot, (), 4032)
        pool.give(slot)
        if name == a:  # A new wave can add demand after the original DMA.
            pool.adjust_demand(a, 1, {})
            pool.adjust_demand(a, 1, {})
            pool.adjust_demand(a, -1, {})
    assert set(pool.parents) == {a}
    assert pool.parent_reuse["evicted_budget"] == 2
    assert pool.parent_reuse["evicted_pending"] == 0
    pool.adjust_demand(a, -1, {})
    pool.clear_parents()
    assert pool.free_bytes() == pool.capacity


def test_pending_ancestors_follow_partial_leaves_legacy_take_and_cancel(records):
    t, source, (root, mid, leaf), reads = records
    aligned = {
        "r": (root, 0, 16, 576, ""),
        "m": (mid, 16, 32, 576, "r"),
    }
    # This leaf shares its last full-block digest with its aligned parent.
    full = {"extra": (leaf, 32, 35, 576, "m"), "bad": ("wrong", 33, 35, 576, "m")}
    links = kv.parent_record_links(aligned, full)
    assert links == {leaf: mid, mid: root}
    vllm = {k: (*v[:3], v[2], *v[3:]) for k, v in aligned.items()}
    assert kv.parent_record_links(vllm) == {mid: root}
    pf = kv.Prefetcher(t, [(0, root), (1, mid)], source, persistent=True, parent_links=links)
    try:
        wait(pf, 1)
        for anchor in (0, 1):
            pf.release(pf.take_payload(anchor)[-1], None)
        with pf.cv:
            pf._reap()
            assert not pf.pool._demand
        pf.append_plan([(2, leaf), (3, leaf)])
        wait(pf, 3)
        assert dict(pf.pool._demand) == {mid: 2, root: 1}
        pf.claim(2)
        pf.claim(2)
        assert dict(pf.pool._demand) == {mid: 1, root: 1}
        pf.release(pf.take(3)[-1], None)
        pf.claim(3)
        assert not pf.pool._demand
        assert pf.promote([(4, mid)]) == [4]
        wait(pf, 4)
        assert set(pf.pool._demand) == {root, mid}
        pf.release(pf.take_payload(4)[-1], None)
        assert not pf.pool._demand and reads.count(mid) == 1
    finally:
        pf.close()
    assert not pf.pool._demand and not pf._pending_parents


def test_deep_chain_uses_one_reference_per_active_subtree(records, monkeypatch):
    t, *_ = records
    pool = _page_pool(t, monkeypatch, 3)
    links = {i: i - 1 for i in range(1, 4096)}
    for i in range(4095, -1, -1):
        pool.adjust_demand(i, 1, links)
    assert len(pool._demand) == 4096 and max(pool._demand.values()) == 2
    for i in range(4096):
        pool.adjust_demand(i, -1, links)
    assert not pool._demand


@pytest.mark.parametrize("short", [False, True])
def test_demand_read_uses_spare_pool_and_publishes_only_after_success(records, monkeypatch, short):
    t, source, (parent, child, _), reads = records
    target = t.full((1, 2, 32, 1, 8), -2, dtype=t.bfloat16)
    store = object.__new__(kv.KVStore)
    store.source, store.torch = source, t
    store.arena = SimpleNamespace(
        k=target[:, 0],
        kv_all=target,
        layer_kv=lambda i: (target[i, 0], target[i, 1]),
        capacity_rows=lambda key: t.arange(16) + key * 16,
    )
    store._geometry = lambda: (1, 1, 8)
    store.direct_read_stats = {}
    store.loaded_lengths = []
    store.loaded_documents = store.loaded_tokens = store.loaded_bytes = 0
    store.prefetched_documents = 0
    store.read_s = store.wait_s = store.copy_s = 0.0
    store._pinned = None
    pf = kv.Prefetcher(t, [(0, child)], source, parent_links={child: parent})
    store.prefetcher = pf
    try:
        wait(pf, 0)
        ids = list(range(16))
        if short:
            read = source.read_into
            monkeypatch.setattr(source, "read_into", lambda *a: read(*a) - 1)
            with pytest.raises(IOError, match="Short KV"):
                store._load_record(parent, 0, ids, 0, "prefix_gap")
            assert parent not in pf.pool.parents
            assert pf.parent_reuse["demand_staged"] == 0
            with pf.cv:
                pf._reap()
                assert pf.pool.free_bytes() == pf.pool.capacity - 4096
            return
        for i in (0, 1):
            assert store._load_record(parent, i, ids, 0, "prefix_gap") == 16
        assert store._pinned is None
        assert reads == [child, parent]
        assert target.eq(1).all()
        assert store.direct_read_stats["prefix_gap"]["records"] == 1
        assert store.direct_read_stats["prefix_gap"]["bytes"] == 576
        assert pf.parent_reuse["prefix_gap_hits"] == pf.parent_reuse["demand_staged"] == 1
        assert store.prefetched_documents == 0 and store.loaded_documents == 2
    finally:
        pf.close()


def test_demand_staging_cannot_evict_a_pending_parent(records, monkeypatch):
    t, _, names, _ = records
    pool = _page_pool(t, monkeypatch, 3)
    a, b, c = [pool.take(4096) for _ in names]
    pool.remember_parent(names[0], a, (), 4032)
    pool.adjust_demand(names[0], 1, {})
    pool.give(a)
    assert pool.take(1, protect_pending=True) is None
    assert names[0] in pool.parents and not pool.parent_reuse["evicted"]
    pool.adjust_demand(names[0], -1, {})
    new = pool.take(1, protect_pending=True)
    assert new is not None and not pool.parents
    for slot in (b, c, new):
        pool.give(slot)
    assert pool.free_bytes() == pool.capacity


def test_demand_keeps_an_adjacent_run_after_its_queued_dependency():
    # Waiting 6 needs 3, waiting 5 needs 0. Continue 0 -> 1 -> 2 after both.
    parent = [None, 0, 1, None, None, 0, 3]
    loads = [0, 1, 2, 3, 4]
    order = kv.demand_order(loads, [6, 5], parent, [16, 24, 32, 40, 200, 80, 96])
    assert order == [3, 0, 1, 2, 4]
    # Neither 1 nor 2 may delay a queued document waiting for 3.
    assert kv.demand_order(loads, [5, 6], parent, [16, 24, 32, 40, 200, 80, 96]) == [0, 3, 4, 1, 2]


def test_demand_never_splits_a_path_or_advances_another_queued_dependency():
    # 5 needs 0 -> 2. 1 is adjacent to 0 but must not interrupt that path.
    # 3 is adjacent to 2 but needed after 4. No other child is pulled in.
    parent = [None, 0, 0, 2, None, 2, 4, 3]
    loads = [0, 1, 2, 3, 4]
    order = kv.demand_order(loads, [5, 6, 7], parent, [16, 24, 32, 40, 8, 80, 96, 112])
    assert order == [0, 2, 4, 3, 1]


@pytest.mark.parametrize("cancel", [None, "leader", "follower"])
def test_arrived_wave_can_pass_a_busy_parent(records, monkeypatch, cancel):
    import threading

    t, source, (parent, _, other), reads = records
    monkeypatch.setenv("LORE_KV_READERS", "2")
    started, finish = threading.Event(), threading.Event()
    read = source.read_into

    def delayed(name, *args):
        if name == parent and not started.is_set():
            started.set()
            assert finish.wait(5)
            if cancel == "leader":
                raise kv.ReadCancelledError(name)
        return read(name, *args)

    monkeypatch.setattr(source, "read_into", delayed)
    pf = kv.Prefetcher(t, [(0, parent)], source, persistent=True, parent_names={parent})
    try:
        assert started.wait(5)
        pf.append_plan([(1, parent), (2, other)])
        wait(pf, 2)
        with pf.cv:
            assert pf.reading == {0} and 1 not in pf._started
            assert not pf.is_ready(1) and parent not in pf.pool.parents
        if cancel:
            pf.claim(0 if cancel == "leader" else 1)
        finish.set()
        anchors = [a for a in (0, 1) if a not in pf.claimed]
        for a in anchors:
            wait(pf, a)
        payloads = [pf.take_payload(a) for a in anchors]
        assert reads == [other, parent]
        assert pf.parent_reuse["prefetch_hits"] == int(cancel is None)
        assert len({p[0].data_ptr() for p in payloads}) == 1
        assert len({p[-1] for p in payloads}) == len(payloads)
        for p in payloads:
            assert p[0].view(t.bfloat16).eq(1).all()
            pf.release(p[-1], None)
        assert not pf._pending_parents
    finally:
        finish.set()
        pf.close()


@pytest.mark.parametrize("tier", ["s3", "ssd", None])
def test_worker_revisits_deferred_parent_without_skipping_partial_reads(tier):
    pf = object.__new__(kv.Prefetcher)
    pf.plan = [(0, "parent"), (1, "parent"), (2, "parent"), (3, "next")]
    pf.names = dict(pf.plan)
    pf.next = pf._s3_cursor = pf._ssd_cursor = pf._s3_evict_epoch = pf._ssd_write_epoch = 0
    pf.planned = len(pf.plan)
    pf.reading, pf._started, pf.inflight, pf.claimed = {0}, {0}, {0}, set()
    pf.limits, pf._parents = {2: 128}, {"parent"}
    pf.pool = SimpleNamespace(parents={})
    pf.source = SimpleNamespace(tier=lambda _: tier)
    for i in (2, 3):
        assert pf._pick_next_locked(tier) == (i, *pf.plan[i])
        pf._started.add(i)
    assert pf._pick_next_locked(tier) is None
    pf.reading.clear()
    assert pf._pick_next_locked(tier) == (1, *pf.plan[1])
    # A partial leader cannot satisfy a complete read.
    pf.reading.add(2)
    pf._s3_cursor = pf._ssd_cursor = 0
    assert pf._pick_next_locked(tier) == (1, *pf.plan[1])


@pytest.mark.parametrize("slab", [False, True])
@pytest.mark.parametrize("staging", ["private", "pool", "short_slot", "misaligned", "unsupported"])
def test_demand_direct_io_respects_slot_and_record_bounds(records, monkeypatch, slab, staging):
    """The decoder must not see slab padding, and no read may hit the next slot."""
    t, source, names, _ = records
    page = kv.DIRECT_ALIGN
    name = names[0]

    raw = Path(name).read_bytes()
    if slab:
        path = Path(name).with_suffix(".qkvpack")
        path.write_bytes(bytes(page) + raw + b"x" * page)
        source._segments[name] = (str(path), page, len(raw))
    monkeypatch.setenv("LORE_KV_DIRECT", "1")
    # Exercise the real selection logic even on a filesystem without O_DIRECT.
    native_open = kv.os.open
    requested = []

    def open_fd(path, flags, *args):
        if flags & kv.os.O_DIRECT:
            requested.append(path)
            if staging == "unsupported":
                raise OSError("filesystem does not support direct I/O")
        return native_open(path, flags & ~kv.os.O_DIRECT, *args)

    monkeypatch.setattr(kv.os, "open", open_fd)
    storage = t.full((3 * page,), 17, dtype=t.uint8)
    first = -storage.data_ptr() % page
    if staging == "misaligned":
        first += 1
    length = {"short_slot": len(raw), "misaligned": 2 * page}.get(staging, page)
    view = storage[first : first + length]
    store = object.__new__(kv.KVStore)
    store.source, store.torch = source, t
    store.prefetcher = SimpleNamespace(
        slots={0: view},
        try_parent_slot=lambda *args: None if staging == "private" else 0,
        finish_parent_slot=lambda *args: None,
    )
    store._pinned = None
    store.arena = SimpleNamespace(k=[storage])
    store.direct_read_stats = {}
    store.loaded_lengths = []
    store.loaded_documents = store.loaded_tokens = store.loaded_bytes = 0
    store.read_s = store.copy_s = 0.0

    def restore(buf, hdr, n, key, ids, start_off):
        assert bytes(buf.numpy()) == raw and n == len(raw) - kv.HEADER_BYTES
        assert (hdr[1], key, len(ids), start_off) == (16, 0, 16, 0)
        return 16

    store._restore = restore
    assert store._load_record(name, 0, list(range(16)), 0, "prefix_gap") == 16
    assert storage[first + length :].eq(17).all()
    if staging != "private":
        assert bytes(view[: len(raw)].numpy()) == raw
    assert bool(requested) == (staging not in ("short_slot", "misaligned"))
    mode = "o_direct" if staging in ("private", "pool") else "buffered"
    stats = store.direct_read_stats["prefix_gap"]
    assert stats["records"] == stats[mode + "_records"] == 1
    assert stats["bytes"] == stats[mode + "_bytes"] == store.loaded_bytes == len(raw)
    assert 0 <= stats["buffer_s"] + stats["io_s"] <= stats["seconds"]
    assert stats["private_buffer_s"] == (stats["buffer_s"] if staging == "private" else 0)


@pytest.mark.parametrize(
    "pieces,abort", [(1, False), (2, False), (4, False), (1, True), (0, False), (0, True)]
)
def test_tiled_gap_streams_only_logical_bytes_in_order(tmp_path, monkeypatch, pieces, abort):
    t = pytest.importorskip("torch")
    if not t.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("nvidia.nvcomp")
    for key, value in {
        "PINNED_GB": "0.002" if pieces else "0.005", "UPLOAD_GB": "0", "REUSE_PARENTS": "1",
        "READERS": "1", "DIRECT": "1", "POOL": "ranges", "SYNC_FREE": "1",
        "RESTORE_STREAM": "1", "CODEC": "bf16e8",
    }.items():
        monkeypatch.setenv("LORE_KV_" + key, value)
    monkeypatch.setattr(kv, "DIRECT_PIECE", (64 if pieces else 16) << 10)
    n = 160
    width = (pieces or 4) * kv.DIRECT_PIECE
    gen = t.Generator().manual_seed(6)
    bits = t.randint(-32768, 32768, (2, 2, n, 8, 128), dtype=t.int16, generator=gen)
    data, ext = kv.encode(t, bits.cuda().view(t.bfloat16), "bf16e8")
    head = kv._HDR.pack(kv.MAGIC, n, 2, 8, 128, kv.CODECS["bf16e8"]) + kv._EXT.pack(*ext)
    name = str(tmp_path / "parent.qkv")
    size = Path(name).write_bytes(head.ljust(kv.HEADER_BYTES, b"\0") + bytes(data))
    assert size > 2 * width
    rows = t.randperm(n, generator=gen)
    whole = t.full_like(bits, -7, device="cuda").view(t.bfloat16)
    store = object.__new__(kv.KVStore)
    store.torch, store.source = t, kv.LocalSource(tmp_path)
    store.arena = SimpleNamespace(
        k=whole[:, 0], kv_all=whole,
        layer_kv=lambda i: (whole[i, 0], whole[i, 1]),
        capacity_rows=lambda key: rows,
        accounting=SimpleNamespace(borrowed_tokens=lambda key: 16),
    )
    store._geometry = lambda: (2, 8, 128)
    store._pinned = None
    store._restores, store.loaded_lengths = [], []
    store.direct_read_stats = {}
    store.loaded_documents = store.loaded_tokens = store.loaded_bytes = 0
    store.prefetched_documents = 0
    store.read_s = store.wait_s = store.copy_s = 0.0
    pf = store.prefetcher = kv.Prefetcher(t, [(0, name)], store.source, parent_names={name})
    try:
        wait(pf, 0)
        handle = pf.take_payload(0)[-1]
        pf.release(handle, None)
        with pf.cv:
            pf._reap()
            pf.pool.clear_parents()
            pressure = None
            if pieces:
                pressure = pf.pool.take(pf.pool.capacity - (2 * width + (32 << 10)))
                assert pressure is not None
            spare = pf.pool.free_bytes()
        offsets = []
        read = store.source.read_range_into

        def inspect(path, offset, length, view):
            offsets.append((offset, length))
            got = read(path, offset, length, view)
            return got - int(abort and len(offsets) == 3)

        monkeypatch.setattr(store.source, "read_range_into", inspect)
        ids = list(range(n))
        if abort:
            with pytest.raises(IOError, match="Short KV range"):
                store._load_record(name, 0, ids, 0, "prefix_gap")
            assert not store.direct_read_stats and whole.view(t.int16).eq(-7).all()
        else:
            assert store._load_record(name, 0, ids, 0, "prefix_gap") == n
            assert offsets == [
                (i, min(size - i, width)) for i in range(0, size, width)
            ]
            out = whole.cpu().view(t.int16)[:, :, rows]
            assert out[:, :, :16].eq(-7).all() and out[:, :, 16:].equal(bits[:, :, 16:])
            stats = store.direct_read_stats["prefix_gap"]
            if pieces:
                assert stats["tiled_bytes"] == size
                assert stats["tiled_reserved_bytes"] == 2 * width
            else:
                assert stats["streamed_bytes"] == size
                assert stats["streamed_ranges"] == len(offsets)
                # The second call must reuse the intact parent even while its
                # first copy is still owned by the prefetcher.
                monkeypatch.setattr(
                    store.source, "read_range_into", lambda *a: pytest.fail("reread")
                )
                whole.fill_(0)
                assert store._load_record(name, 0, ids, 0, "prefix_gap") == n
                out = whole.cpu().view(t.int16)[:, :, rows]
                assert out[:, :, :16].eq(0).all() and out[:, :, 16:].equal(bits[:, :, 16:])
                assert stats["records"] == 1
        t.cuda.synchronize()
        with pf.cv:
            pf._reap()
            assert pf.pool.free_bytes() == spare
            assert bool(pf.pool.parents) == (not pieces and not abort)
            if pressure is not None:
                pf.pool.give(pressure)
        assert store._pinned is None
    finally:
        pf.close()
        store.source.close()
