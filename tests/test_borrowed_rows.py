"""Restore only private rows when a physical record crosses a shared page."""

from types import SimpleNamespace

import pytest

from lore.core import kv_store as k


@pytest.mark.parametrize("prefetched", [False, True])
@pytest.mark.parametrize("start,borrowed", [(0, 16), (8, 16), (16, 16), (0, 32)])
def test_restore_leaves_the_parents_pages_intact(start, borrowed, prefetched):
    t = pytest.importorskip("torch")
    n = 32 - start
    whole = t.full((1, 2, 40, 1, 8), -9, dtype=t.bfloat16)
    saved = t.arange(n * 16).reshape(1, 2, n, 1, 8).to(t.bfloat16)
    rows = t.arange(31, -1, -1)
    store = object.__new__(k.KVStore)
    store.torch = t
    store.arena = SimpleNamespace(
        k=whole[:, 0], kv_all=whole, layer_kv=lambda i: (whole[i, 0], whole[i, 1]),
        accounting=SimpleNamespace(borrowed_tokens=lambda key: borrowed),
        capacity_rows=lambda key: rows,
    )
    store._geometry = lambda: (1, 1, 8)
    hdr = (k.MAGIC, n, 1, 1, 8, k.CODECS["bf16"], (0, 0))
    data = saved.view(t.uint8).flatten()
    expected = whole.clone()
    expected[:, :, rows[borrowed:]] = saved[:, :, borrowed - start:]
    if prefetched:
        result = store._restore_payload(data, hdr, data.numel(), 1, list(range(32)),
                                        None, None, start_off=start)
    else:
        buf = t.cat([t.zeros(k.HEADER_BYTES, dtype=t.uint8), data])
        result = store._restore(buf, hdr, data.numel(), 1, list(range(32)), start_off=start)
    assert result == n
    assert t.equal(rows, t.arange(31, -1, -1))
    assert t.equal(whole, expected)


def test_bf16_gpu_scatter_protects_parent_in_single_and_batch():
    from lore.core.kv_scatter import join_scatter, join_scatter_batch

    t = pytest.importorskip("torch")
    if not t.cuda.is_available():
        pytest.skip("GPU scatter needs CUDA")
    generator = t.Generator().manual_seed(2312)
    table = t.randperm(128, generator=generator)
    store = object.__new__(k.KVStore)
    store.arena = SimpleNamespace(
        accounting=SimpleNamespace(borrowed_tokens=lambda key: 16),
        capacity_rows=lambda key: table[key * 64:(key + 1) * 64],
    )
    initial = t.full((2, 2, 128, 8, 128), -77, dtype=t.bfloat16, device="cuda")
    single = initial.clone()
    batch = initial.clone()
    expected = initial.clone()
    parts, commands = [], []
    plane_at = row_at = 0
    for key, start, n in ((0, 0, 43), (1, 8, 33)):
        rows, skip = store._restore_rows(key, start, n)
        assert skip == 16 - start
        private = table[key * 64 + 16:key * 64 + start + n]
        assert t.all(rows[:skip] == -1) and t.equal(rows[skip:], private)
        bits = t.randint(-32768, 32768, (2, 2, n, 8, 128), dtype=t.int16,
                         generator=generator).cuda()
        expected.view(t.int16)[:, :, private.cuda()] = bits[:, :, skip:]
        raw, ext = k.encode(t, bits.view(t.bfloat16), "bf16e8")
        src = t.frombuffer(bytearray(raw), dtype=t.uint8).cuda()
        lo, hi = k.decode_planes(t, src, ext, k.piece_table(raw))
        lo, hi = lo.flatten(), hi.flatten()
        assert lo.numel() == hi.numel() == bits.numel()
        join_scatter(t, lo, hi, rows.cuda(), single, n, e8=True)
        parts.append((lo, hi, rows.cuda()))
        commands.append((plane_at, plane_at, n, row_at, 1))
        plane_at += lo.numel()
        row_at += n
    planes = [t.cat(group) for group in zip(*parts, strict=True)]
    commands = t.tensor(commands, dtype=t.int64, device="cuda").t().contiguous()
    join_scatter_batch(t, *planes, commands, batch, 43)
    for restored in (single, batch):
        assert t.equal(restored.view(t.int16), expected.view(t.int16))


@pytest.mark.parametrize("indexed", [True, False])
def test_lost_parent_cannot_leave_a_hole_before_a_prefetched_segment(indexed):
    store = object.__new__(k.KVStore)
    store._anchor_sub_plan = {5: [(5, "suffix", 16, 32)]}
    store._consumed = set()
    store.prefetcher = SimpleNamespace()
    store._ensure_segment_index = lambda: indexed
    store.model = "test"
    store._seg_by_full_sha = {}
    store._seg_by_b16 = {}
    loads = []
    store._load_prefetched = lambda *args, **kw: loads.append(args[2]) or 16
    with pytest.raises(ValueError, match="missing.*prefix"):
        store.load_into(5, list(range(32)), 5, shared_off=0)
    assert not loads
    assert not store._consumed


@pytest.mark.parametrize("prefetched", [False, True])
def test_reject_a_truncated_bf16_segment_before_writing(prefetched):
    t = pytest.importorskip("torch")
    whole = t.ones((1, 2, 48, 1, 8), dtype=t.bfloat16)
    store = object.__new__(k.KVStore)
    store.torch = t
    store.arena = SimpleNamespace(
        k=whole[:, 0], kv_all=whole, layer_kv=lambda i: (whole[i, 0], whole[i, 1]),
        capacity_rows=lambda key: t.arange(48),
    )
    store._geometry = lambda: (1, 1, 8)
    hdr = (k.MAGIC, 16, 1, 1, 8, k.CODECS["bf16"], (0, 0))
    data = t.zeros(16 * 2 * 8 * 2, dtype=t.uint8)
    with pytest.raises(ValueError, match="prefix"):
        if prefetched:
            store._restore_payload(data, hdr, data.numel(), 5, list(range(48)),
                                   None, None, start_off=16)
        else:
            store._restore(t.zeros(k.HEADER_BYTES + data.numel(), dtype=t.uint8),
                           hdr, data.numel(), 5, list(range(48)), start_off=16)
    assert t.all(whole == 1)


@pytest.mark.parametrize("gap", [False, True])
def test_count_complete_direct_reads_separately_from_prefetch(gap):
    t = pytest.importorskip("torch")
    whole = t.zeros((1, 2, 32, 1, 8), dtype=t.bfloat16)
    hdr = k._HDR.pack(k.MAGIC, 16, 1, 1, 8, k.CODECS["bf16"]) + k._EXT.pack(0, 0)
    data = t.ones((1, 2, 16, 1, 8), dtype=t.bfloat16)
    raw = hdr.ljust(k.HEADER_BYTES, b"\0") + data.view(t.uint8).numpy().tobytes()

    def read_into(name, buf):
        assert name == "parent"
        buf.cast("B")[:] = raw
        return len(raw)

    store = object.__new__(k.KVStore)
    store.torch = t
    store.arena = SimpleNamespace(
        k=whole[:, 0], kv_all=whole, layer_kv=lambda i: (whole[i, 0], whole[i, 1]),
        capacity_rows=lambda key: t.arange(32),
    )
    store._geometry = lambda: (1, 1, 8)
    store._buffer = lambda n: t.empty(n, dtype=t.uint8)
    store._anchor_sub_plan = {5: [(5, "suffix", 16, 32)]}
    store.prefetcher = SimpleNamespace() if gap else None
    store.source = SimpleNamespace(size=lambda name: len(raw), read_into=read_into)
    store.direct_read_stats = {}
    store.loaded_documents = store.loaded_tokens = store.loaded_bytes = 0
    store.loaded_lengths = []
    store.read_s = store.copy_s = 0.0
    store._consumed = set()
    store._ensure_segment_index = lambda: True
    store.resolve_segment_chain = lambda ids, after_tok: [("parent", 0, 16, len(raw))]
    store._load_prefetched = lambda *args, **kw: 16
    length = 32 if gap else 16
    assert store.load_into(5, list(range(length)), 5) == length
    assert t.equal(whole[:, :, :16], data)
    reason = "prefix_gap" if gap else "no_prefetcher"
    assert store.direct_read_stats == {
        reason: {"records": 1, "bytes": len(raw), "seconds": store.read_s},
    }
    assert store.loaded_bytes == len(raw)
