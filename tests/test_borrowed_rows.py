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
