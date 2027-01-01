"""Local KV reads must expose useful progress before the whole record is ready."""

import mmap
import threading

import pytest

from lore.core import kv_store as k


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("parts", [1, 2])
def test_slab_reports_progress_before_next_piece(tmp_path, monkeypatch, direct, parts):
    for prefix in ("QUAIL_", "LORE_"):
        monkeypatch.setenv(prefix + "KV_DIRECT", str(int(direct)))
        monkeypatch.delenv(prefix + "KV_EMULATE_S3", raising=False)
    chunk = 1 << 20
    monkeypatch.setattr(k, "DIRECT_PIECE", chunk)
    monkeypatch.setattr(k, "optimal_local_io_threads", lambda _: parts)
    src = k.LocalSource(tmp_path)
    length = 8 * chunk + 123
    base = 8192
    src._segments["logical"] = ("pack", base, length)
    monkeypatch.setattr(src, "_get_cached_fd", lambda _, direct=False: int(direct))
    local = threading.local()
    events = []
    reads = []

    def report(name, n):
        events.append((name, n))
        local.reported = True

    def read(fd, views, offset):
        assert fd == int(direct)
        assert offset >= base
        assert getattr(local, "reported", True), "missing intermediate progress"
        local.reported = False
        n = len(views[0])
        reads.append(n)
        return n

    src.on_bytes = report
    monkeypatch.setattr(k.os, "preadv", read)
    buf = mmap.mmap(-1, 9 * chunk)
    assert src.read_range_into("logical", 0, length, memoryview(buf)) == length
    buf.close()
    src.close()
    assert len(events) == len(reads)
    assert all(name == "logical" and 0 < n <= chunk for name, n in events)
    assert sum(n for _, n in events) == length
    assert sum(reads) == (length if not direct else 8 * chunk + k.DIRECT_ALIGN)


@pytest.mark.parametrize("direct", [False, True])
def test_short_slab_read_counts_only_bytes_read(tmp_path, monkeypatch, direct):
    for prefix in ("QUAIL_", "LORE_"):
        monkeypatch.setenv(prefix + "KV_DIRECT", str(int(direct)))
        monkeypatch.delenv(prefix + "KV_EMULATE_S3", raising=False)
    src = k.LocalSource(tmp_path)
    monkeypatch.setattr(src, "_get_cached_fd", lambda _, direct=False: int(direct))
    monkeypatch.setattr(k, "optimal_local_io_threads", lambda _: 2)
    monkeypatch.setattr(k.os, "preadv", lambda fd, views, offset: 4096 if not offset else 0)
    events = []
    src.on_bytes = lambda name, n: events.append((name, n))
    buf = mmap.mmap(-1, 8 << 20)
    with pytest.raises(IOError, match="short range read"):
        src.read_range_into("pack", 0, len(buf), memoryview(buf))
    src.close()
    assert events == [("pack", 4096)]


@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("mode", ["whole", "prefix", "ranges"])
def test_buffered_files_report_each_piece_once(tmp_path, monkeypatch, parts, mode):
    for prefix in ("QUAIL_", "LORE_"):
        monkeypatch.setenv(prefix + "KV_DIRECT", "0")
        monkeypatch.delenv(prefix + "KV_EMULATE_S3", raising=False)
    chunk = 64 << 10
    monkeypatch.setattr(k, "DIRECT_PIECE", chunk)
    monkeypatch.setattr(k, "SPLIT_MIN_BYTES", chunk)
    monkeypatch.setattr(k, "read_split", lambda size=None: parts)
    path = tmp_path / "sample.qkv"
    data = bytes(range(251)) * 4001
    path.write_bytes(data)
    src = k.LocalSource(tmp_path)
    local = threading.local()
    events = []
    preadv = k.os.preadv

    def read(fd, views, offset):
        assert getattr(local, "reported", True), "progress missing before the next read"
        local.reported = False
        return preadv(fd, views, offset)

    def report(name, n):
        assert name == str(path)
        local.reported = True
        events.append(n)

    src.on_bytes = report
    monkeypatch.setattr(k.os, "preadv", read)
    out = bytearray(len(data))
    try:
        if mode == "ranges":
            spans = [(3 * chunk, 2 * chunk + 3, chunk), (10, chunk, 0)]
            expected = data[10 : 10 + chunk] + data[3 * chunk : 5 * chunk + 3]
            got = src.read_ranges_into(str(path), spans, memoryview(out))
        else:
            limit = 7 * chunk + 89 if mode == "prefix" else None
            expected = data[:limit]
            got = src.read_into(str(path), memoryview(out), limit)
    finally:
        src.close()
    assert got == sum(events) == len(expected)
    assert out[:got] == expected
    assert all(0 < n <= chunk for n in events)


def test_progress_prevents_false_stall_during_long_document(tmp_path, monkeypatch):
    from types import SimpleNamespace

    for prefix in ("QUAIL_", "LORE_"):
        monkeypatch.setenv(prefix + "KV_DIRECT", "0")
        monkeypatch.delenv(prefix + "KV_EMULATE_S3", raising=False)
    path = tmp_path / "sample.qkv"
    chunk = 64 << 10
    path.write_bytes(bytes(10 * chunk))
    src = k.LocalSource(tmp_path)
    clock = [0.0]
    monkeypatch.setattr(k, "DIRECT_PIECE", chunk)
    monkeypatch.setattr(k, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(k, "reader_bps", lambda: 0)
    pf = object.__new__(k.Prefetcher)
    pf.__dict__.update(
        cv=threading.Condition(), model={"chunk": chunk, "agg_Bps": 10 * chunk, "alpha_s": 0},
        source=src, recent=[], progress={}, read_bytes=0, last_bytes_at=None,
        _tier_recent={}, _tier_bytes={}, reading={0}, space_waiters=0, started=0.0,
        ready={}, uploaded={}, blocked=[], blocked_since=None,
    )
    src.on_bytes = pf._on_bytes
    preadv = k.os.preadv

    def slow():
        return k.rebalance_rates(pf, withheld={0}, pending={})[2]

    def read(fd, views, offset):
        clock[0] += 0.1
        if clock[0] > 0.5:
            assert not slow()
        return preadv(fd, views, offset)

    monkeypatch.setattr(k.os, "preadv", read)
    try:
        out = memoryview(bytearray(10 * chunk))
        src.read_into(str(path), out)
        assert clock[0] > 0.9 and not slow()
        clock[0] += 0.6
        assert slow()  # Genuine silence still permits a fallback.
    finally:
        src.close()


def test_failed_direct_stripe_waits_for_other_writers(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    page = k.DIRECT_ALIGN
    second_started = threading.Event()
    release_second = threading.Event()
    first_failed = threading.Event()

    def read(fd, views, offset):
        if not offset:
            assert second_started.wait(3)
            first_failed.set()
            raise OSError("stripe failed")
        second_started.set()
        assert release_second.wait(3)
        return len(views[0])

    with ThreadPoolExecutor(2) as workers, ThreadPoolExecutor(1) as caller:
        monkeypatch.setattr(k, "_split_pool", lambda n: workers)
        monkeypatch.setattr(k, "SPLIT_MIN_BYTES", page)
        monkeypatch.setattr(k.os, "preadv", read)
        buf = memoryview(bytearray(2 * page))
        op = caller.submit(k._read_direct_striped, -1, buf, len(buf), "record", 2)
        try:
            assert first_failed.wait(3)
            with pytest.raises(TimeoutError):
                op.result(timeout=0.1)
        finally:
            release_second.set()
        with pytest.raises(OSError, match="stripe failed"):
            op.result(timeout=3)
