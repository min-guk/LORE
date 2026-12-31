"""Local slab reads must expose useful progress before the whole record is ready."""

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
