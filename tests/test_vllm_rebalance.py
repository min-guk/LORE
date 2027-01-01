"""Regression tests for online vLLM KV selection and long-prefix calibration."""

import threading
from types import SimpleNamespace

import pytest

from lore.core import kv_overlap as overlap
from lore.core import kv_store as store

MB = 1_000_000


@pytest.fixture
def pf(monkeypatch):
    monkeypatch.setattr(store, "time", SimpleNamespace(perf_counter=lambda: 1.0))
    monkeypatch.setattr(store, "reader_bps", lambda: 0)
    monkeypatch.setattr(store, "fallback_gated", lambda: True)
    monkeypatch.setattr(store, "pass_host_s", lambda: 0.002)
    reader = object.__new__(store.Prefetcher)
    reader.__dict__.update(
        cv=threading.Condition(),
        source=SimpleNamespace(tier=lambda name: "local", size=lambda name: 2000 * MB),
        model={"alpha_s": 0.001, "chunk": 16 * MB, "agg_Bps": 6000 * MB},
        recent=[(j / 100.0, 48 * MB) for j in range(1, 101)],
        read_bytes=4800 * MB,
        last_bytes_at=1.0,
        started=0.0,
        reading={1},
        inflight={1},
        closed=False,
        blocked=[],
        blocked_since=None,
        space_waiters=0,
        plan=[(1, "last")],
        claimed=set(),
        ready={},
        uploaded={},
        limits={},
        progress={},
        _dual_queue=False,
    )
    return reader


def test_observing_short_window_does_not_create_slow_read(pf):
    assert pf._read_rate() == 4800 * MB
    for _ in range(3):
        assert pf.observed_tier_bps() == 4800 * MB
        assert not pf.slower_than_planned()
    assert pf._read_rate() == 4800 * MB
    assert len(pf.recent) == 100


def test_windows_preserve_backpressure_and_exclude_prior_wave(pf):
    pf.blocked = [(0, 0.25)]
    pf.recent = pf.recent[25:]
    pf.observed_tier_bps()
    assert pf._read_rate() == 4800 * MB
    pf._wave_started = 0.75
    pf.recent = [(t, 12 * MB if t > 0.75 else n) for t, n in pf.recent]
    assert pf._read_rate() == 1200 * MB
    assert pf.observed_tier_bps() == 1200 * MB
    assert not pf.slower_than_planned()  # still settling
    assert pf.slower_than_planned(settle_s=0)
    pf.space_waiters = 1
    assert not pf.slower_than_planned(settle_s=0)


@pytest.mark.parametrize(("prefill", "expected"), [(1.8, []), (0.979, []), (0.1, [1])])
def test_switch_requires_net_savings(pf, prefill, expected):
    pf._effective_rate = lambda: 2000 * MB
    trace = {}
    result = pf.rebalance_plan(0.02, {1}, (), lambda _: prefill, trace=trace)
    assert result["demote"] == expected
    assert trace["remaining_io_s"] == 1.0
    assert trace["predicted_gain_s"] == pytest.approx(0.88 if expected else 0)


def test_reprice_after_each_move(pf):
    pf._effective_rate = lambda: 2000 * MB
    pf.plan.append((2, "another"))
    result = pf.rebalance_plan(0.0, {1, 2}, (), lambda _: 0.85)
    assert result["demote"] == [1]


def test_pending_reads_hold_full_buffers_but_only_pay_remaining_io(pf):
    pf.progress["last"] = 1500 * MB
    jobs = pf.pending_reads({1: 0.5})
    win = overlap.Window("vllm", overlap.aligned(2000 * MB), 0, 1000 * MB, 10e9, 8192, pending=jobs)
    sim = overlap.predict([0], [2000 * MB], [0.5], 0, 0, 0, win)
    assert sim["buffer_gap_s"] == pytest.approx(0.5)
    assert sim["io_s"] == pytest.approx(3.0)
    assert sim["makespan_s"] == pytest.approx(3.5)
    # Recomputing the new wave does not cancel old reads.
    assert overlap.predict([], [], [], 0, 0, 0, win)["makespan_s"] == pytest.approx(1.0)
    pf.upload_pool = object()
    pf.uploaded[1] = (0, None, 2000 * MB - store.HEADER_BYTES, None, None)
    landed = pf.pending_reads({1: 0.5}, suffixes={1: 72})[0]
    assert landed.unread == 0
    assert landed.size == 2000 * MB - store.HEADER_BYTES
    assert landed.suffix_tokens == 72
    pf.claimed.add(1)
    assert pf.pending_reads({1: 0.5}) == ()


def test_first_fit_waits_for_a_contiguous_range_and_merges_both_sides():
    pool = overlap._Pool(10)
    pool.hold(4, 1.0)
    pool.hold(5, 2.0)
    pool.expire(1.0)
    # The leading four and trailing one cannot hold a single five-byte file.
    assert not pool.fits(5)
    assert pool.available(5, 1.0) == 2.0
    assert pool.fits(10)


def test_parallel_readers_wait_for_second_dma_when_first_span_is_too_small():
    unit = 1 << 20
    win = overlap.Window(
        "vllm", 10 * unit, 10 * unit, 10 * unit, 10 * unit, 8192,
        tier_jobs={0: ("a", 0.4), 1: ("b", 1.0), 2: ("a", 0.5)}, local_readers=2,
    )
    sim = overlap.predict([0, 1, 2], [4 * unit, 5 * unit, 5 * unit], [0.5] * 3, 0, 0, 0, win)
    assert sim["read_stops_s"] == [(1.0, 1.5)]
    assert sim["io_s"] == pytest.approx(2.0)


@pytest.mark.parametrize("suffix,ready,admitted", [(10, 0.5, 2), (11, 0.5, 1), (10, 1.1, 1)])
def test_vllm_final_chunk_accounts_for_ready_prefixes_and_suffix_budget(suffix, ready, admitted):
    unit = 1 << 20
    # 180 replay tokens leave 20 slots in the second step. An older load
    # already needs ten, and both its read and the new read can overlap.
    job = overlap.PendingRead(unit, unit, 0.1, False, "a", 0.3, 10)
    win = overlap.Window(
        "vllm", 2 * unit, 2 * unit, unit, 10 * unit, 100, tier_jobs={0: ("b", ready)},
        pending=(job,), local_readers=2, suffix_tokens=(suffix,),
    )
    sim = overlap.predict([0], [unit], [0.1], 1.8, 180, 0, win)
    assert sim["last_step_restores"] == admitted


def test_recomputed_suffix_consumes_the_remaining_vllm_budget():
    unit = 1 << 20
    win = overlap.Window("vllm", unit, unit, 10 * unit, 10 * unit, 100, suffix_tokens=(10, 11))
    # The second prefix cannot be read. Its suffix leaves only nine slots.
    order, sim = overlap.choose(
        [1000, 180], {0: unit}, {0: 10.0, 1: 1.8}, [0.1, 0.1], [0], 0, win,
    )
    assert order == [0]
    assert sim["chunks"] == 2
    assert sim["last_step_restores"] == 0


def test_current_step_has_not_executed_when_connector_replans(monkeypatch):
    pytest.importorskip("vllm")
    from lore.vllm.connector import _running_prefill_s

    monkeypatch.setattr(store, "incremental_prefill_seconds", lambda n, start: n - start)
    step = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["cached", "decoding", "preempted"], num_computed_tokens=[8192, 50, 0]
        ),
        scheduled_new_reqs=[SimpleNamespace(req_id="new", num_computed_tokens=32)],
        num_scheduled_tokens={"cached": 4096, "new": 1024, "decoding": 1},
    )
    ends = {"cached": 19000, "new": 1024, "decoding": 50, "preempted": 512}
    assert _running_prefill_s(step, ends) == 19000 - 8192 + 1024 - 32


def test_long_calibration_respects_context_and_rejects_apc():
    pytest.importorskip("vllm")
    from benchmarks.multimodal.calibrate_and_run import _long_text_prefill

    backend = SimpleNamespace(
        tokenizer=SimpleNamespace(vocab_size=2048),
        reset_query_state=lambda: None,
        llm=SimpleNamespace(generate=lambda req, *a, **kw: [SimpleNamespace(**req[0])]),
    )
    points = _long_text_prefill(backend, 24576)
    assert [p["tokens"] for p in points] == [512, 8192, 16384, 20480]
    assert [p["tokens"] for p in points if p["held_out"]] == [20480]
    assert all(len(p["samples_ms"]) == 3 for p in points)
    backend.llm.generate = lambda req, *a, **kw: [SimpleNamespace(**req[0], num_cached_tokens=16)]
    with pytest.raises(RuntimeError, match="cached prefix"):
        _long_text_prefill(backend, 8193)


def test_refreshed_forecast_does_not_charge_pending_files_twice():
    from benchmarks.overlap_report import forecast

    first = {
        "snapshot_s": 7.0,
        "makespan_s": 3.0,
        "scores_s": {"all": 4.0},
        "buffer_gap_s": 1.0,
        "elapsed_gap_s": 0.0,
    }
    last = {
        "snapshot_s": 7.5,
        "makespan_s": 4.0,
        "scores_s": {"all": 5.0},
        "buffer_gap_s": 2.0,
        "elapsed_gap_s": 0.25,
    }
    assert forecast([first, last]) == (4.5, 5.5, 2.25)


def test_storage_probe_reuses_reader_and_drains_single_slot(tmp_path, monkeypatch):
    import torch

    from benchmarks.run_hybrid import lore_read_profile

    monkeypatch.setenv("LORE_KV_POOL", "slots")
    monkeypatch.setenv("LORE_KV_READERS", "2")
    monkeypatch.setenv("LORE_KV_DIRECT", "0")
    monkeypatch.setitem(store._POOL, "slots", [torch.empty(1 << 20, dtype=torch.uint8)])
    hdr = bytearray(store.HEADER_BYTES)
    store._HDR.pack_into(hdr, 0, store.MAGIC, 4, 1, 1, 1, store.CODECS["bf16"])
    files = [tmp_path / f"{i}.qkv" for i in range(3)]
    for i, path in enumerate(files):
        path.write_bytes(bytes(hdr) + bytes([i]) * 16)
    probe = lore_read_profile(files)
    assert probe["method"] == "lore_full_documents"
    assert probe["documents"] == len(files)
    assert probe["bytes"] == sum(p.stat().st_size for p in files)
    assert probe["readers"] == 2
    assert len(probe["seconds"]) == len(probe["physical_bytes"]) == 3
    assert all(t > 0 for t in probe["seconds"])
    assert probe["GBps"] > 0


def test_all_includes_unmodified_control_order():
    mib = 1 << 20
    lengths = [500, 400, 200]
    sizes = {0: 5 * mib, 1: 4 * mib, 2: 2 * mib}
    win = overlap.Window("vllm", 7 * mib, 12 * mib, mib, 100 * mib, 8192)
    assert overlap.read_order(range(3), sizes, lengths, win) == [0, 2, 1]
    args = lengths, sizes, dict.fromkeys(range(3), 20.0), [0.5, 0.4, 0.2], {0, 1, 2}, 0.0, win
    control, base = overlap.choose(*args, force_all=True)
    order, selected = overlap.choose(*args)
    assert order == control == [0, 1, 2]
    assert selected["scores_s"]["all_original_order"] == base["makespan_s"]
    assert selected["makespan_s"] <= base["makespan_s"]


def test_single_request_does_not_size_the_persistent_pool(monkeypatch):
    mib = 1 << 20
    source = SimpleNamespace(staging_sizes=(2687570464, 2668052528))
    monkeypatch.setattr(store, "host_pinned_ceiling", lambda: 3 << 30)
    monkeypatch.setattr(store, "host_memory_info", lambda: (32 << 30, 24 << 30))
    assert store._persistent_pinned_floor(source) == 80 * 64 * mib
    monkeypatch.setattr(store, "host_memory_info", lambda: (32 << 30, 12 << 30))
    assert store._persistent_pinned_floor(source) <= 0.30 * (12 << 30)
    assert store._persistent_pinned_floor(None) == 3 << 30


def test_slot_reservations_cannot_overtake_but_reads_can_overlap(tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("LORE_KV_POOL", "slots")
    monkeypatch.setenv("LORE_KV_READERS", "2")
    monkeypatch.setenv("LORE_KV_DIRECT", "0")
    monkeypatch.setenv("LORE_KV_UPLOAD_GB", "0")
    slots = [torch.empty(1 << 20, dtype=torch.uint8) for _ in range(2)]
    monkeypatch.setitem(store._POOL, "slots", slots)
    hdr = bytearray(store.HEADER_BYTES)
    store._HDR.pack_into(hdr, 0, store.MAGIC, 4, 1, 1, 1, store.CODECS["bf16"])
    files = [tmp_path / f"{i}.qkv" for i in range(2)]
    for path in files:
        path.write_bytes(bytes(hdr) + bytes(16))
    first, second, allow_first = (threading.Event() for _ in range(3))
    take = store.Prefetcher._take_slot
    both_reading = threading.Barrier(2, timeout=5)
    source = store.LocalSource(str(tmp_path))
    read = source.read_into

    def reserve(pf, name, anchor):
        if anchor == 0:
            first.set()
            allow_first.wait(5)
        else:
            second.set()
        return take(pf, name, anchor)

    def concurrent_read(*args):
        both_reading.wait()
        return read(*args)

    monkeypatch.setattr(store.Prefetcher, "_take_slot", reserve)
    monkeypatch.setattr(source, "read_into", concurrent_read)
    pf = store.Prefetcher(
        torch, [(i, str(p)) for i, p in enumerate(files)], source, persistent=True
    )
    try:
        assert first.wait(2)
        assert not second.wait(0.1)
        allow_first.set()
        assert second.wait(2)
        for a in range(2):
            pf.release(pf.take(a)[-1], None)
        assert sorted(t["queue_index"] for t in pf.read_trace) == [0, 1]
    finally:
        allow_first.set()
        pf.close()
        source.close()


def test_per_device_rates_use_active_time_not_sum_of_worker_time():
    from benchmarks.run_hybrid import _device_rates

    def event(i, start):
        return {"queue_index": i, "start_s": start, "duration_s": 2.0, "bytes": 100}

    trace = [event(0, 0), event(1, 1), event(2, 2), event(3, 5)]
    rates = _device_rates(trace, ["a", "a", "b", "a"])
    assert rates == {"a": 60, "b": 50}


def test_drive_order_requires_a_faster_feasible_schedule():
    mib = 1 << 20
    jobs = {i: (d, 1.0) for i, d in enumerate("aabb")}
    win = overlap.Window(
        "vllm", 6 * mib, 4 * mib, mib, 20 * mib, 8192, tier_jobs=jobs, local_readers=2
    )
    args = (
        [40, 30, 20, 10],
        dict.fromkeys(jobs, mib),
        dict.fromkeys(jobs, 9),
        [0.1] * 4,
        set(jobs),
        0,
    )
    order, s = overlap.choose(*args, win)
    assert s["drive_order"] and order == [0, 2, 1, 3]
    assert s["scores_s"]["all_original_order"] > s["makespan_s"]
    assert overlap.choose(*args, win, force_all=True)[0] == list(range(4))
    # A parent dependency takes precedence over disk placement.
    order, _ = overlap.choose(*args, win, parents=[None, 0, 1, 2])
    assert order == list(range(4))


def test_physical_read_lanes_are_limited_by_worker_count():
    mib = 1 << 20
    jobs = {i: (d, 1.0) for i, d in enumerate("abcd")}
    win = overlap.Window(
        "vllm", 6 * mib, 4 * mib, mib, 20 * mib, 8192, tier_jobs=jobs, local_readers=2
    )
    sim = overlap.predict(list(jobs), [mib] * 4, [0.1] * 4, 0, 0, 0, win)
    assert sim["io_s"] == 2


def test_local_calibration_uses_the_target_of_a_symlink(tmp_path):
    file = tmp_path / "data"
    file.write_bytes(bytes(32))
    link = tmp_path / "alias"
    link.symlink_to(file)
    source = store.LocalSource(str(tmp_path))
    try:
        dev = str(file.stat().st_dev)
        model = {"device_Bps": {dev: 16}}
        assert store._profiled_drives(source, model, {1: str(link)}) == {1: (dev, 2)}
        assert store._profiled_drives(source, {"device_Bps": {"unknown": 1}}, {1: str(link)}) == {}
    finally:
        source.close()


def test_lore_storage_sample_keeps_rare_devices_even_between_quantiles():
    from benchmarks.run_hybrid import _lore_probe_files

    # The fourth device has one record outside the old size quantiles.
    class Record:
        def __init__(self, rank):
            self.st_dev = 3 if rank == 2 else rank % 3
            self.st_size = 2600 * (1 << 20) - rank

        def stat(self):
            return self

    files = [Record(i) for i in range(16)]
    selected = _lore_probe_files(files)
    assert len(set(selected)) == 9
    assert {f.st_dev for f in selected} == {0, 1, 2, 3}
    assert selected[0] is files[0] and selected[-1] is files[-1]
    assert _lore_probe_files(files[:8]) == files[:8]
