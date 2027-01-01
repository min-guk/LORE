"""Finite KV buffering, plan feasibility, and engine-specific admissions."""

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from lore.core import kv_overlap as m
from lore.core import kv_store as store
from lore.quail import scheduling

MiB = 1024**2
GiB = 1024**3
V = m.Window("vllm", 2 * MiB, 0, 2 * MiB, 20 * MiB, 1000)
Q = replace(V, engine="quail")


def test_close_keeps_both_upload_and_parent_reuse_metrics():
    pytest.importorskip("vllm")
    from lore.vllm.connector import _ConnectorHub

    def reader(n):
        return SimpleNamespace(
            close=lambda: None,
            pool=SimpleNamespace(capacity=4 * GiB),
            upload_capacity=n * MiB,
            read_gap_seconds=lambda: n / 10,
            parent_reuse={"peak_pinned_bytes": n * MiB, "prefetch_hits": n},
            read_s=0.0,
            slot_wait_s=0.0,
            tier_span={},
        )

    hub = _ConnectorHub()
    hub.older_pfs.append(reader(2))
    hub.prefetcher = reader(1)
    hub.close_prefetchers()
    assert [s["upload_bytes"] for s in hub.buffer_stats] == [2 * MiB, MiB]
    assert [s["gap_s"] for s in hub.buffer_stats] == [0.2, 0.1]
    assert hub.parent_reuse == {"peak_pinned_bytes": 2 * MiB, "prefetch_hits": 3}
    hub.close_prefetchers()
    assert hub.buffer_stats == [] and hub.parent_reuse == {}


@pytest.fixture(autouse=True)
def native(monkeypatch):
    for prefix in ("LORE_", "QUAIL_"):
        for name in (
            "KV_OVERLAP_PATH",
            "KV_OVERLAP",
            "KV_PLAN",
            "KV_UPLOAD_GB",
            "KV_SELECTOR",
            "HYBRID_VARIANT",
        ):
            monkeypatch.delenv(prefix + name, raising=False)


def test_device_capacity_real_payload_and_headroom():
    assert m.upload_bytes([2 * GiB], 10 * GiB) == 4 * GiB
    assert m.upload_bytes([2 * GiB], 4 * GiB) <= 2.4 * GiB
    assert m.upload_bytes([2 * GiB], 3 * GiB) == 0
    assert m.upload_bytes([400 * MiB + 1], 3 * GiB) % 4096 == 0
    assert m.upload_bytes([2 * GiB, 210 * MiB], GiB) == 420 * MiB
    assert m.upload_bytes([], 0) == 0


def test_manifest_and_manual_override(monkeypatch):
    source = SimpleNamespace(staging_sizes=(2 * GiB, GiB))
    assert store._staging_size(8 * GiB, [64 * MiB], True, source) == 4 * GiB
    monkeypatch.setenv("LORE_KV_UPLOAD_GB", "1.25")
    assert store._staging_size(8 * GiB, [64 * MiB], True, source) == 1_250_000_000
    monkeypatch.delenv("LORE_KV_UPLOAD_GB")
    monkeypatch.setenv("QUAIL_KV_UPLOAD_GB", "0")
    assert store._staging_size(8 * GiB, [64 * MiB], True, source) == 0


def test_activation_budget_counts_reusable_hbm_once():
    cuda = SimpleNamespace(mem_get_info=lambda: (8 * GiB, 80 * GiB))
    reserve, budget = store._hbm_transfer_budget(SimpleNamespace(cuda=cuda), 2 * GiB)
    assert budget + reserve == 10 * GiB
    assert reserve >= int(4.8 * GiB)


def test_calibrated_auto_is_the_default(monkeypatch, tmp_path):
    from benchmarks.overlap_report import ARMS
    from lore.config import LOREConfig, primary_policy_env

    assert m.MODES == ARMS == ("auto", "all")
    assert m.mode() == "auto" and store.overlap_enabled()
    assert primary_policy_env()["QUAIL_KV_PLAN"] == "calibrated"
    monkeypatch.setattr(store, "calibrated", lambda: True)
    path = tmp_path / "lore.json"
    path.write_text('{"planner": {}}')
    for config in (LOREConfig(), LOREConfig.create(), LOREConfig.load_json(path)):
        assert config.planner.mode == "calibrated"
        with config.activate():
            assert store.plan_mode() == "calibrated" and m.mode() == "auto"
    monkeypatch.setenv("LORE_KV_PLAN", "cost")
    assert store.plan_mode() == "calibrated"
    monkeypatch.setenv("LORE_KV_PLAN", "all")
    assert m.mode() == "all" and not store.fallback_mode()


def test_hybrid_cli_uses_lore_when_mode_is_omitted(monkeypatch, tmp_path):
    import sys

    from benchmarks import run_hybrid

    calls = []
    monkeypatch.setattr(run_hybrid, "run", calls.append)
    argv = ["run_hybrid", "--suite", "sembench", "--groups", "EComm", "--model", "test"]
    for arg in ("--data", "--store", "--out"):
        argv.extend((arg, str(tmp_path)))
    monkeypatch.setattr(sys, "argv", argv)
    run_hybrid.main()
    assert calls[0].mode == "lore" and calls[0].overlap_rounds == 0


def test_report_uses_load_all_from_the_matching_round():
    from collections import defaultdict

    from benchmarks.overlap_report import summarize

    def row(mode, epoch, elapsed):
        return defaultdict(
            int, engine="vllm", mode=mode, round=epoch, query_s=elapsed,
            matches_reference=1, all_evaluated=1,
        )

    auto, control = summarize([
        row("all", 1, 4), row("auto", 1, 1),
        row("auto", 2, 8), row("all", 2, 4),
    ])
    assert auto["mode"] == "auto" and auto["speedup_reference"] == "all"
    assert auto["median_paired_speedup"] == (4 + 0.5) / 2
    assert auto["paired_wins"] == 1
    assert control["mode"] == "all" and control["median_paired_speedup"] == 1


@pytest.mark.parametrize("removed", ["legacy", "upload", "cost"])
def test_removed_modes_are_rejected(monkeypatch, tmp_path, removed):
    monkeypatch.setenv("LORE_KV_OVERLAP", removed)
    with pytest.raises(ValueError, match="Expected 'auto' or 'all'"):
        m.mode()
    control = tmp_path / "mode.json"
    control.write_text('{"mode":"' + removed + '"}')
    monkeypatch.setenv("LORE_KV_OVERLAP_PATH", str(control))
    with pytest.raises(ValueError, match="Expected 'auto' or 'all'"):
        m.mode()


def test_variants_not_silently_replanned(monkeypatch, tmp_path):
    control = tmp_path / "mode.json"
    monkeypatch.setenv("LORE_KV_OVERLAP_PATH", str(control))
    control.write_text('{"mode":"auto"}')
    assert m.mode() == "auto"
    control.write_text('{"mode":"all"}')
    assert m.mode() == "all"
    monkeypatch.setenv("LORE_HYBRID_VARIANT", "lore_cf_grid")
    assert m.mode() == "external" and not store.overlap_enabled()
    assert store._staging_size(8 * GiB, [2 * GiB], True) == 4 * GiB
    monkeypatch.delenv("LORE_HYBRID_VARIANT")
    monkeypatch.setenv("LORE_KV_SELECTOR", "recompute_only")
    assert not store.overlap_enabled()
    control.write_text('{"mode":"oops"}')
    with pytest.raises(ValueError):
        m.mode()


def test_gap_and_staged_copy():
    def sim(w):
        return m.predict([0, 1], [2 * MiB] * 2, [0.6] * 2, 0, 0, 0, w)

    raw = sim(V)
    staged = sim(replace(V, device=2 * MiB))
    assert raw["buffer_gap_s"] == pytest.approx(0.6)
    assert staged["buffer_gap_s"] == pytest.approx(0.1)
    assert staged["staged"] == 2
    assert staged["makespan_s"] < raw["makespan_s"]
    assert sim(replace(V, pinned=4 * MiB))["buffer_gap_s"] == 0
    assert sim(replace(V, pinned=1)) is None


def test_read_gap_merges_overlapping_workers():
    pf = SimpleNamespace(
        read_intervals=[(9.0, 10.0), (3.0, 4.0), (1.0, 5.0), (4.0, 7.0), (11.0, 12.0)]
    )
    assert store.Prefetcher.read_gap_seconds(pf) == pytest.approx(3.0)


def test_all_scored_even_if_prior_empty():
    order, stats = m.choose([1000] * 2, {0: MiB, 1: MiB}, {0: 4.0, 1: 4.0}, [0.2, 0.2], [], 0, V)
    assert stats["choice"] == "all"
    assert stats["scores_s"]["all"] < stats["scores_s"]["calibrated"]
    assert order == [0, 1]


def test_infeasible_all_recomputes_oversize_only():
    args = ([1000] * 2, {0: 3 * MiB, 1: MiB}, {0: 1.0, 1: 4.0}, [0.2, 0.2], [1], 0, V)
    order, stats = m.choose(*args)
    assert order == [1]
    assert stats["scores_s"]["all"] is None
    with pytest.raises(ValueError, match="Load All"):
        m.choose(*args, force_all=True)


def test_ancestor_before_child_and_missing_parent():
    args = ([500, 800, 1000], {0: MiB, 2: MiB}, {0: 2.0, 1: 0.2, 2: 3.0}, [0.1] * 3, [0], 0, Q)
    assert m.choose(*args, parents=[2, None, None], force_all=True)[0] == [2, 0]
    assert m.choose(*args, parents=[2, None, 1], force_all=True)[0] == []
    assert m.choose(*args, parents=[2, None, 1], resident=[1], force_all=True)[0] == [2, 0]


def test_interleaving_depends_on_engine():
    def estimate(w):
        return m.predict([0, 1], [2 * MiB] * 2, [0.2, 0.2], 4.0, 4000, 0, w)

    assert estimate(V)["buffer_gap_s"] > estimate(Q)["buffer_gap_s"]
    assert estimate(V)["chunk_tokens"] == 1000
    assert m.quail_budget(1000, MiB, 2 * MiB, 0.001) == 500
    assert m.quail_budget(1000, 0, 2 * MiB, 0.001, 128) == 128


def test_shared_pass_bound_at_actual_admission(monkeypatch):
    monkeypatch.setattr(store, "pcie_h2d_bps", lambda: 32 * GiB)
    monkeypatch.setattr(store, "pass_host_s", lambda: 0)
    monkeypatch.setattr(store, "min_pass_cap", lambda *_: 128)
    pf = SimpleNamespace(
        _mean_file_bytes=lambda: MiB,
        pool=SimpleNamespace(spans=[(0, MiB)], ranges=True, capacity=16 * MiB),
        rate=2 * MiB, num_readers=1, upload_pool=None, cv=threading.Condition(),
    )
    def budget():
        seconds = store.Prefetcher.safe_buffer_seconds(pf)
        return store.analytical_pass_cap(seconds, 0.001)
    assert budget() == 500 and pf.overlap_caps == 1
    pf.upload_pool = SimpleNamespace(spans=[(0, MiB)])
    assert budget() == 1000
    pf.pool.spans = pf.upload_pool.spans = []
    assert budget() == 128
    monkeypatch.setenv("LORE_KV_OVERLAP", "all")
    assert budget() > 1000 and pf.overlap_caps == 3


def test_quail_order_applied_at_store_boundary(monkeypatch):
    records = [(0, "a"), (1, "b"), (2, "extra")]
    kv = SimpleNamespace(overlap_order=[1, 0], columnar_index=None,
                         _ensure_segment_index=lambda: False, torch=None,
                         source=None, name=lambda ids: ids)
    seen = []
    monkeypatch.setattr(store, "Prefetcher", lambda _, plan, *a, **kw: seen.append(plan))
    store.KVStore.start_prefetch(kv, records, planned=2, shared_offsets={0: 0, 1: 0})
    assert seen[-1] == [records[1], records[0], records[2]]
    assert kv.overlap_read_order == [1, 0] and records[0] == (0, "a")
    for kwargs in ({"planned": 2, "shared_offsets": {1: 16}}, {"planned": 3},
                   {"planned": 2, "limits": {1: 16}}):
        store.KVStore.start_prefetch(kv, records, **kwargs)
        assert seen[-1] == records
    assert scheduling.order_reads(kv, [records[0]] * 2, 2, {}) == [records[0]] * 2
    monkeypatch.setenv("LORE_KV_OVERLAP", "all")
    store.KVStore.start_prefetch(kv, records, planned=2)
    assert seen[-1] == records


def test_keep_candidates_for_calibrated_overlap(monkeypatch):
    monkeypatch.setattr(store, "_profitable_read", lambda *_: False)
    monkeypatch.setenv("LORE_KV_SELECTOR", "native")
    monkeypatch.setenv("LORE_KV_PLAN", "calibrated")
    assert store.worth_loading(42)
    monkeypatch.setenv("LORE_KV_PLAN", "adaptive")
    assert not store.worth_loading(42)


def test_packing_and_invalid_rates():
    a = ([0, 1, 2], [1500000, 1400000, 300000], [3, 2, 1])
    assert m.read_order(*a, V) == [0, 2, 1]
    assert m.read_order(*a, replace(V, schedule=False)) == [0, 1, 2]
    with pytest.raises(ValueError):
        replace(V, h2d=float("nan"))


def test_no_inflight_fallback_when_load_all_forced(monkeypatch):
    monkeypatch.setattr(store, "calibrated", lambda: True)
    monkeypatch.setenv("QUAIL_KV_FALLBACK", "1")
    monkeypatch.setenv("QUAIL_KV_REPLAN", "1")
    monkeypatch.setenv("LORE_KV_OVERLAP", "all")
    assert store.fallback_mode() == 0
    assert not store.replan_enabled()
    monkeypatch.setenv("LORE_KV_OVERLAP", "auto")
    assert store.fallback_mode() == 1
    assert store.replan_enabled()


def test_oversize_best_density_job_does_not_hide_usable_files():
    order, stats = m.choose(
        [900, 100],
        {0: 3 * MiB, 1: MiB},
        {0: 40.0, 1: 2.0},
        [0.2, 0.2],
        [],
        0.0,
        V,
    )
    assert order == [1]
    assert stats["scores_s"]["all"] is None


def test_tier_jobs_keep_placement_and_use_independent_lanes():
    fast = {"alpha_s": 0.0, "connections": 1, "chunk": 4 * MiB, "conn_Bps": MiB, "agg_Bps": MiB}
    sources = {0: "ssd", 1: "ssd", 2: "ssd"}
    jobs = store.overlap_tiers(
        {i: MiB for i in range(3)}, sources, {"ssd": fast, "remote": fast}, {0: "remote"}
    )
    assert jobs == {0: ("remote", 1.0), 1: ("ssd", 1.0), 2: ("ssd", 1.0)}
    sim = m.predict(
        [0, 1, 2], [MiB] * 3, [0.1] * 3, 0, 0, 0, replace(V, pinned=4 * MiB, tier_jobs=jobs)
    )
    assert sim["io_s"] == pytest.approx(2.0)
    assert sim["read_stops_s"] == []


def test_gap_intervals_include_h2d_and_host_delay():
    sim = m.predict([0, 1, 2], [2 * MiB] * 3, [0.6] * 3, 0, 0, 0, V)
    assert sim["read_stops_s"][0] == pytest.approx((1.0, 1.6))
    assert sum(end - start for start, end in sim["read_stops_s"]) == pytest.approx(
        sim["buffer_gap_s"]
    )
    landed = m.predict([0], [2 * MiB], [0.6], 0, 0, 0, replace(Q, device=2 * MiB, landed=True))
    assert landed["makespan_s"] == pytest.approx(1.7)


def test_profile_carries_measured_dma_bandwidth(monkeypatch):
    monkeypatch.setenv("LORE_KV_H2D_BPS", "53000000000")
    assert store.pcie_h2d_bps() == 53e9
    monkeypatch.setenv("LORE_KV_H2D_BPS", "nan")
    with pytest.raises(ValueError, match="H2D"):
        store.pcie_h2d_bps()


def test_cuda_upload_buffer_bytes_and_exclusive_ownership(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Needs a CUDA GPU")
    monkeypatch.setattr(store, "_UPLOAD", {})
    first, second = object(), object()
    try:
        capacity = store._ensure_upload_pool(torch, 72 * MiB, owner=first)
        assert capacity is not None and capacity.capacity == 144 * MiB
        assert store._ensure_upload_pool(torch, MiB, owner=second) is None
        store._release_upload_owner(first)
        shrunk = store._ensure_upload_pool(torch, 24 * MiB, owner=second)
        assert shrunk.capacity == 64 * MiB
    finally:
        store._release_upload_owner(first)
        store._release_upload_owner(second)
        store.release_upload_buffer()


def test_persistent_hbm_reuses_inactive_whole_segments_only(monkeypatch):
    cuda = SimpleNamespace(
        mem_get_info=lambda: (6 * GiB, 80 * GiB),
        memory_stats=lambda: {
            "reserved_bytes.all.current": 70 * GiB,
            "active_bytes.all.current": 61 * GiB,
            "inactive_split_bytes.all.current": 2 * GiB,
        },
    )
    torch = SimpleNamespace(cuda=cuda)
    telemetry = {}
    assert store._releasable_cuda_bytes(torch) == 7 * GiB
    budget = store._hbm_transfer_budget(torch, GiB, persistent=True, telemetry=telemetry)
    assert sum(budget) == 14 * GiB
    assert telemetry["allocator_releasable_bytes"] == 7 * GiB
    assert telemetry["driver_free_bytes"] == 6 * GiB
    assert store._staging_size(budget[1], [2 * GiB], True) >= 2 * GiB
    assert sum(store._hbm_transfer_budget(torch, GiB)) == 7 * GiB
    monkeypatch.setenv("LORE_KV_OVERLAP", "all")
    assert sum(store._hbm_transfer_budget(torch, GiB, persistent=True)) == 14 * GiB


def test_gpu_identity_includes_negotiated_width(monkeypatch):
    from benchmarks import hybrid_environment as env

    def fake(command, text):
        if command[0] != "nvidia-smi":
            return "GPU-01"
        assert "pcie.link.width.current" in command[2]
        return "GPU-01, H100, 9, 0000:bc:00.0, driver, 80000, 350, 5, 16, 8"

    monkeypatch.setattr(env.subprocess, "check_output", fake)
    assert env.gpu_identity().endswith("16, 8")
