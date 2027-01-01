"""Verify the actual connector's restore ordering without allocating CUDA memory."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("fused,cap,origin", [
    (False, 128, None), (True, 128, None), (True, 96, None),
    (True, 128, 0), (True, 128, 16),
])
def test_vllm_decode_precedes_page_reuse_fence(monkeypatch, fused, cap, origin):
    pytest.importorskip("vllm")
    import torch
    import lore.vllm.connector as c

    steps = []
    covered = []
    prior, released = object(), object()

    class Event:
        def __init__(self, enable_timing=False):
            self.key = prior if not steps else released

        def record(self, stream):
            steps.append("prior" if stream is compute else "done")

    class Scatter:
        def __getitem__(self, grid):
            def scatter(*args, **kw):
                if origin is not None:
                    # Full snapshot starts at 0, delta starts at 16. APC owns
                    # the first block, so their source offsets must differ.
                    assert args[5] == 16 - origin
                steps.append("scatter")
            return scatter

    compute = SimpleNamespace(wait_stream=lambda stream: steps.append("forward"))
    restore = SimpleNamespace(wait_event=lambda ev: steps.append("fence" if ev.key is prior else "h2d"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: compute)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(c.kv_store, "restore_stream", lambda *args: restore)
    monkeypatch.setattr(c, "_vllm_join_scatter_kernel", Scatter())
    monkeypatch.setattr(c, "_vllm_bf16_scatter_kernel", Scatter())
    monkeypatch.setattr(c, "lore_env", lambda k, default="": default)
    monkeypatch.setattr(c.kv_store, "restore_batch_bounds", lambda *a, **kw: (1, cap))
    monkeypatch.setattr(c.kv_store, "batch_restore", lambda: True)
    payload = torch.zeros(64, dtype=torch.uint8)
    codec = c.kv_store.CODECS["bf16e8"] if fused else -1
    stored_length = 35 - origin if origin is not None else 16
    header = (c.kv_store.MAGIC, stored_length, 1, 1, 1, codec, ())
    pf = SimpleNamespace(
        claim=covered.append,
        take_payload=lambda a: (payload, header, 64, (), (0, 1, SimpleNamespace(key="transfer"))),
        release=lambda handle, ev: steps.append("release"),
    )
    monkeypatch.setattr(c.kv_store, "decode_planes",
                        lambda *args: steps.append("decode") or (payload, payload))
    monkeypatch.setattr(c.kv_store, "decode",
                        lambda *args: steps.append("decode") or payload.view(torch.int16))
    monkeypatch.setattr(c, "_HUB", SimpleNamespace(
        layer_caches=[payload], heads=1, dim=1, payload_codecs={}, kv_strides=(0, 0, 0, 0), elem_bytes=2,
        layer_ptrs=payload, anchor_pf={1: pf, 2: pf, 3: pf},
        covered_prefix_segments=0,
        wait_s=0, copy_s=0, loaded_documents=0, loaded_tokens=0,
        loaded_bytes=0, dbg_decode_s=0, dbg_scatter_s=0,
    ))

    def load(a):
        slots = torch.arange(16)
        if origin is None:
            return c._LoadSpec(a, 0, 16, slots)
        # Exercise both a standalone delta and one with a fully cached parent.
        parent = ((3, 0, 16),) if origin == 16 and a == 1 else ()
        return c._LoadSpec(a, 16, 32, slots, parent + ((a, origin, 32),))

    meta = c.LOREConnectorMetadata(loads=[load(1), load(2)])
    connector = object.__new__(c.LOREKVConnectorV1)
    connector._block_size = 16
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: meta)
    connector.start_load_kv(None)
    assert covered == ([3] if origin == 16 else [])
    assert c._HUB.covered_prefix_segments == len(covered)
    assert c._HUB.loaded_documents == 2
    assert c._HUB.payload_codecs == {codec: 2}
    if fused and cap >= 128:
        assert steps == ["prior", "h2d", "decode", "h2d", "decode", "fence",
                         "scatter", "scatter", "done", "release", "release", "forward"]
        assert c._HUB.prefence_segments == c._HUB.max_wave_segments == 2
        assert c._HUB.restore_waves == 1
    else:
        assert steps == ["prior", "h2d", "decode", "fence", "scatter", "done", "release",
                         "h2d", "decode", "scatter", "done", "release", "forward"]
        if fused:
            assert c._HUB.prefence_segments == c._HUB.max_wave_segments == 1
            assert c._HUB.restore_waves == 2



def test_early_demotion_only_independent_unallocated_requests(monkeypatch):
    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    claims = []
    pf = SimpleNamespace(
        ready=set(), uploaded=set(), claim=claims.append,
        rebalance_plan=lambda **kw: {"demote": list(kw["withheld"])},
    )
    ids = {1: "root", 2: "dependent", 3: "queued", 4: "allocated", 5: "scheduled",
           6: "live", 7: "dispatched", 8: "shared", 9: "multi"}
    state = SimpleNamespace(
        _active_loads=ids.copy(), _live_running_ids={"live"}, _dispatched={"dispatched"},
        _req_prereq={"dependent": "root"}, _alloc_loads={"allocated": ()},
        _anchor_group_reqs={8: 2}, _req_load_stores={}, _promotable={},
        _decided={rid: ("load", a, 32) for a, rid in ids.items()},
        _req_load_segs={rid: ((a, 0, 32),) for a, rid in ids.items()},
        _req_enc_s={}, _active_recomputes=set(),
    )
    state._req_load_segs["multi"] = ((9, 0, 16), (10, 16, 32))
    hub = SimpleNamespace(anchor_pf=dict.fromkeys(ids, pf), fallback_documents=0, fallback_reasons={}, wave_plans=[{}])
    monkeypatch.setattr(c, "_HUB", hub)
    monkeypatch.setattr(c.kv_store, "incremental_prefill_seconds", lambda *a: 1.0)
    monkeypatch.setattr(c.kv_store, "decode_us", lambda: 1.0)
    monkeypatch.setattr(c.kv_store, "restore_overhead_s", lambda: 0.0)
    c.LOREKVConnectorV1._demote_pending(state, pf, {"scheduled"})
    assert claims == [3]
    assert state._active_recomputes == {"queued"}
    assert state._decided["queued"] == ("recompute",)
    assert hub.wave_plans == [{"early_demotions": 1}]


def test_shared_suffix_policy_uses_headroom_and_idle_cost(monkeypatch):
    from lore.core import kv_store as k

    pf = SimpleNamespace(
        pool=SimpleNamespace(capacity=1000, free_bytes=lambda: 100),
        rate=10_000, num_readers=2, upload_capacity=100,
        _mean_file_bytes=lambda: 100, max_file_bytes=150,
    )
    monkeypatch.setattr(k, "pass_host_s", lambda: 0.02)
    monkeypatch.setattr(k, "prefill_coefficients", lambda: (1.0, 0.0))
    monkeypatch.setattr(k, "document_suffix_seconds", lambda *args: 0.001)
    monkeypatch.setattr(k, "knee_tokens", lambda: 1024)
    assert k.suffix_coalescing(pf, 256, 16, 16) == (64, True)
    assert k.suffix_wait_s(pf, staged_gpu_s=0.018) == pytest.approx(0.002)
    assert k.suffix_wait_s(pf, staged_gpu_s=0.021) == 0.0
    pf.rate = 100
    assert k.suffix_coalescing(pf, 256, 16, 16) == (64, False)
    monkeypatch.setenv("LORE_KV_COALESCE_TOKENS", "0")
    assert k.suffix_coalescing(pf, 256, 16, 16) == (0, False)


def test_required_profile_missing_preserves_pending_wave(monkeypatch):
    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    monkeypatch.setenv("LORE_KV_REQUIRE_PROFILE", "1")
    monkeypatch.setenv("LORE_KV_PLAN", "calibrated")
    monkeypatch.setenv("LORE_KV_SELECTOR", "native")
    monkeypatch.setattr(c.kv_store, "calibrated", lambda: False)
    state = SimpleNamespace(connector_mode="lore", _pending_wave={"r": object()})
    with pytest.raises(RuntimeError, match="no complete profile"):
        c.LOREKVConnectorV1._plan_pending_wave(state)
    assert "r" in state._pending_wave


def test_common_policy_defaults_are_not_shared_mutable_state(monkeypatch):
    from lore.config import primary_policy_env, primary_policy_manifest
    from lore.core import kv_policy, kv_store

    policy = primary_policy_env()
    for k, value in policy.items():
        monkeypatch.setenv(k, value)
    assert policy["LORE_KV_REUSE_PARENTS"] == "1"
    policy["LORE_KV_SELECTOR"] = "batch_static"
    assert primary_policy_manifest()["settings"]["LORE_KV_SELECTOR"] == "native"
    assert kv_policy.selector() == "native"
    assert kv_store.codec() == "bf16e8"
    assert kv_store.adaptive_reads() is False
    assert kv_store.plan_suffix() is True


def test_prefill_cap_prices_only_uncovered_prefixes(monkeypatch):
    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    monkeypatch.setattr(c.kv_store, "incremental_prefill_seconds", lambda n, k: (n - k)**2)
    monkeypatch.setattr(c.kv_store, "knee_tokens", lambda: 10)
    monkeypatch.setattr(c.kv_store, "analytical_pass_cap", lambda t, cost, knee_rows: (t, cost, knee_rows))
    pf = SimpleNamespace(safe_buffer_seconds=lambda recompute_s: recompute_s)
    primaries = [(None, None, 0, end, 0, start, 0)
                 for end, start in [(512, 0), (100, 80), (5, 0), (7, 1), (8, 0)]]
    assert c._prefill_admission_cap(pf, primaries, {0}) == (525, 20, 20)
    assert c._prefill_admission_cap(pf, primaries, set(range(5))) == 0


def test_first_prefix_always_progresses_and_only_allocations_consume_cap(monkeypatch):
    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    monkeypatch.setattr(c, "_HUB", SimpleNamespace(pacing_deferrals=0))
    ids = ["large", "small"]
    conn = SimpleNamespace(
        _sync_epoch=lambda: None, _decided={r: ("recompute",) for r in ids},
        _arrived_reqs={}, _active_loads={1: "io"}, _pass_cap=5,
        _pending_prefill={}, _step_prefill=0, _step_admitted=0,
        _recompute_prefix_end={"large": 25, "small": 2}, _req_store_name={},
    )
    large, small = [SimpleNamespace(request_id=r) for r in ids]
    get = c.LOREKVConnectorV1.get_num_new_matched_tokens
    assert get(conn, large, 15) == (0, False)
    assert conn._step_prefill == 0
    assert get(conn, large, 15) == (0, False)
    c.LOREKVConnectorV1.update_state_after_alloc(conn, large, None, 0)
    assert conn._step_prefill == 10
    assert get(conn, small, 0) == (None, False)
    assert c._HUB.pacing_deferrals == 1
    assert get(conn, small, 2) == (0, False)
    conn._active_loads.clear()
    assert get(conn, small, 0) == (0, False)

@pytest.mark.parametrize("case", ["virtual_parent", "apc", "delta"])
def test_payload_origin_is_independent_of_priced_start(monkeypatch, case):
    """A flat file stores tokens 0..31 even when the first 16 are free."""
    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    kv = c.kv_store
    parent = ("p", 0, 16, 16, 128)
    child = ("c", 16 if case == "delta" else 0, 35, 32, 256)
    wave = {"child": (list(range(47)), 16 if case == "apc" else 0,
                      [parent, child] if case == "delta" else [child], (), 1)}
    if case != "apc":
        wave = {"root": (list(range(26)), 0, [parent], (), 1), **wave}

    def select(lengths, indices, *args, **kw):
        assert kw["shared_tokens"][-1] == 16
        if case == "virtual_parent":
            assert kw["parent"] == [None, 0]
        kw["makespan_out"]["makespan_s"] = 1.0
        return list(indices)

    for key, value in {
        "plan_mode": "calibrated", "require_profile": None,
        "calibrated": True, "plan_suffix": False, "tree_plan_enabled": True,
        "restore_overhead_s": 0.0, "decode_us": 1.0, "read_model": {},
        "wave_setup_s": 0.0, "incremental_prefill_seconds": 1.0,
        "spans_encoder_seconds": 0.0, "pass_cap_enabled": False,
    }.items():
        monkeypatch.setattr(kv, key, lambda *a, _value=value, **kw: _value)
    monkeypatch.setattr(kv.kv_policy, "selector", lambda: "native")
    monkeypatch.setattr(kv, "cost_plan", select)
    monkeypatch.setattr(kv, "prefetch_order", lambda ids, *a, **kw: ids)
    monkeypatch.setattr(c, "lore_env", lambda key, default="": default)
    hub = SimpleNamespace(has_delta_segments=case == "delta", model_spec="test",
                          next_anchor=1, wave_plans=[], source=None, store_path="local",
                          prefetcher=None)
    monkeypatch.setattr(c, "_HUB", hub)
    state = SimpleNamespace(connector_mode="lore", _block_size=16, _pending_wave=wave,
                            _req_enc_s={}, _active_loads={}, _decided={}, _req_priced_start={},
                            _dispatched=set(), _hbm_resident_stores=set(), _req_store_name={},
                            _alloc_loads={}, _step_admitted=0)
    c.LOREKVConnectorV1._plan_pending_wave(state)
    c.LOREKVConnectorV1.update_state_after_alloc(
        state, SimpleNamespace(request_id="child"), None, 16
    )
    _, actual_start, end, segments = state._alloc_loads["child"]
    assert (actual_start, end) == (16, 32)
    assert len(segments) == 1
    assert actual_start - segments[0][1] == (0 if case == "delta" else 16)


def test_apc_pages_are_skipped_on_new_and_resumed_block_tables():
    pytest.importorskip("vllm")
    from lore.vllm.connector import _restore_blocks

    assert _restore_blocks([100, 31, 11, 44], 16, 48, 16, full_table=True) == [31, 11]
    assert _restore_blocks([31, 11, 44], 16, 48, 16, full_table=False) == [31, 11]
    for pages in ([100, 31], [100, 31, 31], [100, 100, 4], [100, -1, 4]):
        with pytest.raises(ValueError, match="page mapping"):
            _restore_blocks(pages, 16, 48, 16, full_table=True)


@pytest.mark.parametrize("segments,n", [
    (((1, 0, 32),), 15),
    (((2, 0, 32),), 16),
    (((1, 17, 32),), 16),
    (((1, 0, 24),), 16),
    (((1, 0, 24), (1, 23, 32)), 16),
])
def test_missing_slots_or_segments_fail_before_scatter(monkeypatch, segments, n):
    pytest.importorskip("vllm")
    import torch
    import lore.vllm.connector as c

    conn = object.__new__(c.LOREKVConnectorV1)
    monkeypatch.setattr(c, "_HUB", SimpleNamespace(anchor_pf={1: object()}))
    item = c._LoadSpec(1, 16, 32, torch.arange(n), segments)
    with pytest.raises(ValueError, match="LORE"):
        conn._restore_items(c.LOREConnectorMetadata(loads=[item]), None, None)


@pytest.mark.parametrize("first", [-1, 17])
def test_invalid_slot_bounds_fail_before_gpu_submission(monkeypatch, first):
    pytest.importorskip("vllm")
    import torch
    import lore.vllm.connector as c

    conn = object.__new__(c.LOREKVConnectorV1)
    monkeypatch.setattr(c, "_HUB", SimpleNamespace(anchor_pf={1: object()}, slot_capacity=32))
    item = c._LoadSpec(1, 0, 16, torch.arange(first, first + 16))
    with pytest.raises(ValueError, match="outside registered KV cache"):
        conn._restore_items(c.LOREConnectorMetadata(loads=[item]), None, None)


def _partial_chain(monkeypatch):
    import threading

    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    monkeypatch.setenv("LORE_KV_NAIVE_OVERLAP", "0")
    claims = []
    pf = SimpleNamespace(
        cv=threading.Condition(), closed=False, error=None,
        ready={1: object()}, uploaded={}, reading={2}, _uploading=0,
        read_bytes=0, last_ready_at=None, claim=claims.append,
        model={"chunk": 1024, "agg_Bps": 1e6, "alpha_s": 0.001},
    )
    hub = SimpleNamespace(
        prefetcher=pf, anchor_pf={1: pf, 2: pf}, dbg_meta_calls=0, dbg_empty_steps=0,
        dbg_recomp_steps=0, fallback_documents=0, idle_fallback_documents=0,
        idle_io_wait_s=0.0, idle_io_waits=0, idle_io_progress=0, fallback_reasons={},
    )
    monkeypatch.setattr(c, "_HUB", hub)
    conn = object.__new__(c.LOREKVConnectorV1)
    conn._sync_epoch = lambda: None
    conn._promote_pending = lambda scheduled: None
    conn._dispatched = set()
    conn._promotable = {}
    conn._active_recomputes = set()
    conn._active_loads = {1: "doc", 2: "doc"}
    conn._pending_wave = {}
    conn._dump_reqs = {}
    conn._consecutive_empty_steps = 0
    conn._idle_read_progress = None
    conn._decided = {"doc": ("load", 2, 32)}
    step = SimpleNamespace(
        num_scheduled_tokens={}, finished_req_ids=set(), scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]), total_num_scheduled_tokens=0,
    )
    return conn, step, hub, pf, claims


@pytest.mark.parametrize("progress", ["bytes", "completion", "none"])
def test_empty_scheduler_steps_only_abandon_a_stalled_chain(monkeypatch, progress):
    conn, step, hub, pf, claims = _partial_chain(monkeypatch)
    import lore.vllm.connector as c

    waits = []
    monkeypatch.setattr(c, "time", SimpleNamespace(perf_counter=lambda: len(waits) * 0.01))

    def wait(predicate, timeout):
        assert not predicate()
        waits.append(timeout)
        return False

    monkeypatch.setattr(pf.cv, "wait_for", wait)
    for i in range(1, 65):
        if i == 50:
            if progress == "bytes":
                pf.read_bytes = 128
            elif progress == "completion":
                pf.last_ready_at = 1.25
        conn.build_connector_meta(step)
        if i < 64:
            assert not claims
    assert waits and max(waits) <= 0.005
    if progress != "none":
        assert not claims and hub.idle_io_progress == 1
        for _ in range(49):
            conn.build_connector_meta(step)
        assert not claims
        conn.build_connector_meta(step)
    assert claims == [1, 2]
    assert conn._decided["doc"] == ("recompute",)
    assert hub.idle_fallback_documents == hub.fallback_documents == 1


def test_stalled_load_all_cannot_be_timed_as_recompute(monkeypatch):
    conn, step, hub, pf, claims = _partial_chain(monkeypatch)
    monkeypatch.setenv("LORE_KV_OVERLAP", "all")
    pf.reading.clear()
    conn._consecutive_empty_steps = 63
    with pytest.raises(RuntimeError, match="Load All.*idle_stall"):
        conn.build_connector_meta(step)
    assert not claims and hub.fallback_documents == hub.idle_fallback_documents == 0
    assert conn._decided["doc"] == ("load", 2, 32)


def test_idle_observation_never_delays_ready_or_scheduled_work(monkeypatch):
    conn, step, hub, pf, claims = _partial_chain(monkeypatch)
    conn._consecutive_empty_steps = 62
    pf.uploaded[2] = object()
    conn.build_connector_meta(step)
    assert not hub.idle_io_waits
    pf.uploaded.clear()
    step.num_scheduled_tokens = {"other": 16}
    step.total_num_scheduled_tokens = 16
    conn.build_connector_meta(step)
    assert not claims and not hub.idle_io_waits
    assert conn._consecutive_empty_steps == 0 and conn._idle_read_progress is None


def test_idle_read_error_reaches_scheduler(monkeypatch):
    conn, step, _, pf, claims = _partial_chain(monkeypatch)
    pf.error = OSError("read failed")
    conn._consecutive_empty_steps = 7
    with pytest.raises(OSError, match="read failed"):
        conn.build_connector_meta(step)
    assert not claims


@pytest.mark.parametrize(
    "computed,has_reader,reason",
    [(0, True, "prefix_shortfall"), (16, False, "missing_prefetcher"), (32, True, None)],
)
def test_rejected_load_accounting(monkeypatch, computed, has_reader, reason):
    conn, _, hub, _, claims = _partial_chain(monkeypatch)
    conn._arrived_reqs = {}
    conn._active_loads = {2: "doc"}
    conn._req_priced_start = {"doc": 16}
    conn._req_load_segs = {"doc": ((2, 16, 32),)}
    conn._req_load_stores = {"doc": ("store",)}
    conn._hbm_resident_stores = set()
    hub.redundant_loads = 0
    if not has_reader:
        hub.anchor_pf.clear()
    assert conn.get_num_new_matched_tokens(SimpleNamespace(request_id="doc"), computed) == (0, False)
    assert claims == ([2] if has_reader else [])
    assert not conn._active_loads
    assert hub.redundant_loads == int(reason is None)
    assert hub.fallback_documents == int(reason is not None)
    assert hub.fallback_reasons == ({reason: 1} if reason else {})
    assert conn._hbm_resident_stores == (set() if reason else {"store"})


@pytest.mark.parametrize("computed", [0, 16, 32])
def test_arrival_uses_actual_apc_over_stale_residency(monkeypatch, computed):
    conn, _, hub, _, _ = _partial_chain(monkeypatch)
    import lore.vllm.connector as c

    monkeypatch.setattr(c, "lore_env", lambda key, default="": default)
    monkeypatch.setattr(c.kv_store, "apply_config_file", lambda: None)
    monkeypatch.setattr(c, "_extract_mm_spans", lambda req: ())
    req = SimpleNamespace(request_id="current", prompt_token_ids=list(range(33)))
    conn._arrived_reqs = {"current": req}
    conn._block_size = 16
    conn._req_store_name = {}
    conn._hbm_resident_stores = {"parent", "leaf"}
    conn._plan_pending_wave = lambda: None
    hub.dbg_match_calls = hub.dbg_match_s = hub.dbg_plan_s = hub.resident_skips = 0
    chain = [("parent", 0, 16, 16, 128), ("leaf", 16, 32, 32, 128)]
    hub.match_prompt_chain = lambda *a: chain
    conn._ingest_arrived_wave(req, computed)
    if computed == 32:
        assert not conn._pending_wave and hub.resident_skips == 1
    else:
        assert conn._pending_wave["current"][1:3] == (computed, chain[computed // 16:])
        assert not hub.resident_skips


def test_incomplete_chain_does_not_bypass_io_stall_window(monkeypatch):
    conn, step, hub, pf, claims = _partial_chain(monkeypatch)
    import lore.vllm.connector as c

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(c, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(pf.cv, "wait_for", lambda condition, timeout: condition())
    for _ in range(80):
        conn.build_connector_meta(step)
    assert not claims
    clock.now = 0.499
    conn.build_connector_meta(step)
    assert not claims
    clock.now = 0.51
    conn.build_connector_meta(step)
    assert claims == [1, 2]
    assert hub.fallback_reasons == {"idle_stall": 1}


def test_first_segment_pending_yields_without_discarding_chain(monkeypatch):
    conn, _, hub, pf, claims = _partial_chain(monkeypatch)
    import lore.vllm.connector as c

    monkeypatch.setattr(c.kv_store, "fallback_enabled", lambda: False)
    monkeypatch.setattr(c.kv_store, "suffix_coalescing", lambda *a: (0, False))
    conn._arrived_reqs = {}
    conn._step_admitted = 0
    conn._live_running_ids = set()
    conn._req_load_segs = {"doc": ((1, 0, 16), (2, 16, 32))}
    conn._req_priced_start = {"doc": 0}
    hub.dbg_wait_ready_s = 0
    pf.ready.clear()
    pf.reading.add(1)
    pf.wait_ready = c.kv_store.Prefetcher.wait_ready.__get__(pf)
    pf._reap = lambda: None
    pf._order_index = {}
    req = SimpleNamespace(request_id="doc")
    assert conn.get_num_new_matched_tokens(req, 0) == (None, False)
    assert not claims and not hub.fallback_documents
    pf.reading.clear()
    assert conn.get_num_new_matched_tokens(req, 0) == (0, False)
    assert claims == [1, 2]
    assert hub.fallback_reasons == {"no_pending_read": 1}


def test_wait_once_per_scheduler_step_and_admit_completed_sibling(monkeypatch):
    conn, step, hub, pf, claims = _partial_chain(monkeypatch)
    import lore.vllm.connector as c

    monkeypatch.setattr(c.kv_store, "fallback_enabled", lambda: False)
    monkeypatch.setattr(c.kv_store, "suffix_coalescing", lambda *a: (0, False))
    conn._arrived_reqs = {}
    conn._step_admitted = 0
    conn._live_running_ids = set()
    conn._active_loads = {i: f"doc{i}" for i in range(32)}
    conn._req_load_segs = {r: ((a, 0, 16),) for a, r in conn._active_loads.items()}
    conn._req_priced_start = {r: 0 for r in conn._active_loads.values()}
    conn._decided = {r: ("load", a, 16) for a, r in conn._active_loads.items()}
    reqs = [SimpleNamespace(request_id=r) for r in conn._active_loads.values()]
    hub.anchor_pf = dict.fromkeys(conn._active_loads, pf)
    hub.dbg_wait_ready_s = 0.0
    pf.ready.clear()
    pf.reading = set(conn._active_loads)
    pf.full = lambda: False
    waits = []
    pf.wait_ready = lambda *a, **kw: waits.append(kw["first_timeout_s"])
    for req in reqs[:-1]:
        assert conn.get_num_new_matched_tokens(req, 0) == (None, False)
    pf.ready[31] = object()
    pf.reading.remove(31)
    assert conn.get_num_new_matched_tokens(reqs[-1], 0) == (16, False)
    assert waits == [0.005]
    pf.error = OSError("read failed")
    with pytest.raises(OSError, match="read failed"):
        conn.get_num_new_matched_tokens(reqs[0], 0)
    pf.error = None
    pf.ready.clear()
    pf.reading.add(31)
    conn.build_connector_meta(step)
    assert conn.get_num_new_matched_tokens(reqs[0], 0) == (None, False)
    assert waits == [0.005, 0.005]
    assert not claims and not hub.fallback_documents


def test_slow_read_cannot_bypass_joint_cost_rejection(monkeypatch):
    conn, _, hub, pf, claims = _partial_chain(monkeypatch)
    import lore.vllm.connector as c

    monkeypatch.setattr(c.kv_store, "fallback_enabled", lambda: True)
    monkeypatch.setattr(c.kv_store, "suffix_coalescing", lambda *a: (0, False))
    monkeypatch.setattr(c.kv_store, "incremental_prefill_seconds", lambda n, start: n - start)
    conn._arrived_reqs = {}
    conn._step_admitted = 0
    conn._live_running_ids = set()
    conn._req_load_segs = {"doc": ((1, 0, 16), (2, 16, 32))}
    conn._req_priced_start = {"doc": 8}
    hub.dbg_wait_ready_s = 0
    pf.ready.clear()
    pf.reading.add(1)
    pf.slower_than_planned = lambda: True
    pf.wait_ready = lambda *a, **kw: None
    pf.fallback_choice = lambda *a: pytest.fail("bypassed rejection")
    costs = []

    def reject(**kwargs):
        costs.append(kwargs["prefill_fn"](2))
        return {"demote": []}

    pf.rebalance_plan = reject
    req = SimpleNamespace(request_id="doc")
    assert conn.get_num_new_matched_tokens(req, 8) == (None, False)
    assert costs == [24]
    assert not claims and not hub.fallback_documents


def test_slow_chain_demotion_counts_and_claims_each_once(monkeypatch):
    conn, _, hub, pf, claims = _partial_chain(monkeypatch)
    import lore.vllm.connector as c

    monkeypatch.setattr(c.kv_store, "fallback_enabled", lambda: True)
    monkeypatch.setattr(c.kv_store, "wave_setup_s", lambda: 0.0)
    monkeypatch.setattr(c.kv_store, "plan_suffix", lambda: False)
    conn._arrived_reqs = {}
    conn._step_admitted = 0
    conn._live_running_ids = set()
    conn._req_load_segs = {"doc": ((1, 0, 16), (2, 16, 32))}
    conn._req_priced_start = {"doc": 0}
    pf.ready.clear()
    pf.reading.add(1)
    pf.slower_than_planned = lambda: True
    pf.rebalance_plan = lambda **kw: {"demote": [1, 2]}
    req = SimpleNamespace(request_id="doc")
    assert conn.get_num_new_matched_tokens(req, 0) == (0, False)
    assert claims == [1, 2] and not conn._active_loads
    assert hub.fallback_documents == 1 and not hub.idle_fallback_documents
    assert hub.fallback_reasons == {"slow_read": 1}


def test_partial_prefix_stats_do_not_change_whole_request_counts(tmp_path, monkeypatch):
    import json

    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    stats = tmp_path / "stats.jsonl"
    monkeypatch.setenv("LORE_KV_STATS", str(stats))
    monkeypatch.setenv("QUAIL_KV_STATS", str(stats))
    monkeypatch.setattr(c._ConnectorHub, "_refresh_hardware", lambda self: None)
    hub = c._ConnectorHub()
    assert hub.covered_prefix_segments == 0
    hub.store_path = str(tmp_path)
    hub.wave_plans = [{"planned_reads": 6}]
    hub.loaded_documents = 1
    hub.covered_prefix_segments = 2
    hub.redundant_loads = 3
    hub.flush_stats()
    row = json.loads(stats.read_text())
    assert row["covered_prefix_segments"] == 2
    assert row["redundant_loads"] == 3
    assert row["loaded_documents"] == 1
    assert row["fallback_documents"] == 0
    assert hub.covered_prefix_segments == 0


@pytest.mark.parametrize("plan", ["adaptive", "split", "fraction"])
def test_unsupported_plan_cannot_drain_vllm_wave(monkeypatch, plan):
    pytest.importorskip("vllm")
    import lore.vllm.connector as c

    monkeypatch.setenv("LORE_KV_PLAN", plan)
    monkeypatch.setenv("LORE_KV_SELECTOR", "native")
    request = object()
    state = SimpleNamespace(connector_mode="lore", _pending_wave={"r": request})
    with pytest.raises(ValueError, match="Quail-only|Unknown LORE_KV_PLAN"):
        c.LOREKVConnectorV1._plan_pending_wave(state)
    assert state._pending_wave == {"r": request}

@pytest.mark.parametrize("layout", ["packed", "split", "transposed", "staged"])
def test_connector_streams_the_selected_bf16_pages_in_layer_order(tmp_path, monkeypatch, layout):
    pytest.importorskip("vllm")
    import torch
    import lore.vllm.connector as c

    monkeypatch.setenv("LORE_KV_CODEC", "bf16")
    monkeypatch.setenv("LORE_KV_DUMP", str(tmp_path))
    monkeypatch.setenv("LORE_KV_ASYNC_DUMP", "0")
    layers, blocks, block, heads, dim = 4, 5, 16, 2, 8
    bits = torch.arange(layers * 2 * blocks * block * heads * dim, dtype=torch.int16)
    bits[block * heads * dim:][:4] = torch.tensor([-1, 0, -32768, 32705], dtype=torch.int16)
    full = bits.view(torch.bfloat16).view(layers, 2, blocks, block, heads, dim)
    pages = torch.tensor([4, 1])
    expected = full[:, :, pages].reshape(layers, 2, 32, heads, dim).contiguous()
    caches = full
    if layout == "packed":
        caches = full.permute(0, 2, 4, 3, 1, 5).reshape(layers, blocks, heads, block, 2 * dim)
    if layout == "transposed":
        caches = full.transpose(3, 4).contiguous()
    meta = c.LOREConnectorMetadata(dumps=[c._DumpSpec(
        "q", list(range(32)), 32, (pages[:, None] * block + torch.arange(block)).flatten()
    )])
    hub = SimpleNamespace(layer_caches=list(caches), heads=heads, dim=dim, model_spec="qwen",
                          _async_dump_sink=None, dumped_documents=0, dumped_bytes=0, dump_s=0.)
    monkeypatch.setattr(c, "_HUB", hub)
    conn = object.__new__(c.LOREKVConnectorV1)
    conn._save_stream = None
    conn._block_size = block
    conn._staged_layer_dumps = {"q": dict(enumerate(expected))} if layout == "staged" else {}
    conn._get_connector_metadata = lambda: meta
    stack = torch.stack
    def bounded(values, *args, **kwargs):
        assert len(values) <= 2
        return stack(values, *args, **kwargs)
    monkeypatch.setattr(torch, "stack", bounded)
    conn.wait_for_save()
    [record] = tmp_path.glob("*.qkv")
    assert hub.dumped_documents == 1 and hub.dumped_bytes == record.stat().st_size
    assert record.read_bytes()[c.kv_store.HEADER_BYTES:] == expected.view(torch.uint8).numpy().tobytes()
