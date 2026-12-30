"""Check bounded KV selection and contract materialization in standalone `lore-kv` (`quail=None`)."""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from lore.core import kv_policy, kv_store
from lore.core.types import KVArenaLite


def test_skipping_the_crossing_breaks_unbounded_prefix_materialization():
    batch = kv_policy.Batch.price([5, 2], [2, 1], [8, 4])
    assert batch.materialize(3, 1, 0) == {0}
    assert batch.choose(3, 1, 1) == {0}
    assert batch.choose(0, 1, 1) == {1}
    assert batch.choose(0, 1, 1, {0}) == set()
    assert batch.choose(0, 1, 0) == set()
    stored = batch.materialize(3, 1, 1)
    assert batch.choose(0, 1, 1, stored) == {1}


def test_every_bounded_choice_survives_storage_for_flat_batches_and_trees():
    rng = random.Random(19)
    for n in range(1, 11):
        for _ in range(20):
            parents = [rng.choice([None, *range(i)]) for i in range(n)]
            batch = kv_policy.Batch.price(
                [rng.randrange(20) for _ in range(n)],
                [rng.randrange(10) for _ in range(n)],
                [rng.randrange(1, 31) for _ in range(n)],
                parents,
            )
            for extra in (0, 1, 3):
                stored = batch.materialize(9, 2, extra)
                assert batch.feasible(stored) == stored
                for q, bandwidth in itertools.product((0, 1, 5, 9), (0.25, 0.5, 1, 2)):
                    required = batch.materialize(q, bandwidth, extra)
                    assert required <= stored
                    full = batch.choose(q, bandwidth, extra)
                    longer = batch.choose(q, bandwidth, n)

                    def ideal(nodes):
                        return max(
                            q + sum(batch.prefill) - batch.saving(nodes),
                            batch.volume(nodes) / bandwidth,
                        )

                    gain = ideal(full) - ideal(longer)
                    assert 0 <= gain <= batch.tail_bound(full, q, bandwidth, extra)
                    assert batch.feasible(full) == full
                    assert batch.choose(q, bandwidth, extra, stored) == full


def test_a_negative_parent_and_valuable_child_cross_together():
    batch = kv_policy.Batch.price([1, 8, 1], [2, 1, 1], [2, 10, 2], [None, 0, None])
    assert batch.materialize(0, 1, 0) == {0, 1}
    assert batch.choose(0, 2, 0) == {0, 1}
    assert batch.choose(0, 2, 0, {1}) == set()
    assert batch.select("load_all", [1, 2], 0, 2, 0) == {2}
    assert batch.select("per_record", [0, 1], 0, 2, 0) == set()


def test_equal_densities_and_costs_have_deterministic_ties():
    batch = kv_policy.Batch.price([2, 2], [1, 1], [4, 4])
    assert batch.groups == ((0,), (1,))
    assert batch.choose(0, 1, 1) == set()
    assert batch.choose(1, 1, 1) == {0}
    assert batch.select("per_record", [1, 0], 0, 4, 1) == set()


def test_missing_storage_still_contributes_recompute_work():
    batch = kv_policy.Batch.price([5, 10], [1, 10], [8, 50])
    assert batch.choose(0, 1, 0, {0}) == {0}
    assert batch.choose(0, 1, 0, set()) == set()
    selected, trace = kv_policy.decide(
        batch, {0}, 0, 1, "guarded", read_cost=lambda nodes: 8, extra=0, prior=set()
    )
    assert selected == {0}
    assert trace["gpu_s"] == 11
    assert trace["scores"]["recompute_only"]["predicted_s"] == 15


def test_the_guard_charges_dispatch_and_the_first_read(monkeypatch):
    monkeypatch.setenv("LORE_KV_SELECTOR", "guarded")
    batch = kv_policy.Batch.price([0.012], [0.001], [200])
    model = dict(
        alpha_s=0.002,
        alpha_p95_s=0.017,
        conn_Bps=1e6,
        agg_Bps=1e7,
        connections=64,
        chunk=1 << 20,
    )
    for delay, setup, expected in [
        (0.017, 0, set()),
        (0.002, 0, {0}),
        (0.002, 0.02, set()),
    ]:
        model["alpha_p95_s"] = delay
        chosen, trace = kv_store.select_batch(
            batch, {0}, 0, model, [200], prior={0}, setup_s=setup
        )
        assert chosen == expected
        assert trace["predicted_s"] <= trace["scores"]["recompute_only"]["predicted_s"]
    monkeypatch.setenv("LORE_KV_DISPATCH_US", "15000")
    assert not kv_store.select_batch(batch, {0}, 0, model, [200])[0]


def test_clipped_active_set_does_not_claim_full_coverage():
    batch = kv_policy.Batch.price([5, 2], [2, 1], [8, 4])
    chosen, trace = kv_policy.decide(
        batch, {0}, 0, 1, "batch_static", read_cost=lambda nodes: 8, extra=1
    )
    assert not chosen and not trace["full_static_match"]
    assert trace["uncovered_nodes"] == 1


def test_invalid_inputs_fail_before_scheduling(monkeypatch):
    monkeypatch.setenv("QUAIL_KV_SELECTOR", "typo")
    with pytest.raises(ValueError):
        kv_policy.selector()
    with pytest.raises(ValueError):
        kv_policy.Batch.price([10], [0], [3], [0])
    with pytest.raises(ValueError):
        kv_policy.Batch.price([10], [0], [-1])
    batch = kv_policy.Batch.price([], [], [])
    assert not batch.choose(0, 1, 1)
    for q, b, extra in [(0, 0, 1), (-1, 1, 1), (0, 1, -1), (0, float("nan"), 1)]:
        with pytest.raises(ValueError):
            batch.materialize(q, b, extra)


def test_native_store_uses_the_same_policy_on_full_and_selective_files(
    monkeypatch, tmp_path
):
    import torch

    monkeypatch.setenv("QUAIL_KV_STORE", str(tmp_path))
    monkeypatch.setenv("QUAIL_KV_CODEC", "bf16e8")
    monkeypatch.setenv("QUAIL_KV_EMULATE_GBPS", "3.25")
    monkeypatch.setenv("QUAIL_KV_CALIBRATION", str(tmp_path / "calibration"))
    monkeypatch.setenv("QUAIL_KV_A1_MS", "0.04")
    monkeypatch.setenv("QUAIL_KV_A2_MS", "0.00000067")
    monkeypatch.setenv("QUAIL_KV_DECODE_US", "3")
    monkeypatch.setenv("QUAIL_KV_PROFILE", "1")
    monkeypatch.setenv("QUAIL_KV_SELECTOR", "batch_static")
    monkeypatch.setenv("QUAIL_KV_CONTRACT_LOOKAHEAD", "1")
    monkeypatch.setitem(kv_store._HARDWARE, "key", None)
    arena = KVArenaLite(40, 1, 16, 8, 128, device="cpu")
    store = kv_store.KVStore(torch, arena, model="cpu-policy")
    lengths = [10000, 9000, 7000, 4000, 3000, 1000]
    prefixes = [[i] * length for i, length in enumerate(lengths)]
    _, estimates = store.estimate_anchor_bytes(lengths)
    for prefix in prefixes:
        Path(store.name(prefix)).write_bytes(b"sample")
    bw = kv_store.planned_bps(kv_store.read_model(str(tmp_path)))
    keep = kv_store.plan_contract_materialization(
        lengths, hw_bandwidth_cap_bps=bw, anchor_bytes=estimates
    )
    full = store.plan(
        lengths, prefixes, range(len(lengths)), doc_suffix_s=[0] * len(lengths)
    )
    partial = store.plan(
        lengths, prefixes, sorted(keep), doc_suffix_s=[0] * len(lengths)
    )
    assert set(full) <= keep and partial == full
    assert store.policy_trace["full_static_match"]
    for name in kv_policy.STATIC:
        monkeypatch.setenv("QUAIL_KV_SELECTOR", name)
        chosen = store.plan(lengths, prefixes, [1, 4])
        assert set(chosen) <= {1, 4}
        assert kv_store.plan_mode() == "calibrated"
        assert not kv_store.fallback_enabled()
        assert not kv_store.adaptive_reads()
        assert not kv_store.replan_enabled()
        if name == "recompute_only":
            assert chosen == []
        if name == "load_all":
            assert chosen == [1, 4]


def test_the_tree_builder_keeps_the_complete_crossing_component(monkeypatch):
    from lore.core.kv_branch_store import (
        build_token_branch_tree,
        plan_tree_contract_materialization,
    )

    monkeypatch.setenv("QUAIL_KV_CONTRACT_LOOKAHEAD", "0")
    prefix = [1] * 16
    tree = build_token_branch_tree([prefix + [2] * 16, prefix + [3] * 16])
    assert len(tree.segments) == 3
    keep = plan_tree_contract_materialization(
        tree,
        [100] * 3,
        hw_bandwidth_cap_bps=1,
        prefill_fn=lambda n: (n / 16) ** 2,
        suffix_fn=lambda n, cap: 0,
        restore_per_tok_s=0,
        restore_ovh_fn=lambda n: 1.5,
    )
    assert keep == {0, 1, 2}


def test_sales_sibling_system_preamble_does_not_block_selective_queries(
    monkeypatch, tmp_path
):
    import torch

    monkeypatch.setenv("QUAIL_KV_STORE", str(tmp_path))
    monkeypatch.setenv("QUAIL_KV_CODEC", "bf16e8")
    monkeypatch.setenv("QUAIL_KV_EMULATE_GBPS", "2.0")
    monkeypatch.setenv("QUAIL_KV_CALIBRATION", str(tmp_path / "calibration"))
    monkeypatch.setenv("QUAIL_KV_A1_MS", "0.04")
    monkeypatch.setenv("QUAIL_KV_A2_MS", "0.00000067")
    monkeypatch.setenv("QUAIL_KV_DECODE_US", "3")
    monkeypatch.setenv("QUAIL_KV_SFX_MS", "0.02")
    monkeypatch.setenv("QUAIL_KV_PROFILE", "1")
    monkeypatch.setenv("QUAIL_KV_CONTRACT_LOOKAHEAD", "1")
    monkeypatch.setitem(kv_store._HARDWARE, "key", None)

    arena = KVArenaLite(40, 1, 16, 8, 128, device="cpu")
    store = kv_store.KVStore(torch, arena, model="cpu-sales")
    lengths = [500, 1300, 1280, 1250, 1200, 700, 650, 600]
    sys_hdr = [7] * 32
    prefixes = [sys_hdr + [100 + i] * (L - 32) for i, L in enumerate(lengths)]
    row_tree = SimpleNamespace(
        parent=[None] + [0] * (len(lengths) - 1),
        shared=[0] + [32] * (len(lengths) - 1),
    )
    st_par, st_sh = kv_store.storage_tree_parents(
        lengths, row_tree.parent, row_tree.shared
    )
    assert st_par == [None] * len(lengths)
    assert st_sh == [0] * len(lengths)
    _, estimates = store.estimate_anchor_bytes(lengths, shared_tokens=st_sh)
    for idx, p in enumerate(prefixes):
        f = Path(store.name(p))
        f.write_bytes(b"x" * max(1, int(estimates[idx] // 10000)))
    monkeypatch.setattr(
        store,
        "size",
        lambda nm: next(
            int(estimates[i]) for i, p in enumerate(prefixes) if store.name(p) == nm
        ),
    )

    monkeypatch.setenv("QUAIL_KV_SELECTOR", "batch_static")
    bw = kv_store.planned_bps(kv_store.read_model(str(tmp_path)))
    keep = kv_store.plan_contract_materialization(
        lengths,
        hw_bandwidth_cap_bps=bw,
        anchor_bytes=estimates,
        shared_tokens=row_tree.shared,
        parent=row_tree.parent,
        contract_max_suffix_tokens=32,
    )
    assert 0 not in keep and len(keep) >= 2
    monkeypatch.setenv("QUAIL_KV_SELECTOR", "per_record")
    assert store.plan(lengths, prefixes, sorted(keep), prefix_tree=row_tree) == []
    for policy in ("batch_static", "guarded", "native"):
        monkeypatch.setenv("QUAIL_KV_SELECTOR", policy)
        full_chosen = store.plan(
            lengths,
            prefixes,
            list(range(len(lengths))),
            prefix_tree=row_tree,
            doc_suffix_s=[0.0005] * len(lengths),
        )
        sel_chosen = store.plan(
            lengths,
            prefixes,
            sorted(keep),
            prefix_tree=row_tree,
            doc_suffix_s=[0.0005] * len(lengths),
        )
        assert len(sel_chosen) > 0
        if policy == "batch_static":
            assert sel_chosen == full_chosen
            assert store.policy_trace["uncovered_nodes"] == 0
            assert store.policy_trace["full_static_match"] is True
        warm_chosen = store.plan(
            lengths,
            prefixes,
            sorted(keep),
            prefix_tree=row_tree,
            doc_suffix_s=[0.0005] * len(lengths),
            resident_anchors={0},
        )
        assert len(warm_chosen) > 0


def test_true_multiturn_prefix_ancestors_remain_coupled():
    lengths = [1205, 2410, 2600, 3615]
    parents = [None, 0, 1, 1]
    shared = [0, 1200, 1200, 2400]
    out_par, out_sh = kv_store.storage_tree_parents(
        lengths, parents, shared, page_tokens=16
    )
    assert out_par == [None, 0, 0, 1]
    assert out_sh == [0, 1200, 1200, 2400]


def test_demand_order_places_loaded_ancestors_before_children_when_queue_empty():
    parent = [None, 0, 1, None]
    lengths = [400, 2000, 15000, 8000]
    order = kv_store.demand_order([0, 1, 2, 3], [], parent, lengths)
    assert set(order) == {0, 1, 2, 3}
    assert order.index(0) < order.index(1) < order.index(2)
    assert order == [0, 1, 2, 3]
