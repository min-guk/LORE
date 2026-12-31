from itertools import product
from types import SimpleNamespace as NS

import pytest
import torch

from lore.vllm.hybrid_variants import best_cut, binary_plan


def test_binary_cacheflow_is_optimal_for_small_exact_costs():
    p = [0.01, 0.5, 0.4, 0.2]
    g = [0.003, 0.1, 0.04, 0.01]
    sizes = [5, 2, 5, 1]
    chosen, trace = binary_plan(p, g, sizes, 8.0, 0.1, 4)

    def score(indices):
        return max(
            0.1 + sum(g[i] if i in indices else p[i] for i in range(4)),
            0.025 + sum(sizes[i] for i in indices) / 8.0,
        )

    oracle = min(score([i for i, b in enumerate(bits) if b]) for bits in product((0, 1), repeat=4))
    assert trace["makespan_s"] == pytest.approx(oracle)
    assert score(chosen) == pytest.approx(oracle)


@pytest.mark.parametrize("compute,transfer,expected", [(1, 3, 160), (0, 5, 192), (5, 0, 64)])
def test_last_split_all_boundaries(compute, transfer, expected):
    cut, info = best_cut(
        64, 192, 16, 0, 0, lambda k: (k - 64) * compute, lambda k: 0, lambda k: (192 - k) * transfer
    )
    assert cut == expected and info["candidates"] == 9
    assert info["makespan_s"] <= min(info["load_s"], info["recompute_s"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_gpu_partial_restore(tmp_path, monkeypatch, packed):
    from collections import Counter

    from lore.core import kv_store
    from lore.vllm import hybrid_forward
    from lore.vllm.hybrid_io import page_view
    from lore.vllm.hybrid_plan import Hit
    from lore.vllm.hybrid_tiles import PartialRestore, layout

    monkeypatch.setenv("LORE_BUILD_TILES", "1")
    layers, n, heads, dim = 4, 1200, 4, 128
    x = torch.arange(layers * 2 * n * heads * dim, device="cuda", dtype=torch.int32).short()
    x = x.view(torch.bfloat16).view(layers, 2, n, heads, dim)
    key, _ = kv_store.dump_kv_tensor(
        torch, x, list(range(n)), str(tmp_path), "probe", codec_name="bf16e8"
    )
    path = str(tmp_path / key)
    cfg = layout(path)
    caches = [
        torch.zeros(2, n // 16, 16, heads, dim, dtype=torch.bfloat16, device="cuda")
        for _ in range(layers)
    ]
    if packed:
        caches = [v.permute(1, 3, 2, 0, 4).contiguous().flatten(3) for v in caches]
    hub = NS(
        layer_caches=caches,
        kv_strides=page_view(caches[0], 16).stride()[:4],
        checked_tokens=0,
        layer_ptrs=torch.tensor([t.data_ptr() for t in caches], device="cuda"),
        partial_stats=Counter(),
    )
    model = NS(
        model=NS(layers=[NS(self_attn=NS(attn=NS(layer_name=str(i)))) for i in range(layers)])
    )
    runner = NS(get_model=lambda: model, device=x.device)
    store = PartialRestore(runner, 16, hub)
    hit = Hit("r", path, tuple(reversed(range(n // 16))), 16, n, 0)
    row = (1200, 1056, 512, 32)
    monkeypatch.setattr(hybrid_forward, "recompute", lambda *args: None)
    for _ in range(3):
        store.run(None, [(hit, row)])
    for src, cache, k in zip(x, caches, row, strict=True):
        actual = page_view(cache, 16).flip(1).flatten(1, 2).view(torch.int16)
        assert torch.equal(actual[:, k:], src.view(torch.int16)[:, k:])
        assert torch.count_nonzero(actual[:, :k]) == 0
    assert hub.checked_tokens == 3 * sum(n - k for k in row)
    assert hub.partial_stats["read_bytes"] < 3 * cfg.size
    assert cfg.tail_bytes(512, n) == cfg.tail_bytes(640, n)
    store.pool.shutdown()


def test_only_last_document_can_split_and_encoder_cost_changes_cut(monkeypatch):
    from lore.core import kv_store
    from lore.vllm import hybrid_tiles
    from lore.vllm.hybrid_variants import choose

    monkeypatch.setattr(kv_store, "planned_bps", lambda _: 1.0)
    monkeypatch.setattr(kv_store, "decode_us", lambda: 0.0)
    monkeypatch.setattr(kv_store, "incremental_prefill_seconds", lambda hi, lo: hi - lo)
    monkeypatch.setattr(kv_store, "encoder_seconds", lambda *args: 2000.0)
    monkeypatch.setattr(
        hybrid_tiles,
        "layout",
        lambda path: NS(tokens=2048, layers=4, tail_bytes=lambda lo, hi: hi - lo),
    )
    entries = [("a", "A", 2048, 2048, 1024, 0, 0), ("b", "B", 2048, 2048, 2048, 0, 0)]
    for spans, expected in [([], 1536), ([("image", 1024, 1024, "image")], 1024)]:
        wave = {"a": (None, None, None, []), "b": (None, None, None, spans)}
        trace = {"makespan_s": 3072}
        chosen, partial = choose(
            "lore_split",
            entries,
            wave,
            [None, None],
            0,
            [2048, 4048 if spans else 2048],
            [0, 0],
            {},
            [0, 1],
            trace,
            4,
            16,
            sorted,
        )
        assert chosen == {0, 1} and partial == {1: (expected,) * 4}
        assert trace["split"]["candidates"] == 129
        assert trace["split"]["read_bytes"] == 2048 - expected


def test_grid_can_select_layer_dependent_cuts(monkeypatch):
    from lore.core import kv_store
    from lore.vllm.hybrid_variants import choose

    monkeypatch.setattr(kv_store, "planned_bps", lambda _: 1.0)
    monkeypatch.setattr(kv_store, "incremental_prefill_seconds", lambda hi, lo: float(hi - lo))
    monkeypatch.setenv("LORE_GRID_CHUNK", "512")
    trace = {}
    chosen, partial = choose(
        "lore_cf_grid",
        [("x", "X", 512, 512, 512, 0, 0)],
        {"x": (None, None, None, [])},
        [None],
        0,
        [512],
        [0],
        {},
        None,
        trace,
        4,
        16,
        sorted,
    )
    assert chosen == {0}
    assert partial == {0: (512, 512, 0, 0)}
    assert trace["planned_staircases"] == 1 and trace["makespan_s"] == pytest.approx(256)


def test_preview_is_not_a_measured_query(tmp_path):
    import json

    from benchmarks.summarize_hybrid import median_rows, planner_rows, summarize

    job = tmp_path / "runs_preview"
    job.mkdir()
    cfg = {"suite": "quailb", "queries": ["RUNS-1"], "preview": 16}
    (job / "config.json").write_text(json.dumps(cfg))
    for mode, t in [("recompute", 3), ("lore", 2), ("lore_split", 1)]:
        (job / mode).mkdir()
        result = {
            "id": "RUNS-1",
            "mode": mode,
            "kind": "preview",
            "kv": {},
            "rows": 2,
            "calls": 16,
            "query_s": t,
            "operator_s": t,
            "comparison": "rows",
            "multiset_sha256": "a",
        }
        (job / mode / "RUNS-1.json").write_text(json.dumps(result))
    assert summarize(tmp_path) == ({}, [])
    assert not list(planner_rows(tmp_path))
    rows = list(planner_rows(tmp_path, preview=True))
    assert len(rows) == 3
    assert list(median_rows(rows))[-1]["median_paired_vs_lore"] == 2


def test_runs_subset_partition():
    from benchmarks.hybrid_queue import RUNS_SUBSETS, select_job

    measured = [q for key in RUNS_SUBSETS if key != "runs_preview" for q in select_job(key)[2]]
    assert sorted(measured) == [f"RUNS-{i}" for i in range(1, 5)]
