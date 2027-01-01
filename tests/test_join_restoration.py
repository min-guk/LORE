"""CPU checks for the independent vLLM baseline connectors."""

from itertools import combinations_with_replacement, product

import pytest
import torch

from lore.core import kv_store
from lore.vllm.conditional.io import page_view, read_kv, scatter
from lore.vllm.conditional.plan import Hit, cacheflow, read_ranges


@pytest.mark.parametrize("bps", [1, 7, 80, 1e5])
def test_cacheflow_optimal_for_joint_batch_and_residual_pages(bps):
    hits = [Hit("a", "", (), 16, 96, 3), Hit("b", "", (), 0, 48, 7)]
    layers = 3

    def cost(end, start):
        return (end - start) * 0.5 + 0.002 * (end**2 - start**2)

    tail = 2.0 + sum(cost(h.end + h.suffix, h.end) for h in hits)

    def objective(rows):
        gpu = tail
        io = tail / layers
        for h, row in zip(hits, rows, strict=True):
            assert sorted(row, reverse=True) == list(row)
            assert all(x in h.boundaries(32) for x in row)
            gpu += sum(cost(x, h.start) for x in row) / layers
            io += sum((h.end - x) * 2 / bps for x in row)
        return max(gpu, io)

    choices = [combinations_with_replacement(h.boundaries(32)[::-1], layers) for h in hits]
    best = min(objective(rows) for rows in product(*choices))
    plan = cacheflow(hits, layers, 32, 2, bps, cost, other_suffix_s=2.0)
    assert objective(plan) == pytest.approx(best)
    ranges = read_ranges(hits, plan, depth_limit=2)
    cells = [(h.request, d, lo) for i, j, h, lo in ranges for d in range(i, j)]
    assert sorted(cells) == sorted(
        (h.request, d, lo)
        for h, row in zip(hits, plan, strict=True)
        for d, lo in enumerate(row)
        if lo < h.end
    )


def test_raw_kv_slice_and_strided_destination(tmp_path):
    root = tmp_path / "index"
    kv = torch.randn(4, 2, 80, 2, 8, dtype=torch.bfloat16)
    name, _ = kv_store.dump_kv_tensor(
        torch, kv, list(range(80)), str(root), "paper", codec_name="bf16"
    )
    path = root / name
    chunk = read_kv(path, (4, 2, 8), 16, 48, 1, 3, pin=False)
    assert torch.equal(chunk, kv[1:3, :, 16:48])
    packed = torch.full((6, 2, 16, 16), -100, dtype=torch.bfloat16)
    view = page_view(packed, 16)
    pages = torch.tensor([5, 2])
    scatter(view, pages, chunk[0])
    assert torch.equal(view.index_select(1, pages).flatten(1, 2), kv[1, :, 16:48])
    assert torch.equal(packed[5, :, :, :8], kv[1, 0, 16:32].transpose(0, 1))
    assert torch.equal(packed[2, :, :, 8:], kv[1, 1, 32:48].transpose(0, 1))
    assert packed[[0, 1, 3, 4]].eq(-100).all()
    with pytest.raises(ValueError):
        read_kv(path, (4, 2, 8), 0, 81, 0, 1, pin=False)
    with path.open("r+b") as f:
        f.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError):
        read_kv(path, (4, 2, 8), 0, 16, 0, 1, pin=False)


def test_join_plan_and_partial_apc():
    from lore.vllm.conditional.plan import join_decision

    hits = [Hit("x", "", (), 16, 64, 2)]
    h = {"mode": "cuts", "cuts": [64, 32, 0], "end": 64, "pending_s": 5.0}
    with pytest.raises(ValueError, match="Missing join plan"):
        join_decision(hits, {}, 3, 16)
    assert join_decision(hits, {"x": h}, 3, 16) == ([(64, 32, 16)], 0, "cuts")
    assert join_decision(hits, {"x": dict(h, mode="stats")}, 3, 16) == (None, 5, "stats")
    assert join_decision(hits, {"x": dict(h, mode="cf")}, 3, 16) == (None, 0, "cf")
    for invalid in (
        {"cuts": [0, 32, 64]},
        {"cuts": [32, 18, 16]},
        {"cuts": [64]},
        {"end": 80},
        {"pending_s": float("nan")},
        {"mode": "invalid"},
    ):
        with pytest.raises(ValueError):
            join_decision(hits, {"x": {**h, **invalid}}, 3, 16)


def test_vllm_metadata_and_real_local_lookup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("vllm")
    from vllm import SamplingParams
    from vllm.v1.request import Request

    from lore.vllm.conditional.connector import ConditionalJoinConnectorV1
    from lore.vllm.connector import _ConnectorHub

    for k, v in [("KV_STORE", str(tmp_path)), ("KV_CODEC", "bf16"), ("VLLM_MODEL_SPEC", "sample")]:
        monkeypatch.setenv("LORE_" + k, v)
    ids = list(range(32))
    kv_store.dump_kv_tensor(
        torch,
        torch.randn(4, 2, 32, 2, 8, dtype=torch.bfloat16),
        ids,
        str(tmp_path),
        "sample",
        codec_name="bf16",
    )
    c = object.__new__(ConditionalJoinConnectorV1)
    c.index, c.store, c.block = _ConnectorHub(), str(tmp_path), 16
    c.lookup, c.admitted, c.hints, c.resume = {}, {}, {}, {}
    hint = {"end": 32, "cuts": [32, 16, 0, 0], "resume": True, "pending_s": 0, "mode": "cuts"}
    params = SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": {"lore_join": hint}})
    req = Request("a", ids + [198], params, None)
    assert c.get_num_new_matched_tokens(req, 16) == (16, False)
    blocks = SimpleNamespace(blocks=[[]], get_block_ids=lambda: [[1, 2, 3]])
    c.update_state_after_alloc(req, blocks, 16)
    sched = SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={"a": 1})
    meta = c.build_connector_meta(sched)
    assert meta.hints == {"a": hint} and meta.resumed == (1, 0)
    assert meta.hits[0].pages == (1, 2) and meta.hits[0].start == 16
    assert c.get_num_new_matched_tokens(req, 32) == (0, False)
    c.update_state_after_alloc(req, blocks, 0)
    meta = c.build_connector_meta(sched)
    assert meta.hits == [] and meta.hints == {} and meta.resumed == (1, 1)
    req.kv_transfer_params = None
    with pytest.raises(ValueError, match="metadata"):
        c.get_num_new_matched_tokens(req, 0)


def test_bf16_store_validator(tmp_path, monkeypatch):
    pytest.importorskip("quail_b")
    from benchmarks.conditional_joins.gpu import MODEL_SPEC, validate

    ids = list(range(16))
    monkeypatch.setenv("LORE_KV_CODEC", "bf16")
    name, _ = kv_store.dump_kv_tensor(
        torch,
        torch.zeros(40, 2, 16, 8, 128, dtype=torch.bfloat16),
        ids,
        str(tmp_path),
        MODEL_SPEC,
        codec_name="bf16",
    )
    expected = {kv_store.key_of(ids, MODEL_SPEC): ids}
    assert validate(tmp_path, expected) == [tmp_path / name]
    (tmp_path / name).write_bytes(b"bad header")
    with pytest.raises(ValueError, match="Truncated KV header"):
        validate(tmp_path, expected)


def test_offload_is_opt_in_and_calibration_tracks_runtime(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.conditional_joins.gpu import ENGINE, engine_options, runtime_identity

    gpu = engine_options(SimpleNamespace(cpu_offload_gb=0))
    diagnostic = engine_options(SimpleNamespace(cpu_offload_gb=16))
    assert gpu["cpu_offload_gb"] == 0
    assert diagnostic["cpu_offload_gb"] == 16
    assert "cpu_offload_gb" not in ENGINE
    assert gpu["dtype"] == diagnostic["dtype"] == "bfloat16"
    assert gpu["tensor_parallel_size"] == diagnostic["tensor_parallel_size"] == 1
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "0")
    default = runtime_identity()
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
    assert runtime_identity() != default


@pytest.mark.parametrize("name", ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
def test_join_rejects_page_remapping_before_fit(monkeypatch, name):
    from benchmarks.conditional_joins.gpu import check_allocator

    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        monkeypatch.delenv(key, raising=False)
    check_allocator()
    monkeypatch.setenv(name, "max_split_size_mb:128,expandable_segments:True")
    with pytest.raises(ValueError, match=name):
        check_allocator()
    monkeypatch.setenv(name, "expandable_segments:False")
    check_allocator()


def test_join_and_hybrid_use_the_same_text_positions():
    from types import SimpleNamespace

    from lore.vllm.hybrid_forward import embed_slice

    state = SimpleNamespace(prompt_token_ids=list(range(48)), mm_features=[], mrope_positions=None)
    model = SimpleNamespace(embed_input_ids=lambda ids: ids[:, None] * 3)
    join = embed_slice(model, state, 16, 32, "cpu")
    hybrid = embed_slice(model, state, 16, 32, "cpu", {})
    assert torch.equal(join[0], hybrid[0])
    assert torch.equal(join[1], hybrid[1])
    assert join[0][:, 0].tolist() == [i * 3 for i in range(16, 32)]
    assert join[1].tolist() == list(range(16, 32))


@pytest.mark.parametrize("media,positions", [([object()], None), ([], torch.zeros(3, 8))])
def test_join_rejects_non_text_before_embedding(media, positions):
    from types import SimpleNamespace

    from lore.vllm.hybrid_forward import embed_slice

    state = SimpleNamespace(prompt_token_ids=list(range(8)), mm_features=media, mrope_positions=positions)
    with pytest.raises(ValueError, match="text-only"):
        embed_slice(None, state, 0, 8, "cpu")
