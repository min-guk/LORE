"""Functional regression tests. None of these certify GPU speed."""
import json
import sys
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from lore import LOREConfig
from lore.audit import verify_outputs
from lore.audit.parity import compare_runs
from lore.cli import main
from lore.clore import CLOREEngine, StandaloneCLOREPipeline
from lore.core import attention, kv_columnar
from lore.core.early_exit import PredicateShortCircuitStopper, TrieUniqueBranchStopper
from lore.format import QCOL2Dataset, QKV3Store
from lore.integrations import BatchAdmissionRouter, CLORESemanticBackend
from lore.planner import DocumentCostSpec
from lore.runtime.multimodal import MultimodalDocument
from lore.vllm.plugin import build_lore_kv_transfer_config
from test_v2_standalone_architecture import _make_qwen_like_model

DOCS = [[12, 23, 31, 42, 13], [18, 20, 51, 27, 28, 29], [19, 20, 53, 27]]
TAILS = [[52], [51, 54, 58], [44, 43, 42]]


def make_engine(config=None):
    torch.manual_seed(2026)
    pipe = StandaloneCLOREPipeline.from_model(_make_qwen_like_model(num_layers=4))
    return CLOREEngine(pipe, config=config)


@pytest.mark.parametrize("codec", ["bf16", "bf16zc"])
def test_decode_vs_recompute_and_one_read_per_wave(tmp_path, codec):
    engine = make_engine()
    expected = engine.decode(DOCS, TAILS, max_tokens=6).token_ids
    labels = [[12, 34, 5], [12, 56, 7], [13, 98, 2]]
    ref = engine.decode(DOCS, TAILS, max_tokens=4, trie_stopper=TrieUniqueBranchStopper(labels))
    ds = engine.materialize(iter(DOCS + DOCS), tmp_path, codec=codec, row_group_tokens=8)
    assert ds.num_documents == 3
    reads = []
    for mode in ("ar", "self_spec"):
        result = engine.decode(DOCS, TAILS, mode=mode, max_tokens=6)
        assert result.token_ids == expected and not result.recomputed
        assert len(result.waves) == 1
        assert 1 < result.waves[0].num_sweeps <= 6
        reads.append(result.waves[0].storage_read_bytes)
    single = engine.decode(DOCS, TAILS, max_tokens=1)
    assert reads[0] == reads[1] == single.waves[0].storage_read_bytes > 0
    result = engine.decode(DOCS, TAILS, max_tokens=4, trie_stopper=TrieUniqueBranchStopper(labels))
    assert result.token_ids == ref.token_ids
    assert all(row in labels for row in result.token_ids)
    predicate = PredicateShortCircuitStopper(lambda idx, tokens: idx != 0, check_at_len=2)
    result = engine.decode(DOCS, TAILS, max_tokens=6, predicate_stopper=predicate)
    assert result.token_ids == [expected[0][:2], *expected[1:]]
    assert predicate.tokens_saved == 4


def test_length_and_two_slot_bound(tmp_path):
    bytes_per_token = 2 * 2 * 8 * 2
    cfg = LOREConfig.create(layer_slab_gb=6 * bytes_per_token / 2**30)
    engine = make_engine(cfg)
    ds = engine.materialize(DOCS + [list(range(7))], tmp_path, codec="bf16")
    out = engine.execute(DOCS, [[s] for s in TAILS])
    assert out.stats.window_slots == 2
    assert 0 < out.stats.pingpong_bytes <= 2 * 6 * bytes_per_token
    assert out.loaded_anchors == 3 and out.stats.macro_batches >= 3
    assert len(engine.decode(DOCS, TAILS, max_tokens=2).waves) == 3
    with pytest.raises(ValueError, match="capacity"):
        engine.execute([list(range(7))], [[[9]]])
    with pytest.raises(ValueError, match="length"):
        engine.pipeline.check_length(engine.pipeline.max_positions + 1)
    with pytest.raises(ValueError, match="mismatch"):
        make_engine(LOREConfig.create(model_spec="other")).bind_dataset(ds)
    with pytest.raises(FileExistsError):
        engine.materialize(DOCS, tmp_path)


def test_prompt_groups_frames_and_planner_actions(tmp_path):
    cfg = LOREConfig.create()
    engine = make_engine(replace(cfg, clore=replace(cfg.clore, max_suffix_tokens=5)))
    frames = [[6], [], [5, 4]]
    tails = [[[7, 8, 9], [1, 5], [3, 7]], [[5, 6]], [[4, 2]]]
    kwargs = dict(frame_ids_per_anchor=frames, candidate_token_ids=[3, 11, 78])
    expected = engine.execute(DOCS, tails, **kwargs)
    engine.materialize(DOCS, tmp_path)
    loaded = engine.execute(DOCS, tails, **kwargs)
    torch.testing.assert_close(loaded.logits, expected.logits, rtol=0.03, atol=0.03)
    plan = BatchAdmissionRouter().route_batch(
        [DocumentCostSpec(str(i), len(doc)) for i, doc in enumerate(DOCS)]
    ).plan
    assert plan.recommended_engine == "recompute"
    bypass = engine.execute(DOCS, tails, plan=plan, **kwargs)
    assert bypass.loaded_anchors == 0 and bypass.recomputed_anchors == 3
    assert torch.equal(bypass.logits, expected.logits)
    with pytest.raises(ValueError, match="Plan"):
        engine.execute(DOCS[::-1], tails, plan=plan, **kwargs)


@torch.inference_mode()
def test_native_hf_qwen3_reference(tmp_path):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(42)
    cfg = transformers.Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=512, rope_theta=1_000_000.0,
    )
    model = transformers.Qwen3ForCausalLM(cfg).eval().bfloat16()
    pipe = StandaloneCLOREPipeline.from_model(model)
    assert pipe.max_positions == 512
    engine = CLOREEngine(pipe)
    docs = [DOCS[0] * 40, DOCS[1]]
    suffixes = [[TAILS[0], TAILS[1]], [TAILS[2]]]
    ref = torch.stack([
        model(torch.tensor([p + s]), use_cache=False).logits[0, -1].float()
        for p, group in zip(docs, suffixes) for s in group
    ])
    engine.materialize(docs, tmp_path, codec="bf16zc")
    got = engine.execute(docs, suffixes)
    assert got.loaded_anchors == 2 and got.recomputed_anchors == 0
    torch.testing.assert_close(got.logits, ref, rtol=0.02, atol=0.008)
    assert got.predictions == ref.argmax(-1).tolist()


def test_stream_abort_and_multimodal_keys(tmp_path):
    raw = torch.randn(2, 2, 3, 2, 8).bfloat16()
    col = tmp_path / "col"
    def bad_records():
        yield [1, 2, 3], raw
        yield [3, 2, 1], raw[:1]
    with pytest.raises(ValueError, match="geometry"):
        QCOL2Dataset.write(col, bad_records())
    assert not (col / kv_columnar.MANIFEST_FILE).exists()
    assert not list(col.rglob("*.tmp"))
    with pytest.raises(ValueError, match="BF16"):
        QCOL2Dataset.write(col, [([1, 2, 3], raw.float())])
    store = QKV3Store(tmp_path / "qkv")
    ids = [1, 2, 3]
    for marker, tensor in [("a", raw), ("b", -raw)]:
        spans = [("image", 1, 2, marker * 64)]
        store.put(ids, tensor, mm_spans=spans)
    assert not store.exists(ids)
    for marker, tensor in [("a", raw), ("b", -raw)]:
        spans = [("image", 1, 2, marker * 64)]
        assert store.exists(ids, mm_spans=spans) and store.size(ids, mm_spans=spans)
        assert torch.equal(store.get(ids, mm_spans=spans), tensor)


def test_sql_content_keys_media_and_multiple_tokens(tmp_path):
    backend = CLORESemanticBackend(make_engine(), encode_tokens=lambda s: list(s.encode()),
                                   decode_tokens=lambda row: str(len(row)))
    docs = [MultimodalDocument.from_text("same-id", s) for s in ("aaa", "bbb", "aaa")]
    backend.materialize_qcol2(docs, tmp_path)
    assert backend.generate_batch(docs, ["?"] * 3, max_tokens=4) == ["4"] * 3
    assert backend.reset_query_state()["recomputed"] == 0
    assert set(backend.generate_batch(docs, ["?"] * 3, choices=["ok", "no"])) <= {"ok", "no"}
    backend.generate_batch(docs, ["?"] * 3, choices=["0", "1"])
    assert backend.reset_query_state()["loaded_anchors"] == 2
    with pytest.raises(ValueError, match="media"):
        backend.generate_batch([MultimodalDocument.from_image("i", raw_bytes=b"abc")], ["?"])


def test_lse_api_and_square_layout(monkeypatch):
    q = torch.randn(4, 4, 8)
    lse = torch.randn(4, 4)
    def fake(**kw):
        assert kw == {"return_softmax_lse": True}
        return q, lse
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", SimpleNamespace(flash_attn_varlen_func=fake))
    monkeypatch.setattr(attention, "_FA_PROBED", False)
    monkeypatch.setattr(attention, "_FA_VARLEN_FN", None)
    monkeypatch.setattr(attention, "_FA_BACKEND", None)
    fn, backend = attention._resolve_flash_attn_varlen()
    assert backend == "vllm"
    result = fn(return_softmax_lse=True)
    assert torch.equal(attention._flash_output(result, q)[1], lse)
    with pytest.raises(RuntimeError, match="LSE"):
        attention._flash_output(q, q)


def test_explicit_bypass_and_official_connector():
    routed = BatchAdmissionRouter().route_batch([
        DocumentCostSpec("miss", 128),
        DocumentCostSpec("hit", 8000, stored_bytes=10000, tier="dram"),
    ])
    assert routed.dispatch(load=lambda xs: ["L" + x for x in xs],
                           recompute=lambda xs: ["R" + x for x in xs]) == ["Rmiss", "Lhit"]
    with pytest.raises(ValueError, match="one backend output"):
        routed.dispatch(load=lambda xs: [], recompute=lambda xs: [])
    cfg = build_lore_kv_transfer_config("lmcache_official", as_dict=True)
    assert cfg["kv_connector"] == "LMCacheMPConnector"
    assert cfg["kv_connector_module_path"].startswith("lmcache.")
    assert build_lore_kv_transfer_config("lmcache", as_dict=True)["kv_connector_module_path"].startswith("lore.")


def reports():
    cond = dict(hardware="fixture", mode="lore", tier="nvme", model="m", timer="operator_wall_s",
                hbm_sampler={"scope": "nvml_device_0", "period_ms": 10},
                versions={"vllm": "test"}, revision="fixed", store="nvme", cache_policy="reset", warmup=1, queries=["q"], profile="1"*64, query_code="2"*64)
    ref = dict(runtime="reference", kind="measured", conditions=cond, cases=[
        dict(id="q", input_sha256="f"*64, runs=[
            dict(wall_s=s, query_s=s+1, peak_device_bytes=16000, device_samples=3,
                 kv_stats={"loaded_bytes": 20}, output_sha256="e"*64, calls=7, outputs=2) for s in [1, 2, 3]
        ]),
    ])
    return ref, dict(deepcopy(ref), runtime="standalone")


def test_reject_incomplete_or_incompatible_measurements():
    for fault in ("smoke", "mock", "projected", "missing", "duplicate", "hardware", "short", "input"):
        ref, cand = reports()
        if fault in ("smoke", "projected"):
            cand["kind"] = fault
        elif fault == "mock":
            cand["conditions"]["mode"] = "mock"
        elif fault == "missing":
            cand["cases"].clear()
        elif fault == "duplicate":
            cand["cases"] *= 2
        elif fault == "hardware":
            cand["conditions"]["hardware"] = "different"
        elif fault == "short":
            cand["cases"][0]["runs"].pop()
        else:
            cand["cases"][0]["input_sha256"] = "a"*64
        with pytest.raises(ValueError):
            compare_runs(ref, cand)


def test_cli_fails_for_p95_flip_and_duplicate_ids(tmp_path):
    ref, cand = reports()
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text(json.dumps(ref))
    b.write_text(json.dumps(cand))
    assert main(["compare", str(a), str(b)]) == 0
    cand["cases"][0]["runs"][2]["wall_s"] = 3.01
    b.write_text(json.dumps(cand))
    assert main(["compare", str(a), str(b)]) == 1
    cand["cases"][0]["runs"][2].update(wall_s=3, output_sha256="b"*64)
    assert not compare_runs(ref, cand)["passed"]
    b.write_text('{"q": 1, "q": 1}')
    assert main(["verify", str(b), str(b)]) == 2
    with pytest.raises(ValueError):
        verify_outputs([("a", True), ("a", False)], {})
    assert not verify_outputs({1: True}, {2: True}).passed

def test_legacy_planner_honors_shared_prefix_and_overhead(monkeypatch):
    from lore.core import kv_store

    monkeypatch.setattr(kv_store, "incremental_prefill_seconds", lambda p, shared: 0.003)
    args = dict(lengths=[10000], shared_tokens=[9990], stored=[0], document_bytes={0: 100},
                t_dec_us=1.0)
    assert kv_store.cost_plan(**args, restore_ovh_s=0.0005) == [0]
    assert kv_store.cost_plan(**args, restore_ovh_s=0.004) == []


def test_missing_kv_or_end_to_end_regression_fails():
    ref, cand = reports()
    cand["cases"][0]["runs"][2]["query_s"] += 1
    assert not compare_runs(ref, cand)["passed"]
    for run in cand["cases"][0]["runs"]:
        run["kv_stats"] = {}
    with pytest.raises(ValueError, match="KV reads"):
        compare_runs(ref, cand)


def test_default_serving_path_uses_generate_only(monkeypatch):
    from lore.runtime.multimodal import VLLMMultimodalBackend

    backend = object.__new__(VLLMMultimodalBackend)
    backend.legacy_wave_buffering = False
    backend._render_prompt_and_mm = lambda d, s, p: d.doc_id + s
    seen = []

    def generate(prompts, params, use_tqdm):
        seen.extend(prompts)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=s)]) for s in prompts]

    backend.llm = SimpleNamespace(generate=generate)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(StructuredOutputsParams=dict))
    docs = [MultimodalDocument.from_text("a", "aa"), MultimodalDocument.from_text("b", "bb")]
    assert backend.generate_batch(docs, ["1", "2"]) == seen == ["a1", "b2"]
    with pytest.raises(RuntimeError, match="Incomplete"):
        backend._texts([], 2)


def test_synthetic_multi_device_runner_rejects_cpu_aliases(monkeypatch):
    from benchmarks import bench_clore_paper_suite as runner

    monkeypatch.setattr(sys, "argv", ["suite", "--devices", "cpu", "cpu", "--model", "dummy"])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


def test_trie_ties_match_dense_vocabulary_order(tmp_path):
    engine = make_engine()
    with torch.no_grad():
        engine.pipeline.lm_head.weight.zero_()
    labels = [[7, 1], [3, 5], [3, 4]]
    trie = TrieUniqueBranchStopper(labels)
    assert trie.allowed_next_tokens([]) == [3, 7]
    assert trie.allowed_next_tokens([3]) == [4, 5]
    ref = engine.decode(DOCS[:1], TAILS[:1], max_tokens=2, trie_stopper=trie)
    engine.materialize(DOCS[:1], tmp_path)
    got = engine.decode(DOCS[:1], TAILS[:1], max_tokens=2,
                        trie_stopper=TrieUniqueBranchStopper(labels))
    assert ref.token_ids == got.token_ids == [[3, 4]]


def test_two_live_decoders_cannot_overwrite_each_others_host_buffers():
    from lore.core.kv_columnar_decode import HostLayerSlabCache

    rg = kv_columnar.RowGroupEntry(0, 0, 16, 8, 8, 1)
    plan = SimpleNamespace(rg_entries=[rg], spans=[], gap_bytes=0)
    index = SimpleNamespace(tokens=[1], doc_rg=[0], doc_in_rg_tok=[0], layer_paths=["0"])
    a = HostLayerSlabCache(torch, index, 1, is_cuda=False)
    b = HostLayerSlabCache(torch, index, 1, is_cuda=False)
    try:
        a.store_from_sweep0(0, torch.full((16,), 7, dtype=torch.uint8), plan)
        b.store_from_sweep0(0, torch.full((16,), 9, dtype=torch.uint8), plan)
        stage_a, *_ = a.build_active_plan(0, [0], [1])
        stage_b, *_ = b.build_active_plan(0, [0], [1])
        assert stage_a.data_ptr() != stage_b.data_ptr()
        assert stage_a[:16].tolist() == [7] * 16
        assert stage_b[:16].tolist() == [9] * 16
    finally:
        a.close()
        b.close()


def test_device_peak_sampling_and_regression():
    from lore.audit.memory import sample_hbm

    values = iter([400, 800])
    with sample_hbm(lambda: next(values), period_ms=60000) as stats:
        assert stats["device_samples"] == 1
    assert stats == {"peak_device_bytes": 800, "device_samples": 2}
    with pytest.raises(ValueError, match="memory"):
        with sample_hbm(lambda: 0):
            pass
    ref, cand = reports()
    cand["cases"][0]["runs"][1]["peak_device_bytes"] += 1
    assert compare_runs(ref, cand)["failed_queries"] == ["q"]
    cand["cases"][0]["runs"][0].pop("device_samples")
    with pytest.raises(ValueError, match="memory"):
        compare_runs(ref, cand)
