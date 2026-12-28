"""CPU guards for the CUDA benchmark plus a CUDA-only cache regression."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.bench_clore_paper_suite import build_synthetic_qwen3_pipeline
from benchmarks.compare_qcol_cuda import _digest, compare, compare_orders
from lore.clore import CLOREEngine
from lore.clore.engine import PackedSuffixes
from lore.core import kv_columnar as col
from lore.core import kv_cpu_fast


def test_segmented_prompts_do_not_merge_token_boundaries():
    pytest.importorskip("transformers")
    from benchmarks.bench_qcol_cuda import partition, tokenize
    # One token per call, like a BPE vocabulary containing a cross-boundary merge.
    tok = SimpleNamespace(encode=lambda text, **kwargs: [len(text)])
    rows = [dict(prompt_format="quail-qwen3", prefix_parts=["aa", "bbb"],
                 suffix_parts=[["x", "yy", "zzz", "end"], ["ab", "bc"]])]
    groups = tokenize(rows, tok)
    assert groups == [([2, 3], [[1, 2, 3, 3], [2, 2]])]
    assert len(partition(groups * 2, 6)) == 2
    with pytest.raises(ValueError):
        partition(groups, 5)
    with pytest.raises(ValueError):
        tokenize([dict(rows[0], prompt_format="unknown")], tok)


def test_plain_and_chat_prompt_segments_match_benchmark():
    qb = pytest.importorskip("quail_b")
    from quail_b import rendering
    from quail_b.substrait import Join
    from benchmarks.prepare_binary import QWEN3_CLOSE, QWEN3_OPEN, format_group
    for name in ["SUPPORT-1", "SUPPORT-2"]:
        op, = [o for o in qb.get_query(name).info.operators if hasattr(o, "prompt")]
        is_pair = isinstance(op, Join)
        text = (rendering.render_join_prompt(op.prompt, ("doc", "partner")) if is_pair
                else rendering.render_filter_prompt(op.prompt, "doc"))
        pre = rendering.SHARED_PRE + "doc"
        args = (name, op, pre, [text[len(pre):]])
        raw = format_group(*args, "raw")
        assert raw["prefix"] + raw["suffixes"][0] == text
        chat = format_group(*args, "quail-qwen3")
        assert chat["prefix_parts"] == [QWEN3_OPEN + rendering.SHARED_PRE, "doc"]
        assert len(chat["suffix_parts"][0]) == (4 if is_pair else 1)
        assert "".join(chat["prefix_parts"] + chat["suffix_parts"][0]) == QWEN3_OPEN + text + QWEN3_CLOSE


def test_native_target_key(monkeypatch):
    flags = [b"#define __AVX2__ 1", b"#define __SSE__ 1"]
    monkeypatch.setattr(kv_cpu_fast.subprocess, "check_output", lambda *a, **kw: b"\n".join(flags))
    first = kv_cpu_fast._native_tag()
    flags.reverse()
    assert kv_cpu_fast._native_tag() == first
    flags.append(b"#define __AVX512F__ 1")
    assert kv_cpu_fast._native_tag() != first
    flags.clear()
    with pytest.raises(RuntimeError):
        kv_cpu_fast._native_tag()


def test_layout_cache_and_budget():
    cache = col.DecodedLayerCache(64)
    k = torch.ones(2, 4)
    stream = SimpleNamespace(device=torch.device("cpu"), record_event=lambda: "ready")
    layout = ((2, 7), (5, 4))

    def plan(layer=2, layout=layout):
        p = SimpleNamespace(layer=layer, spans=[1], rg_entries=[1], total_read_bytes=4)
        cache.prepare(p, layout)
        return p

    cold = plan()
    assert cold.decoded_hit is None
    assert cache.stage(cold.decoded_key, k, -k, stream, torch) is not None
    assert cache.stage(plan(3).decoded_key, k, k, stream, torch) is None
    assert cache.used_bytes == cache.budget_bytes
    for other in (plan(1), plan(layout=((7, 2), (5, 4))), plan(layout=((2, 7), (5, 3)))):
        assert other.decoded_hit is None and other.total_read_bytes == 4
    hot = plan()
    assert cache.hits == 1 and hot.total_read_bytes == 0 and not hot.rg_entries
    assert torch.equal(hot.decoded_hit[1], -k)


def test_fa2_nonempty_hint_tracks_unused_prefix():
    spec = col.ColumnarDocSpec(
        anchor=0, doc_idx=2, prefix_tokens=4, frame_ids=np.empty(0, dtype=np.int64),
        suffixes=PackedSuffixes.of([[4, 5]]), partner_start=0, partner_end=1,
    )
    device = torch.device("cpu")
    batch = col.pack_columnar_batch(torch, [spec], 0, device)
    assert batch.col_meta["doc_queries_nonempty"] and batch.col_meta["sfx_nonempty"]
    sparse = col.pack_columnar_batch(torch, [spec], 0, device, shared_prefix_layout=([1, 2], [3, 4]))
    assert not sparse.col_meta["doc_queries_nonempty"]
    assert sparse.col_meta["cu_q_doc"].tolist() == [0, 0, 2]


def test_custom_head_respected():
    p = build_synthetic_qwen3_pipeline()
    x = torch.ones((3, 64), dtype=p.dtype)
    p.compute_logits = lambda x: p.lm_head(x) * 2
    assert torch.equal(p.readout_logits(x, [5, 4]), p.compute_logits(x)[:, [5, 4]].float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs one CUDA device")
def test_zstd_gpu_cache_rebind(tmp_path):
    pipe = build_synthetic_qwen3_pipeline(device="cuda:0")
    engine = CLOREEngine(pipe)
    docs = [[5, 10, 13, 28], [6, 11, 21]]
    ds = engine.materialize(docs, tmp_path, codec="bf16zc", row_group_tokens=8)

    def query(mode="fast"):
        return engine.execute(docs, [[[11]], [[15]]], candidate_token_ids=[11, 12],
                              execution_mode=mode, hbm_cache_gb=0.025)
    first = query()
    second = query()
    assert first.stats.loaded_bytes > 0 and second.stats.loaded_bytes == 0
    assert second.stats.hbm_cache_hits == len(pipe.layers)
    engine.bind_dataset(ds)
    again = query()
    assert again.stats.loaded_bytes == first.stats.loaded_bytes and not again.stats.hbm_cache_hits
    for batch in (second, again, query("memory_efficient")):
        assert torch.equal(first.logits, batch.logits)


def reports():
    sig = "a" * 64
    sample = dict(wall_s=2., peak_allocated_bytes=16, loaded_bytes=24, positive=1,
                  peak_device_bytes=40, device_samples=5,
                  logits_sha256=sig, output_sha256=_digest([True]))
    case = dict(query="Q1", documents=1, calls=1, batches=1, prefix_tokens=1, suffix_tokens=1,
                longest_prompt=2, store_bytes=24, input_sha256=sig, manifest_sha256=sig,
                store_signature=sig, decisions=[True], runs=[sample.copy() for _ in range(3)])
    report = dict(kind="qcol2_stage", mode="reference", revision="test", gpu="Test", uuid="gpu1",
                  torch="torch", cuda="cuda", vllm="vllm", loader="vllm", codec="bf16",
                  row_group=128, suffix_budget=256, batch_invariant="1", answer_ids=[3, 4],
                  positive_indices=[0], warmup=1, repeat=3, driver_sha256=sig,
                  config_sha256=sig, cases=[case], hbm_period_ms=10, storage_device=1)
    return report, dict(deepcopy(report), mode="standalone")


def test_stage_comparator_checks_every_repetition():
    ref, cand = reports()
    assert compare(ref, cand, ["Q1"])["passed"]
    with pytest.raises(ValueError):
        compare(ref, cand, ["Q1", "Q2"])
    with pytest.raises(ValueError):
        compare(ref, dict(cand, uuid="gpu2"), ["Q1"])
    with pytest.raises(ValueError):
        compare(ref, dict(cand, cases=[dict(cand["cases"][0], prompt_format="quail-qwen3")]), ["Q1"])
    run = cand["cases"][0]["runs"][1]
    for key, value in (("wall_s", 3), ("peak_allocated_bytes", 17), ("loaded_bytes", 26),
                       ("peak_device_bytes", 41),
                       ("logits_sha256", "c" * 64)):
        before = run[key]
        run[key] = value
        assert not compare(ref, cand, ["Q1"])["passed"]
        run[key] = before
    for key, value in (("wall_s", float("nan")), ("output_sha256", "c" * 64), ("device_samples", 1)):
        with pytest.raises(ValueError):
            before = run[key]
            run[key] = value
            compare(ref, cand, ["Q1"])
        run[key] = before
    cand["cases"][0]["runs"].pop()
    with pytest.raises(ValueError):
        compare(ref, cand, ["Q1"])


def test_pooled_times_do_not_hide_one_bad_order():
    ref, cand = reports()
    with pytest.raises(ValueError):
        compare_orders(ref, cand, cand, ref, ["Q1"])
    last, first = reports()
    for doc, elapsed in [(ref, 3), (cand, 2), (first, 2.5), (last, 2.4)]:
        for sample in doc["cases"][0]["runs"]:
            sample["wall_s"] = elapsed
    summary = compare_orders(ref, cand, first, last, ["Q1"])
    assert not summary["passed"] and summary["pooled_passed"]
    assert summary["conditions"]["repeat"] == 6
    assert not summary["orders"]["standalone_first"]["passed"]
    for doc in (last, first):
        doc["cases"][0]["store_signature"] = "f" * 64
    with pytest.raises(ValueError):
        compare_orders(ref, cand, first, last, ["Q1"])
