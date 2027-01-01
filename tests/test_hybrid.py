"""CPU checks for the independent vLLM baseline connectors."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement, product
from pathlib import Path
from threading import Event

import pytest
import torch

from lore.core import kv_store
from lore.vllm.hybrid_io import page_view, read_kv, scatter
from lore.vllm.hybrid_plan import Hit, cacheflow, cake, read_ranges
from lore.vllm.plugin import build_lore_kv_transfer_config


@pytest.mark.parametrize("policy", ["cake", "cacheflow"])
def test_connector_selection(policy):
    c = build_lore_kv_transfer_config(policy, kv_role="kv_consumer", as_dict=True)
    assert c["kv_connector_module_path"] == "lore.vllm.hybrid"
    assert (
        c["kv_connector"]
        == {"cake": "CakeConnectorV1", "cacheflow": "CacheFlowConnectorV1"}[policy]
    )
    assert c["kv_role"] == "kv_consumer"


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


def test_cake_overlap_and_short_doc_are_accounted_once():
    # Let the reader finish a competing fetch and the entire second document
    # while computation is in flight. Only the non-overlapping tail may install.
    begun = Event()
    hits = [Hit("a", "", (), 16, 112, 0), Hit("b", "", (), 0, 16, 0)]
    trace = []

    def read(h, lo, hi):
        assert begun.wait(3)
        return torch.arange(lo, hi).view(1, 1, -1)

    def compute(batch):
        assert batch == [(hits[0], 16, 80)]
        begun.set()
        pool.submit(lambda: None).result(timeout=3)

    def install(h, lo, hi, value):
        assert value.flatten().tolist() == list(range(lo, hi))
        trace.append((h.request, lo, hi))

    # One worker preserves document order.
    with ThreadPoolExecutor(1) as pool:
        dropped = cake(hits, 64, pool, read, compute, install, fetch_chunk=48)
    assert dropped == 16  # do not issue a second read wholly reserved by the GPU
    assert trace == [("a", 80, 112), ("b", 0, 16)]


def test_cake_reader_exception_fails_closed():
    def fail(*args):
        raise OSError("read failure")

    with ThreadPoolExecutor(1) as pool, pytest.raises(OSError, match="read failure"):
        cake([Hit("a", "", (), 0, 256, 0)], 64, pool, fail, lambda batch: None, lambda *args: None)


@pytest.mark.parametrize("striped", [True, False])
def test_raw_kv_slice_and_strided_destination(tmp_path, monkeypatch, striped):
    root = tmp_path / "index"
    if striped:
        monkeypatch.setenv("LORE_KV_SHARD_DIRS", f"{tmp_path}/a:{tmp_path}/b")
    kv = torch.randn(4, 2, 80, 2, 8, dtype=torch.bfloat16)
    name, _ = kv_store.dump_kv_tensor(
        torch, kv, list(range(80)), str(root), "paper", codec_name="bf16"
    )
    path = root / name
    assert path.is_symlink() == striped
    assert path.resolve() == Path(kv_store.local_qkv_path(str(root), name))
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


def test_streamed_qkv1_matches_standard_writer(tmp_path):
    words = torch.arange(3 * 2 * 32 * 2 * 8, dtype=torch.int16)
    words[:4] = torch.tensor([-32768, 32705, -1, 0], dtype=torch.int16)
    kv = words.view(torch.bfloat16).reshape(3, 2, 32, 2, 8).transpose(-2, -1)
    ids = list(range(32))
    files = []
    for root, data in ((tmp_path / "full", kv),
                       (tmp_path / "stream", kv_store.BF16Layers(tuple(kv.shape), iter(kv)))):
        name, size = kv_store.dump_kv_tensor(torch, data, ids, str(root), "qwen", codec_name="bf16")
        payload = (root / name).read_bytes()
        assert payload[kv_store.HEADER_BYTES:] == kv.contiguous().view(torch.uint8).numpy().tobytes()
        files.append((payload, (root / name).with_suffix(".meta").read_bytes()))
        assert len(payload) == size
    assert files[0] == files[1]


@pytest.mark.parametrize("error", ["extra", "missing", "layout", "dtype", "async"])
def test_invalid_layered_dump_is_atomic_and_releases_claims(tmp_path, error):
    full = torch.zeros((3, 2, 32, 2, 8), dtype=torch.bfloat16)
    layers = list(full)
    if error == "extra":
        layers.append(full[0])
    if error == "missing":
        layers.pop()
    if error == "layout":
        layers[-1] = layers[-1].transpose(-1, -2)
    if error == "dtype":
        layers[-1] = layers[-1].half()
    data = kv_store.BF16Layers(tuple(full.shape), iter(layers))
    def dump(x, background=False):
        return kv_store.dump_kv_tensor(torch, x, list(range(32)), str(tmp_path), "qwen",
                                       codec_name="bf16", async_write=background)
    with pytest.raises(ValueError):
        dump(data, error == "async")
    assert not list(tmp_path.iterdir())
    assert dump(full)[1] == kv_store.HEADER_BYTES + 2 * full.numel()


@pytest.mark.parametrize("rotate", [False, True])
def test_lore_replay_detects_bit_changes_on_noncontiguous_pages(rotate):
    from lore.vllm.hybrid_io import verify_lore_scatter

    # Include arbitrary BF16 bit patterns, even NaNs and negative zero.
    data = torch.arange(-32768, 32768, dtype=torch.int16).view(2, 2, 128, 4, 32)
    raw = data.flatten().view(torch.uint8).reshape(-1, 2)
    lo, hi = raw[:, 0], raw[:, 1]
    if rotate:
        lo, hi = (lo & 127) | (hi & 128), (hi << 1) | (lo >> 7)
    slots = torch.cat([torch.arange(64, 96), torch.arange(16)])
    caches = torch.zeros(2, 2, 8, 16, 4, 32, dtype=torch.bfloat16)
    caches.view(torch.int16)[:, :, slots // 16, slots % 16] = data[:, :, 16:64]
    verify_lore_scatter(caches, 16, slots, lo, hi, 128, 16, rotate)
    caches.view(torch.int16)[1, 0, 4, 0, 0, 0] ^= 1
    with pytest.raises(RuntimeError, match="layer 1"):
        verify_lore_scatter(caches, 16, slots, lo, hi, 128, 16, rotate)


def test_queue_covers_each_archived_plan_once():
    import json
    from collections import Counter

    from benchmarks.hybrid_queue import JOBS
    from benchmarks.multimodal.sembench_all55 import list_all_55_queries

    root = Path(__file__).resolve().parents[1]
    oracle = json.loads((root / "docs/validation/quailb-oracle.json").read_text())
    for suite, ids, expected in (
        ("quailb", [q["id"] for q in oracle["queries"]], 85),
        ("sembench", list_all_55_queries(), 55),
    ):
        groups = Counter(g for name, section in JOBS.values() if name == suite for g in section)
        assert len(set(ids)) == expected
        assert groups == {q.rsplit("-", 1)[0]: 1 for q in ids}


def test_prefill_first_covers_all_ecomm_queries_once():
    from benchmarks.hybrid_queue import select_job
    from benchmarks.multimodal.sembench_all55 import list_all_55_queries

    suite, groups, qids = select_job("ecomm_prefill")
    assert (suite, groups, qids) == ("sembench", ["EComm"], ("EComm-Q13", "EComm-Q2"))
    rest = select_job("ecomm_rest")[2]
    assert not set(qids).intersection(rest)
    assert sorted(qids + rest) == sorted(q for q in list_all_55_queries() if q.startswith("EComm-"))
    assert select_job("ecomm") == (suite, groups, ())


def test_count_real_tokens_by_query():
    from types import SimpleNamespace

    from benchmarks.run_hybrid import count_generations

    def output(cached):
        return SimpleNamespace(
            prompt_token_ids=[1] * 100,
            num_cached_tokens=cached,
            outputs=[SimpleNamespace(token_ids=[2, 3])],
        )

    llm = SimpleNamespace(generate=lambda *args, **kwargs: [output(c) for c in args])
    total = count_generations(llm)
    assert len(llm.generate(16, 32, use_tqdm=False)) == 2
    llm.generate(48)
    assert total == {
        "requests": 3,
        "prompt": 300,
        "generated": 6,
        "cached": 96,
        "unknown_cached": 0,
    }
    total.clear()
    llm.generate(-1, None)
    assert total == {"requests": 2, "prompt": 200, "generated": 4, "cached": 0, "unknown_cached": 2}


def test_batch_probe_tracks_scheduled_tokens():
    from types import SimpleNamespace

    from benchmarks.probe_sembench_batch import drain_trace, install_trace, target_steps

    worker = SimpleNamespace(model_runner=SimpleNamespace(execute_model=lambda output: 1))
    install_trace(worker)
    for row in ({"1-foo": 16, "10": 91}, {"10": 5}, {"1-foo": 1}):
        assert worker.model_runner.execute_model(SimpleNamespace(num_scheduled_tokens=row)) == 1
    assert target_steps(drain_trace(worker), "1") == [
        {"requests": 2, "tokens": 107, "target": 16},
        {"requests": 1, "tokens": 1, "target": 1},
    ]
    assert drain_trace(worker) == []


def test_batch_probe_prioritizes_changed_ids(tmp_path):
    import json

    from benchmarks.probe_sembench_batch import targets

    for mode, ids in (("recompute", ["3"]), ("lore", ["1", "3"])):
        root = tmp_path / mode
        root.mkdir()
        row = {"profile_sha256": "p", "corpus_sha256": "c", "filter_ids": ids}
        (root / "EComm-Q13.json").write_text(json.dumps(row))
        scores = {str(i): {"true_minus_false": i - 4} for i in range(1, 5)}
        (root / "filter_replay.json").write_text(json.dumps({"scores": scores, "rows": ids}))
    assert targets(tmp_path)[0] == ["1", "4", "3", "2"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA and nvCOMP")
@pytest.mark.parametrize("codec", ["bf16", "bf16e8"])
def test_hybrid_restore_probe(tmp_path, monkeypatch, codec):
    pytest.importorskip("vllm")
    if codec == "bf16e8":
        pytest.importorskip("nvidia.nvcomp")
    from benchmarks.multimodal.calibrate_and_run import _measure_tdec_us_on_qkv

    monkeypatch.setenv("LORE_REQUIRE_MEASURED_RESTORE", "1")
    monkeypatch.setenv("LORE_KV_VERIFY_ENCODE", "1")
    kv = torch.randn(8, 2, 512, 4, 128, device="cuda", dtype=torch.bfloat16)
    kv_store.dump_kv_tensor(torch, kv, list(range(512)), str(tmp_path), "Qwen", codec_name=codec)
    assert _measure_tdec_us_on_qkv(str(tmp_path)) > 0


def test_summary_pairs_completed_queries(tmp_path):
    import json

    from benchmarks.summarize_hybrid import summarize

    job = tmp_path / "movie"
    (job / "recompute").mkdir(parents=True)
    (job / "cake").mkdir()
    (job / "config.json").write_text(
        json.dumps({"suite": "sembench", "queries": ["Movie-Q1", "Movie-Q2"]})
    )
    for mode, qid, seconds in [
        ("recompute", "Movie-Q1", 2),
        ("recompute", "Movie-Q2", 98),
        ("cake", "Movie-Q1", 4),
    ]:
        r = {
            "id": qid,
            "kind": "measured",
            "mode": mode,
            "kv": {},
            "tokens": {
                "prompt": 100,
                "generated": 3,
                "unknown_cached": 0,
                "cached": 16 if mode == "recompute" else 80,
            },
            "calls": 10,
            "rows": 4,
            "comparison": "rows",
            "multiset_sha256": "abcd",
            "query_s": seconds,
            "operator_s": seconds,
        }
        (job / mode / f"{qid}.json").write_text(json.dumps(r))
    summary, rows = summarize(tmp_path)
    cake = summary["movie"]["vs_recompute"]["cake"]
    assert cake["n"] == 1 and cake["speedup"] == 0.5
    assert len(rows) == 3
    assert rows[-1]["same_answers"] is None
    assert rows[-1]["baseline_uncached_prompt_tokens"] == 84
    assert rows[-1]["vllm_cached_tokens"] == 80
    assert not summary["movie"]["all_methods"]
    for mode in ("lore", "cacheflow"):
        (job / mode).mkdir()
        (job / mode / "Movie-Q1.json").write_text(json.dumps(dict(r, mode=mode)))
    complete, _ = summarize(tmp_path)
    assert complete["movie"]["complete_queries"] == ["Movie-Q1"]
    assert complete["movie"]["all_methods"]["recompute"]["seconds"] == 2
    assert complete["movie"]["all_methods"]["lore"]["speedup"] == 0.5


def test_summary_checks_profile_and_both_stores(tmp_path):
    import json

    from benchmarks.hybrid_environment import digest
    from benchmarks.summarize_hybrid import provenance

    bundle = {"environment": {"model": "Qwen3"}, "measured_at_ns": 1}
    cfg = {"profile_sha256": digest(bundle)}
    (tmp_path / "profile.json").write_text(json.dumps(bundle))
    for phase, codec in (("materialize", "bf16"), ("materialize_lore", "bf16e8")):
        root = tmp_path / phase
        root.mkdir()
        store = {
            **cfg,
            "codec": codec,
            "files": 1,
            "bytes": 1024,
            "keys_sha256": "same",
            "rate": {"GBps": 5},
            "elapsed_s": 1,
        }
        (root / "store.json").write_text(json.dumps(store))
    assert provenance(tmp_path, cfg)["same_store_keys"]
    store["keys_sha256"] = "different"
    (root / "store.json").write_text(json.dumps(store))
    assert not provenance(tmp_path, cfg)["same_store_keys"]
    store["profile_sha256"] = "stale"
    (root / "store.json").write_text(json.dumps(store))
    with pytest.raises(ValueError, match="Store"):
        provenance(tmp_path, cfg)
    (tmp_path / "profile.json").write_text("{}")
    with pytest.raises(ValueError, match="Profile"):
        provenance(tmp_path, cfg)


def fake_calibration(model):
    from benchmarks.hybrid_environment import CODECS, FIELDS

    def profile():
        return {"model": model, **{"QUAIL_KV_" + key: 1.0 for key in FIELDS}}

    return {"storage": {"GBps": 5.0}, "profiles": {c: profile() for c in CODECS}}


@pytest.mark.parametrize(
    "changed",
    [
        "gpu",
        "node",
        "boot",
        "pid_namespace",
        "init_start_ticks",
        "driver",
        "model",
        "storage",
        "limits",
        "packages",
        "sources",
        "env",
        "engine",
        "chunk",
        "batch",
    ],
)
def test_environment_requires_full_recalibration(tmp_path, monkeypatch, changed):
    from types import SimpleNamespace

    from benchmarks import hybrid_environment as checks

    calls = []
    state = {changed: "A"}
    args = SimpleNamespace(model="model", profile_root=tmp_path)
    monkeypatch.setattr(checks, "environment", lambda args: dict(state))

    def measure(args, directory):
        calls.append(state[changed])
        return fake_calibration(args.model)

    monkeypatch.setattr(checks, "calibrate", measure)
    for mode in ("recompute", "cake", "cacheflow", "lore"):
        args.mode = mode
        checks.ensure(args)
    state[changed] = "B"
    assert checks.ensure(args)["environment"][changed] == "B"
    state[changed] = "A"
    checks.ensure(args)
    assert calls == ["A", "B", "A"]


def test_untrusted_or_incomplete_calibration_never_runs(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from benchmarks import hybrid_environment as checks

    args = SimpleNamespace(model="model", profile_root=tmp_path)
    monkeypatch.setattr(checks, "environment", lambda args: {"gpu": "H100"})
    monkeypatch.setattr(checks, "calibrate", lambda args, directory: fake_calibration(args.model))
    valid = checks.ensure(args)
    active = next(tmp_path.glob("*/active.json"))
    valid["measurements"]["profiles"]["bf16"]["QUAIL_KV_TDEC_US"] = 0
    active.write_text(json.dumps(valid))

    def missing(args, directory):
        partial = fake_calibration(args.model)
        del partial["profiles"]["bf16e8"]["QUAIL_KV_IMG_TOK_MS"]
        return partial

    monkeypatch.setattr(checks, "calibrate", missing)
    with pytest.raises(ValueError, match="incomplete"):
        checks.ensure(args)
    assert "measurements" not in json.loads(active.read_text())

    def fail(*args):
        raise RuntimeError("no device")

    monkeypatch.setattr(checks, "calibrate", fail)
    with pytest.raises(RuntimeError, match="no device"):
        checks.ensure(args)


def test_environment_drift_during_calibration(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from benchmarks import hybrid_environment as checks

    args = SimpleNamespace(model="model", profile_root=tmp_path)
    states = iter([{"storage": "ram"}, {"storage": "nvme"}])
    monkeypatch.setattr(checks, "environment", lambda args: next(states))
    monkeypatch.setattr(checks, "calibrate", lambda args, directory: fake_calibration(args.model))
    with pytest.raises(RuntimeError, match="changed during"):
        checks.ensure(args)


def test_batch_sweep_uses_real_scheduler_sizes_and_profile(tmp_path):
    import json

    from benchmarks.summarize_hybrid import batch_sweep_rows

    folder = tmp_path / "ecomm_prefill" / "batch_probe"
    folder.mkdir(parents=True)
    (folder.parent / "config.json").write_text(json.dumps({"profile_sha256": "same"}))
    target = {
        "answer": "TRUE",
        "prompt_sha256": "input",
        "true_minus_false": 0.0,
        "cached": 2288,
        "prompt_tokens": 2345,
        "steps": [{"requests": 1, "tokens": 57, "target": 57}],
    }
    trial = {
        "kind": "untimed",
        "profile_sha256": "same",
        "query": "EComm-Q13",
        "mode": "load_all",
        "cases": [{"case": "full", "batch": 199, "targets": {"4038": target}}],
    }
    p = folder / "load_all.json"
    p.write_text(json.dumps(trial))
    [row] = batch_sweep_rows(tmp_path)
    assert row["step_requests"] == [1] and row["submitted_requests"] == 199
    assert row["logp_true_minus_false"] == 0.0 and row["target_tokens"] == [57]
    trial["profile_sha256"] = "different"
    p.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="Batch probe"):
        list(batch_sweep_rows(tmp_path))


@pytest.mark.parametrize(
    "changed", ["bundle", "gpu", "rate", "run", "coeff", "alias", "context", "engine"]
)
def test_measured_vllm_costs_are_bound_to_worker_and_store(tmp_path, monkeypatch, changed):
    import json

    from benchmarks.hybrid_environment import FIELDS, digest

    for key in ("_FITS", "_FIT_CHECKED", "_FIT_SOLVED"):
        monkeypatch.setattr(kv_store, key, {})
    monkeypatch.setattr(kv_store, "_HARDWARE", {"key": None})
    model = str(tmp_path.resolve())
    env = {"model": {"path": model}, "env": {"CUDA_VISIBLE_DEVICES": digest("1")}}
    measured = fake_calibration(model)
    bundle = {
        "environment": env,
        "fingerprint": digest(env),
        "measurements": measured,
        "measurements_sha256": digest(measured),
    }
    run_id = digest(bundle)
    bundle_path = tmp_path / "profile.json"
    bundle_path.write_text(json.dumps(bundle))
    store = tmp_path / run_id / "bf16e8"
    store.mkdir(parents=True)
    rate = {"GBps": 11.3}
    probe = store / ".rate.json"
    probe.write_text(json.dumps(rate))
    for key, value in {
        "MEASURED_PROFILE": str(bundle_path),
        "RUN_FINGERPRINT": run_id,
        "STORE": str(store),
        "RATE_SHA256": digest(rate),
        "SSD_PROFILE": str(probe),
        "CODEC": "bf16e8",
        "REQUIRE_PROFILE": "1",
        "PROFILE": "0",
    }.items():
        monkeypatch.setenv("LORE_KV_" + key, value)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    for name in FIELDS:
        for prefix in ("QUAIL_", "LORE_"):
            monkeypatch.setenv(prefix + "KV_" + name, "1.0")
    kv_store.set_hardware("test worker", engine="vllm", layout=(1, 16))
    kv_store.require_profile()
    assert kv_store.calibration_evidence() == {"measurement_sha256": run_id, "engine": "vllm"}
    assert kv_store.read_model(str(store))["agg_Bps"] == pytest.approx(11.3e9)
    kv_store.require_profile()
    if changed == "bundle":
        bundle_path.write_text("{}")
    elif changed == "rate":
        probe.write_text('{"GBps": 10}')
    elif changed == "engine":
        kv_store.set_hardware("test worker", engine="quail")
    else:
        name = {
            "gpu": "CUDA_VISIBLE_DEVICES",
            "run": "LORE_KV_RUN_FINGERPRINT",
            "coeff": "QUAIL_KV_A1_MS",
            "alias": "LORE_KV_RESTORE_OVERHEAD_US",
            "context": "LORE_KV_PINNED_GB",
        }[changed]
        monkeypatch.setenv(name, "3")
    with pytest.raises(RuntimeError):
        kv_store.require_profile()


def test_sembench_cli_uses_the_shared_queries_and_requires_real_inputs(tmp_path, monkeypatch):
    from benchmarks import run_sembench
    from benchmarks.multimodal import sembench_all55

    assert run_sembench.suite is sembench_all55
    csv = tmp_path / "repo/reasondb/evaluation/benchmarks/files/ecommerce_products_large.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text("id,product_display_name\n1,Example\n")
    monkeypatch.setenv("STRETTO_ROOT", str(tmp_path))
    loader = sembench_all55.SemBenchLoader(root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="styles_details.parquet"):
        loader.load_ecomm()


def test_wildlife_rejects_an_unavailable_media_member(tmp_path):
    import zipfile

    from benchmarks.multimodal.sembench_all55 import SemBenchLoader

    directory = tmp_path / "repo/files/animals/data/sf_200"
    directory.mkdir(parents=True)
    (directory / "image_data.csv").write_text("ImagePath\nmissing.jpg\n")
    (directory / "audio_data.csv").write_text("AudioPath\n")
    (tmp_path / "wildlife_src").mkdir()
    with zipfile.ZipFile(tmp_path / "wildlife_src/wildlife.zip", "w"):
        pass
    with pytest.raises(FileNotFoundError, match="missing.jpg"):
        SemBenchLoader(root=str(tmp_path)).load_wildlife()
