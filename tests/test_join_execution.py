"""CPU integration tests for the same executor, trace and validation used on GPU."""

import json
from itertools import product
from types import SimpleNamespace

import pytest

quail = pytest.importorskip("quail_b")
from benchmarks.conditional_joins.experiment import digest, write
from benchmarks.conditional_joins.gpu import telemetry
from benchmarks.conditional_joins.report import interval, ledger, summarize
from lore.integrations.conditional_joins import ARMS, Executor, evidence
from lore.planner.workload.conditional import Profile
from lore.vllm.conditional.inference import metadata


def fixture(qid):
    spec = quail.get_query(qid)
    docs = {r.alias: dict.fromkeys("01234", "same text") for r in spec.info.relations}
    lengths = {a: dict(zip(d, [48, 16, 80, 32, 64], strict=True)) for a, d in docs.items()}
    tails = {j.id: dict.fromkeys(docs[j.relations[1]], 40) for j in spec.info.joins}
    tails.update({f.id: {None: 10} for f in spec.info.filters})
    return SimpleNamespace(spec=spec, docs=docs, lengths=lengths, tails=tails, priced=True)


@pytest.mark.parametrize("qid", ["FEV-7", "FEV-8", "FEV-9"])
def test_all_routes_preserve_witnesses_and_bag(qid):
    q = fixture(qid)
    # Centers 0 and 1 are live, 2 and 3 have a witness on opposite arms only.
    positive = [
        {("0", "0"), ("0", "4"), ("1", "1"), ("2", "0")},
        {("0", "0"), ("0", "1"), ("1", "0"), ("3", "0")},
    ]
    if len(q.spec.info.joins) == 3:
        positive.insert(0, {("0", "0"), ("1", "0"), ("3", "4"), ("3", "1")})
    truth = {j.id: e for j, e in zip(q.spec.info.joins, positive, strict=True)}
    for name in (
        "cf",
        "cf_gate",
        "stats_resume",
        "joint_gate",
        "joint_resume",
        "joint_pilot",
        "joint_priced",
    ):
        checked = set()

        def predict(op, keys, hints, phase, checked=checked):
            out = []
            for key in keys:
                assert (op.id, key) not in checked
                checked.add((op.id, key))
                out.append(len(key) == 1 or key in truth[op.id])
            return out

        result = Executor(
            q, Profile(30, 1, 40), predict, arm=ARMS[name], width=2, size=1, resume_us=2
        ).run()
        assert result["support_sha256"] == evidence(positive)["support_sha256"]
        assert result["rows"] == (7 if len(positive) == 3 else 5)
        if name == "joint_resume":
            assert result["resumes"] == 2
            assert result["pairs"] < 25 * len(positive)
        if name == "joint_pilot":
            assert result["pilots"] == 2 and result["phases"]["pilot"] == (
                16 if len(positive) == 3 else 20
            )


def test_exhaustive_two_by_two_and_empty_output():
    q = fixture("FEV-7")
    q.docs = {a: dict.fromkeys("01", "same") for a in q.docs}
    pairs = list(product("01", repeat=2))
    for mask in range(256):
        edges = [
            {pair for i, pair in enumerate(pairs) if mask & (1 << (4 * k + i))} for k in range(2)
        ]

        def predict(op, keys, hints, phase, edges=edges):
            return [key in edges[q.spec.info.joins.index(op)] for key in keys]

        r = Executor(
            q, Profile(20, 1, 80), predict, arm=ARMS["joint_resume"], width=2, size=1
        ).run()
        assert r["support_sha256"] == evidence(edges)["support_sha256"]
        assert r["rows"] == sum(a == b for a, x in edges[0] for b, y in edges[1])


def test_scheduled_gate_updates_only_after_completed_waves():
    q = fixture("LEP-4")

    def execute(accepted):
        def predict(op, keys, hints, phase):
            return [key[0] in accepted for key in keys]

        ex = Executor(q, Profile(30, 1, 40), predict, arm=ARMS["risk"], width=2, size=1)
        return ex.run(), ex.plans

    no, p = execute(set())
    yes, r = execute(set("01234"))
    assert p[0] == r[0] and p[1]["predicted_s"] < r[1]["predicted_s"]
    assert no["pairs"] == 0 and yes["pairs"] == 25


def test_pending_work_and_resume_are_tagged_once():
    keys = [("a", "x"), ("b", "x"), ("a", "y")]
    hints = {
        k: {"mode": "stats", "end": 16, "cuts": None, "future_s": t}
        for k, t in [("a", 2), ("b", 1)]
    }
    seen, resumed = set(), set()

    def tags(stage):
        return list(metadata(keys, hints, stage, {"a": 0.5, "b": 2}, seen, resumed))

    assert [t["pending_s"] for t in tags("probe")] == [1.5, 0, 0]
    assert [t["resume"] for t in tags("resume")] == [True, True, False]
    assert not any(t["resume"] or t["pending_s"] for t in tags("resume"))


def test_no_silent_incomplete_read(tmp_path):
    path = tmp_path / "events"
    path.write_text('{"external_tokens":1,"recomputed_layer_tokens":38,"loaded_layer_tokens":1}\n')
    with pytest.raises(RuntimeError):
        telemetry(path, 0)


@pytest.mark.parametrize("failure", ["missing", "trace", "result", "calibration", "clean"])
def test_reports_fail_closed(tmp_path, failure):
    env = {"inputs": {"queries": ["q"], "smoke": False}}
    cfg = {
        "arms": {"q": ["cf", "stats"]},
        "mode": "controlled",
        "reference": {"q": "ref"},
        "trials": 2,
        "environment": env,
    }
    write(tmp_path / "config.json", cfg)
    write(
        tmp_path / "audit.json", [{"verified_layer_tokens": 2}, {"recomputed_layer_tokens": 1}, {}]
    )
    assert [x[2] for x in ledger(tmp_path, cfg)] == ["cf", "stats", "stats", "cf"]
    for q, t, name, path in ledger(tmp_path, cfg):
        result = {
            "query": q,
            "trial": t,
            "arm": name,
            "config_sha256": digest(cfg),
            "seconds": 2 if name == "cf" else 1,
            "pairs": 16,
            "rows": 1,
            "support_sha256": "ref",
            "dispatch_sha256": "abc",
            "planning_s": 0.01,
            "worker": {
                "plan_s": 0.02,
                "external_tokens": 16,
                "loaded_layer_tokens": 640,
                "recomputed_layer_tokens": 0,
                "resume_checked": 0,
                "resume_resident": 0,
                "fetched_bytes": 5,
            },
            "resumes": 0,
            "inference": {"generations": 16},
            "calls": {"op": 16},
        }
        if name == "stats" and t == 1:
            if failure == "missing":
                continue
            if failure == "trace":
                result["dispatch_sha256"] = "extra"
            if failure == "result":
                result["support_sha256"] = "bad"
            if failure == "calibration":
                result["config_sha256"] = "bad"
        write(path, result)
    if failure == "clean":
        assert summarize(tmp_path)[0]["speedup"] == 2
        assert interval([2] * 5) == (2, 2)
    else:
        with pytest.raises((FileNotFoundError, ValueError)):
            summarize(tmp_path)
        if failure in ("trace", "result"):
            assert json.loads((tmp_path / "summary.json").read_text())[0]["speedup"] is None


def test_live_and_controlled_emit_identical_real_sampling_metadata():
    pytest.importorskip("vllm")
    from lore.vllm.conditional.inference import Inference, Prompts

    q = fixture("FEV-7")
    p = Profile(30, 1, 40)
    op = q.spec.info.joins[0]

    class MockPrompts(Prompts):
        def __init__(self):
            self.true = {1}
            self.choices = [1, 2]

        def request(self, op, doc, partner=None):
            return {"prompt_token_ids": list(range(52))}

    class MockEngine:
        def generate(self, inputs, params, use_tqdm):
            hints = [s.extra_args["kv_transfer_params"]["lore_join"] for s in params]
            assert hints[0]["pending_s"] > 0 and hints[1]["pending_s"] == 0
            assert all(s.allowed_token_ids == [1, 2] for s in params)
            assert len(hints) == len(inputs) == 2
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[2])]) for _ in inputs]

    args = (
        op,
        [("0", "0"), ("0", "1")],
        {"0": {"mode": "stats", "end": 48, "future_s": 1, "cuts": None}},
        "probe",
    )
    live = Inference(MockEngine(), MockPrompts(), q, p, None)
    controlled = Inference(MockEngine(), MockPrompts(), q, p, lambda *args: [True, False])
    assert live(*args) == [False, False] and controlled(*args) == [True, False]
    assert live.dispatch.digest() == controlled.dispatch.digest()
    assert controlled.stats["label_disagreements"] == 1


def test_archive_trace_multiplicity():
    # Two inputs may have identical text. IDs and the multiple leaf choices survive.
    edges = [{("x", "b"), ("y", "b")}, {("p", "b")}, {("p", "d"), ("p", "e")}]
    result = evidence(edges)
    assert result["rows"] == 4 and result["support_sizes"] == [2, 1, 2]
    edges[-1] = {("p", "d"), ("p", "f")}
    assert evidence(edges)["rows"] == 4
    assert evidence(edges)["support_sha256"] != result["support_sha256"]


def test_join_prefix_budget_uses_actual_cache_capacity():
    from lore.vllm.conditional.inference import prefix_budget

    cache = SimpleNamespace(
        enable_prefix_caching=True, block_size=16, num_gpu_blocks=5120, kv_cache_size_tokens=83536
    )
    sched = SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=32)
    cfg = SimpleNamespace(cache_config=cache, scheduler_config=sched)
    llm = SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=cfg))
    assert prefix_budget(llm) == 74368
    cache.kv_cache_size_tokens = None
    assert prefix_budget(llm) == 72752
    cache.num_gpu_blocks = 128
    assert prefix_budget(llm) == 16
    cache.num_gpu_blocks = 0
    assert prefix_budget(llm) is None
    cache.enable_prefix_caching = False
    cache.num_gpu_blocks = 2048
    assert prefix_budget(llm) is None


def test_join_waves_keep_original_boundaries_and_handle_oversize():
    q = fixture("FEV-7")
    a = q.spec.info.joins[0].relations[0]
    ids = list(q.docs[a])
    ex = Executor(q, Profile(30, 1, 40), SimpleNamespace(prefix_budget=64), width=4)
    assert list(ex.join_waves(a, ids)) == [ids[:2], ids[2:3], ids[3:4], ids[4:]]
    assert not list(ex.join_waves(a, []))
    ex.prefix_budget = 1000
    assert list(ex.join_waves(a, ids)) == [ids[:4], ids[4:]]
    with pytest.raises(ValueError):
        Executor(q, Profile(30, 1, 40), SimpleNamespace(prefix_budget=0))


@pytest.mark.parametrize("qid", ["CUAD-13", "FEV-7", "IMDB-9"])
def test_bounded_join_preserves_support_and_matches_dispatch(qid):
    q = fixture(qid)
    many = len(q.spec.info.joins) > 1
    names = ("cf", "matched_resume", "joint_resume") if many else ("cf", "matched", "joint")
    outputs, traces = [], []
    for name in names:
        calls = []

        def predict(op, keys, hints, phase, calls=calls):
            calls.append((op.id, phase, tuple(keys)))
            return [len(k) == 1 or k[0] == k[1] for k in keys]

        predict.prefix_budget = 80
        ex = Executor(q, Profile(30, 1, 40), predict, arm=ARMS[name], size=1)
        r = ex.run()
        outputs.append((r["support_sha256"], r["rows"]))
        traces.append(calls)
        assert r["rows"] == 5
        assert len(ex.plans) >= 3
        assert len({(op, k) for op, _, keys in calls for k in keys}) == sum(
            len(keys) for _, _, keys in calls
        )
    assert len(set(outputs)) == 1
    assert traces[1] == traces[2]
