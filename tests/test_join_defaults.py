"""Default query, package and experiment paths share one verified join policy."""

import json
from itertools import product
from types import SimpleNamespace

import pytest

quail = pytest.importorskip("quail_b")
pa = pytest.importorskip("pyarrow")
from quail_b.substrait import output_name

from benchmarks.conditional_joins import experiment
from benchmarks.conditional_joins.report import ledger, summarize
from lore.integrations.conditional_joins import (
    ARMS,
    SINGLES,
    STARS,
    Executor,
    Query,
    default_arm,
    supports,
)
from lore.integrations.quailb import execute
from lore.planner.workload.conditional import Profile


def tables_for(spec, n=3):
    return {
        r.table: pa.table({"id": list(range(n)), r.text_column: ["identical text"] * n})
        for r in spec.info.relations
    }


@pytest.mark.parametrize("qid", SINGLES + STARS)
def test_default_executor_matches_independent_cartesian_product(qid):
    spec = quail.get_query(qid)
    info = spec.info
    expected = "joint_resume" if len(info.joins) > 1 else "joint"
    assert supports(spec) and default_arm(qid) == expected
    args = SimpleNamespace(arms=None, compare=False, smoke=False)
    assert experiment.arms(args, qid) == [expected]
    assert experiment.audit_modes({qid: [expected]}) == ("read", "mixed")
    args.compare = True
    assert expected in experiment.arms(args, qid)
    assert "cf" in experiment.arms(args, qid)

    def keep(op, key):
        if len(key) == 1:
            return key[0] != "2"
        return key[0] == key[1] or (key[0] == "1" and key[1] == "0")

    def predict(op, keys):
        return [keep(op, k) for k in keys]

    tables = tables_for(spec)
    ex = Executor(Query(spec, tables), None, None)
    assert ex.a is ARMS[expected] and ex.a.mode == "cuts"
    rows, _ = execute(spec, tables, predict)
    assert list(rows.columns) == [output_name(col) for col in info.select]
    reference = []
    for values in product("012", repeat=len(info.relations)):
        ids = dict(zip([r.alias for r in info.relations], values, strict=True))
        if all(keep(f, (ids[f.relation],)) for f in info.filters) and all(
            keep(j, tuple(ids[a] for a in j.relations)) for j in info.joins
        ):
            reference.append(tuple(ids[k[:-3]] for k in info.select))
    assert sorted(rows.itertuples(index=False, name=None)) == sorted(reference)
    rows, calls = execute(spec, tables_for(spec, 0), predict)
    assert rows.empty and not sum(calls.values())


def test_default_prunes_dead_branches_without_changing_reference_api():
    from lore.integrations.quailb import join_edges

    spec = quail.get_query("FEV-7")
    tables = tables_for(spec, 15)

    def none(op, keys):
        return [False] * len(keys)

    rows, calls = execute(spec, tables, none)
    full, every_call = join_edges(spec, tables, none)
    assert rows.empty and all(frame.empty for frame in full)
    assert sum(calls.values()) == 225 < sum(every_call.values())
    duplicated = {name: pa.table({"id": [1, 1]}) for name in tables}
    with pytest.raises(ValueError, match="unique"):
        execute(spec, duplicated, none)
    assert not supports(SimpleNamespace())
    assert not supports(quail.get_query("LEP-1"))
    with pytest.raises(ValueError, match="Unsupported"):
        default_arm("LEP-1")


@pytest.mark.parametrize("mode,expected", [("live", None), ("controlled", True), ("bad", False)])
def test_single_plan_does_not_publish_a_speedup(tmp_path, mode, expected):
    q = "FEV-7"
    cfg = {
        "arms": {q: ["joint_resume"]},
        "mode": "live" if mode == "live" else "controlled",
        "environment": {"inputs": {"queries": [q], "smoke": True}},
        "reference": {} if mode == "live" else {q: "good"},
        "trials": 1,
    }
    experiment.write(tmp_path / "config.json", cfg)
    experiment.write(
        tmp_path / "audit.json",
        [
            {"verified_layer_tokens": 640},
            {"recomputed_layer_tokens": 20},
        ],
    )
    for query, t, name, path in ledger(tmp_path, cfg):
        experiment.write(
            path,
            {
                "query": query,
                "trial": t,
                "arm": name,
                "config_sha256": experiment.digest(cfg),
                "support_sha256": "bad" if mode == "bad" else "good",
                "seconds": 0.3,
                "pairs": 16,
                "rows": 0,
                "planning_s": 0.01,
                "worker": {
                    "plan_s": 0.02,
                    "external_tokens": 16,
                    "loaded_layer_tokens": 640,
                    "recomputed_layer_tokens": 0,
                    "resume_checked": 0,
                    "resume_resident": 0,
                    "fetched_bytes": 100,
                },
                "resumes": 0,
                "inference": {"generations": 16},
                "calls": {"op": 16},
            },
        )
    if mode == "bad":
        with pytest.raises(ValueError, match="Invalid"):
            summarize(tmp_path)
    else:
        summarize(tmp_path)
    [result] = json.loads((tmp_path / "summary.json").read_text())
    assert result["valid"] is expected
    assert result["speedup"] is result["baseline"] is None
    assert result["candidate"] == "joint_resume" and result["rows"] == [0]


def test_live_cli_defaults_and_explicit_comparison(tmp_path, monkeypatch):
    from benchmarks.conditional_joins import gpu

    def select(args, *inputs):
        return args.mode, args.trials, experiment.arms(args, "FEV-7")

    monkeypatch.setattr(experiment, "inputs", lambda args: (None,) * 5)
    monkeypatch.setattr(gpu, "execute", select)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "mock-only")
    base = ["experiment", "run", "--work", str(tmp_path)]
    monkeypatch.setattr("sys.argv", base)
    assert experiment.main() == ("live", 1, ["joint_resume"])
    monkeypatch.setattr("sys.argv", base + ["--compare", "--mode", "controlled"])
    assert experiment.main() == (
        "controlled",
        3,
        ["cf", "cf_resume", "matched_resume", "joint_resume"],
    )
    monkeypatch.setattr("sys.argv", base + ["--arms", "ordered", "joint"])
    with pytest.raises(ValueError, match="including cf"):
        experiment.main()


def test_engine_uses_same_immutable_profile_and_no_global_fallback(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    from lore.vllm.conditional import join_engine_options
    from lore.vllm.conditional.connector import ConditionalJoinConnectorV1
    from lore.vllm.conditional.inference import execute_join

    profile = Profile(300, 2, 40)
    options = join_engine_options(profile)
    transfer = options["kv_transfer_config"]
    assert KVConnectorFactory.get_connector_class(transfer) is ConditionalJoinConnectorV1
    assert options["worker_cls"].endswith(".JoinWorker")
    assert options["enforce_eager"] and options["block_size"] == 16
    worker = object.__new__(ConditionalJoinConnectorV1)
    worker.profile = Profile(**transfer.kv_connector_extra_config["profile"])
    monkeypatch.setenv("QUAIL_KV_A1_MS", "99")
    assert worker._prefill(32, 16) == pytest.approx(
        (300 * 16 + 2 * (32**2 - 16**2)) / 1e15, abs=1e-24
    )
    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=transfer))
    )
    with pytest.raises(ValueError, match="same cost profile"):
        execute_join(None, None, llm, None, Profile(300, 2, 41))


def test_packaged_live_execution_forwards_cuts_and_resumes():
    pytest.importorskip("vllm")
    from lore.vllm.conditional import join_engine_options
    from lore.vllm.conditional.inference import execute_join

    p = Profile(300, 2, 40)
    transfer = join_engine_options(p)["kv_transfer_config"]

    class Tokenizer:
        def encode(self, text, **kwargs):
            return [3] * len(text)

        def __call__(self, text, **kwargs):
            return {"input_ids": [1 if text.strip().lower() == "true" else 2]}

    class Engine:
        llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=transfer))

        def generate(self, inputs, params, use_tqdm):
            hints = [s.extra_args["kv_transfer_params"]["lore_join"] for s in params]
            assert len(inputs) == len(hints)
            assert all(hint["mode"] == "cuts" and len(hint["cuts"]) == 40 for hint in hints)
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1])]) for _ in inputs]

    spec = quail.get_query("FEV-7")
    factors, metrics = execute_join(spec, tables_for(spec, 9), Engine(), Tokenizer(), p)
    assert [len(e) for e in factors.values()] == [81, 81]
    assert metrics["resumes"] == 9 and metrics["rows"] == 729


def test_dry_run_default_skips_labels_and_comparisons(tmp_path):
    import subprocess
    from pathlib import Path

    node = Path(experiment.__file__).with_name("node.sh")
    cmd = ["bash", str(node), "plan", str(tmp_path / "demo"), "smoke"]
    default = subprocess.check_output(cmd, text=True)
    assert "run --mode live" in default and "controlled" not in default and "replay" not in default
    comparison = subprocess.check_output(cmd + ["--compare"], text=True)
    assert "run --mode controlled" in comparison and "replay" in comparison
    assert not (tmp_path / "demo").exists()


def test_controlled_4b_binds_model_layers_and_comparison_arms(tmp_path, monkeypatch):
    from benchmarks.conditional_joins import gpu
    from benchmarks.conditional_joins.stages import data, profile

    seen = []

    def setup(args):
        seen.append(args)
        return (None,) * 5

    monkeypatch.setattr(experiment, "inputs", setup)
    monkeypatch.setattr(gpu, "execute", lambda args, *inputs: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "mock-only")
    monkeypatch.delenv("JOIN_MODEL", raising=False)
    base = ["experiment", "run", "--work", str(tmp_path), "--paired", "--suite", "all"]
    monkeypatch.setattr("sys.argv", base + ["--checkpoint", "4b", "--sample-rows", "16"])
    experiment.main()
    small = seen.pop()
    assert small.spec == experiment.SMALL_SPEC
    assert small.model.name == small.spec.split("@")[1] and small.trials == 3
    assert experiment.arms(small, "LEP-5") == ["cf", "matched", "joint"]
    assert experiment.arms(small, "FEV-7") == ["cf", "cf_resume", "matched_resume", "joint_resume"]
    assert small.sample_rows == 16
    monkeypatch.setattr("sys.argv", base)
    experiment.main()
    large = seen.pop()
    assert large.spec == experiment.MODEL_SPEC and large.sample_rows is None
    assert large.model.name == experiment.REVISION
    p = profile(data(), 1, layers=36)
    assert p.layers == 36 and p.transfer == pytest.approx(profile(data(), 1).transfer * 0.9, abs=1)
    monkeypatch.setattr("sys.argv", base + ["--sample-rows", "0"])
    with pytest.raises(SystemExit):
        experiment.main()


def test_4b_report_rejects_layer_mismatch(tmp_path):
    from benchmarks.conditional_joins.gpu import telemetry
    from benchmarks.conditional_joins.report import summarize

    trace = tmp_path / "worker.jsonl"
    trace.write_text(json.dumps({"external_tokens": 16, "loaded_layer_tokens": 576}) + "\n")
    assert telemetry(trace, 0, layers=36)["loaded_layer_tokens"] == 576
    with pytest.raises(RuntimeError, match="telemetry"):
        telemetry(trace, 0, layers=40)
    cfg = {
        "arms": {"LEP-5": ["joint"]},
        "profile": {"layers": 40},
        "environment": {"inputs": {"model": experiment.SMALL_SPEC, "layers": 36}},
    }
    experiment.write(tmp_path / "config.json", cfg)
    experiment.write(
        tmp_path / "audit.json", [{"verified_layer_tokens": 576}, {"recomputed_layer_tokens": 128}]
    )
    with pytest.raises(ValueError, match="profile"):
        summarize(tmp_path)
