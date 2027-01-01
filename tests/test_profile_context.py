"""Regression tests for calibration isolation on a host without a GPU."""

import json
from pathlib import Path

import pytest

from lore.core import kv_store as kv


@pytest.fixture
def profile(tmp_path, monkeypatch):
    for key in ("_FITS", "_FIT_CHECKED", "_FIT_SOLVED"):
        monkeypatch.setattr(kv, key, {})
    monkeypatch.setattr(kv, "_HARDWARE", {"key": None})
    for name, value in {"PLAN": "calibrated", "CALIBRATION": str(tmp_path / "fits"),
                        "PROFILE": "1", "STORE": str(tmp_path), "CODEC": "bf16e8"}.items():
        monkeypatch.setenv("LORE_KV_" + name, value)
    key = "test hardware"
    kv.set_hardware(key)
    kv.record_measurements([(n, n * (n + 1) / 2, n * 1e-4 + n * n * 1e-9)
                            for n in (1024, 2048, 3072, 4096)], [(1024, .2, .001)])
    kv.record_startup(1, .01)
    kv.record_reader_rate(2 << 30, .25)
    monkeypatch.setenv("LORE_KV_PROFILE", "0")
    kv.set_hardware(key)
    kv.require_profile()
    assert kv.profile_complete()
    return key, Path(kv._fit_path(key))


@pytest.mark.parametrize("var", ["DIRECT", "READERS", "PINNED_GB", "MODEL_REVISION",
                                  "RUN_FINGERPRINT", "RESTORE_STREAM", "REUSE_PARENTS", "SYNC_FREE", "STORE", "CODEC"])
def test_change_requires_new_measurement(profile, var, monkeypatch):
    key, _ = profile
    monkeypatch.setenv("LORE_KV_" + var, "other")
    kv.set_hardware(key)
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


def test_a_cached_fit_cannot_follow_a_root_switch(profile, monkeypatch, tmp_path):
    monkeypatch.setenv("LORE_KV_CALIBRATION", str(tmp_path / "other"))
    assert kv.measured() is None
    with pytest.raises(RuntimeError):
        kv.require_profile()


@pytest.mark.parametrize("change", ["remove", "legacy", "edit", "wrong-key", "syntax"])
def test_corruption_invalidates_a_warm_fit(profile, change):
    _, path = profile
    data = json.loads(path.read_bytes())
    if change == "remove":
        path.unlink()
    elif change == "syntax":
        path.write_text("{")
    else:
        if change == "edit":
            data["reader_Bps"] *= 4
        elif change == "wrong-key":
            data["key"] = "other"
        else:
            del data["environment"]
        path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()
    assert kv.measured() is None


def test_an_engine_or_layout_change_does_not_mix_measurements(profile, monkeypatch):
    key, path = profile
    kv.set_hardware(key, engine="vllm", layout=(2, 8, 16, 128))
    assert kv.measured() is None
    monkeypatch.setenv("LORE_KV_PROFILE", "1")
    kv.record_reader_rate(1 << 30, .5)
    assert "passes" not in kv.measured()
    assert Path(kv._fit_path(key)) != path
    kv.set_hardware(key, engine="vllm", layout=(8, 16, 2, 128))
    assert kv.measured() is None
    kv.set_hardware(key)
    assert kv.profile_complete()


def test_same_path_new_manifest_invalidates_old_calibration(profile, tmp_path):
    key, _ = profile
    (tmp_path / "_manifest.json").write_text("{}")
    kv.set_hardware(key)
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


def test_a_required_profile_cannot_be_bypassed_with_manual_constants(profile, monkeypatch):
    monkeypatch.setenv("LORE_KV_A1_MS", "0.003")
    with pytest.raises(RuntimeError, match="manual"):
        kv.require_profile()


def test_measurement_id_is_bound_to_the_query(profile):
    from lore.core.profile_context import digest

    key, path = profile
    entry = json.loads(path.read_bytes())
    assert kv.calibration_evidence() == {
        "engine": "quail", "measurement_sha256": entry.pop("measurement_sha256")
    }
    entry["reader_Bps"] *= .9
    entry["measurement_sha256"] = digest(entry)
    path.write_text(json.dumps(entry))
    with pytest.raises(RuntimeError, match="changed during"):
        kv.require_profile()
    kv.set_hardware(key)
    kv.require_profile()
    assert kv.calibration_evidence()["measurement_sha256"] == entry["measurement_sha256"]


def test_default_bf16_protocol_rejects_missing_calibration(profile, monkeypatch):
    monkeypatch.delenv("LORE_KV_PLAN")
    monkeypatch.setenv("LORE_KV_BF16_ONLY", "1")
    kv.set_hardware("new machine")
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


def test_warm_planning_rechecks_environment_without_restarting(profile, monkeypatch):
    monkeypatch.setenv("LORE_KV_RUN_FINGERPRINT", "changed-after-validation")
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


def test_rechecking_a_manifest_does_not_need_a_hardware_reset(profile, tmp_path):
    (tmp_path / "_manifest.json").write_text('{"rev":2}')
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


def test_inflight_query_pins_its_fit_until_the_next_check(profile, monkeypatch):
    from lore.core.profile_context import digest

    key, path = profile
    old = kv.measured()["reader_Bps"]
    entry = json.loads(path.read_bytes())
    entry.pop("measurement_sha256")
    entry["reader_Bps"] *= .8
    entry["measurement_sha256"] = digest(entry)
    path.write_text(json.dumps(entry))
    monkeypatch.setitem(kv._FIT_CHECKED, key, -1)
    assert kv.measured()["reader_Bps"] == old
    with pytest.raises(RuntimeError, match="changed during"):
        kv.require_profile()


def test_a_bound_local_plan_ignores_untracked_bandwidth(profile, tmp_path, monkeypatch):
    store = tmp_path / "local"
    store.mkdir()
    measured = kv.reader_bps()
    (tmp_path / ".rate.json").write_text('{"GBps":0.001}')
    assert kv.read_model(str(store))["agg_Bps"] == measured
    (store / ".rate.json").write_text('{"GBps":0.002}')
    assert kv.read_model(str(store))["agg_Bps"] == measured


def test_profile_collection_leaves_the_shared_store_unchanged(profile, tmp_path, monkeypatch):
    monkeypatch.setenv("LORE_KV_PROFILE", "1")
    monkeypatch.setenv("LORE_KV_REQUIRE_PROFILE", "0")
    monkeypatch.setenv("LORE_KV_RUN_FINGERPRINT", "measured-inputs")
    kv.save_rate(str(tmp_path), 4096, 1 << 30, 1)
    assert not (tmp_path / ".rate.json").exists()


def test_bound_direct_read_uses_the_fit_instead_of_an_unmeasured_cap(profile, monkeypatch):
    monkeypatch.setenv("LORE_KV_DIRECT", "1")
    monkeypatch.setattr(kv, "reader_bps", lambda: 3e9)
    assert kv.read_model("/unused-store")["agg_Bps"] == 3e9


def test_bound_plan_keeps_a_measured_drive_cap(profile, tmp_path, monkeypatch):
    measured = tmp_path / "device.json"
    measured.write_text('{"best_direct_GBps":1.2}')
    monkeypatch.setenv("LORE_KV_SSD_PROFILE", str(measured))
    assert kv.read_model(str(tmp_path))["agg_Bps"] == 1.2e9
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


def test_required_s3_costs_cannot_silently_use_defaults(profile, monkeypatch):
    monkeypatch.delenv("LORE_KV_IO_PROFILE", raising=False)
    with pytest.raises(RuntimeError, match="S3"):
        kv.read_model("s3://test-bucket/fixture")


def test_quail_plugin_rejects_unprofiled_store_without_explicit_plan(profile, monkeypatch):
    from types import SimpleNamespace

    from lore.quail.plugin import LOREQuailPlugin

    for name in ("PLAN", "BF16_ONLY", "REQUIRE_PROFILE"):
        monkeypatch.delenv("QUAIL_KV_" + name, raising=False)
        monkeypatch.delenv("LORE_KV_" + name, raising=False)
    kv.set_hardware("unmeasured hardware")
    executor = SimpleNamespace(prefixes=[[1, 2, 3]])
    store = SimpleNamespace(source=object(), has=lambda p: True)
    plugin = LOREQuailPlugin()
    monkeypatch.setattr(plugin, "_get_or_create_store", lambda executor: store)
    with pytest.raises(RuntimeError, match="no complete profile"):
        plugin.plan_anchors(executor, {})


@pytest.mark.parametrize("name", [
    "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "VLLM_USE_V2_MODEL_RUNNER",
    "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY",
])
def test_worker_change_rejects_a_warm_profile(profile, monkeypatch, name):
    monkeypatch.setenv(name, "changed-after-validation")
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


@pytest.mark.parametrize("getter,changed", [
    ("_pid_namespace", "pid:[different-container]"),
    ("_cuda_allocator", [0, "native", 0.45]),
])
def test_actual_runtime_change_invalidates_the_fit(profile, monkeypatch, getter, changed):
    from lore.core import profile_context
    monkeypatch.setattr(profile_context, getter, lambda: changed)
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()


def test_allocator_check_does_not_start_cuda(monkeypatch):
    from types import SimpleNamespace
    from lore.core import profile_context
    cuda = SimpleNamespace(is_initialized=lambda: False)
    monkeypatch.setitem(profile_context.sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert profile_context._cuda_allocator() is None
    cuda.is_initialized = lambda: True
    cuda.current_device = lambda: 1
    cuda.memory = SimpleNamespace(
        get_allocator_backend=lambda: "native",
        get_per_process_memory_fraction=lambda device: 0.75 if device == 1 else 1.0,
    )
    assert profile_context._cuda_allocator() == [1, "native", .75, None]
    config = SimpleNamespace(_accelerator_getAllocatorSettings=lambda: "garbage_collection_threshold:0.8")
    monkeypatch.setitem(profile_context.sys.modules, "torch", SimpleNamespace(cuda=cuda, _C=config))
    before = profile_context.identify("key", "vllm", {}, "bf16e8")
    config._accelerator_getAllocatorSettings = lambda: "expandable_segments:False"
    after = profile_context.identify("key", "vllm", {}, "bf16e8")
    assert before["runtime"] != after["runtime"]


def test_missing_fit_never_relabels_a_native_run_as_load_all(profile, monkeypatch):
    for ns in ["LORE", "QUAIL"]:
        for key in ["PLAN", "REQUIRE_PROFILE", "BF16_ONLY"]:
            monkeypatch.delenv(f"{ns}_KV_{key}", raising=False)
    kv.set_hardware("no profile here")
    assert kv.plan_mode() == "calibrated"
    for required in [None, "0", "1"]:
        if required is not None:
            monkeypatch.setenv("LORE_KV_REQUIRE_PROFILE", required)
        with pytest.raises(RuntimeError, match="no complete profile"):
            kv.require_profile()
    monkeypatch.delenv("LORE_KV_REQUIRE_PROFILE")
    monkeypatch.setenv("LORE_KV_PLAN", "all")
    kv.require_profile()
    assert kv.plan_mode() == "all" and not kv.fallback_enabled()


def test_none_does_not_launch_reads_or_disable_writes(profile, monkeypatch):
    monkeypatch.setenv("LORE_KV_PLAN", "none")
    monkeypatch.setenv("LORE_KV_PREFETCH", "1")
    monkeypatch.setenv("LORE_KV_DUMP", "test-dump")
    assert kv.plan_mode() == "none"
    assert kv.store_dir() is None and kv.dump_dir() == "test-dump"
    assert not kv.prefetch_enabled() and not kv.fallback_enabled() and not kv.replan_enabled()


@pytest.mark.parametrize("key,value", [
    ("PLAN", "fraction"), ("PLAN", "misspelled"), ("LOAD_FRACTION", "0.4")
])
def test_obsolete_plans_do_not_change_selected_work(profile, monkeypatch, key, value):
    monkeypatch.setenv("LORE_KV_" + key, value)
    with pytest.raises(ValueError):
        kv.plan_mode()


def test_disable_flag_cannot_bypass_runtime_recalibration(profile, monkeypatch):
    monkeypatch.setenv("LORE_KV_REQUIRE_PROFILE", "0")
    monkeypatch.setenv("LORE_KV_A1_MS", "1")
    with pytest.raises(RuntimeError, match="manual cost"):
        kv.require_profile()
    monkeypatch.delenv("LORE_KV_A1_MS")
    monkeypatch.setenv("LORE_KV_PINNED_GB", "12")
    with pytest.raises(RuntimeError, match="no complete profile"):
        kv.require_profile()
