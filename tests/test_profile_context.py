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
                                  "RUN_FINGERPRINT", "RESTORE_STREAM", "STORE", "CODEC"])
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
