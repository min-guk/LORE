"""Measured vLLM coefficients shared between the benchmark and the engine."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from lore.core.types import lore_env

CODECS = ("bf16", "bf16e8")
FIELDS = (
    "H2D_BPS",
    "A1_MS",
    "A2_MS",
    "TDEC_US",
    "RESTORE_OVERHEAD_US",
    "WAVE_SETUP_MS",
    "DECODE_STEP_MS",
    "IMG_BASE_MS",
    "IMG_TOK_MS",
    "AUD_BASE_MS",
    "AUD_TOK_MS",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def valid_profile(profile, model):
    if profile.get("model") != model:
        return False
    for field in FIELDS:
        value = profile.get("QUAIL_KV_" + field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return False
        if field in ("H2D_BPS", "A1_MS", "TDEC_US", "DECODE_STEP_MS") and not value:
            return False
    return True


def validate(bundle, identity, model):
    if bundle.get("environment") != identity or bundle.get("fingerprint") != digest(identity):
        return False
    data = bundle.get("measurements", {})
    if digest(data) != bundle.get("measurements_sha256"):
        return False
    rate = data.get("storage", {}).get("GBps", 0)
    if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
        return False
    return all(valid_profile(data.get("profiles", {}).get(c, {}), model) for c in CODECS)


def verify_worker(path, codec):
    """Check the exact bundle, codec, disk probe and both coefficient namespaces.

    The driver runs ensure() against the live machine before starting vLLM.
    Every worker plan must use that same run and its corresponding KV store.
    """
    expected = lore_env("LORE_KV_RUN_FINGERPRINT")
    store = Path(lore_env("LORE_KV_STORE") or "")
    try:
        bundle = json.loads(Path(path).read_bytes())
        env = bundle["environment"]
        profiles = bundle["measurements"]["profiles"]
        model = profiles[codec]["model"]
        rate_path = store / ".rate.json"
        rate = json.loads(rate_path.read_bytes())
        valid = (
            expected
            and digest(bundle) == expected
            and validate(bundle, env, model)
            and str(Path(model).resolve()) == env["model"]["path"]
            and env["env"]["CUDA_VISIBLE_DEVICES"] == digest(os.environ["CUDA_VISIBLE_DEVICES"])
            and store.name == codec
            and store.parent.name == expected
            and Path(lore_env("LORE_KV_SSD_PROFILE") or "").resolve() == rate_path.resolve()
            and digest(rate) == lore_env("LORE_KV_RATE_SHA256")
            and math.isfinite(rate["GBps"])
            and rate["GBps"] > 0
        )
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise RuntimeError("Invalid vLLM calibration or store profile") from exc
    if not valid:
        raise RuntimeError("vLLM calibration differs from the measured environment or store")
    for field in FIELDS:
        key = "QUAIL_KV_" + field
        value = str(profiles[codec][key])
        if (
            lore_env(key) != value
            or os.environ.get(key) != value
            or os.environ.get("LORE_KV_" + field) != value
        ):
            raise RuntimeError(f"Manual or stale vLLM cost coefficient: {field}")
    return expected
