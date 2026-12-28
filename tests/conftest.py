"""Pytest configuration enforcing zero runtime dependency on `quail`."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Hard-block `quail` across the entire test suite so any accidental import fails immediately.
sys.modules["quail"] = None  # type: ignore[assignment]
