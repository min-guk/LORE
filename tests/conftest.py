"""Pytest configuration enforcing zero runtime dependency on `quail`."""

from __future__ import annotations

import sys

# Hard-block `quail` across the entire test suite so any accidental import fails immediately.
sys.modules["quail"] = None  # type: ignore[assignment]
