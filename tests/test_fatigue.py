"""Tests for time on task in analysis/fit_fatigue_lr.py (synthetic rows)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from fit_fatigue_lr import ols_cols, time_on_task_min  # noqa: E402


def row(period, start_s, prompt_s, paused_s=0.0):
    return {"period": str(period), "period_start_utc_ms": str(int(start_s * 1000)),
            "prompt_utc_ms": str(int(prompt_s * 1000)), "paused_s_in_period": str(paused_s)}


def test_midpoints_exclude_checkins_and_pauses():
    # Period 0: 300 s active. 40 s check-in. Period 1: 360 s wall time with 60 s paused.
    tot = time_on_task_min([row(0, 0, 300), row(1, 340, 700, paused_s=60)])
    assert np.isclose(tot[0], 2.5)              # midpoint of the first 5 min
    assert np.isclose(tot[1], 5 + 2.5)          # 5 min before it, plus half of its 5 active min


def test_ols_cols_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    y = 3 + 2 * a - 1 * b                       # exact, no noise
    f = ols_cols([a, b], y)
    assert np.allclose(f["beta"], [3, 2, -1]) and np.isclose(f["r2"], 1.0)
