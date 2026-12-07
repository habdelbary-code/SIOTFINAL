"""Tests for the noise generator in analysis/make_noisy_sessions.py (synthetic signals)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import make_noisy_sessions as mns  # noqa: E402


def test_scale_to_snr_hits_target():
    rng = np.random.default_rng(0)
    unit = rng.standard_normal(10_000)
    unit /= np.sqrt(np.mean(unit ** 2))
    for snr in mns.SNR_LEVELS_DB:
        n = mns.scale_to_snr(unit, signal_power=1000.0, snr_db=snr)
        assert abs(10 * np.log10(1000.0 / np.mean(n ** 2)) - snr) < 1e-6


def test_gsr_severity_doubles_per_6_db():
    assert mns.gsr_severity(12) == 1.0
    assert np.isclose(mns.gsr_severity(6), 2 * mns.gsr_severity(12))


def test_leadoffs_marked_and_inside_adc_range():
    rng = np.random.default_rng(1)
    fs = 250
    t = np.arange(0, 120_000, 4, dtype=np.int64)
    y = np.full(len(t), 33000.0)
    arts = mns.add_leadoffs(y, t, fs, rng)
    assert len(arts) == mns.LEADOFF_EVENTS
    assert all(a["type"].startswith("leadoff_") and a["end_utc_ms"] > a["start_utc_ms"] for a in arts)
    assert y.min() >= 0 and y.max() <= mns.ADC_MAX
