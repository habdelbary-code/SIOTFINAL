"""Tests for analysis/window_features.py on synthetic signals with known answers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import window_features as wf  # noqa: E402


def rr_series(n, mean_ms=800.0, resp_hz=0.25, amp_ms=40.0):
    """SYNTHETIC RR intervals with respiratory sinus arrhythmia at resp_hz."""
    t, rr, now = [], [], 0.0
    for _ in range(n):
        r = mean_ms + amp_ms * np.sin(2 * np.pi * resp_hz * now / 1000.0)
        now += r
        rr.append(r)
        t.append(now)
    return np.array(rr), np.array(t)


def test_hr_rmssd_sdnn_known_values():
    rr = np.array([800.0, 820.0, 800.0, 820.0] * 10)
    t = np.cumsum(rr)
    m = wf.hrv_metrics(rr, t, np.ones(len(rr) - 1, bool), window_s=30)
    assert m["hr"] == pytest.approx(60000 / 810)
    assert m["rmssd"] == pytest.approx(20.0)
    assert m["sdnn"] == pytest.approx(np.std(rr, ddof=1))
    assert np.isnan(m["lnhf"])                                   # 30 s window: too short for HF


def test_non_adjacent_pairs_are_excluded_from_rmssd():
    rr = np.array([800.0, 820.0] * 20)
    adj = np.ones(len(rr) - 1, bool)
    adj[::2] = False                                             # only the 820 -> 800 pairs count
    m = wf.hrv_metrics(rr, np.cumsum(rr), adj, window_s=30)
    assert m["rmssd"] == pytest.approx(20.0)


def test_hf_power_follows_breathing_band():
    rr_hf, t_hf = rr_series(90, resp_hz=0.25)                     # breathing at 0.25 Hz: inside HF
    rr_lf, t_lf = rr_series(90, resp_hz=0.08)                     # 0.08 Hz: below HF
    hf_in = wf.hrv_metrics(rr_hf, t_hf, np.ones(89, bool), 60)["lnhf"]
    hf_out = wf.hrv_metrics(rr_lf, t_lf, np.ones(89, bool), 60)["lnhf"]
    assert hf_in > hf_out + 2                                     # e^2 = 7x more HF power


def test_too_few_beats_gives_nan():
    m = wf.hrv_metrics(np.array([800.0] * 5), np.cumsum([800.0] * 5), np.ones(4, bool), window_s=60)
    assert all(np.isnan(v) for v in m.values())


def test_scr_rate_counts_responses():
    fs = 10.0
    t = np.arange(0, 60, 1 / fs)
    x = np.zeros_like(t)
    for c in (10, 25, 40, 52):                                    # 4 SYNTHETIC SCRs: fast rise, slow decay
        x += 0.3 * np.clip((t - c) / 1.5, 0, 1) * np.exp(-np.clip(t - c - 1.5, 0, None) / 4)
    lp = wf.lowpass_phasic(x, fs, [slice(0, len(x))])
    assert wf.scr_rate(lp, fs, 1.0) == 4
    assert wf.scr_rate(np.zeros(600), fs, 1.0) == 0


def test_rolling_baseline_is_causal_and_needs_enough_windows():
    ends = np.array([0, 60_000, 120_000, 180_000, 240_000], dtype=float)
    vals = np.array([70.0, 72.0, 74.0, 90.0, 95.0])
    assert wf.rolling_baseline(ends, vals, 180_000, 10) == pytest.approx(73.0)   # median of 70, 72, 74, 90
    assert np.isnan(wf.rolling_baseline(ends, vals, 60_000, 10))                  # only 2 earlier windows
    assert np.isnan(wf.rolling_baseline(ends, vals, 240_000, 2))                   # 2-min look-back: only 90, 95
    assert wf.rolling_baseline(ends, vals, 240_000, 2, min_n=2) == pytest.approx(92.5)
    assert wf.rolling_baseline(ends, vals, 120_000, 10) == pytest.approx(72.0)    # later windows never used
