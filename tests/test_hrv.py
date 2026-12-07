"""Tests for app/processing/hrv.py on synthetic ECG."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.processing import hrv  # noqa: E402

FS = 250


def synthetic_ecg(seed=0, n_beats=120, artefact=False, invert=False):
    """Known RR (800 +/- 40 ms); QRS + T wave + 0.3 Hz baseline wander + noise."""
    rng = np.random.default_rng(seed)
    rr = 800 + 40 * rng.standard_normal(n_beats)
    beats = np.cumsum(rr) / 1000
    t = np.arange(0, beats[-1] + 1, 1 / FS)
    x = np.zeros_like(t)
    for b in beats:
        x += (np.exp(-((t - b) / 0.012) ** 2) - 0.15 * np.exp(-((t - b - 0.03) / 0.01) ** 2)
              + 0.3 * np.exp(-((t - b - 0.25) / 0.05) ** 2))
    x += 0.5 * np.sin(2 * np.pi * 0.3 * t) + 0.05 * rng.standard_normal(len(t))
    if artefact:
        s = (t > 30) & (t < 31)
        x[s] += 8 * rng.standard_normal(s.sum())
    return t, (-x if invert else x), beats, rr


def matched(t, idx, beats, tol_s=0.02):
    det = t[idx]
    return sum(np.min(np.abs(det - b)) < tol_s for b in beats)


def test_detects_all_beats_both_polarities():
    for invert in (False, True):
        t, x, beats, _ = synthetic_ecg(invert=invert)
        idx = hrv.pan_tompkins(x, FS)
        assert matched(t, idx, beats) == len(beats)
        assert len(idx) == len(beats)


def test_recovers_after_motion_artefact():
    # Regression test: an artefact used to freeze detection for the rest of the
    # record. Known limitation: beats within ~2 s after a large artefact (here
    # 30-31 s) can still be missed while thresholds settle; the resulting long
    # RR intervals are removed by clean_rr. Require full recovery from 33 s.
    t, x, beats, _ = synthetic_ecg(artefact=True)
    idx = hrv.pan_tompkins(x, FS)
    after = beats[beats > 33]
    assert matched(t, idx, after) == len(after)


def test_rmssd_matches_known_rr():
    t, x, _, rr = synthetic_ecg()
    rr_det = np.diff(t[hrv.pan_tompkins(x, FS)]) * 1000
    true = np.sqrt(np.mean(np.diff(rr) ** 2))
    assert abs(hrv.rmssd_ms(rr_det, hrv.clean_rr(rr_det)) - true) < 3.0  # ms


def test_rmssd_formula():
    assert np.isclose(hrv.rmssd_ms(np.array([800, 810, 790, 800, 820.0])),
                      np.sqrt(np.mean(np.array([10, -20, 10, 20.0]) ** 2)))


def test_clean_rr_rejects_missed_beat_and_out_of_range():
    rr = np.full(20, 800.0)
    rr[5], rr[12] = 1600.0, 250.0
    ok = hrv.clean_rr(rr)
    assert not ok[5] and not ok[12] and ok.sum() == 18


def test_quality_passes_clean_ecg():
    _, x, _, _ = synthetic_ecg(n_beats=12)
    q = hrv.ecg_quality(30000 + 4000 * x, FS)  # scaled into a mid-range ADC band
    assert q["ok"], q
    assert 65 < q["hr_bpm"] < 85


def test_quality_rejects_noise_and_saturation():
    rng = np.random.default_rng(1)
    noise = 33000 + 200 * rng.standard_normal(10 * FS)          # electrodes off: noise only
    assert not hrv.ecg_quality(noise, FS)["ok"]
    rails = np.where(rng.random(10 * FS) > 0.5, 65535.0, 0.0)   # floating input, rail to rail
    q = hrv.ecg_quality(rails, FS)
    assert not q["ok"] and "limits" in q["reason"]


def test_too_few_rr_gives_nan():
    assert np.isnan(hrv.rmssd_ms(np.array([800.0, 810.0, 790.0])))
