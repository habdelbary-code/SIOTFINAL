"""Tests for the 20 s HRV window pairing in analysis/fit_cognitive_load_mlr.py."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import numpy as np  # noqa: E402

from fit_cognitive_load_mlr import WINDOW_MS, hrv_spans, window_gsr_range, window_rr_range  # noqa: E402


def test_rr_range_uses_only_valid_rr_in_window():
    rr_end = np.array([1000, 2000, 3000, 4000, 5000, 6000, 12_000])
    E = {"rr_end": rr_end, "rr": np.array([800., 820, 1500, 790, 810, 805, 600]),
         "rr_ok": np.array([True, True, False, True, True, True, True]),
         "_gate_cache": {(0, WINDOW_MS): True}}          # pretend the ECG gate passed
    # Window [0, 10 s): valid RR are 800, 820, 790, 810, 805 -> range 30 ms.
    # 1500 (artefact) and 600 (next window) are excluded.
    assert window_rr_range(E, 0, WINDOW_MS) == 30.0


def test_rr_range_nan_when_gate_fails():
    E = {"rr_end": np.array([1000]), "rr": np.array([800.]), "rr_ok": np.array([True]),
         "_gate_cache": {(0, WINDOW_MS): False}}
    assert np.isnan(window_rr_range(E, 0, WINDOW_MS))


def test_gsr_range_is_max_minus_min_and_sign_free():
    t = np.arange(0, 10_000, 100)
    ph = np.sin(np.linspace(0, np.pi, len(t)))            # peak 1, ends ~0
    G = {"t": t, "ph": ph, "dt": 100.0}
    G_neg = {"t": t, "ph": -ph, "dt": 100.0}
    assert np.isclose(window_gsr_range(G, 0, WINDOW_MS), np.ptp(ph))
    assert np.isclose(window_gsr_range(G_neg, 0, WINDOW_MS), window_gsr_range(G, 0, WINDOW_MS))


def wins(n, start=0):
    return [(start + i * WINDOW_MS, start + (i + 1) * WINDOW_MS) for i in range(n)]


def test_six_windows_give_three_aligned_20s_spans():
    s = hrv_spans(wins(6))
    assert s == [(0, 20_000), (0, 20_000), (20_000, 40_000), (20_000, 40_000),
                 (40_000, 60_000), (40_000, 60_000)]


def test_unpaired_last_window_uses_previous_one():
    s = hrv_spans(wins(5))
    assert s[4] == (30_000, 50_000)          # paired with window 3, stays inside the stretch
    assert all(b - a == 20_000 for a, b in s)


def test_spans_never_leave_the_stretch():
    w = wins(7, start=1_000)
    assert all(w[0][0] <= a and b <= w[-1][1] for a, b in hrv_spans(w))
