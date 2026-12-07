"""Tests for app/processing/gsr.py on synthetic GSR."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.processing import gsr  # noqa: E402

FS = 10


def synthetic_gsr(onsets=range(20, 300, 30)):
    """Slow tonic drift + SCRs with fast rise (tau 1 s) and slow recovery (tau 6 s)."""
    t = np.arange(0, 300, 1 / FS)
    g = 0.002 * t
    for on in onsets:
        g += np.where(t >= on, (1 - np.exp(-(t - on) / 1.0)) * np.exp(-(t - on) / 6.0), 0)
    return t, g


def test_orientation_detects_inversion():
    _, g = synthetic_gsr()
    assert gsr.orientation(g, FS)[0] == 1
    assert gsr.orientation(-g, FS)[0] == -1


def test_highpass_removes_tonic_drift():
    t = np.arange(0, 300, 1 / FS)
    ph = gsr.phasic(0.01 * t, FS)  # pure slow ramp, no SCRs
    assert np.abs(ph[300:-300]).max() < 0.05


def test_phasic_auc_larger_in_window_with_scr():
    t, g = synthetic_gsr(onsets=[100])
    ph = gsr.phasic(gsr.zscore(g), FS)
    with_scr = gsr.phasic_auc(ph[(t >= 100) & (t < 110)], FS)
    without = gsr.phasic_auc(ph[(t >= 200) & (t < 210)], FS)
    assert with_scr > 3 * without
