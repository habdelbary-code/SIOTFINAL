"""Tests that the synthetic fake Pico produces signals the real pipeline accepts."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.processing import hrv  # noqa: E402
from app.tools import fake_pico as fp  # noqa: E402

T0 = 1_800_000_000.0   # arbitrary UTC epoch seconds


def run(level, seconds=120, artefact=None):
    rng = np.random.default_rng(1)
    scen = fp.Scenario(level, T0)
    ecg, gsr = fp.EcgGen(scen, rng, T0), fp.GsrGen(scen, rng, T0)
    x, g = [], []
    for k in range(int(seconds * 1000 / (fp.ECG_BATCH * fp.ECG_DT_MS))):     # streamed in Pico-sized batches
        t_s = T0 + (k * fp.ECG_BATCH + np.arange(fp.ECG_BATCH)) * fp.ECG_DT_MS / 1000
        art = np.zeros(len(t_s), bool) if artefact is None else artefact(t_s - T0)
        x += ecg.samples(t_s, art)
    for k in range(seconds):
        g += gsr.samples(T0 + k + np.arange(fp.GSR_BATCH) / fp.GSR_FS)
    return np.array(x, float), np.array(g, float)


def test_ecg_passes_quality_gate_and_hits_rmssd_target():
    for level in ("rest", "high"):
        x, _ = run(level)
        assert hrv.ecg_quality(x[:2000], fp.ECG_FS)["ok"]
        peaks = hrv.pan_tompkins(x, fp.ECG_FS)
        rr = np.diff(peaks) * 1000 / fp.ECG_FS
        rr_mean, rmssd_target, _ = fp.LEVELS[level]
        assert abs(np.mean(rr) - rr_mean) < 30
        assert abs(hrv.rmssd_ms(rr, hrv.clean_rr(rr)) - rmssd_target) < 0.35 * rmssd_target


def test_electrode_off_burst_fails_the_gate():
    x, _ = run("rest", seconds=20, artefact=lambda t: (t > 5) & (t < 15))
    assert not hrv.ecg_quality(x[1500:3500], fp.ECG_FS)["ok"]


def test_gsr_in_adc_range_and_more_scrs_under_load():
    _, g_rest = run("rest", seconds=300)
    _, g_high = run("high", seconds=300)
    assert g_rest.min() >= 0 and g_high.max() <= 65535
    assert np.std(np.diff(g_high)) > np.std(np.diff(g_rest))     # more phasic activity
