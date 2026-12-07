"""Tests that live features match the training pipeline on synthetic ECG + GSR."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "tests"))
from app import config  # noqa: E402
from app.processing import live_features as lf  # noqa: E402
from fit_cognitive_load_mlr import baseline_values, ecg_rr, gsr_phasic, rmssd_gated, window_auc  # noqa: E402
from test_hrv import synthetic_ecg  # noqa: E402

T0 = 1_800_000_000_000          # arbitrary UTC epoch ms
BASE_MS = config.BASELINE_S * 1000
LAG_MS = config.INGEST_LAG_S * 1000


def session(seed=1, total_s=420):
    """SYNTHETIC: ECG as ADC counts at 250 Hz, GSR at 10 Hz with SCRs every 25 s
    on a slow tonic drift, inverted like the real Grove wiring (GSR_SIGN = -1)."""
    t_s, x, _, _ = synthetic_ecg(seed=seed, n_beats=int(total_s / 0.8) + 5)
    keep = t_s < total_s
    t_e = T0 + np.round(t_s[keep] * 1000).astype(np.int64)
    x_e = 32768 + 4000 * x[keep]
    tg = np.arange(0, total_s, 0.1)
    scr = sum(np.where(tg > o, (tg - o) * np.exp(-(tg - o) / 2.0), 0) for o in np.arange(5, total_s, 25))
    rng = np.random.default_rng(seed)
    x_g = 30000 - 400 * scr - 20 * tg + 15 * rng.standard_normal(len(tg))
    return t_e, x_e, T0 + np.round(tg * 1000).astype(np.int64), x_g


def offline_deltas(t_e, x_e, t_g, x_g, a, b):
    """Training pipeline on the whole recording (as fit_cognitive_load_mlr.py does)."""
    E, G = ecg_rr(t_e, x_e), gsr_phasic(t_g, x_g)
    base_w = lf.tile_windows(t_e, T0, T0 + BASE_MS)
    bl = baseline_values(E, G, base_w)
    return rmssd_gated(E, a, b) - bl["rmssd20"], window_auc(G, a, b) - bl["auc20"], bl


def live_deltas(t_e, x_e, t_g, x_g, a, b):
    """Live pipeline: only data up to b + lag, ECG context limited."""
    now = b + LAG_MS
    be = (t_e >= T0) & (t_e < T0 + BASE_MS)
    bl = lf.baseline_ecg(t_e[be], x_e[be], T0, T0 + BASE_MS)
    ce = (t_e >= b - config.ECG_CONTEXT_S * 1000) & (t_e < now)
    r20, gate = lf.span_rmssd(t_e[ce], x_e[ce], a, b)
    cg = t_g < now
    auc, bl_auc = lf.gsr_span_and_baseline(t_g[cg], x_g[cg], T0, T0 + BASE_MS, a, b)
    return r20 - bl["rmssd20_ms"], auc - bl_auc, bl, gate


def spans_after_baseline(n=6):
    return [(T0 + BASE_MS + k * 20_000, T0 + BASE_MS + (k + 1) * 20_000) for k in range(n)]


def test_live_ecg_feature_matches_training():
    t_e, x_e, t_g, x_g = session()
    for a, b in spans_after_baseline():
        d_off, _, bl_off, = offline_deltas(t_e, x_e, t_g, x_g, a, b)
        d_live, _, bl_live, gate = live_deltas(t_e, x_e, t_g, x_g, a, b)
        assert gate and bl_live["ok"]
        assert abs(bl_live["rmssd20_ms"] - bl_off["rmssd20"]) < 1e-6
        assert abs(d_live - d_off) < 1.0          # ms; same beats -> same RMSSD


def test_live_gsr_feature_close_to_training():
    t_e, x_e, t_g, x_g = session()
    errs, scale = [], []
    for a, b in spans_after_baseline():
        _, g_off, _ = offline_deltas(t_e, x_e, t_g, x_g, a, b)
        _, g_live, _, _ = live_deltas(t_e, x_e, t_g, x_g, a, b)
        errs.append(abs(g_live - g_off))
        scale.append(abs(g_off))
    # Causal approximation (shorter SD history, filter edge): bounded, not exact.
    # Model weight 3.5 RTLX per unit -> report the error in RTLX points too.
    mean_err = float(np.mean(errs))
    print(f"GSR live-vs-training |dAUC20| error {mean_err:.3f} units = {3.5 * mean_err:.2f} RTLX points")
    assert mean_err < 0.5 * float(np.mean(scale)) + 0.05


def test_bad_baseline_ecg_is_flagged():
    t_e, x_e, _, _ = session()
    be = (t_e >= T0) & (t_e < T0 + BASE_MS)
    noise = np.random.default_rng(0).integers(0, 65535, be.sum()).astype(float)   # electrodes off
    bl = lf.baseline_ecg(t_e[be], noise, T0, T0 + BASE_MS)
    assert not bl["ok"]


def test_predict_linear_uses_model_coefficients():
    m = {"_terms": {"intercept": 34.0, "d_rmssd20_ms": 0.7, "d_phasic_auc20": 3.5}}
    assert lf.predict_linear(m, {"d_rmssd20_ms": 10, "d_phasic_auc20": 2}) == 34 + 7 + 7
    assert np.isnan(lf.predict_linear(m, {"d_rmssd20_ms": float("nan"), "d_phasic_auc20": 2}))
    assert lf.clamp_score(140) == 100 and lf.clamp_score(-5) == 0


def test_saved_models_have_the_expected_terms():
    load = lf.load_model(config.LOAD_MODEL_PATH)
    fat = lf.load_model(config.FATIGUE_MODEL_PATH)
    assert set(load["_terms"]) == {"intercept", "d_rmssd20_ms", "d_phasic_auc20"}
    assert set(fat["_terms"]) == {"time_on_task_min"}
    assert isinstance(fat["fallback_start_rating"], float) and fat["equation"].startswith("fatigue =")


def test_live_load_model_gives_a_number():
    # the live model file must hold only intercept + inputs (a personal intercept stored
    # under "coefficients" would be read as a missing input and make every prediction NaN)
    load = lf.load_model(config.LOAD_MODEL_PATH)
    assert np.isfinite(lf.predict_linear(load, {"d_rmssd20_ms": -5.0, "d_phasic_auc20": 0.3}))


def test_predict_fatigue_anchors_on_the_start_rating():
    m = {"_terms": {"time_on_task_min": 1.5}, "fallback_start_rating": 2.0}
    assert lf.predict_fatigue(m, 10, 30.0) == (45.0, 30.0)          # start 30 + 1.5 x 10 min
    assert lf.predict_fatigue(m, 0, 30.0) == (30.0, 30.0)           # at the start: the rating itself
    assert lf.predict_fatigue(m, 10, None) == (17.0, 2.0)           # no rating -> model fallback
    assert lf.predict_fatigue(m, 10, float("nan")) == (17.0, 2.0)
