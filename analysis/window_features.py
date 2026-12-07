"""Per-window physiological features (pure functions) used by the model-accuracy analyses."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, lombscargle, sosfiltfilt

FEATURES = ("hr", "rmssd", "sdnn", "lnhf", "scr_rate", "phasic_auc")
# Expected direction under higher cognitive load (monotonic constraints, Step 2a):
# HR up, HRV down, more skin responses [HRV17][EDA17].
SIGNS = {"hr": 1, "rmssd": -1, "sdnn": -1, "lnhf": -1, "scr_rate": 1, "phasic_auc": 1}
HF_BAND_HZ = (0.15, 0.40)              # [HRV17]
HF_GRID_HZ = np.linspace(0.04, 0.50, 231)
MIN_BEATS_PER_S = 0.5                  # >= 30 valid beats per minute, else no HRV value
MIN_HF_WINDOW_S = 60.0                 # [HRV21]
SCR_LOWPASS_HZ = 1.0                   # SCRs rise over ~1-3 s; removes sensor noise before peak finding
SCR_MIN_GAP_S = 1.0
SCR_PROMINENCE_Z = 0.05                # z-units of the recording's GSR; checked on resting data


def hrv_metrics(rr_ms: np.ndarray, rr_end_ms: np.ndarray, adjacent: np.ndarray, window_s: float) -> dict:
    """HR, RMSSD, SDNN and ln HF power from the valid RR intervals of one window.
    adjacent[i] is True when rr[i] and rr[i+1] are neighbouring beats (len = len(rr) - 1)."""
    out = {"hr": np.nan, "rmssd": np.nan, "sdnn": np.nan, "lnhf": np.nan}
    rr = np.asarray(rr_ms, dtype=float)
    need = MIN_BEATS_PER_S * window_s
    if len(rr) < max(need, 3):
        return out
    out["hr"] = 60000.0 / float(np.median(rr))
    out["sdnn"] = float(np.std(rr, ddof=1))
    d = np.diff(rr)[np.asarray(adjacent, dtype=bool)]
    if len(d) >= need / 2:
        out["rmssd"] = float(np.sqrt(np.mean(d ** 2)))
    if window_s >= MIN_HF_WINDOW_S:
        t = np.asarray(rr_end_ms, dtype=float) / 1000.0
        p = lombscargle(t, rr - rr.mean(), 2 * np.pi * HF_GRID_HZ)
        band = (HF_GRID_HZ >= HF_BAND_HZ[0]) & (HF_GRID_HZ <= HF_BAND_HZ[1])
        hf = float(p[band].sum() * (HF_GRID_HZ[1] - HF_GRID_HZ[0]))
        out["lnhf"] = float(np.log(hf)) if hf > 0 else np.nan
    return out


def lowpass_phasic(ph: np.ndarray, fs_hz: float, segments: list[slice]) -> np.ndarray:
    """1 Hz low-pass of the phasic signal, per contiguous segment (NaN stays NaN)."""
    out = np.full(len(ph), np.nan)
    sos = butter(2, SCR_LOWPASS_HZ, btype="lowpass", fs=fs_hz, output="sos")
    for seg in segments:
        x = ph[seg]
        ok = np.isfinite(x)
        if ok.sum() > 30 and ok.all():
            out[seg] = sosfiltfilt(sos, x)
    return out


def scr_rate(ph_lp: np.ndarray, fs_hz: float, minutes: float) -> float:
    """Skin-conductance responses per minute in one window of the low-passed phasic signal."""
    x = ph_lp[np.isfinite(ph_lp)]
    if minutes <= 0 or len(x) < 3:
        return np.nan
    peaks, _ = find_peaks(x, prominence=SCR_PROMINENCE_Z, distance=max(1, int(SCR_MIN_GAP_S * fs_hz)))
    return len(peaks) / minutes


def rolling_baseline(end_times: np.ndarray, values: np.ndarray, t: float, minutes: float, min_n: int = 3) -> float:
    """Median of a feature over windows that ENDED in the `minutes` before time t (causal:
    only earlier data). NaN if fewer than min_n finite values."""
    m = (end_times <= t) & (end_times > t - minutes * 60_000) & np.isfinite(values)
    return float(np.median(values[m])) if m.sum() >= min_n else np.nan
