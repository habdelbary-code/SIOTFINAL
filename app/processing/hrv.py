"""ECG R-peak detection (Pan-Tompkins), ECG quality gate and HRV as RMSSD."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

# --- Pan-Tompkins parameters [PT85] ---------------------------------------
PT_BAND_HZ = (5.0, 15.0)   # QRS energy band: rejects baseline wander, P/T waves, most EMG [PT85]
PT_INTEGRATION_S = 0.150   # moving-window integration width (30 samples at 200 Hz) [PT85]
PT_REFRACTORY_S = 0.200    # physiologically no two QRS within 200 ms [PT85]
PT_TWAVE_S = 0.360         # a peak this soon after a QRS may be a T wave -> slope check [PT85]
PT_SEARCHBACK_RR = 1.66    # RR > 166% of recent average -> search back for a missed beat [PT85]
PT_LEARN_S = 2.0           # 2 s learning phase to initialise thresholds [PT85]
PT_RR_AVG_BEATS = 8        # running RR average over the last 8 beats [PT85]
# Not in PT85: if no QRS is found for this long, re-initialise the thresholds
# from the last PT_LEARN_S of signal. Without it, one large motion artefact
# inflates SPKI so much that every later beat falls below threshold (seen in
# session 4: clean ECG, 0 beats detected after an artefact). 3 s = 20 bpm.
PT_RELEARN_S = 3.0

# --- RR artefact rejection ------------------------------------------------
# A missed or extra beat creates one huge successive difference, which
# dominates a 10 s RMSSD (~10-15 beats). Limits are general knowledge, not
# verified against a specific source: 300-2000 ms = 30-200 bpm; >20% jump
# from the local median treated as an artefact / ectopic beat.
RR_MIN_MS, RR_MAX_MS = 300.0, 2000.0
RR_MAX_REL_CHANGE = 0.20
RR_MEDIAN_BEATS = 5


def bandpass_qrs(ecg: np.ndarray, fs_hz: float) -> np.ndarray:
    """Zero-phase 5-15 Hz band-pass (2nd-order Butterworth) [PT85]."""
    sos = butter(2, PT_BAND_HZ, btype="bandpass", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, ecg - np.median(ecg))


def pan_tompkins(ecg: np.ndarray, fs_hz: float) -> np.ndarray:
    """Detect R peaks in one CONTIGUOUS ECG segment.

    Args:
        ecg: raw samples (any linear unit, e.g. ADC counts), evenly spaced.
        fs_hz: sampling rate in Hz.
    Returns:
        Sorted sample indices of R peaks (int array).
    """
    x = np.asarray(ecg, dtype=float)
    learn = int(PT_LEARN_S * fs_hz)
    if len(x) <= learn:
        return np.array([], dtype=int)

    bp = bandpass_qrs(x, fs_hz)
    # Five-point derivative [PT85]: y[n] = (fs/8)(-x[n-2] - 2x[n-1] + 2x[n+1] + x[n+2])
    der = np.convolve(bp, np.array([1, 2, 0, -2, -1]) * fs_hz / 8.0, mode="same")
    sq = der ** 2  # squaring: all positive, emphasises the steep QRS slopes [PT85]
    w = max(1, int(round(PT_INTEGRATION_S * fs_hz)))
    mwi = np.convolve(sq, np.ones(w) / w, mode="same")  # centred -> no delay to undo

    refractory = int(PT_REFRACTORY_S * fs_hz)
    cands, _ = find_peaks(mwi, distance=refractory)
    if len(cands) == 0:
        return np.array([], dtype=int)

    # Threshold initialisation from the learning phase. Fractions (1/3 of
    # max, 1/2 of mean) are a common implementation choice -- general
    # knowledge, not taken from the 1985 paper.
    spki = mwi[:learn].max() / 3.0
    npki = mwi[:learn].mean() / 2.0

    def slope(i: int) -> float:
        return float(np.max(np.abs(der[max(0, i - w // 2): i + w // 2 + 1])))

    qrs: list[int] = []
    qrs_slopes: list[float] = []
    relearn = int(PT_RELEARN_S * fs_hz)
    for i in cands:
        # Search-back [PT85], driven by elapsed time (not by the next detection,
        # which may never come): if the gap since the last QRS exceeds 166% of
        # the recent average RR, take the strongest skipped candidate above the
        # lower threshold thr2 = 0.5 * thr1.
        if qrs:
            rr_avg = (np.mean(np.diff(qrs[-(PT_RR_AVG_BEATS + 1):])) if len(qrs) >= 2
                      else fs_hz)  # ~60 bpm until two beats are known
            if (i - qrs[-1]) > PT_SEARCHBACK_RR * rr_avg:
                thr1 = npki + 0.25 * (spki - npki)
                lo, hi = qrs[-1] + refractory, i - refractory
                missed = [c for c in cands if lo < c < hi and mwi[c] > 0.5 * thr1]
                if missed:
                    m = max(missed, key=lambda c: mwi[c])
                    qrs.append(int(m))
                    qrs_slopes.append(slope(m))
                    spki = 0.25 * mwi[m] + 0.75 * spki  # [PT85] search-back update
        # Threshold recovery after a long silence (see PT_RELEARN_S).
        if i - (qrs[-1] if qrs else 0) > relearn:
            recent = mwi[max(0, i - learn):i]
            spki, npki = recent.max() / 3.0, recent.mean() / 2.0

        peak = mwi[i]
        thr1 = npki + 0.25 * (spki - npki)  # [PT85]
        is_qrs = peak > thr1
        if is_qrs and qrs and (i - qrs[-1]) < PT_TWAVE_S * fs_hz:
            # T waves rise more slowly than QRS complexes [PT85]
            if slope(i) < 0.5 * qrs_slopes[-1]:
                is_qrs = False
        if is_qrs:
            qrs.append(int(i))
            qrs_slopes.append(slope(i))
            spki = 0.125 * peak + 0.875 * spki  # [PT85]
        else:
            npki = 0.125 * peak + 0.875 * npki  # [PT85]

    # Locate the R wave in the band-passed ECG near each integrator peak.
    # Electrode placement can invert the ECG, so pick the polarity whose
    # extreme is larger across all detected complexes.
    half = w // 2 + 1
    wins = [(max(0, q - half), min(len(bp), q + half + 1)) for q in qrs]
    up = np.median([bp[a:b].max() for a, b in wins])
    down = np.median([-bp[a:b].min() for a, b in wins])
    pol = 1.0 if up >= down else -1.0
    r = np.array([a + int(np.argmax(pol * bp[a:b])) for a, b in wins], dtype=int)
    r = np.unique(r)
    if len(r) > 1:  # re-enforce the refractory period after relocation
        keep = np.concatenate(([True], np.diff(r) >= refractory))
        r = r[keep]
    return r


# --- Live ECG quality gate -------------------------------------------------
# Thresholds are engineering choices (general knowledge, not from a source), checked
# against sessions 1-4.
QUALITY_HR_RANGE_BPM = (40.0, 150.0)   # plausible seated rest / n-back heart rate
QUALITY_MIN_VALID_RR_FRAC = 0.75       # noise gives irregular "beats" -> many rejected RR
QUALITY_MIN_BEATS = 5
QUALITY_RAIL_FRAC = 0.02               # >2% of samples within 2% of ADC limits = saturated
ADC_FULL_SCALE = 65535                 # Pico read_u16 range


def ecg_quality(ecg_counts: np.ndarray, fs_hz: float) -> dict:
    """Does this ECG excerpt (~8-10 s, raw ADC counts) contain a usable heartbeat?

    Returns dict: ok (bool), hr_bpm, valid_rr_frac, rail_frac, beats, reason.
    """
    x = np.asarray(ecg_counts, dtype=float)
    out = {"ok": False, "hr_bpm": None, "valid_rr_frac": None, "rail_frac": None,
           "beats": 0, "reason": ""}
    if len(x) < PT_LEARN_S * fs_hz + 2:
        out["reason"] = "not enough data yet"
        return out
    margin = 0.02 * ADC_FULL_SCALE
    out["rail_frac"] = round(float(np.mean((x < margin) | (x > ADC_FULL_SCALE - margin))), 3)
    if out["rail_frac"] > QUALITY_RAIL_FRAC:
        out["reason"] = "signal at ADC limits (lead off / saturated)"
        return out
    peaks = pan_tompkins(x, fs_hz)
    out["beats"] = int(len(peaks))
    if len(peaks) < QUALITY_MIN_BEATS:
        out["reason"] = "too few beats detected"
        return out
    rr = np.diff(peaks) * 1000.0 / fs_hz
    ok = clean_rr(rr)
    out["valid_rr_frac"] = round(float(ok.mean()), 2)
    if ok.any():
        out["hr_bpm"] = round(60000.0 / float(np.median(rr[ok])), 1)
    lo, hi = QUALITY_HR_RANGE_BPM
    if out["valid_rr_frac"] < QUALITY_MIN_VALID_RR_FRAC:
        out["reason"] = "irregular beats (noise / poor contact)"
    elif out["hr_bpm"] is None or not lo <= out["hr_bpm"] <= hi:
        out["reason"] = f"implausible heart rate ({out['hr_bpm']} bpm)"
    else:
        out["ok"] = True
    return out


def clean_rr(rr_ms: np.ndarray) -> np.ndarray:
    """Boolean mask of plausible RR intervals (range + local-median rule)."""
    rr = np.asarray(rr_ms, dtype=float)
    if len(rr) == 0:
        return np.zeros(0, dtype=bool)
    in_range = (rr >= RR_MIN_MS) & (rr <= RR_MAX_MS)
    med = median_filter(rr, size=RR_MEDIAN_BEATS, mode="nearest")
    return in_range & (np.abs(rr - med) <= RR_MAX_REL_CHANGE * med)


def rmssd_ms(rr_ms: np.ndarray, valid: np.ndarray | None = None, min_rr: int = 5) -> float:
    """RMSSD in ms over successive RR pairs where BOTH intervals are valid.

    Args:
        rr_ms: consecutive RR intervals (ms) from one contiguous recording.
        valid: mask from clean_rr (default: all valid).
        min_rr: minimum number of valid RR intervals, else NaN.
    Returns:
        sqrt(mean(diff(RR)^2)) [HRV17], or NaN if too few beats.
    """
    rr = np.asarray(rr_ms, dtype=float)
    v = np.ones(len(rr), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if v.sum() < min_rr or len(rr) < 2:
        return float("nan")
    pair_ok = v[:-1] & v[1:]
    d = np.diff(rr)[pair_ok]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")
