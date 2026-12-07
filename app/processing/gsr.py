"""Phasic GSR (skin conductance response) features."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import skew

GSR_HIGHPASS_HZ = 0.05   # tonic/phasic split (see module docstring)

# Fixed orientation: with this board on the Pico a HIGHER ADC
# reading means LESS sweat, so multiply by -1 to make "up" = more sweat. Evidence: shape-based
# orientation() gave -1 in all 5 real sessions (skew -4.7 to -5.6). Not estimated per session:
# under noise it flipped in 3/5 copies, inverting the phasic feature. orientation() is QC only.
GSR_SIGN = -1
SIGN_LOWPASS_HZ = 1.0    # smooth ADC quantisation before judging SCR shape


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x - x.mean()


def orientation(x: np.ndarray, fs_hz: float) -> tuple[int, float]:
    """+1 if the signal already rises with sweat, -1 if inverted.

    SCRs rise quickly and recover slowly [EDA12], so in the "more sweat =
    up" orientation the first difference has POSITIVE skew (rare large
    rises, many small falls). Uses only signal shape, never the load
    labels, so it can't bias the regression. Returns (sign, skewness);
    |skewness| near 0 means the call is weak and should be checked against
    the placement test.
    """
    sos = butter(2, SIGN_LOWPASS_HZ, btype="lowpass", fs=fs_hz, output="sos")
    s = float(skew(np.diff(sosfiltfilt(sos, np.asarray(x, dtype=float)))))
    return (1 if s >= 0 else -1), s


def phasic(x: np.ndarray, fs_hz: float) -> np.ndarray:
    """Phasic component of one CONTIGUOUS segment: zero-phase 0.05 Hz high-pass."""
    sos = butter(2, GSR_HIGHPASS_HZ, btype="highpass", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=float))


def phasic_auc(ph: np.ndarray, fs_hz: float) -> float:
    """Area under the positive phasic curve (input units x seconds)."""
    return float(np.clip(ph, 0, None).sum() / fs_hz)
