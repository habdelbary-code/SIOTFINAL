""""Does this match how you feel?" feedback: confirmation logging, prediction offsets and training rows."""

from __future__ import annotations

import numpy as np

# NASA-TLX subscales and anchors (Hart & Staveland 1988; online form [NASATLX]), shared with
# the recorders. Performance is reverse-anchored (0 = perfect) so higher = more load on every
# scale. Physical and Temporal demand are excluded (decision 2026-11-15): "rtlx" is the
# unweighted mean of these 4 (Raw TLX, Hart 2006), not the standard 6 [L-REG].
TLX_SCALES = (
    ("mental", "Mental demand", "Very low", "Very high"),
    ("performance", "Performance", "Perfect", "Failure"),
    ("effort", "Effort", "Very low", "Very high"),
    ("frustration", "Frustration", "Very low", "Very high"),
)
TLX_KEYS = tuple(k for k, *_ in TLX_SCALES)
FATIGUE_QUESTION = "Mental fatigue over the last 5 minutes"     # continuous_recorder.py
SPAN_MIN = 5            # a rating describes the last 5 min, like the field check-ins
SHRINK_K = 1.0          # prior weight of "no correction" (engineering choice)
ROW_SPACING_MS = 20_000  # training rows: one per non-overlapping 20 s span (like hrv20_gsr20)


def rtlx_score(ratings: dict) -> float:
    """Raw TLX: unweighted mean of the 4 retained 0-100 subscale ratings."""
    return float(np.mean([float(ratings[k]) for k in TLX_KEYS]))


def residual(rating: float | None, raw_preds: list[float]) -> float | None:
    """rating - mean uncorrected prediction over the rated span (None if either is missing)."""
    vals = [v for v in raw_preds if v is not None and np.isfinite(v)]
    if rating is None or not vals:
        return None
    return float(rating - np.mean(vals))


def session_offset(residuals: list[float | None]) -> tuple[float, int]:
    """(offset, n) = shrunk mean residual of this session's ratings."""
    r = [x for x in residuals if x is not None]
    if not r:
        return 0.0, 0
    return float(np.sum(r) / (len(r) + SHRINK_K)), len(r)


def label_rows(preds: list[dict], span_start_ms: int, span_end_ms: int, rtlx: float) -> list[dict]:
    """Training rows for one rated span: live predictions inside the span that
    scored both features, thinned to one per non-overlapping 20 s (live
    predictions come every 10 s with 50 % overlapping spans)."""
    rows, last = [], None
    for p in sorted(preds, key=lambda p: p["ts_ms"]):
        if not (span_start_ms <= p["ts_ms"] < span_end_ms) or p.get("state") != "recording":
            continue
        d_r, d_g = p.get("d_rmssd20_ms"), p.get("d_phasic_auc20")
        if d_r is None or d_g is None or not (np.isfinite(d_r) and np.isfinite(d_g)):
            continue
        if last is not None and p["ts_ms"] - last < ROW_SPACING_MS:
            continue
        rows.append({"ts_ms": p["ts_ms"], "d_rmssd20_ms": float(d_r), "d_phasic_auc20": float(d_g),
                     "rtlx": float(rtlx)})
        last = p["ts_ms"]
    return rows
