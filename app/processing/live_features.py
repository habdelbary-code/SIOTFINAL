"""Live versions of the model features, built from the same functions the models were fitted with."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from fit_cognitive_load_mlr import (  # noqa: E402  training feature code, reused unchanged
    WINDOW_MS, contiguous_segments, ecg_rr, gsr_phasic, hrv_spans, rmssd_gated, window_auc, window_ecg_ok,
)

SCORE_RANGE = (0.0, 100.0)   # RTLX and fatigue ratings are 0-100


def tile_windows(t_ms: np.ndarray, a_ms: int, b_ms: int) -> list[tuple[int, int]]:
    """10 s windows tiling [a, b) from a, inside contiguous stretches of t only
    (the same tiling field_features() uses for the rest baseline)."""
    t = t_ms[(t_ms >= a_ms) & (t_ms < b_ms)]
    if len(t) < 2:
        return []
    dt = float(np.median(np.diff(t)))
    return [(s, s + WINDOW_MS) for seg in contiguous_segments(t, dt)
            for s in range(int(t[seg][0]), int(t[seg][-1]) - WINDOW_MS + 1, WINDOW_MS)]


def baseline_ecg(t_e: np.ndarray, x_e: np.ndarray, start_ms: int, end_ms: int) -> dict:
    """Mean 20 s RMSSD over the rest baseline (training: baseline_values()['rmssd20'])."""
    base_w = tile_windows(t_e, start_ms, end_ms)
    spans = sorted(set(hrv_spans(base_w)))
    if not spans:
        return {"rmssd20_ms": float("nan"), "ecg_spans_ok": 0, "ecg_spans_total": 0, "ok": False,
                "detail": "no baseline ECG received"}
    E = ecg_rr(t_e, x_e)
    vals = np.array([rmssd_gated(E, a, b) for a, b in spans])
    n_ok = int(np.isfinite(vals).sum())
    # Engineering choice: at least half the baseline spans must give an RMSSD,
    # otherwise the reference is too thin to subtract from.
    ok = n_ok >= max(1, len(spans) // 2)
    return {"rmssd20_ms": float(np.nanmean(vals)) if n_ok else float("nan"), "ecg_spans_ok": n_ok,
            "ecg_spans_total": len(spans), "ok": bool(ok),
            "detail": "ok" if ok else f"only {n_ok}/{len(spans)} baseline spans had clean ECG"}


def span_rmssd(t_e: np.ndarray, x_e: np.ndarray, a_ms: int, b_ms: int) -> tuple[float, bool]:
    """(RMSSD over [a, b), ECG gate passed in every 10 s sub-window)."""
    if len(t_e) < 2:
        return float("nan"), False
    E = ecg_rr(t_e, x_e)
    gate = all(window_ecg_ok(E, s, min(s + WINDOW_MS, b_ms)) for s in range(a_ms, b_ms, WINDOW_MS))
    return rmssd_gated(E, a_ms, b_ms), gate


def gsr_span_and_baseline(t_g: np.ndarray, x_g: np.ndarray, base_start_ms: int, base_end_ms: int,
                          a_ms: int, b_ms: int) -> tuple[float, float]:
    """(phasic AUC over [a, b), mean baseline 20 s-span AUC), both from one
    gsr_phasic() pass over ALL session GSR so far (see module docstring, 1-2)."""
    if len(t_g) < 30:
        return float("nan"), float("nan")
    G = gsr_phasic(t_g, x_g)
    spans = sorted(set(hrv_spans(tile_windows(t_g, base_start_ms, base_end_ms))))
    with np.errstate(all="ignore"):
        bl = float(np.nanmean([window_auc(G, a, b) for a, b in spans] or [np.nan]))
    return window_auc(G, a_ms, b_ms), bl


def load_model(path: Path) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    m["_terms"] = {k: float(v) for k, v in m["coefficients"].items()}
    return m


def predict_linear(model: dict, x: dict) -> float:
    """b0 + sum(b_k * x_k) with the fitted coefficients; NaN if an input is missing."""
    terms = model["_terms"]
    vals = [x.get(k, float("nan")) for k in terms if k != "intercept"]
    if not all(np.isfinite(vals)):
        return float("nan")
    return float(terms["intercept"] + sum(terms[k] * x[k] for k in terms if k != "intercept"))


def predict_fatigue(model: dict, time_on_task_min: float, fatigue_start: float | None) -> tuple[float, float]:
    """Fatigue model (analysis/fit_fatigue_lr.py): fatigue = start rating + b * time on task (min).
    Without a start rating (older sessions, fake Pico) the model's fallback baseline
    is used. Returns (raw prediction, baseline used)."""
    base = fatigue_start
    if base is None or not np.isfinite(base):
        base = float(model["fallback_start_rating"])
    return float(base + model["_terms"]["time_on_task_min"] * time_on_task_min), float(base)


def clamp_score(v: float) -> float:
    """Ratings are 0-100, so displayed predictions are clipped to that range
    (the raw value is stored too)."""
    return float(np.clip(v, *SCORE_RANGE)) if np.isfinite(v) else float("nan")
