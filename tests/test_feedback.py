"""Tests for feedback offsets and training rows in app/processing/feedback.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.processing import feedback as fb  # noqa: E402


def test_rtlx_is_mean_of_four_scales():
    assert fb.rtlx_score({"mental": 80, "performance": 40, "effort": 60, "frustration": 20}) == 50


def test_residual_uses_mean_raw_prediction_and_ignores_missing():
    assert fb.residual(70, [40, 60, None, float("nan")]) == 20
    assert fb.residual(None, [40]) is None and fb.residual(70, []) is None


def test_offset_is_shrunk_so_one_answer_moves_half_way():
    assert fb.session_offset([20]) == (10.0, 1)           # 20 / (1 + 1)
    off, n = fb.session_offset([20, 20, 20, None])
    assert n == 3 and off == 15.0                          # 60 / (3 + 1): approaches 20
    assert fb.session_offset([]) == (0.0, 0)


def test_label_rows_inside_span_scored_and_non_overlapping():
    preds = [{"ts_ms": t, "state": "recording", "d_rmssd20_ms": 1.0, "d_phasic_auc20": 0.1} for t in
             range(0, 120_000, 10_000)]
    preds[3]["d_rmssd20_ms"] = None                         # ECG gate failed: no row
    preds[5]["state"] = "break"
    rows = fb.label_rows(preds, 0, 100_000, 55.0)
    ts = [r["ts_ms"] for r in rows]
    assert all(b - a >= 20_000 for a, b in zip(ts, ts[1:])) and max(ts) < 100_000
    assert 30_000 not in ts and 50_000 not in ts and all(r["rtlx"] == 55.0 for r in rows)
