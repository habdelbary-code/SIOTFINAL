"""Tests for the break lookup table in app/processing/break_logic.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.processing import break_logic as bl  # noqa: E402

B = 1.578   # fatigue slope per minute (models/fatigue_lr.json, 2026-11-25)

# The break table as specified: low, moderate, high, break length
EXPECTED = {0: (50, 45, 40, 5), 10: (45, 40, 35, 5), 20: (40, 35, 30, 5), 30: (35, 30, 25, 10),
            40: (30, 25, 20, 10), 50: (25, 20, 15, 10), 60: (20, 15, 10, 15), 70: (15, 10, 5, 15),
            80: (10, 5, 0, 20), 90: (5, 0, 0, 20), 100: (0, 0, 0, 30)}


def test_table_is_exactly_the_agreed_one():
    t = bl.break_table()
    assert {f: (r["low"], r["moderate"], r["high"], r["break"]) for f, r in t.items()} == EXPECTED


def test_rows_are_matched_at_or_below_the_fatigue():
    assert [bl.table_row(f) for f in (0, 9.9, 10, 37, 99.9, 100, -3, 120)] == [0, 0, 10, 30, 90, 100, 0, 100]
    assert bl.work_interval(37, "low") == 35 and bl.break_length(37) == 10


def test_load_bands():
    assert [bl.load_band(x) for x in (None, 0, 19.9, 20, 50, 50.1, 100)] == \
        ["low", "low", "low", "moderate", "moderate", "high", "high"]


def test_countdown_uses_block_start_fatigue_not_current():
    # started the block at 20 (row 20, moderate: 35 min); 10 min later fatigue is ~36
    r = bl.recommend(10, 20 + 10 * B, "moderate", B)
    assert r["fatigue_block_start"] == pytest.approx(20) and r["table_row"] == 20
    assert r["interval_min"] == 35 and r["due_in_min"] == pytest.approx(25) and not r["due"]
    assert bl.recommend(35, 20 + 35 * B, "moderate", B)["due"]


def test_zero_minutes_means_due_at_once_with_the_longer_break():
    r = bl.recommend(0, 85, "high", B)                                   # row 80, high load: 0 min
    assert r["due"] and r["interval_min"] == 0 and r["break_length_min"] == 20


def test_median_smoothing():
    assert bl.recent_load([10] * 11 + [90]) == 10                       # one noisy reading can't change the band
    assert bl.recent_load([]) is None and bl.recent_load([None, None]) is None
    assert bl.recent_load([10] * 20 + [70] * 12) == 70                  # only the last ~2 min count


class _St:   # minimal stand-in for app.session_state.Status
    def __init__(self, state, breaks=(), tot_s=0.0, checkins=()):
        self.state, self.breaks, self.time_on_task_s, self.checkins = state, list(breaks), tot_s, list(checkins)


def test_minutes_since_break_excludes_feedback_checkins():
    assert bl.minutes_since_break(_St("break"), 0) is None
    assert bl.minutes_since_break(_St("recording", tot_s=600), 0) == 10
    assert bl.minutes_since_break(_St("recording", [(0, 60_000)], 9999), 360_000) == 5
    st = _St("recording", [(0, 60_000)], 9999, checkins=[(120_000, 240_000)])   # 2 min form inside the block
    assert bl.minutes_since_break(st, 360_000) == 3


def test_break_due_uses_the_live_model_slope():
    assert bl.fatigue_slope() > 0
    r = bl.break_due(_St("recording", tot_s=60 * 60), 0, 10 + 60 * bl.fatigue_slope(), [])
    assert r["due"] and r["load_band"] == "low" and r["table_row"] == 10
    assert bl.break_due(_St("break"), 0, 50, []) is None
