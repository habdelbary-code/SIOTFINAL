"""Tests for the dashboard's display logic (no server, no database)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import session_state as ss  # noqa: E402
from app.dashboard import live_dashboard as d  # noqa: E402


def test_avatar_bands():
    assert [d.avatar_level(f) for f in (None, 0, 24.9, 25, 60, 75, 100)] == [0, 0, 0, 1, 2, 3, 3]


def test_avatar_files_exist_for_every_level():
    assets = Path(d.__file__).parent / "assets" / "avatar"
    assert all((assets / f"fatigue_{i}.svg").exists() for i in range(len(d.AVATAR_BANDS) + 1))


def test_load_band_and_timer_format():
    # same bands as the break table: low < 20, moderate 20-50, high > 50
    assert [d.load_band(v) for v in (None, 0, 19.9, 20, 40, 50, 50.1, 100)] == \
        ["", "low", "low", "moderate", "moderate", "moderate", "high", "high"]
    assert all(b in d.LOAD_CHIP for b in ("low", "moderate", "high"))
    assert d.fmt_hms(3725) == "1:02:05" and d.fmt_hms(-3) == "0:00:00"


def test_buttons_follow_state():
    assert not d.button_states(ss.IDLE)["start_disabled"] and d.button_states(ss.IDLE)["break_disabled"]
    assert d.button_states(ss.BASELINE)["break_disabled"]           # no break during the baseline
    assert d.button_states(ss.BREAK)["break_label"] == "Resume"
    assert d.button_states(ss.RECORDING)["start_disabled"] and not d.button_states(ss.RECORDING)["stop_disabled"]


def test_quality_ignores_baseline_and_break_rows():
    # QuestDB stores unset BOOLEAN as false: baseline/break rows must not turn the lights red
    base = {"state": ss.BASELINE, "cognitive_load": None, "d_phasic_auc20": None, "ecg_ok": False, "gsr_ok": False}
    assert d.quality_flags([base]) == (None, None)
    good = {"state": ss.RECORDING, "cognitive_load": 30.0, "d_phasic_auc20": 0.1, "ecg_ok": True, "gsr_ok": True}
    brk = dict(base, state=ss.BREAK)
    assert d.quality_flags([good, brk]) == (True, True)


def test_no_load_streak_needs_three_scored_failures():
    bad = {"state": ss.RECORDING, "cognitive_load": None, "d_phasic_auc20": 0.1, "ecg_ok": False}
    unscored = {"state": ss.RECORDING, "cognitive_load": None, "d_phasic_auc20": None, "ecg_ok": False}
    assert d.no_load_streak([bad, bad, bad]) and not d.no_load_streak([bad, bad, unscored])


def test_shown_load_is_a_causal_moving_average():
    def rec(ts, v, state=ss.RECORDING):
        return {"ts_ms": ts, "state": state, "cognitive_load": v}
    preds = [rec(0, 90.0), rec(60_000, 10.0), rec(120_000, 20.0), rec(180_000, 30.0),
             rec(190_000, None), rec(200_000, 99.0, ss.BREAK)]
    # newest scored RECORDING reading is at 180 s; a 3 min window (0, 180 s] holds 10, 20, 30
    assert d.smoothed_load(preds, minutes=3) == 20.0
    assert d.smoothed_load(preds, at_ms=60_000, minutes=3) == 50.0     # later readings never used
    assert d.smoothed_load([rec(0, None)]) is None and d.smoothed_load([]) is None
    # the trend line plots the same average, so it ends at the shown number
    assert d.load_trend(preds, 200_000).data[0].y[-1] == d.smoothed_load(preds)


def test_alert_shows_until_dismissed_or_break():
    from app.actuation import soft_actuation as sa
    st = ss.Status(state=ss.RECORDING, session_id="s")
    acts = [{"kind": sa.BREAK_DUE, "ts_ms": 100, "message": "It's time."},
            {"kind": sa.FATIGUE, "ts_ms": 100, "message": "Fatigue 72."}]
    style, txt = d.active_alert(st, acts)
    assert style == {} and txt.startswith("Fatigue 72.")                       # fatigue first, both shown
    assert d.active_alert(st, acts + [{"kind": sa.DISMISSED, "ts_ms": 150}])[0] == {"display": "none"}
    st_b = ss.Status(state=ss.RECORDING, session_id="s", breaks=[(200, 300)])
    assert d.active_alert(st_b, acts)[0] == {"display": "none"}               # a break after the alert
    assert d.active_alert(ss.Status(state=ss.BREAK, session_id="s"), acts)[0] == {"display": "none"}


def test_start_needs_a_fatigue_rating():
    detail, problem = d.start_request(ss.IDLE, None)
    assert detail is None and "Rate how tired" in problem                       # refused, with a message
    assert d.start_request(ss.IDLE, 40) == ("fatigue_start=40", None)
    assert d.start_request(ss.STOPPED, 0) == ("fatigue_start=0", None)          # 0 is a valid rating
    for running in (ss.BASELINE, ss.RECORDING, ss.BREAK, ss.CHECKIN):
        assert d.start_request(running, 40) == (None, None)                     # ignored mid-session


def test_device_note_names_the_ignored_device():
    st = ss.Status(state=ss.RECORDING, device="pico01", rejected_devices=["fake_pico_SYNTHETIC"])
    assert "fake_pico_SYNTHETIC" in d.device_note(st) and "pico01" in d.device_note(st)
    assert d.device_note(ss.Status(state=ss.RECORDING, device="pico01")) == ""
    assert d.device_note(ss.Status(state=ss.STOPPED, device="pico01", rejected_devices=["x"])) == ""
