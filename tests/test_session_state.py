"""Tests for the session state machine in app/session_state.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import session_state as ss  # noqa: E402

B = 180  # baseline seconds


def ev(t_s, event, sid="s1"):
    return {"ts_ms": int(t_s * 1000), "session_id": sid, "event": event}


def test_idle_without_start():
    assert ss.status([], 10_000, B).state == ss.IDLE


def test_baseline_then_recording_and_time_on_task():
    e = [ev(0, "start")]
    st = ss.status(e, 60_000, B)
    assert st.state == ss.BASELINE and st.time_on_task_s == 0 and abs(st.baseline_remaining_s - 120) < 1e-9
    st = ss.status(e, (B + 90) * 1000, B)
    assert st.state == ss.RECORDING and st.time_on_task_s == 90


def test_break_pauses_time_on_task():
    e = [ev(0, "start"), ev(B + 60, "break_start"), ev(B + 360, "break_end")]
    assert ss.status(e, (B + 100) * 1000, B).state == ss.BREAK
    assert ss.status(e, (B + 100) * 1000, B).time_on_task_s == 60      # frozen during break
    st = ss.status(e, (B + 400) * 1000, B)
    assert st.state == ss.RECORDING and st.time_on_task_s == 100        # 60 + 40, break excluded


def test_break_during_baseline_is_ignored():
    e = [ev(0, "start"), ev(30, "break_start")]
    assert ss.status(e, 60_000, B).state == ss.BASELINE
    assert ss.status(e, (B + 10) * 1000, B).state == ss.RECORDING


def test_stop_freezes_and_closes_open_break():
    e = [ev(0, "start"), ev(B + 50, "break_start"), ev(B + 80, "stop")]
    st = ss.status(e, (B + 500) * 1000, B)
    assert st.state == ss.STOPPED and st.time_on_task_s == 50 and st.breaks == [((B + 50) * 1000, (B + 80) * 1000)]


def test_latest_session_wins():
    e = [ev(0, "start", "old"), ev(10, "stop", "old"), ev(100, "start", "new")]
    st = ss.status(e, 120_000, B)
    assert st.session_id == "new" and st.state == ss.BASELINE


def test_span_check_excludes_baseline_and_breaks():
    e = [ev(0, "start"), ev(B + 60, "break_start"), ev(B + 120, "break_end")]
    st = ss.status(e, (B + 300) * 1000, B)
    assert not st.recorded_overlap_ok((B - 5) * 1000, (B + 15) * 1000)    # crosses baseline end
    assert not st.recorded_overlap_ok((B + 50) * 1000, (B + 70) * 1000)   # crosses break
    assert st.recorded_overlap_ok((B + 130) * 1000, (B + 150) * 1000)


def test_checkin_pauses_like_a_break_but_is_not_a_break():
    e = [ev(0, "start"), ev(B + 60, "checkin_start"), ev(B + 90, "checkin_end")]
    st = ss.status(e, (B + 75) * 1000, B)
    assert st.state == ss.CHECKIN and st.time_on_task_s == 60 and st.breaks == []
    st = ss.status(e, (B + 120) * 1000, B)
    assert st.state == ss.RECORDING and st.time_on_task_s == 90           # 60 + 30, form time excluded
    assert not st.recorded_overlap_ok((B + 70) * 1000, (B + 95) * 1000)  # span touching the form
    assert ss.CHECKIN not in ss.STORE_STATES                             # samples not stored


def test_break_end_cannot_close_a_checkin():
    e = [ev(0, "start"), ev(B + 10, "checkin_start"), ev(B + 20, "break_end")]
    assert ss.status(e, (B + 30) * 1000, B).state == ss.CHECKIN


def test_start_rating_is_read_from_the_start_event():
    e = [{**ev(0, "start"), "detail": ss.start_detail(35)}]
    assert ss.start_detail(35) == "fatigue_start=35"
    assert ss.status(e, 10_000, B).fatigue_start == 35.0
    assert ss.status([ev(0, "start")], 10_000, B).fatigue_start is None          # older events: no detail
    # only the latest session's rating counts
    e2 = e + [{**ev(500, "stop")}, {**ev(600, "start", sid="s2"), "detail": "fatigue_start=10"}]
    assert ss.status(e2, 700_000, B).fatigue_start == 10.0


def test_bad_start_details_are_ignored():
    assert [ss.parse_fatigue_start(d) for d in (None, "", "fatigue_start=abc", "fatigue_start=150",
                                                "other=1; fatigue_start=20")] == [None, None, None, None, 20.0]


def test_device_lock_and_rejections_come_from_events():
    e = [ev(0, "start"),
         {**ev(1, ss.DEVICE_LOCK), "detail": ss.device_detail("pico01")},
         {**ev(2, ss.DEVICE_LOCK), "detail": ss.device_detail("late")},        # a second lock never wins
         {**ev(3, ss.DEVICE_REJECTED), "detail": ss.device_detail("fake_pico_SYNTHETIC")},
         {**ev(4, ss.DEVICE_REJECTED), "detail": ss.device_detail("fake_pico_SYNTHETIC")}]
    st = ss.status(e, (B + 10) * 1000, B)
    assert st.device == "pico01" and st.rejected_devices == ["fake_pico_SYNTHETIC"]
    assert st.state == ss.RECORDING and st.time_on_task_s == 10          # device events don't affect state
