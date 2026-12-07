"""Tests for soft actuation alert timing and the synthetic tone (no sound played)."""

import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import session_state as ss  # noqa: E402
from app.actuation import soft_actuation as sa  # noqa: E402

MIN = 60_000
REPEAT = 10 * MIN


def rec(tot_min=5.0, breaks=()):
    st = ss.Status(state=ss.RECORDING, session_id="s", breaks=list(breaks))
    st.time_on_task_s = tot_min * 60
    return st


def test_should_alert_first_time_then_every_repeat_and_after_break():
    assert sa.should_alert(True, None, None, 0, REPEAT)                  # first crossing: immediately
    assert not sa.should_alert(True, 0, None, 5 * MIN, REPEAT)           # 5 min later: wait
    assert sa.should_alert(True, 0, None, 10 * MIN, REPEAT)              # 10 min later: remind
    assert not sa.should_alert(True, 0, 8 * MIN, 12 * MIN, REPEAT)       # break ended 4 min ago: wait
    assert not sa.should_alert(False, None, None, 0, REPEAT)


def test_fatigue_alert_only_above_threshold_and_only_while_recording():
    hist = []
    assert sa.decide(rec(), 0, 69.9, [], hist, 70, REPEAT) == []
    a = sa.decide(rec(), 0, 72.4, [], hist, 70, REPEAT)
    assert [x["kind"] for x in a] == [sa.FATIGUE] and "72/100" in a[0]["message"]
    on_break = ss.Status(state=ss.BREAK, session_id="s")
    assert sa.decide(on_break, 0, 95, [], hist, 70, REPEAT) == []


def test_break_due_alert_and_both_at_once():
    # 60 min of study, fatigue 10 -> 50 min interval passed -> break due
    a = sa.decide(rec(tot_min=60), 0, 10, [], [], 70, REPEAT)
    assert [x["kind"] for x in a] == [sa.BREAK_DUE]
    both = sa.decide(rec(tot_min=60), 0, 80, [], [], 70, REPEAT)
    assert {x["kind"] for x in both} == {sa.FATIGUE, sa.BREAK_DUE}
    hist = [{"kind": sa.BREAK_DUE, "ts_ms": 0}]                          # already alerted: no repeat yet
    assert sa.decide(rec(tot_min=60), 3 * MIN, 10, [], hist, 70, REPEAT) == []


def test_tone_is_a_short_valid_wav():
    with wave.open(io.BytesIO(sa.tone_wav())) as w:
        dur = w.getnframes() / w.getframerate()
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and 0.5 < dur < 1.0


def test_break_message_states_minutes_studied_not_the_interval():
    from app import session_state as ss
    B = 180
    st = ss.status([{"ts_ms": 0, "session_id": "s", "event": "start"}], (B + 55 * 60) * 1000, B)
    msgs = {a["kind"]: a["message"] for a in sa.decide(st, (B + 55 * 60) * 1000, 80.0, [], [], 70, 600_000)}
    assert "studied for 55 min" in msgs[sa.BREAK_DUE] and "for 0 min" not in msgs[sa.BREAK_DUE]
    assert "Take about 5 minutes off" in msgs[sa.BREAK_DUE]          # block began at row 0: 50 min, 5 min off
