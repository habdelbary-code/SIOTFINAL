"""Tests for the session recorder's fatigue ratings (no hardware)."""

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.tools import session_recorder as sr  # noqa: E402


def make(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sr, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(sr, "PROTOCOL", (sr.Phase("1-back", 0.2, "low", tlx_after=True),
                                         sr.Phase("rest_1", 0.2, "rest")))
    monkeypatch.setattr(sr, "beep", lambda: None)
    rec = sr.SessionRecorder()
    rec.stream_ok = lambda s: True                              # pretend the Pico is streaming
    rec.ecg_q = {"ok": True, "hr_bpm": 70.0, "reason": ""}
    rec._last_q_mono = time.monotonic() + 3600                  # skip live ECG checks in tick()
    return rec


def test_start_needs_fatigue_and_blocks_record_it(tmp_path, monkeypatch):
    rec = make(tmp_path, monkeypatch)
    env = sorted(sr.ENVIRONMENTS)[0]
    assert "tired" in rec.start(env, 1, None)                   # refused without a start rating
    assert rec.start(env, 1, 25).startswith("Recording to")
    time.sleep(0.3)
    rec.tick()
    assert rec.status == "tlx"
    full = {k: 50 for k in sr.TLX_KEYS}
    assert "including mental fatigue" in rec.submit_tlx(full)   # fatigue missing -> refused
    assert rec.submit_tlx({**full, sr.FATIGUE_KEY: 40}).startswith("Saved")
    rec.stop()

    d = next((tmp_path / "sessions").iterdir())
    rows = list(csv.DictReader(open(d / "tlx.csv")))
    assert rows[0][sr.FATIGUE_KEY] == "40" and 0 < float(rows[0]["minutes_since_start_excl_tlx"]) < 1
    meta = json.loads((d / "meta.json").read_text())
    assert meta["fatigue_at_start"] == 25 and meta["fatigue_question"] == sr.FATIGUE_QUESTION
    assert any("fatigue_at_start" in r["event"] for r in csv.DictReader(open(d / "events.csv")))


def test_fatigue_fit_reads_what_the_recorder_writes(tmp_path, monkeypatch):
    test_start_needs_fatigue_and_blocks_record_it(tmp_path, monkeypatch)
    sys.path.insert(0, str(ROOT / "analysis"))
    import fit_fatigue_lr as ff
    monkeypatch.setattr(ff, "SESSIONS_DIR", tmp_path / "sessions")
    rows = ff.load_nback_periods()
    assert [(r["period"], r["mental_fatigue"]) for r in rows] == [("start", 25.0), ("1-back", 40.0)]
    assert rows[0]["time_on_task_min"] == 0 and 0 < rows[1]["time_on_task_min"] < 1
    assert not any(r["usable"] for r in rows)          # kept out of the RMSSD comparison
