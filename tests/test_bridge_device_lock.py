"""Tests for the one-device-per-session lock in the MQTT bridge (no broker, no database)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config, session_state as ss  # noqa: E402
from app.acquisition import mqtt_bridge as mb  # noqa: E402


class FakeSender:
    def __init__(self):
        self.rows = []

    def row(self, table, symbols, columns, at):
        self.rows.append((table, symbols["device"], columns["value"]))


def msg(device, n=5, topic=config.TOPIC_ECG):
    body = {"device": device, "channel": "ecg", "t0_utc_ms": 1_000, "dt_ms": 4, "samples": list(range(n))}
    return SimpleNamespace(topic=topic, payload=json.dumps(body).encode())


def make(monkeypatch, tmp_path, device=None):
    events = []
    monkeypatch.setattr(mb.db, "insert_event", lambda t, sid, ev, detail="": events.append((sid, ev, detail)))
    monkeypatch.setattr(mb, "ARCHIVE_DIR", tmp_path)
    b = mb.Bridge(FakeSender())
    b.status = ss.Status(state=ss.RECORDING, session_id="s1", device=device)
    return b, events


def test_first_device_is_locked_and_others_dropped(monkeypatch, tmp_path):
    b, events = make(monkeypatch, tmp_path)
    b.on_message(None, None, msg("pico01"))
    b.on_message(None, None, msg("fake_pico_SYNTHETIC"))
    b.on_message(None, None, msg("fake_pico_SYNTHETIC"))
    b.on_message(None, None, msg("pico01", topic=config.TOPIC_GSR))   # same device, other channel: kept
    assert {d for _, d, _ in b.sender.rows} == {"pico01"} and len(b.sender.rows) == 10
    assert b.rejected == 10
    assert events == [("s1", ss.DEVICE_LOCK, "device=pico01"),
                      ("s1", ss.DEVICE_REJECTED, "device=fake_pico_SYNTHETIC")]   # reported once


def test_lock_from_questdb_survives_a_bridge_restart(monkeypatch, tmp_path):
    b, events = make(monkeypatch, tmp_path, device="pico01")   # lock already in session_events
    b.on_message(None, None, msg("fake_pico_SYNTHETIC"))       # arrives first after the restart
    b.on_message(None, None, msg("pico01"))
    assert {d for _, d, _ in b.sender.rows} == {"pico01"}
    assert [e[1] for e in events] == [ss.DEVICE_REJECTED]        # no new lock written


def test_a_new_session_locks_afresh(monkeypatch, tmp_path):
    b, events = make(monkeypatch, tmp_path)
    b.on_message(None, None, msg("pico01"))
    b.status = ss.Status(state=ss.BASELINE, session_id="s2")
    b.on_message(None, None, msg("fake_pico_SYNTHETIC"))        # first in s2 -> s2's device
    assert events[-1] == ("s2", ss.DEVICE_LOCK, "device=fake_pico_SYNTHETIC")


def test_nothing_is_locked_outside_baseline_or_recording(monkeypatch, tmp_path):
    b, events = make(monkeypatch, tmp_path)
    b.status = ss.Status(state=ss.BREAK, session_id="s1")
    b.on_message(None, None, msg("fake_pico_SYNTHETIC"))
    assert events == [] and b.sender.rows == [] and b.dropped == 5
