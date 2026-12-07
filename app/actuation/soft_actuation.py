"""Soft actuation: a chime on the laptop plus a dashboard alert when a break is due or load is high.

Run: python -m app.actuation.soft_actuation   (app.main starts it)
"""

from __future__ import annotations

import io
import logging
import shutil
import signal
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from app import config
from app import session_state as ss
from app.processing import break_logic as bl
from app.storage import questdb as db

log = logging.getLogger("soft_actuation")
CHECK_EVERY_S = 5
FATIGUE, BREAK_DUE, DISMISSED = "fatigue_alert", "break_due_alert", "alert_dismissed"
TONE_RATE_HZ = 22_050


# --- pure logic (unit-tested) ----------------------------------------------------
def should_alert(condition: bool, last_alert_ms: int | None, last_break_end_ms: int | None,
                 now_ms: int, repeat_ms: int) -> bool:
    if not condition:
        return False
    refs = [x for x in (last_alert_ms, last_break_end_ms) if x is not None]
    return not refs or now_ms - max(refs) >= repeat_ms


def decide(st: ss.Status, now_ms: int, fatigue: float | None, loads: list[float],
           history: list[dict], threshold: float, repeat_ms: int) -> list[dict]:
    """Alerts to raise now (0, 1 or 2 rows) for the current session."""
    if st.state != ss.RECORDING:
        return []
    last = {k: max((h["ts_ms"] for h in history if h["kind"] == k), default=None) for k in (FATIGUE, BREAK_DUE)}
    closed = [e for _, e in st.breaks if e is not None]
    last_break_end = closed[-1] if closed else None
    out = []
    if should_alert(fatigue is not None and fatigue > threshold, last[FATIGUE], last_break_end, now_ms, repeat_ms):
        out.append({"kind": FATIGUE, "value": fatigue,
                    "message": f"Your fatigue is {fatigue:.0f}/100. Take a break now."})
    rec = bl.break_due(st, now_ms, fatigue, loads)
    if should_alert(bool(rec and rec["due"]), last[BREAK_DUE], last_break_end, now_ms, repeat_ms):
        out.append({"kind": BREAK_DUE, "value": rec["interval_min"],
                    # minutes actually studied, not the interval (which can be 0 at high fatigue)
                    "message": (f"It's time for your recommended break: you've studied for "
                                f"{rec['minutes_since_break']:.0f} min since your last break. "
                                f"Take about {rec['break_length_min']} minutes off.")})
    return out


def tone_wav() -> bytes:
    """A soft two-note chime (880 Hz then 660 Hz, 0.35 s each) with fade in/out
    so it doesn't click; amplitude 0.3 of full scale (moderate volume)."""
    def note(freq, dur):
        t = np.arange(int(TONE_RATE_HZ * dur)) / TONE_RATE_HZ
        env = np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.12))   # 20 ms attack, 120 ms release
        return 0.3 * env * np.sin(2 * np.pi * freq * t)
    x = np.concatenate([note(880, 0.35), note(660, 0.35)])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TONE_RATE_HZ)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return buf.getvalue()


# --- service -------------------------------------------------------------------
class Player:
    def __init__(self, enabled: bool):
        self.cmd = shutil.which("afplay") if enabled else None
        self.path = Path(tempfile.gettempdir()) / "siot_break_chime.wav"   # synthetic tone, no personal data
        if self.cmd:
            self.path.write_bytes(tone_wav())
        log.info("sound %s", f"on ({self.cmd})" if self.cmd else "off (muted, or afplay not available)")

    def play(self) -> bool:
        if not self.cmd:
            return False
        subprocess.Popen([self.cmd, str(self.path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True   # non-blocking: the loop never waits for the sound


def step(player: Player) -> None:
    t = int(time.time() * 1000)
    st = ss.status(db.fetch_events(), t, config.BASELINE_S)
    if st.state != ss.RECORDING:
        return
    preds = db.fetch_predictions(st.session_id, t - 5 * 60_000)
    fatigue = next((p["fatigue"] for p in reversed(preds) if p["fatigue"] is not None), None)
    loads = [p["cognitive_load"] for p in preds if p["cognitive_load"] is not None]
    alerts = decide(st, t, fatigue, loads, db.fetch_actuation(st.session_id),
                    config.FATIGUE_ALERT_THRESHOLD, int(config.ALERT_REPEAT_MIN * 60_000))
    if not alerts:
        return
    sound = player.play()                     # one chime even if both alerts fire
    for a in alerts:
        db.insert_actuation(t, {"session_id": st.session_id, "sound": sound, **a})
        log.info("%s: %s (sound %s)", a["kind"], a["message"], sound)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    running = [True]
    signal.signal(signal.SIGINT, lambda *_: running.__setitem__(0, False))
    signal.signal(signal.SIGTERM, lambda *_: running.__setitem__(0, False))
    db.setup_tables()
    player = Player(config.ACTUATION_SOUND)
    log.info("fatigue threshold %.0f, repeat every %.0f min", config.FATIGUE_ALERT_THRESHOLD, config.ALERT_REPEAT_MIN)
    while running[0]:
        try:
            step(player)
        except Exception as e:   # DB restart etc.: log and keep going
            log.warning("actuation step failed: %s", e)
        for _ in range(CHECK_EVERY_S * 10):
            if not running[0]:
                break
            time.sleep(0.1)
    log.info("stopped cleanly")


if __name__ == "__main__":
    main()
