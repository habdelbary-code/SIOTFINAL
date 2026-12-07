"""Recommend the next break from a lookup table of fatigue, cognitive load and time since the last break."""

from __future__ import annotations

import json
from pathlib import Path

from app import config

RECENT_LOADS = 12         # ~2 min of 10 s readings: one noisy value can't change the band
BANDS = ("low", "moderate", "high")
_SLOPE_CACHE: dict = {}


def fatigue_slope(path: Path = config.FATIGUE_MODEL_PATH) -> float:
    """Fatigue rise per minute on task from the live model file (re-read if it changes)."""
    mtime = path.stat().st_mtime
    if _SLOPE_CACHE.get("mtime") != mtime:
        m = json.loads(path.read_text(encoding="utf-8"))
        _SLOPE_CACHE.update(mtime=mtime, slope=float(m["coefficients"]["time_on_task_min"]))
    return _SLOPE_CACHE["slope"]


def load_band(load: float | None) -> str:
    """'low' (< 20) / 'moderate' (20-50) / 'high' (> 50); unknown load -> 'low'."""
    if load is None or load < config.BREAK_LOAD_LOW_BELOW:
        return "low"
    return "moderate" if load <= config.BREAK_LOAD_HIGH_ABOVE else "high"


def recent_load(loads: list[float | None]) -> float | None:
    """Median of the most recent readings (None if there are none)."""
    recent = sorted(x for x in loads[-RECENT_LOADS:] if x is not None)
    if not recent:
        return None
    mid = len(recent) // 2
    return recent[mid] if len(recent) % 2 else (recent[mid - 1] + recent[mid]) / 2


def table_row(fatigue: float) -> int:
    """The table row at or below this fatigue (fatigue clipped to the table's range)."""
    rows = sorted(config.BREAK_TABLE)
    f = min(max(fatigue, rows[0]), rows[-1])
    return max(r for r in rows if r <= f)


def work_interval(fatigue_block_start: float, band: str) -> float:
    """Minutes of study before the next break (the 2D lookup)."""
    return float(config.BREAK_TABLE[table_row(fatigue_block_start)][BANDS.index(band)])


def break_length(fatigue_block_start: float) -> int:
    return config.BREAK_TABLE[table_row(fatigue_block_start)][3]


def recommend(minutes_since_break: float, fatigue: float | None, band: str, slope: float) -> dict:
    """Next-break recommendation.

    minutes_since_break: time on task since the last break ended (or since the baseline)
    fatigue:             current fatigue estimate 0-100 (None = unknown -> treated as 0)
    band:                'low' / 'moderate' / 'high' recent cognitive load
    slope:               fatigue rise per minute on task (fatigue_slope())
    Returns interval_min, due_in_min (>= 0), due, minutes_since_break, load_band,
    fatigue_block_start, table_row and break_length_min."""
    f_now = 0.0 if fatigue is None else float(fatigue)
    f_block = max(0.0, f_now - slope * minutes_since_break)
    interval = work_interval(f_block, band)
    due_in = max(0.0, interval - minutes_since_break)
    return {"interval_min": interval, "due_in_min": due_in, "due": due_in <= 0,
            "minutes_since_break": float(minutes_since_break), "load_band": band,
            "fatigue_block_start": f_block, "table_row": table_row(f_block),
            "break_length_min": break_length(f_block)}


def break_table() -> dict:
    """{fatigue row: {'low': min, 'moderate': min, 'high': min, 'break': min}}."""
    return {f: {**dict(zip(BANDS, v[:3])), "break": v[3]} for f, v in sorted(config.BREAK_TABLE.items())}


# --- shared by the dashboard and the soft-actuation service ---------------------------
def minutes_since_break(st, now_ms: int) -> float | None:
    """Time ON TASK since the last break ended (or since the baseline); None unless
    recording. Feedback check-ins don't count (fatigue doesn't rise during them, so
    counting them would misplace the block-start fatigue). `st` is a session_state.Status."""
    if st.state != "recording":
        return None
    closed = [b for b in st.breaks if b[1] is not None]
    if not closed:
        return st.time_on_task_s / 60
    start = closed[-1][1]
    paused = sum(max(0, min(now_ms, e if e is not None else now_ms) - max(start, s))
                 for s, e in getattr(st, "checkins", []))
    return (now_ms - start - paused) / 60_000


def break_due(st, now_ms: int, fatigue: float | None, loads: list[float | None]) -> dict | None:
    """recommend() for the current session, or None when not recording."""
    since = minutes_since_break(st, now_ms)
    if since is None:
        return None
    return recommend(since, fatigue, load_band(recent_load(loads)), fatigue_slope())
