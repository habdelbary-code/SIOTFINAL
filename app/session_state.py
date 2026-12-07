"""Session state machine derived from the session_events table (pure functions)."""

from __future__ import annotations

from dataclasses import dataclass, field

IDLE, BASELINE, RECORDING, BREAK, STOPPED = "idle", "baseline", "recording", "break", "stopped"
CHECKIN = "checkin"
STORE_STATES = (BASELINE, RECORDING)   # raw samples are stored only in these (breaks drop them)


@dataclass
class Status:
    state: str = IDLE
    session_id: str | None = None
    start_ms: int | None = None
    baseline_end_ms: int | None = None
    stop_ms: int | None = None
    breaks: list[tuple[int, int | None]] = field(default_factory=list)   # (start, end or None)
    checkins: list[tuple[int, int | None]] = field(default_factory=list)  # feedback-form pauses
    time_on_task_s: float = 0.0
    baseline_remaining_s: float = 0.0
    fatigue_start: float | None = None   # start rating (0-100) from the 'start' event; None if not given
    device: str | None = None            # the one device this session accepts (first device_lock event)
    rejected_devices: list[str] = field(default_factory=list)   # other devices seen and dropped

    def in_break(self, t_ms: int) -> bool:
        return any(a <= t_ms < (b if b is not None else 2 ** 62) for a, b in self.breaks)

    def in_checkin(self, t_ms: int) -> bool:
        return any(a <= t_ms < (b if b is not None else 2 ** 62) for a, b in self.checkins)

    @property
    def pauses(self) -> list[tuple[int, int | None]]:
        return self.breaks + self.checkins

    def recorded_overlap_ok(self, a_ms: int, b_ms: int) -> bool:
        """True if [a, b) lies after the baseline and touches no break."""
        if self.baseline_end_ms is None or a_ms < self.baseline_end_ms:
            return False
        return not any(a_ms < (e if e is not None else 2 ** 62) and s < b_ms for s, e in self.pauses)


FATIGUE_START_KEY = "fatigue_start"   # 'start' event detail, e.g. "fatigue_start=25"

# One device per session (app/acquisition/mqtt_bridge.py): the lock is stored so a restart keeps it.
DEVICE_LOCK, DEVICE_REJECTED = "device_lock", "device_rejected"


def device_detail(device: str) -> str:
    return f"device={device}"


def parse_device(detail: str | None) -> str | None:
    key, _, val = (detail or "").partition("=")
    return val if key == "device" and val else None


def start_detail(fatigue_start: float) -> str:
    """The 'start' event detail string written by the dashboard."""
    return f"{FATIGUE_START_KEY}={float(fatigue_start):g}"


def parse_fatigue_start(detail: str | None) -> float | None:
    """Start rating from a 'start' event detail; None if absent or not a 0-100 number."""
    for part in (detail or "").replace(",", ";").split(";"):
        key, _, val = part.strip().partition("=")
        if key == FATIGUE_START_KEY:
            try:
                v = float(val)
            except ValueError:
                return None
            return v if 0 <= v <= 100 else None
    return None


def status(events: list[dict], now_ms: int, baseline_s: float) -> Status:
    """events: dicts with ts_ms (int), session_id, event; any order, any sessions.
    Only the most recent session (latest 'start') counts."""
    starts = [e for e in events if e["event"] == "start"]
    if not starts:
        return Status()
    sid = max(starts, key=lambda e: e["ts_ms"])["session_id"]
    ev = sorted((e for e in events if e["session_id"] == sid), key=lambda e: e["ts_ms"])
    st = Status(session_id=sid)
    start_ev = next(e for e in ev if e["event"] == "start")
    st.start_ms = start_ev["ts_ms"]
    st.fatigue_start = parse_fatigue_start(start_ev.get("detail"))
    for e in ev:
        dev = parse_device(e.get("detail"))
        if e["event"] == DEVICE_LOCK and dev and st.device is None:
            st.device = dev                       # the first lock wins
        elif e["event"] == DEVICE_REJECTED and dev and dev not in st.rejected_devices:
            st.rejected_devices.append(dev)
    st.rejected_devices = [d for d in st.rejected_devices if d != st.device]
    st.baseline_end_ms = st.start_ms + int(baseline_s * 1000)
    stop = next((e["ts_ms"] for e in ev if e["event"] == "stop"), None)
    st.stop_ms = stop
    end_ms = min(now_ms, stop) if stop is not None else now_ms

    # Breaks and check-ins: only after the baseline and before the stop; one pause
    # at a time; repeated presses ignored.
    open_at, open_kind = None, None
    for e in ev:
        t = e["ts_ms"]
        if stop is not None and t >= stop:
            break
        kind, _, edge = e["event"].partition("_")
        if kind not in ("break", "checkin"):
            continue
        if edge == "start" and open_at is None and t >= st.baseline_end_ms:
            open_at, open_kind = t, kind
        elif edge == "end" and open_at is not None and kind == open_kind:
            (st.breaks if kind == "break" else st.checkins).append((open_at, t))
            open_at = None
    if open_at is not None:                 # a stop closes an open pause
        (st.breaks if open_kind == "break" else st.checkins).append((open_at, stop))

    if stop is not None and now_ms >= stop:
        st.state = STOPPED
    elif now_ms < st.baseline_end_ms:
        st.state = BASELINE
        st.baseline_remaining_s = (st.baseline_end_ms - now_ms) / 1000
    elif st.in_break(now_ms):
        st.state = BREAK
    elif st.in_checkin(now_ms):
        st.state = CHECKIN
    else:
        st.state = RECORDING

    if end_ms > st.baseline_end_ms:
        on_break = sum(max(0, min(end_ms, b if b is not None else end_ms) - max(st.baseline_end_ms, a))
                       for a, b in st.pauses)
        st.time_on_task_s = (end_ms - st.baseline_end_ms - on_break) / 1000
    return st
