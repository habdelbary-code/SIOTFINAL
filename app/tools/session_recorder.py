"""Guided n-back data-collection sessions (ECG + GSR + NASA-RTLX).

Run: python app/tools/session_recorder.py
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import ssl
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt
from dash import Dash, Input, Output, State, dcc, html, no_update

REPO_ROOT = Path(__file__).resolve().parents[2]
SESSIONS_DIR = REPO_ROOT / "data" / "raw" / "sessions"
sys.path.insert(0, str(REPO_ROOT))
from app.processing import hrv  # noqa: E402  (Pan-Tompkins based ECG quality gate)
from app.processing.feedback import TLX_KEYS, TLX_SCALES, rtlx_score  # noqa: E402,F401  (shared labels)

# Live ECG quality gate: the last ECG_QUALITY_WINDOW_S of ECG is checked for a plausible
# heartbeat (hrv.ecg_quality) every second. Passes 80% of 8 s windows of good ECG and
# 0-2% of bad ECG (sessions 1-4).
ECG_FS_HZ = 250
ECG_QUALITY_WINDOW_S = 8
ECG_QUALITY_EVERY_S = 1.0
# ~20% of good-ECG windows still fail on movement artefacts, so only log a
# loss (and beep) after this long of continuous failure while recording.
ECG_QUALITY_GRACE_S = 5.0


# ----------------------------------------------------------------------
# Protocol [L-DATA] (adapted from [CL25]). Step 1 "connect sensors, confirm
# recording" is the pre-start check: Start is refused until both streams
# are live.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Phase:
    name: str
    duration_s: int
    label: str          # regression label: rest / low / medium / high load
    tlx_after: bool = False


# 1 min per task and rest (shortened from the logbook's 3/2 min);
# meta.json stores the timings used. 60 s is short for RMSSD; ultra-short (<5 min) RMSSD
# validity: [HRV17][HRV21].
PROTOCOL: tuple[Phase, ...] = (
    Phase("calibration", 120, "calibration"),
    Phase("baseline", 60, "rest"),
    Phase("1-back", 60, "low", tlx_after=True),
    Phase("rest_1", 60, "rest"),
    Phase("2-back", 60, "medium", tlx_after=True),
    Phase("rest_2", 60, "rest"),
    Phase("3-back", 60, "high", tlx_after=True),
)

ENVIRONMENTS = ("quiet", "moderate", "busy")  # 3 environments x 4 sessions [L-DATA]

# TLX scales and rtlx_score are imported from app/processing/feedback.py (one definition for
# training labels and dashboard feedback); meta.json records the scales used. Sessions recorded
# before 2026-11-15 stored all 6 subscales and are rescored from these 4 in analysis.

# Mental fatigue, asked before Start and after every block. "Right now" rather than the field
# recorder's "over the last 5 minutes" because blocks last 1 min. Start ratings vary between
# sessions, which lets the fatigue model separate starting fatigue from time on task.
FATIGUE_KEY = "mental_fatigue"
FATIGUE_QUESTION = "Mental fatigue right now"
FATIGUE_ANCHORS = ("None", "Extreme")

TOPICS = {"pico/ecg": "ecg", "pico/gsr": "gsr"}

# The Pico publishes GSR once per second and ECG every 200 ms
# (MicropicoProject/main.py), so 3 s without a message means the stream has
# genuinely stalled rather than just being between batches.
STREAM_TIMEOUT_S = 3.0

# macOS built-in alert sound, played with the built-in `afplay` tool.
BEEP_SOUND = "/System/Library/Sounds/Glass.aiff"


def utc_ms_now() -> int:
    return time.time_ns() // 1_000_000


def utc_iso(ms: int) -> str:
    return (datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"))


def label_at(boundaries_ms: list[int], labels: list[str], t_ms: int) -> str:
    """Label in force at time t_ms, given sorted phase-start times."""
    i = bisect.bisect_right(boundaries_ms, t_ms) - 1
    return labels[i] if i >= 0 else "pre_start"


def beep() -> None:
    # Non-blocking so the phase timer never waits on audio.
    try:
        subprocess.Popen(["afplay", BEEP_SOUND],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        print("\a", end="", flush=True)


# ----------------------------------------------------------------------
# Recorder state machine: idle -> running <-> tlx -> done
# Touched by three threads (MQTT, phase ticker, Dash callbacks), so every
# public method takes the lock.
# ----------------------------------------------------------------------
class SessionRecorder:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.status = "idle"
        self.last_msg_mono: dict[str, float | None] = {"ecg": None, "gsr": None}
        self.stream_lost = {"ecg": False, "gsr": False}
        self.devices: set[str] = set()
        self.warning = ""
        self.ecg_buf: deque = deque(maxlen=ECG_QUALITY_WINDOW_S * ECG_FS_HZ)
        self.ecg_q = {"ok": False, "hr_bpm": None, "reason": "no data yet"}
        self._last_q_mono = 0.0
        self._ecg_bad_since: float | None = None
        self._ecg_q_lost = False
        self._reset_session()

    def _reset_session(self) -> None:
        self.session_dir: Path | None = None
        self.files: dict = {}
        self.writers: dict = {}
        self.phase_idx = -1
        self.phase_start_mono = 0.0
        self.bound_ms: list[int] = []
        self.bound_labels: list[str] = []
        self.counts = {"ecg": 0, "gsr": 0}
        self.start_utc_ms: int | None = None
        self.env: str | None = None
        self.session_no: int | None = None
        self.completed = False
        self.fatigue_start: float | None = None
        self.start_mono = 0.0
        self.tlx_pause_s = 0.0           # questionnaire time so far (excluded from time on task)
        self._tlx_start_mono: float | None = None
        self._minutes_at_block_end: float | None = None

    @property
    def recording(self) -> bool:
        return self.status in ("running", "tlx")

    # --- stream health ------------------------------------------------
    def stream_age_s(self, stream: str) -> float | None:
        t = self.last_msg_mono[stream]
        return None if t is None else time.monotonic() - t

    def stream_ok(self, stream: str) -> bool:
        age = self.stream_age_s(stream)
        return age is not None and age < STREAM_TIMEOUT_S

    # --- file helpers (call with lock held) -----------------------------
    def _log(self, event: str, detail: str = "") -> None:
        t = utc_ms_now()
        self.writers["events"].writerow([t, utc_iso(t), event, detail])
        self.files["events"].flush()

    def _add_boundary(self, t_ms: int, label: str) -> None:
        self.bound_ms.append(t_ms)
        self.bound_labels.append(label)

    def _enter_phase(self, i: int, t_ms: int | None = None) -> None:
        self.phase_idx = i
        ph = PROTOCOL[i]
        self.phase_start_mono = time.monotonic()
        self._add_boundary(t_ms or utc_ms_now(), ph.label)
        self._log("phase_start", ph.name)
        beep()

    def _next_phase(self) -> None:
        if self.phase_idx + 1 < len(PROTOCOL):
            self._enter_phase(self.phase_idx + 1)
        else:
            self._finish(completed=True)

    def _finish(self, completed: bool) -> None:
        self.completed = completed
        self._log("session_end", "completed" if completed else "stopped_early")
        end_ms = utc_ms_now()
        meta = {
            "session_id": self.session_dir.name,
            "environment": self.env,
            "session_number": self.session_no,
            "start_utc": utc_iso(self.start_utc_ms),
            "end_utc": utc_iso(end_ms),
            "completed": completed,
            "protocol": [asdict(p) for p in PROTOCOL],
            "devices": sorted(self.devices),
            "sample_counts": self.counts,
            "tlx_scales": list(TLX_KEYS),  # rtlx = unweighted mean of exactly these
            "fatigue_at_start": self.fatigue_start,
            "fatigue_question": FATIGUE_QUESTION,
            "fatigue_time_note": ("tlx.csv minutes_since_start_excl_tlx = minutes from Start to the end of "
                                  "the rated block, questionnaire pauses excluded (calibration and rests included)"),
            "adc_units": "raw Pico read_u16 counts (0-65535), unconverted",
            "timestamp_note": ("utc_ms = Pico sample time (t0_utc_ms + i*dt_ms, NTP-synced Pico "
                               "clock); recv_utc_ms = laptop receive time; labels assigned by "
                               "comparing utc_ms with laptop phase times in events.csv"),
            "synthetic": False,
        }
        with open(self.session_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        for f in self.files.values():
            f.close()
        self.files, self.writers = {}, {}
        self.status = "done"
        beep()

    # --- public actions -----------------------------------------------
    def start(self, env: str | None, session_no: int | None, fatigue_start: float | None = None) -> str:
        with self.lock:
            if self.recording:
                return "Already recording."
            if env not in ENVIRONMENTS:
                return "Choose an environment first."
            if not session_no or session_no < 1:
                return "Enter a session number (1 or more)."
            if fatigue_start is None:
                return "Rate how mentally tired you are right now before starting."
            missing = [s.upper() for s in ("ecg", "gsr") if not self.stream_ok(s)]
            if missing:
                return (f"Not started: no live {' or '.join(missing)} data. Check the Pico is "
                        "powered and connected, and the lights are green (protocol step 1).")
            if not self.ecg_q["ok"]:
                return (f"Not started: ECG data is arriving but shows no usable heartbeat "
                        f"({self.ecg_q['reason']}). Check electrode contact and leads, wait for "
                        "the ECG light to show a heart rate, then try again.")

            self._reset_session()
            start_ms = utc_ms_now()
            stamp = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            d = SESSIONS_DIR / f"{stamp}_{env}_s{session_no:02d}"
            try:
                # exist_ok=False: never append to or overwrite an earlier session.
                d.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                return f"{d.name} already exists; wait a second and try again."

            headers = {
                "ecg": ["utc_ms", "recv_utc_ms", "adc_counts", "label"],
                "gsr": ["utc_ms", "recv_utc_ms", "adc_counts", "label"],
                "events": ["utc_ms", "utc_iso", "event", "detail"],
                "tlx": ["utc_ms", "utc_iso", "task", "label", *TLX_KEYS, "rtlx", FATIGUE_KEY,
                        "minutes_since_start_excl_tlx"],
            }
            for name, header in headers.items():
                f = open(d / f"{name}.csv", "w", newline="", encoding="utf-8")
                w = csv.writer(f)
                w.writerow(header)
                self.files[name], self.writers[name] = f, w

            self.session_dir, self.env, self.session_no = d, env, session_no
            self.start_utc_ms = start_ms
            self.fatigue_start = float(fatigue_start)
            self.start_mono = time.monotonic()
            self.stream_lost = {"ecg": False, "gsr": False}
            self._ecg_bad_since, self._ecg_q_lost = None, False
            self.warning = ""
            self.status = "running"
            self._log("session_start", f"environment={env} session={session_no}")
            self._log("ecg_quality_at_start", f"hr_bpm={self.ecg_q['hr_bpm']}")
            self._log("fatigue_at_start", f"{FATIGUE_KEY}={self.fatigue_start:g}")
            self._enter_phase(0, t_ms=start_ms)
            return f"Recording to {d.relative_to(REPO_ROOT)}"

    def stop(self) -> str:
        with self.lock:
            if not self.recording:
                return "Not recording."
            self._log("stop_button")
            self._finish(completed=False)
            return "Stopped early. Files saved and closed (meta.json marks it incomplete)."

    def submit_tlx(self, ratings: dict[str, float | None]) -> str:
        with self.lock:
            if self.status != "tlx":
                return "No questionnaire is due right now."
            if any(ratings.get(k) is None for k in (*TLX_KEYS, FATIGUE_KEY)):
                return f"Rate all {len(TLX_KEYS) + 1} scales (including mental fatigue) before submitting."
            ph = PROTOCOL[self.phase_idx]
            score = rtlx_score(ratings)
            t = utc_ms_now()
            self.writers["tlx"].writerow(
                [t, utc_iso(t), ph.name, ph.label, *(ratings[k] for k in TLX_KEYS), f"{score:.2f}",
                 ratings[FATIGUE_KEY], f"{self._minutes_at_block_end:.2f}"])
            self.files["tlx"].flush()
            if self._tlx_start_mono is not None:
                self.tlx_pause_s += time.monotonic() - self._tlx_start_mono
                self._tlx_start_mono = None
            self._log("tlx_submitted", f"{ph.name} rtlx={score:.1f} {FATIGUE_KEY}={ratings[FATIGUE_KEY]:g}")
            self.status = "running"
            self._next_phase()
            return f"Saved RTLX {score:.1f} for {ph.name}."

    def tick(self) -> None:
        """Called every 200 ms by the ticker thread: ECG quality, phase timing, stream watch."""
        with self.lock:
            now = time.monotonic()
            if now - self._last_q_mono >= ECG_QUALITY_EVERY_S:
                self._last_q_mono = now
                if self.stream_ok("ecg"):
                    self.ecg_q = hrv.ecg_quality(np.fromiter(self.ecg_buf, float), ECG_FS_HZ)
                else:
                    self.ecg_q = {"ok": False, "hr_bpm": None, "reason": "no ECG messages"}
                if self.recording:
                    self._watch_ecg_quality(now)
            if not self.recording:
                return
            for s in ("ecg", "gsr"):
                ok = self.stream_ok(s)
                if not ok and not self.stream_lost[s]:
                    self.stream_lost[s] = True
                    self._log(f"{s}_stream_lost")
                    self.warning = f"{s.upper()} stream lost at {utc_iso(utc_ms_now())} -- check the Pico."
                    beep()
                elif ok and self.stream_lost[s]:
                    self.stream_lost[s] = False
                    self._log(f"{s}_stream_restored")
                    self.warning = ""

            if self.status != "running":
                return
            ph = PROTOCOL[self.phase_idx]
            if time.monotonic() - self.phase_start_mono < ph.duration_s:
                return
            self._log("phase_end", ph.name)
            if ph.tlx_after:
                # Pause the protocol for the questionnaire; data keeps flowing,
                # labelled "tlx" so it can be dropped in analysis.
                self.status = "tlx"
                self._tlx_start_mono = time.monotonic()
                self._minutes_at_block_end = (self._tlx_start_mono - self.start_mono - self.tlx_pause_s) / 60
                self._add_boundary(utc_ms_now(), "tlx")
                self._log("tlx_start", ph.name)
                beep()
            else:
                self._next_phase()

    def _watch_ecg_quality(self, now: float) -> None:
        """Log ecg_quality_lost after ECG_QUALITY_GRACE_S of continuous failure,
        and ecg_quality_restored when it recovers (call with lock held)."""
        if self.ecg_q["ok"]:
            self._ecg_bad_since = None
            if self._ecg_q_lost:
                self._ecg_q_lost = False
                self._log("ecg_quality_restored", f"hr_bpm={self.ecg_q['hr_bpm']}")
                self.warning = ""
            return
        if self._ecg_bad_since is None:
            self._ecg_bad_since = now
        elif not self._ecg_q_lost and now - self._ecg_bad_since >= ECG_QUALITY_GRACE_S:
            self._ecg_q_lost = True
            self._log("ecg_quality_lost", self.ecg_q["reason"])
            self.warning = (f"ECG heartbeat lost ({self.ecg_q['reason']}) -- check electrodes. "
                            "Recording continues; this stretch is marked in events.csv.")
            beep()

    def on_message(self, topic: str, raw: bytes) -> None:
        stream = TOPICS.get(topic)
        if stream is None:
            return
        try:
            p = json.loads(raw.decode())
            t0, dt, samples = int(p["t0_utc_ms"]), int(p["dt_ms"]), p["samples"]
        except (ValueError, KeyError, TypeError) as e:
            # Skip, and don't echo the payload: it's biometric data.
            print(f"Skipped unparseable message on {topic}: {e}")
            return
        recv_ms = utc_ms_now()
        with self.lock:
            self.last_msg_mono[stream] = time.monotonic()
            if stream == "ecg":
                self.ecg_buf.extend(samples)  # rolling window for the quality gate
            if p.get("device"):
                self.devices.add(str(p["device"]))
            if not self.recording:
                return
            w = self.writers[stream]
            for i, c in enumerate(samples):
                t = t0 + i * dt
                if t < self.start_utc_ms:
                    continue  # batch began before Start was pressed
                w.writerow([t, recv_ms, int(c), label_at(self.bound_ms, self.bound_labels, t)])
                self.counts[stream] += 1
            self.files[stream].flush()  # durability over speed: sessions can't be re-run cheaply

    def snapshot(self) -> dict:
        with self.lock:
            ph = PROTOCOL[self.phase_idx] if self.phase_idx >= 0 else None
            remaining = None
            if self.status == "running" and ph:
                remaining = max(0.0, ph.duration_s - (time.monotonic() - self.phase_start_mono))
            return {
                "status": self.status, "phase_idx": self.phase_idx, "phase": ph,
                "remaining_s": remaining, "completed": self.completed,
                "streams": {s: (self.stream_ok(s), self.stream_age_s(s)) for s in ("ecg", "gsr")},
                "counts": dict(self.counts), "warning": self.warning,
                "ecg_q": dict(self.ecg_q),
                "session": self.session_dir.name if self.session_dir else None,
            }


# ----------------------------------------------------------------------
# MQTT (same TLS setup as app/acquisition/mqtt_bridge.py)
# ----------------------------------------------------------------------
# Mutual TLS: the broker requires a client certificate signed by the
# project CA. Present the laptop's certificate if it exists (hivemq/tls/clients/,
# gitignored); without it, this only works against a broker without mTLS.
def _client_cert(repo_root: Path) -> tuple[str | None, str | None]:
    c, k = repo_root / "hivemq" / "tls" / "clients" / "laptop.crt", repo_root / "hivemq" / "tls" / "clients" / "laptop.key"
    return (str(c), str(k)) if c.exists() and k.exists() else (None, None)


def start_mqtt(rec, host: str, port: int, ca: str,
               client_id: str = "laptop_session_recorder") -> mqtt.Client:
    """Subscribe `rec.on_message` to the Pico topics. Also used by
    continuous_recorder.py, which passes its own client_id."""
    def on_connect(client, userdata, flags, reason_code, properties=None):
        if reason_code == 0:
            print(f"MQTT connected to {host}:{port} (TLS)")
            for topic in TOPICS:
                client.subscribe(topic, qos=0)
        else:
            print(f"MQTT connect failed: {reason_code}")

    def on_disconnect(client, userdata, flags, reason_code, properties=None):
        print(f"MQTT disconnected ({reason_code}); retrying")

    # Unique client ID so this can run alongside mqtt_bridge.py / gsr_live_plot.py
    # without the broker kicking one of them off.
    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                         client_id=client_id)
    cert, key = _client_cert(REPO_ROOT)
    client.tls_set(ca_certs=ca, certfile=cert, keyfile=key, cert_reqs=ssl.CERT_REQUIRED,
                   tls_version=ssl.PROTOCOL_TLS_CLIENT)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = lambda c, u, msg: rec.on_message(msg.topic, msg.payload)
    client.reconnect_delay_set(min_delay=1, max_delay=10)
    client.connect_async(host, port, keepalive=60)
    client.loop_start()
    return client


# ----------------------------------------------------------------------
# Dash UI
# ----------------------------------------------------------------------
def fmt_mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def build_app(rec: SessionRecorder) -> Dash:
    app = Dash(__name__, title="Session recorder")
    box = {"border": "1px solid #ccc", "borderRadius": "8px", "padding": "12px", "marginBottom": "12px"}

    tlx_rows = []
    for key, title, lo, hi in TLX_SCALES:
        tlx_rows.append(html.Div([
            html.B(title),
            html.Div([html.Span(lo), html.Span(hi, style={"float": "right"})],
                     style={"fontSize": "12px", "color": "#666"}),
            # value=None: no pre-set handle, so every scale needs a deliberate
            # rating (a default of 50 would anchor the answer).
            dcc.Slider(id=f"tlx-{key}", min=0, max=100, step=5, value=None,
                       marks={0: "0", 50: "50", 100: "100"},
                       tooltip={"placement": "bottom", "always_visible": True}),
        ], style={"marginBottom": "14px"}))
    tlx_rows.append(html.Div([
        html.B(FATIGUE_QUESTION),
        html.Div([html.Span(FATIGUE_ANCHORS[0]), html.Span(FATIGUE_ANCHORS[1], style={"float": "right"})],
                 style={"fontSize": "12px", "color": "#666"}),
        dcc.Slider(id="tlx-fatigue", min=0, max=100, step=5, value=None,
                   marks={0: "0", 50: "50", 100: "100"},
                   tooltip={"placement": "bottom", "always_visible": True}),
    ], style={"marginBottom": "14px"}))

    app.layout = html.Div(style={"fontFamily": "sans-serif", "maxWidth": "760px", "margin": "20px auto"}, children=[
        html.H2("n-back session recorder"),
        html.Div(style=box, children=[
            html.Div([html.Span(id="ecg-light"), html.Span("   "), html.Span(id="gsr-light")]),
            html.Div(style={"marginTop": "10px", "display": "flex", "gap": "10px", "alignItems": "center"}, children=[
                dcc.Dropdown(id="env", options=list(ENVIRONMENTS), placeholder="Environment",
                             style={"width": "180px"}),
                dcc.Input(id="session-no", type="number", min=1, step=1, placeholder="Session #",
                          style={"width": "100px"}),
                html.Button("Start recording", id="start-btn",
                            style={"background": "#2e7d32", "color": "white", "padding": "8px 14px"}),
                dcc.ConfirmDialogProvider(
                    id="stop-confirm",
                    message="Stop recording now? The session will be saved but marked incomplete.",
                    children=html.Button("Stop recording", id="stop-btn",
                                         style={"background": "#c62828", "color": "white", "padding": "8px 14px"}),
                ),
            ]),
            html.Div(style={"marginTop": "12px"}, children=[
                html.B("Before starting: how mentally tired are you right now?"),
                html.Div([html.Span(FATIGUE_ANCHORS[0]), html.Span(FATIGUE_ANCHORS[1], style={"float": "right"})],
                         style={"fontSize": "12px", "color": "#666"}),
                dcc.Slider(id="fatigue-start", min=0, max=100, step=5, value=None,
                           marks={0: "0", 50: "50", 100: "100"},
                           tooltip={"placement": "bottom", "always_visible": True}),
            ]),
            html.Div(id="start-msg", style={"marginTop": "8px"}),
            html.Div(id="stop-msg"),
            html.Div(id="warn", style={"color": "#c62828", "fontWeight": "bold"}),
        ]),
        html.Div(style=box, children=[
            html.Div(id="phase-name", style={"fontSize": "22px", "fontWeight": "bold"}),
            html.Div(id="countdown", style={"fontSize": "56px", "fontFamily": "monospace"}),
            html.Ol(id="progress"),
            html.Div(id="session-info", style={"fontSize": "12px", "color": "#666"}),
        ]),
        html.Div(id="tlx-panel", style={**box, "display": "none"}, children=[
            html.H3(id="tlx-title"),
            *tlx_rows,
            html.Button("Submit ratings", id="tlx-submit", style={"padding": "8px 14px"}),
            html.Div(id="tlx-msg", style={"marginTop": "8px"}),
        ]),
        dcc.Interval(id="tick", interval=500),
    ])

    @app.callback(Output("start-msg", "children"), Input("start-btn", "n_clicks"),
                  State("env", "value"), State("session-no", "value"), State("fatigue-start", "value"),
                  prevent_initial_call=True)
    def on_start(_n, env, session_no, fatigue_start):
        return rec.start(env, int(session_no) if session_no else None, fatigue_start)

    @app.callback(Output("stop-msg", "children"), Input("stop-confirm", "submit_n_clicks"),
                  prevent_initial_call=True)
    def on_stop(_n):
        return rec.stop()

    form_ids = [f"tlx-{k}" for k in TLX_KEYS] + ["tlx-fatigue"]

    @app.callback(Output("tlx-msg", "children"), *[Output(i, "value") for i in form_ids],
                  Input("tlx-submit", "n_clicks"), *[State(i, "value") for i in form_ids],
                  prevent_initial_call=True)
    def on_tlx(_n, *values):
        msg = rec.submit_tlx(dict(zip((*TLX_KEYS, FATIGUE_KEY), values)))
        reset = msg.startswith("Saved")  # clear sliders only after a successful save
        return (msg, *([None] * len(form_ids) if reset else [no_update] * len(form_ids)))

    @app.callback(
        Output("ecg-light", "children"), Output("gsr-light", "children"),
        Output("phase-name", "children"), Output("countdown", "children"),
        Output("progress", "children"), Output("tlx-panel", "style"), Output("tlx-title", "children"),
        Output("start-btn", "disabled"), Output("stop-btn", "disabled"),
        Output("env", "disabled"), Output("session-no", "disabled"),
        Output("session-info", "children"), Output("warn", "children"),
        Input("tick", "n_intervals"),
    )
    def render(_n):
        s = rec.snapshot()

        def light(name):
            ok, age = s["streams"][name]
            txt = "no data yet" if age is None else f"last msg {age:.1f}s ago"
            color = "#2e7d32" if ok else "#c62828"
            if name == "ecg" and ok:
                q = s["ecg_q"]
                # Messages arriving is not enough: green only with a real heartbeat.
                if q["ok"]:
                    txt = f"heartbeat {q['hr_bpm']:.0f} bpm"
                else:
                    color, txt = "#ef6c00", f"no heartbeat: {q['reason']}"
            return [html.Span("● ", style={"color": color, "fontSize": "20px"}),
                    f"{name.upper()} ({txt})"]

        st, ph, idx = s["status"], s["phase"], s["phase_idx"]
        if st == "idle":
            title, clock = "Ready. Connect sensors; start when both lights are green.", "--:--"
        elif st == "running":
            title = f"Phase {idx + 1}/{len(PROTOCOL)}: {ph.name}  [{ph.label}]"
            clock = fmt_mmss(s["remaining_s"])
        elif st == "tlx":
            title, clock = f"Paused: rate the {ph.name} task below", "TLX"
        else:
            title = "Session complete." if s["completed"] else "Session stopped early."
            clock = "--:--"

        items = []
        for i, p in enumerate(PROTOCOL):
            done = i < idx or (st == "done" and i <= idx)
            current = i == idx and st in ("running", "tlx")
            style = {"fontWeight": "bold"} if current else ({"color": "#999"} if done else {})
            items.append(html.Li(f"{p.name} ({p.duration_s // 60} min, {p.label})"
                                 + ("  + RTLX" if p.tlx_after else ""), style=style))

        tlx_style = {"border": "2px solid #1565c0", "borderRadius": "8px", "padding": "12px",
                     "display": "block" if st == "tlx" else "none"}
        tlx_title = f"NASA-RTLX: {ph.name}" if st == "tlx" else ""
        recording = st in ("running", "tlx")
        info = ""
        if s["session"]:
            info = f"{s['session']}  |  ECG samples {s['counts']['ecg']}  |  GSR samples {s['counts']['gsr']}"
        return (light("ecg"), light("gsr"), title, clock, items, tlx_style, tlx_title,
                recording, not recording, recording, recording, info, s["warning"])

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Guided n-back recording session (ECG + GSR + RTLX).")
    ap.add_argument("--host", default="localhost", help="MQTT broker; must match a SAN in server.crt")
    ap.add_argument("--port", type=int, default=8883)
    ap.add_argument("--ca", default=str(REPO_ROOT / "hivemq" / "tls" / "ca.crt"))
    ap.add_argument("--ui-port", type=int, default=8050)
    args = ap.parse_args()

    rec = SessionRecorder()
    client = start_mqtt(rec, args.host, args.port, args.ca)

    def ticker():
        while True:
            rec.tick()
            time.sleep(0.2)

    threading.Thread(target=ticker, daemon=True).start()

    app = build_app(rec)
    print(f"Open http://127.0.0.1:{args.ui_port} in your browser. Ctrl+C to quit.")
    try:
        # debug=False: the debug reloader would start a second process with a
        # second MQTT client and ticker, double-writing every sample.
        app.run(host="127.0.0.1", port=args.ui_port, debug=False)
    finally:
        # Ctrl+C mid-session: close files cleanly rather than leaving them half-written.
        if rec.recording:
            rec.stop()
            print("Session was still recording; saved and marked incomplete.")
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
