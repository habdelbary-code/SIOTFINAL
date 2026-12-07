"""Open-ended ECG + GSR recording with 5-minute check-ins.

Run: python app/tools/continuous_recorder.py   then open http://127.0.0.1:8051
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html, no_update

import session_recorder as sr  # shared MQTT, timing, beep, RTLX, ECG gate settings
from session_recorder import TLX_KEYS, TLX_SCALES, beep, rtlx_score, utc_iso, utc_ms_now

from app.processing import gsr as gsrp  # noqa: E402  (sr already put the repo root on sys.path)
from app.processing import hrv  # noqa: E402

CONTINUOUS_DIR = sr.REPO_ROOT / "data" / "raw" / "continuous"

CHECKIN_INTERVAL_S = 300   # 5 min of recording between check-ins
# Optional seated rest at the start: gives each field recording its own rest baseline, like the n-back sessions. 3 min
# matches the n-back protocol's rest baseline [L-DATA]. Samples get period = -1.
BASELINE_S = 180
BASELINE_PERIOD = -1
REMINDER_EVERY_S = 30      # re-beep while a check-in is unanswered
GSR_TRACE_S = 60           # live GSR plot length
GSR_FS_HZ = 10
ACTIVITIES = ("lecture / seminar", "reading / revision", "problem-solving", "writing",
              "admin / email", "break", "other")
# Mental fatigue: single item, 0 = none, 100 = extreme, over the last 5 min.
# A visual-analogue style item chosen for a continuous regression target; it is
# not a formally validated instrument, so justify it in the report.
FATIGUE_QUESTION = "Mental fatigue over the last 5 minutes"
RATING_FIELDS = ["period", "period_start_utc_ms", "prompt_utc_ms", "submitted_utc_ms",
                 "response_s", "paused_s_in_period", "activity", *TLX_KEYS, "rtlx", "mental_fatigue"]


class ContinuousRecorder:
    """States: idle -> [baseline ->] recording <-> (checkin | paused) -> done.
    Touched by the MQTT thread, the ticker thread and Dash callbacks: every
    public method takes the lock."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.status = "idle"
        self.last_msg_mono: dict[str, float | None] = {"ecg": None, "gsr": None}
        self.devices: set[str] = set()
        self.ecg_buf: deque = deque(maxlen=sr.ECG_QUALITY_WINDOW_S * sr.ECG_FS_HZ)
        self.ecg_q = {"ok": False, "hr_bpm": None, "reason": "no data yet"}
        self.gsr_trace: deque = deque(maxlen=GSR_TRACE_S * GSR_FS_HZ)  # (utc_ms, counts)
        self._last_q_mono = 0.0
        self.warning = ""
        self.message = ""
        self._reset()

    def _reset(self) -> None:
        self.dir: Path | None = None
        self.files: dict = {}
        self.writers: dict = {}
        self.counts = {"ecg": 0, "gsr": 0}
        self.env: str | None = None
        self.start_utc_ms: int | None = None
        self.period = 0
        self.period_start_utc_ms = 0
        self.next_checkin_mono = 0.0
        self.timer_remaining_s = float(CHECKIN_INTERVAL_S)  # while paused / in check-in
        self.prompt_utc_ms: int | None = None
        self.last_reminder_mono = 0.0
        self.pause_started_mono: float | None = None
        self.paused_s_in_period = 0.0
        # Samples are saved only inside an active interval [active_from, active_until).
        # Using Pico sample time (not arrival time) means a batch that arrives just
        # after a pause began is still split correctly at the pause moment.
        self.active_from_ms = 0
        self.active_until_ms: int | None = None
        self.stream_lost = {"ecg": False, "gsr": False}
        self._ecg_bad_since: float | None = None
        self._ecg_q_lost = False
        self.baseline_end_mono: float | None = None
        self.baseline_requested = False
        self.baseline_completed = False

    # --- helpers (call with lock held) ---------------------------------------
    @property
    def active(self) -> bool:
        return self.status in ("baseline", "recording", "checkin", "paused")

    @property
    def watching(self) -> bool:
        """States in which streams and ECG quality are monitored and logged."""
        return self.status in ("baseline", "recording")

    def _begin_rated_recording(self) -> None:
        """Start period 0 and the check-in timer (after the baseline, if any)."""
        self.period = 0
        self.period_start_utc_ms = utc_ms_now()
        self.next_checkin_mono = time.monotonic() + CHECKIN_INTERVAL_S
        self.status = "recording"

    def stream_ok(self, s: str) -> bool:
        t = self.last_msg_mono[s]
        return t is not None and time.monotonic() - t < sr.STREAM_TIMEOUT_S

    def _log(self, event: str, detail: str = "") -> None:
        t = utc_ms_now()
        self.writers["events"].writerow([t, utc_iso(t), event, detail])
        self.files["events"].flush()

    def _stop_saving(self) -> None:
        self.active_until_ms = utc_ms_now()

    def _resume_saving(self) -> None:
        self.active_from_ms, self.active_until_ms = utc_ms_now(), None

    # --- public actions ------------------------------------------------------
    def start(self, env: str | None, with_baseline: bool = True) -> str:
        with self.lock:
            if self.active:
                return "Already recording."
            if env not in sr.ENVIRONMENTS:
                return "Choose an environment first."
            missing = [s.upper() for s in ("ecg", "gsr") if not self.stream_ok(s)]
            if missing:
                return f"Not started: no live {' or '.join(missing)} data. Check the Pico is streaming."
            if not self.ecg_q["ok"]:
                return f"Not started: no usable heartbeat in the ECG ({self.ecg_q['reason']}). Check electrodes."
            self._reset()
            now_ms = utc_ms_now()
            stamp = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            d = CONTINUOUS_DIR / f"{stamp}_{env}"
            try:
                d.mkdir(parents=True, exist_ok=False)  # never append to an earlier recording
            except FileExistsError:
                return f"{d.name} already exists; wait a second and try again."
            headers = {
                "ecg": ["utc_ms", "recv_utc_ms", "adc_counts", "period"],
                "gsr": ["utc_ms", "recv_utc_ms", "adc_counts", "period"],
                "events": ["utc_ms", "utc_iso", "event", "detail"],
                "ratings": RATING_FIELDS,
            }
            for name, h in headers.items():
                f = open(d / f"{name}.csv", "w", newline="", encoding="utf-8")
                w = csv.writer(f)
                w.writerow(h)
                self.files[name], self.writers[name] = f, w
            self.dir, self.env, self.start_utc_ms = d, env, now_ms
            self.active_from_ms = now_ms
            self.warning = ""
            self.baseline_requested = bool(with_baseline)
            self._log("recording_start", f"environment={env} baseline={self.baseline_requested}")
            self._log("ecg_quality_at_start", f"hr_bpm={self.ecg_q['hr_bpm']}")
            if self.baseline_requested:
                self.period = BASELINE_PERIOD
                self.period_start_utc_ms = now_ms
                self.baseline_end_mono = time.monotonic() + BASELINE_S
                self.status = "baseline"
                self._log("baseline_start", f"duration_s={BASELINE_S}")
            else:
                self._begin_rated_recording()
            beep()
            shown = d.relative_to(sr.REPO_ROOT) if d.is_relative_to(sr.REPO_ROOT) else d
            first = "rest baseline first: sit still and relax" if self.baseline_requested else "no baseline"
            return f"Recording to {shown} ({first})"

    def toggle_pause(self) -> str:
        with self.lock:
            now = time.monotonic()
            if self.status == "recording":
                self.timer_remaining_s = max(0.0, self.next_checkin_mono - now)
                self.pause_started_mono = now
                self._stop_saving()
                self.status = "paused"
                self._log("pause")
                return "Paused: nothing is being saved and the check-in timer is frozen."
            if self.status == "paused":
                self.paused_s_in_period += now - (self.pause_started_mono or now)
                self.next_checkin_mono = now + self.timer_remaining_s
                self._resume_saving()
                self.status = "recording"
                self._log("resume")
                return "Resumed."
            if self.status == "baseline":
                return "Finish the rest baseline first (or Stop if you need to leave)."
            return "Pause is only available while recording."

    def submit_checkin(self, activity: str | None, ratings: dict, fatigue: float | None) -> str:
        with self.lock:
            if self.status != "checkin":
                return "No check-in is due."
            if activity is None or fatigue is None or any(ratings.get(k) is None for k in TLX_KEYS):
                return "Please answer every item (activity, all rating sliders, and fatigue)."
            now_ms = utc_ms_now()
            score = rtlx_score(ratings)
            row = {"period": self.period, "period_start_utc_ms": self.period_start_utc_ms,
                   "prompt_utc_ms": self.prompt_utc_ms, "submitted_utc_ms": now_ms,
                   "response_s": round((now_ms - self.prompt_utc_ms) / 1000, 1),
                   "paused_s_in_period": round(self.paused_s_in_period, 1),
                   "activity": activity, **{k: ratings[k] for k in TLX_KEYS},
                   "rtlx": f"{score:.2f}", "mental_fatigue": fatigue}
            self.writers["ratings"].writerow([row[k] for k in RATING_FIELDS])
            self.files["ratings"].flush()
            self._log("checkin_submitted", f"period={self.period} rtlx={score:.1f} fatigue={fatigue}")
            self.period += 1
            self.period_start_utc_ms = now_ms
            self.paused_s_in_period = 0.0
            self.next_checkin_mono = time.monotonic() + CHECKIN_INTERVAL_S
            self._resume_saving()
            self.status = "recording"
            return f"Saved (RTLX {score:.1f}, fatigue {fatigue:.0f}). Recording resumed."

    def stop(self) -> str:
        with self.lock:
            if not self.active:
                return "Not recording."
            if self.status == "checkin":
                self._log("checkin_unanswered", f"period={self.period}")
            if self.status == "baseline":
                self._log("baseline_incomplete")
            self._stop_saving()
            self._log("recording_stop", f"periods_rated={self.period}")
            end_ms = utc_ms_now()
            meta = {
                "recording_id": self.dir.name, "type": "continuous", "synthetic": False,
                "environment": self.env, "start_utc": utc_iso(self.start_utc_ms), "end_utc": utc_iso(end_ms),
                "checkin_interval_s": CHECKIN_INTERVAL_S, "periods_rated": max(self.period, 0),
                "rest_baseline": {"requested": self.baseline_requested, "completed": self.baseline_completed,
                                  "duration_s": BASELINE_S, "period_label": BASELINE_PERIOD},
                "tlx_scales": list(TLX_KEYS),
                "fatigue_item": {"question": FATIGUE_QUESTION, "range": [0, 100],
                                 "anchors": ["none", "extreme"]},
                "activities": list(ACTIVITIES),
                "recording_paused_during_checkins": True,
                "devices": sorted(self.devices), "sample_counts": self.counts,
                "adc_units": "raw Pico read_u16 counts (0-65535), unconverted",
                "ecg_quality_gate": {"window_s": sr.ECG_QUALITY_WINDOW_S, "grace_s": sr.ECG_QUALITY_GRACE_S},
            }
            (self.dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            for f in self.files.values():
                f.close()
            self.files, self.writers = {}, {}
            self.status = "done"
            beep()
            return f"Stopped and saved: {max(self.period, 0)} check-ins rated."

    # --- background ----------------------------------------------------------
    def tick(self) -> None:
        with self.lock:
            now = time.monotonic()
            if now - self._last_q_mono >= sr.ECG_QUALITY_EVERY_S:
                self._last_q_mono = now
                self.ecg_q = (hrv.ecg_quality(np.fromiter(self.ecg_buf, float), sr.ECG_FS_HZ)
                              if self.stream_ok("ecg") else
                              {"ok": False, "hr_bpm": None, "reason": "no ECG messages"})
                if self.watching:
                    self._watch_ecg(now)
            if self.status == "baseline" and now >= self.baseline_end_mono:
                self.baseline_completed = True
                self._log("baseline_end")
                self._begin_rated_recording()
                beep()
            if self.watching:
                for s in ("ecg", "gsr"):
                    ok = self.stream_ok(s)
                    if ok == self.stream_lost[s]:  # state changed
                        self.stream_lost[s] = not ok
                        self._log(f"{s}_stream_{'restored' if ok else 'lost'}")
                        self.warning = "" if ok else f"{s.upper()} stream lost -- check the Pico."
                        if not ok:
                            beep()
            if self.status == "recording":
                if now >= self.next_checkin_mono:
                    self._stop_saving()
                    self.prompt_utc_ms = utc_ms_now()
                    self.last_reminder_mono = now
                    self.status = "checkin"
                    self._log("checkin_prompt", f"period={self.period}")
                    beep()
            elif self.status == "checkin" and now - self.last_reminder_mono >= REMINDER_EVERY_S:
                self.last_reminder_mono = now
                beep()

    def _watch_ecg(self, now: float) -> None:
        if self.ecg_q["ok"]:
            self._ecg_bad_since = None
            if self._ecg_q_lost:
                self._ecg_q_lost = False
                self._log("ecg_quality_restored", f"hr_bpm={self.ecg_q['hr_bpm']}")
                self.warning = ""
            return
        if self._ecg_bad_since is None:
            self._ecg_bad_since = now
        elif not self._ecg_q_lost and now - self._ecg_bad_since >= sr.ECG_QUALITY_GRACE_S:
            self._ecg_q_lost = True
            self._log("ecg_quality_lost", self.ecg_q["reason"])
            self.warning = f"ECG heartbeat lost ({self.ecg_q['reason']}) -- check electrodes."
            beep()

    def on_message(self, topic: str, raw: bytes) -> None:
        stream = sr.TOPICS.get(topic)
        if stream is None:
            return
        try:
            p = json.loads(raw.decode())
            t0, dt, samples = int(p["t0_utc_ms"]), int(p["dt_ms"]), p["samples"]
        except (ValueError, KeyError, TypeError) as e:
            print(f"Skipped unparseable message on {topic}: {e}")  # never echo biometric payloads
            return
        recv_ms = utc_ms_now()
        with self.lock:
            self.last_msg_mono[stream] = time.monotonic()
            if p.get("device"):
                self.devices.add(str(p["device"]))
            if stream == "ecg":
                self.ecg_buf.extend(samples)
            else:
                self.gsr_trace.extend((t0 + i * dt, c) for i, c in enumerate(samples))
            if not self.active:
                return
            w, n = self.writers[stream], 0
            for i, c in enumerate(samples):
                t = t0 + i * dt
                if t >= self.active_from_ms and (self.active_until_ms is None or t < self.active_until_ms):
                    w.writerow([t, recv_ms, int(c), self.period])
                    n += 1
            if n:
                self.counts[stream] += n
                self.files[stream].flush()

    def snapshot(self) -> dict:
        with self.lock:
            now = time.monotonic()
            if self.status == "recording":
                remaining = max(0.0, self.next_checkin_mono - now)
            elif self.status == "baseline":
                remaining = max(0.0, self.baseline_end_mono - now)
            elif self.status == "paused":
                remaining = self.timer_remaining_s
            else:
                remaining = None
            return {"status": self.status, "remaining_s": remaining, "period": self.period,
                    "streams": {s: self.stream_ok(s) for s in ("ecg", "gsr")},
                    "ecg_q": dict(self.ecg_q), "gsr_trace": list(self.gsr_trace),
                    "counts": dict(self.counts), "warning": self.warning,
                    "dir": self.dir.name if self.dir else None}


# ----------------------------------------------------------------------
# Dash UI
# ----------------------------------------------------------------------
def build_app(rec: ContinuousRecorder) -> Dash:
    app = Dash(__name__, title="Continuous recorder")
    box = {"border": "1px solid #ccc", "borderRadius": "8px", "padding": "12px", "marginBottom": "12px"}
    btn = {"padding": "8px 14px", "color": "white", "border": "none", "borderRadius": "4px"}

    def slider(sid, lo, hi):
        return [html.Div([html.Span(lo), html.Span(hi, style={"float": "right"})],
                         style={"fontSize": "12px", "color": "#666"}),
                # value=None: no default handle, so each answer is deliberate (no anchoring at 50)
                dcc.Slider(id=sid, min=0, max=100, step=5, value=None, marks={0: "0", 50: "50", 100: "100"},
                           tooltip={"placement": "bottom", "always_visible": True})]

    tlx_rows = [html.Div([html.B(title), *slider(f"ci-{k}", lo, hi)], style={"marginBottom": "12px"})
                for k, title, lo, hi in TLX_SCALES]

    app.layout = html.Div(style={"fontFamily": "sans-serif", "maxWidth": "820px", "margin": "20px auto"}, children=[
        html.H2("Continuous ECG + GSR recorder"),
        html.Div(style=box, children=[
            html.Div([html.Span(id="ecg-light"), html.Span("   "), html.Span(id="gsr-light")]),
            html.Div(style={"marginTop": "10px", "display": "flex", "gap": "10px", "alignItems": "center"}, children=[
                dcc.Dropdown(id="env", options=list(sr.ENVIRONMENTS), placeholder="Environment",
                             style={"width": "180px"}),
                dcc.Checklist(id="with-baseline", value=["yes"],
                              options=[{"label": f" Start with {BASELINE_S // 60}-min rest baseline",
                                        "value": "yes"}]),
                html.Button("Start recording", id="start-btn", style={**btn, "background": "#2e7d32"}),
                html.Button("Pause", id="pause-btn", style={**btn, "background": "#f9a825"}),
                dcc.ConfirmDialogProvider(
                    id="stop-confirm", message="Stop and save this recording?",
                    children=html.Button("Stop", id="stop-btn", style={**btn, "background": "#c62828"})),
            ]),
            html.Div(id="msg", style={"marginTop": "8px"}),
            html.Div(id="warn", style={"color": "#c62828", "fontWeight": "bold"}),
        ]),
        html.Div(style=box, children=[
            html.Div(id="status", style={"fontSize": "20px", "fontWeight": "bold"}),
            html.Div(id="hr", style={"fontSize": "40px", "fontFamily": "monospace"}),
            dcc.Graph(id="gsr-graph", config={"displayModeBar": False}, style={"height": "220px"}),
            html.Div(id="info", style={"fontSize": "12px", "color": "#666"}),
        ]),
        html.Div(id="checkin-panel", style={**box, "display": "none"}, children=[
            html.H3("Check-in: the last 5 minutes (recording paused)"),
            html.B("What were you mainly doing?"),
            dcc.RadioItems(id="ci-activity", options=list(ACTIVITIES), value=None,
                           inline=True, style={"margin": "6px 0 14px"}),
            *tlx_rows,
            html.Div([html.B(FATIGUE_QUESTION), *slider("ci-fatigue", "None", "Extreme")],
                     style={"marginTop": "10px"}),
            html.Button("Submit and resume", id="ci-submit", style={**btn, "background": "#1565c0", "marginTop": "10px"}),
            html.Div(id="ci-msg", style={"marginTop": "8px"}),
        ]),
        dcc.Interval(id="tick", interval=1000),
    ])

    @app.callback(Output("msg", "children", allow_duplicate=True), Input("start-btn", "n_clicks"),
                  State("env", "value"), State("with-baseline", "value"), prevent_initial_call=True)
    def on_start(_n, env, with_baseline):
        return rec.start(env, with_baseline=bool(with_baseline))

    @app.callback(Output("msg", "children", allow_duplicate=True), Input("pause-btn", "n_clicks"),
                  prevent_initial_call=True)
    def on_pause(_n):
        return rec.toggle_pause()

    @app.callback(Output("msg", "children", allow_duplicate=True), Input("stop-confirm", "submit_n_clicks"),
                  prevent_initial_call=True)
    def on_stop(_n):
        return rec.stop()

    ci_ids = [f"ci-{k}" for k in TLX_KEYS] + ["ci-fatigue"]

    @app.callback(Output("ci-msg", "children"), Output("ci-activity", "value"),
                  *[Output(i, "value") for i in ci_ids],
                  Input("ci-submit", "n_clicks"), State("ci-activity", "value"),
                  *[State(i, "value") for i in ci_ids], prevent_initial_call=True)
    def on_checkin(_n, activity, *vals):
        msg = rec.submit_checkin(activity, dict(zip(TLX_KEYS, vals[:-1])), vals[-1])
        clear = msg.startswith("Saved")  # reset the form only after a successful save
        n = len(ci_ids) + 1
        return (msg, *([None] * n if clear else [no_update] * n))

    @app.callback(
        Output("ecg-light", "children"), Output("gsr-light", "children"), Output("status", "children"),
        Output("hr", "children"), Output("gsr-graph", "figure"), Output("info", "children"),
        Output("warn", "children"), Output("checkin-panel", "style"), Output("pause-btn", "children"),
        Output("start-btn", "disabled"), Output("stop-btn", "disabled"), Output("env", "disabled"),
        Input("tick", "n_intervals"))
    def render(_n):
        s = rec.snapshot()
        q = s["ecg_q"]

        def dot(color):
            return html.Span("● ", style={"color": color, "fontSize": "20px"})

        if not s["streams"]["ecg"]:
            ecg = [dot("#c62828"), "ECG (no data)"]
        elif q["ok"]:
            ecg = [dot("#2e7d32"), f"ECG (heartbeat {q['hr_bpm']:.0f} bpm)"]
        else:
            ecg = [dot("#ef6c00"), f"ECG (no heartbeat: {q['reason']})"]
        gsr = [dot("#2e7d32" if s["streams"]["gsr"] else "#c62828"),
               "GSR (live)" if s["streams"]["gsr"] else "GSR (no data)"]

        st = s["status"]
        mmss = (lambda r: f"{int(r) // 60:02d}:{int(r) % 60:02d}")
        status = {
            "idle": "Ready. Wait for a heartbeat on the ECG light, choose the environment, press Start.",
            "baseline": (f"REST BASELINE: sit still, relax, eyes open. {mmss(s['remaining_s'] or 0)} left"),
            "recording": f"Recording. Next check-in in {mmss(s['remaining_s'])}" if s["remaining_s"] is not None else "",
            "paused": f"PAUSED. Nothing is being saved (check-in timer frozen at {mmss(s['remaining_s'] or 0)})",
            "checkin": "CHECK-IN DUE. Recording paused until you submit the form below.",
            "done": "Stopped. Recording saved.",
        }[st]
        hr = f"{q['hr_bpm']:.0f} bpm" if q["ok"] else "-- bpm"

        tr = s["gsr_trace"]
        fig = go.Figure()
        if tr:
            t_last = tr[-1][0]
            # Shown with the fixed orientation so "up" = more sweat (gsr.GSR_SIGN).
            fig.add_trace(go.Scatter(x=[(t - t_last) / 1000 for t, _ in tr],
                                     y=[gsrp.GSR_SIGN * c for _, c in tr], mode="lines"))
        fig.update_layout(margin=dict(l=40, r=10, t=30, b=30), height=220, uirevision="gsr",
                          title=dict(text=f"GSR, last {GSR_TRACE_S} s (up = more sweat, arbitrary units)",
                                     font=dict(size=12)),
                          xaxis_title="s", showlegend=False)

        info = ""
        if s["dir"]:
            info = (f"{s['dir']}  |  check-ins rated {max(s['period'], 0)}  |  "
                    f"ECG samples {s['counts']['ecg']}  |  GSR samples {s['counts']['gsr']}")
        active = st in ("baseline", "recording", "checkin", "paused")
        panel = {"border": "2px solid #1565c0", "borderRadius": "8px", "padding": "12px",
                 "marginBottom": "12px", "display": "block" if st == "checkin" else "none"}
        return (ecg, gsr, status, hr, fig, info, s["warning"], panel,
                "Resume" if st == "paused" else "Pause", active, not active, active)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Continuous ECG + GSR recording with 5-minute check-ins.")
    ap.add_argument("--host", default="localhost", help="MQTT broker; must match a SAN in server.crt")
    ap.add_argument("--port", type=int, default=8883)
    ap.add_argument("--ca", default=str(sr.REPO_ROOT / "hivemq" / "tls" / "ca.crt"))
    ap.add_argument("--ui-port", type=int, default=8051)  # 8050 is the n-back recorder
    args = ap.parse_args()

    rec = ContinuousRecorder()
    client = sr.start_mqtt(rec, args.host, args.port, args.ca, client_id="laptop_continuous_recorder")

    def ticker():
        while True:
            rec.tick()
            time.sleep(0.2)

    threading.Thread(target=ticker, daemon=True).start()
    app = build_app(rec)
    print(f"Open http://127.0.0.1:{args.ui_port} in your browser. Ctrl+C to quit.")
    try:
        # debug=False: the reloader would start a second MQTT client and double-write samples.
        app.run(host="127.0.0.1", port=args.ui_port, debug=False)
    finally:
        if rec.active:
            print(rec.stop())
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
