"""The study-session dashboard (Plotly Dash).

Run: python -m app.dashboard.live_dashboard   -> http://127.0.0.1:8050
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from app import config
from app import session_state as ss
from app.actuation import soft_actuation as sa
from app.processing import break_logic as bl
from app.processing import feedback as fb
from app.processing import gsr as gsrp
from app.processing import hrv
from app.storage import questdb as db

TREND_MIN = 15                 # minutes of RMSSD history
ECG_VIEW_S, GSR_VIEW_S = 8, 60  # seconds of raw signal on screen
FRESH_S = 5                    # a signal is "live" if its newest sample is < 5 s old
STALE_S = 30                   # no new load reading for this long (3 missed updates) -> shown as stale
# Display bands: engineering choices for the UI, not validated thresholds.
AVATAR_BANDS = (25, 50, 75)    # fatigue 0-25 / 25-50 / 50-75 / 75-100 -> fatigue_0..3.svg
# Load chips use the break table's bands (low < 20, moderate 20-50, high > 50; app/config.py),
# via break_logic.load_band, so the chip and the break suggestion always agree.
LOAD_CHIP = {"low": ("Low", "chip-low"), "moderate": ("Moderate", "chip-mid"), "high": ("High", "chip-high")}
FATIGUE_CHIP = (("Fresh", "chip-low"), ("A little tired", "chip-mid"), ("Tired", "chip-high"),
                ("Exhausted", "chip-max"))
CRIMSON, ROSE, GREEN = "#890620", "#B6465F", "#729B79"   # palette (see module docstring)


# --- pure display helpers (unit-tested) ---------------------------------------
def avatar_level(fatigue: float | None) -> int:
    if fatigue is None:
        return 0
    return sum(fatigue >= b for b in AVATAR_BANDS)


def load_band(load: float | None) -> str:
    """Chip band for a load score ('' = no reading yet, so no chip)."""
    return "" if load is None else bl.load_band(load)


def fmt_hms(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_ms(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def button_states(state: str) -> dict:
    """disabled flags and the break-button label for each session state."""
    return {"start_disabled": state not in (ss.IDLE, ss.STOPPED),
            "break_disabled": state not in (ss.RECORDING, ss.BREAK),
            "break_label": "Resume" if state == ss.BREAK else "Take a break",
            "stop_disabled": state not in (ss.BASELINE, ss.RECORDING, ss.BREAK, ss.CHECKIN)}


START_FATIGUE_QUESTION = "Before you start: how mentally tired are you right now?"


def start_request(state: str, rating: float | None) -> tuple[str | None, str | None]:
    """Start-button decision. Returns (start-event detail, None) when a
    session may start, (None, message) when the start rating is missing, and
    (None, None) when a session is already running (the press is ignored)."""
    if state not in (ss.IDLE, ss.STOPPED):
        return None, None
    if rating is None:
        return None, "Rate how tired you are right now, then press Start session."
    return ss.start_detail(rating), None


def device_note(st: ss.Status) -> str:
    """Banner text when the bridge is dropping data from a second device (one device
    per session, app/acquisition/mqtt_bridge.py). Empty once the session is over."""
    if not st.rejected_devices or st.state in (ss.IDLE, ss.STOPPED):
        return ""
    others = ", ".join(st.rejected_devices)
    return (f"Ignoring data from {others}: this session uses {st.device}. "
            "Switch the other device off if you don't need it.")


def quality_flags(preds: list[dict]) -> tuple[bool | None, bool | None]:
    """(ecg_ok, gsr_ok) of the latest RECORDING-state prediction that scored a
    span. QuestDB BOOLEAN columns cannot be NULL (unset = false), so predictions
    written during the baseline/break carry a meaningless false: ignore them."""
    scored = [p for p in preds if p.get("state") == ss.RECORDING
              and (p.get("cognitive_load") is not None or p.get("d_phasic_auc20") is not None)]
    if not scored:
        return None, None
    return scored[-1].get("ecg_ok"), scored[-1].get("gsr_ok")


def smoothed_load(preds: list[dict], at_ms: int | None = None,
                  minutes: float = config.LOAD_SMOOTH_MIN) -> float | None:
    """The cognitive load shown on screen: mean of the RECORDING-state readings in the
    `minutes` up to at_ms (default: the newest reading). Causal: later readings are never
    used. None if there are none (config.LOAD_SMOOTH_MIN, chosen in Step 2c)."""
    pts = [p for p in preds if p.get("state") == ss.RECORDING and p.get("cognitive_load") is not None]
    if not pts:
        return None
    at_ms = pts[-1]["ts_ms"] if at_ms is None else at_ms
    win = [p["cognitive_load"] for p in pts if at_ms - minutes * 60_000 < p["ts_ms"] <= at_ms]
    return float(np.mean(win)) if win else None


def no_load_streak(preds: list[dict], n: int = 3) -> bool:
    """True if the last n scored recording spans all failed the ECG gate."""
    scored = [p for p in preds if p.get("state") == ss.RECORDING and p.get("d_phasic_auc20") is not None]
    return len(scored) >= n and all(p["cognitive_load"] is None and p["ecg_ok"] is False for p in scored[-n:])


def active_alert(st: ss.Status, acts: list[dict]) -> tuple[dict, str]:
    """Show the latest soft-actuation alert(s) while recording, until the user
    dismisses it or starts a break (a break start is newer than the alert)."""
    hidden = {"display": "none"}
    alerts = [a for a in acts if a["kind"] in (sa.FATIGUE, sa.BREAK_DUE)]
    if st.state != ss.RECORDING or not alerts:
        return hidden, ""
    latest = max(a["ts_ms"] for a in alerts)
    dismissed = max((a["ts_ms"] for a in acts if a["kind"] == sa.DISMISSED), default=-1)
    broke = max((s for s, _ in st.breaks), default=-1)
    if dismissed >= latest or broke >= latest:
        return hidden, ""
    now = [a for a in alerts if a["ts_ms"] == latest]
    now.sort(key=lambda a: a["kind"] != sa.FATIGUE)      # fatigue message first if both
    return {}, " ".join(a["message"] for a in now)


def placeholder():
    """Muted dash for a value that doesn't exist yet (keeps the line height, no layout shift)."""
    return html.Span("–", className="placeholder")


def now_ms() -> int:
    return int(time.time() * 1000)


def local_hm(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).strftime("%H:%M")   # local time, for display only


# --- layout --------------------------------------------------------------------
app = Dash(__name__, title="Study session dashboard", update_title=None)


def icon(name: str):
    return html.Img(src=app.get_asset_url(f"icons/{name}.svg"), className="nav-icon", alt="")


def panel(*children, cls: str = "", **kw):
    """One surface style for every block on the page (see assets/live.css)."""
    return html.Section(className=f"panel {cls}".strip(), children=list(children), **kw)


def panel_head(title: str, note: str = ""):
    return html.Div(className="panel-head", children=[html.H2(title)] + ([html.P(note, className="meta")] if note else []))


def graph(gid: str, height: int = 120):
    return dcc.Graph(id=gid, className=f"plot {gid}", style={"height": f"{height}px"},
                     config={"displayModeBar": False, "staticPlot": True})


def signal_plot(title: str, gid: str, dot_id: str | None = None, note: str = ""):
    head = [html.H3(title)]
    if dot_id:
        head.append(html.Span(className="signal-state", children=[
            html.Span(id=f"dot-{dot_id}", className="dot"), html.Span(id=f"q-{dot_id}")]))
    return html.Div(className="signal", children=[
        html.Div(className="signal-head", children=head), graph(gid), html.P(note, className="meta")])


def rating(sid: str, label: str, lo: str, hi: str):
    """A 0-100 rating slider. Starts unset (no anchoring); the wrapper's "unset" class is
    managed in the browser (see the clientside callbacks below the layout)."""
    return html.Div(id=f"wrap-{sid}", className="fb-scale unset", children=[
        html.Label(label, htmlFor=sid),
        dcc.Slider(0, 100, 5, value=None, id=sid, marks={0: lo, 100: hi},
                   tooltip={"placement": "top", "always_visible": True}, allow_direct_input=False)])


# Layout (2026-11-25 redesign): the tree scene carries the fatigue readout; one session
# panel holds the timer, the action that fits the state, and both breaks; metrics in one
# row; the four sensor traces in one strip. Element ids are unchanged (callbacks use them).
live_page = html.Div(id="page-live", className="page-body page-live", children=[
    html.Header(className="page-head", children=[
        html.Div([html.H1("Live data"),
                  html.P(f"Welcome back{', ' + config.USER_NAME if config.USER_NAME else ''}.", className="page-sub")]),
        html.Span(className="status", children=[
            html.Span(id="led", className="led", **{"aria-hidden": "true"}),
            html.Span(id="state", **{"aria-live": "polite"})]),
    ]),
    html.Div(id="act-alert", className="act-alert", role="alert", style={"display": "none"}, children=[
        html.P(id="act-alert-text", className="act-alert-text"),
        html.Div(className="act-alert-actions", children=[
            html.Button("Start break now", id="btn-alert-break", className="btn btn-alert"),
            html.Button("Dismiss", id="btn-alert-dismiss", className="btn btn-alert-quiet")]),
    ]),
    html.Div(id="banner", className="banner", role="status"),
    html.Div(className="hero", children=[
        html.Figure(className="scene", children=[
            html.Img(id="avatar", alt="Tree avatar showing your estimated fatigue"),
            html.Figcaption(className="readout", children=[
                html.Span("Fatigue", className="readout-label"),
                html.Div(className="metric-row", children=[
                    html.Span(id="fatigue-value", className="metric"), html.Span("/100", className="metric-max"),
                    html.Span(id="fatigue-chip", className="chip")]),
                html.P(id="fatigue", className="readout-note"),
            ]),
        ]),
        panel(
            html.Div(className="session-time", children=[
                html.Div(id="timer", className="timer"), html.P(id="session-label", className="meta")]),
            html.P(id="break-clock", className="break-clock", **{"aria-live": "polite"}),
            # Start rating: anchors the fatigue score. Shown only before a session; the 1 s
            # refresh sets its visibility, never its value, so it can't fight dragging.
            html.Div(id="start-panel", className="start-panel", style={"display": "none"}, children=[
                rating("start-fatigue", START_FATIGUE_QUESTION, "None", "Extreme"),
                html.P(id="start-note", className="start-note", role="status"),
            ]),
            html.Div(className="session-actions", children=[
                html.Button("Start session", id="btn-start", className="btn btn-primary"),
                html.Button("Take a break", id="btn-break", className="btn btn-primary"),
                dcc.ConfirmDialogProvider(
                    html.Button("Stop session", id="btn-stop-inner", className="btn btn-quiet"), id="btn-stop",
                    message="Stop this session? Recording ends and the session can't be resumed."),
            ]),
            html.P(id="break-note", className="meta"),
            html.Dl(className="facts", children=[
                html.Div(className="fact", children=[
                    html.Dt("Next break"),
                    html.Dd(className="fact-row", children=[html.Span(id="next-break-time", className="fact-value"),
                                                            html.Span(id="next-break-chip", className="chip")]),
                    html.Dd(id="next-break-note", className="meta")]),
                html.Div(className="fact", children=[
                    html.Dt("Last break"),
                    html.Dd(className="fact-row", children=[html.Span(id="last-break-time", className="fact-value"),
                                                            html.Span(id="last-break-chip", className="chip")]),
                    html.Dd(id="last-break-note", className="meta")]),
            ]),
            cls="session"),
    ]),
    html.Div(className="metrics", children=[
        panel(panel_head("Cognitive load"),
              html.Div(className="metric-row", children=[
                  html.Span(id="load", className="metric"), html.Span("/100", className="metric-max"),
                  html.Span(id="load-chip", className="chip")]),
              html.P(id="load-sub", className="meta"),
              graph("g-load", 76),
              html.P(id="calib-note", className="meta calib-note"), cls="metric-panel"),
        panel(panel_head("Heart-rate variability",
                         f"RMSSD per 20 s, last {TREND_MIN} min. Dashed line: your rest baseline."),
              graph("g-rmssd", 150), cls="trend-panel"),
        panel(panel_head("Does this match how you feel?", "Your answer helps the scores fit you better."),
              html.Div(className="feedback-buttons", children=[
                  html.Button("Yes", id="btn-fb-yes", className="btn btn-quiet"),
                  html.Button("No", id="btn-fb-no", className="btn btn-quiet")]),
              html.P(id="fb-note", className="meta", role="status"), cls="feedback"),
    ]),
    html.Div(id="fb-form", className="panel fb-form", style={"display": "none"}, children=[
        panel_head(f"Rate the last {fb.SPAN_MIN} minutes",
                   "Recording is paused. Click or drag along each line; your answer shows above the handle."),
        html.Div(className="fb-scales", children=[
            *[rating(f"fb-{key}", title, lo, hi) for key, title, lo, hi in fb.TLX_SCALES],
            rating("fb-fatigue", fb.FATIGUE_QUESTION, "None", "Extreme")]),
        html.Div(className="fb-actions", children=[
            html.Button("Submit ratings", id="btn-fb-submit", className="btn btn-primary"),
            html.Button("Cancel", id="btn-fb-cancel", className="btn btn-quiet")]),
    ]),
    panel(panel_head("Sensor signals", "The filtered traces are what the models use."),
          html.Div(className="signal-grid", children=[
              signal_plot("ECG", "g-ecg-raw", "ecg", f"Raw, last {ECG_VIEW_S} s (ADC counts)"),
              signal_plot("ECG, filtered", "g-ecg-filt", note="5–15 Hz QRS band (Pan–Tompkins)"),
              signal_plot("Skin conductance", "g-gsr-raw", "gsr", f"Raw, last {GSR_VIEW_S} s (ADC counts)"),
              signal_plot("Skin responses", "g-gsr-phasic", note="Phasic GSR, 0.05 Hz high-pass; up = more sweat"),
          ]), cls="signals"),
])

home_page = html.Div(id="page-home", className="page-body", children=[
    html.Header(className="page-head", children=[html.Div([html.H1("Home"), html.P("Today at a glance.")])]),
    html.Div(id="home-summary", className="grid-3"),
    html.P(className="home-link", children=dcc.Link("Open live data to start or follow a session", href="/live")),
])

history_page = html.Div(id="page-history", className="page-body", children=[
    html.Header(className="page-head", children=[html.Div([
        html.H1("Historic data"), html.P("Your sessions from the last 30 days, newest first.")])]),
    html.Div(id="history-table", className="card table-card"),
])

app.layout = html.Div(className="shell", children=[
    dcc.Location(id="url"),
    html.Nav(className="sidebar", **{"aria-label": "Main"}, children=[
        dcc.Link([icon("home"), "Home"], href="/", id="nav-home", className="nav-item"),
        dcc.Link([icon("live"), "Live data"], href="/live", id="nav-live", className="nav-item"),
        dcc.Link([icon("history"), "Historic data"], href="/history", id="nav-history", className="nav-item"),
    ]),
    html.Main(className="content", children=[home_page, live_page, history_page]),
    dcc.Interval(id="tick", interval=1000),
    dcc.Interval(id="tick-signals", interval=2000),
    dcc.Interval(id="tick-slow", interval=30_000),
    dcc.Store(id="action-msg"),
])

PAGES = {"/": "home", "/live": "live", "/history": "history"}

# Until a rating slider is moved it looks identical to a rating of 0 (Dash reports 0), so its
# wrapper is marked "unset" in the browser and CSS hides the misleading "0" bubble. Clientside
# (no server round trip); writes only the wrapper's className, which nothing else sets.
for _sid in ["start-fatigue"] + [f"fb-{k}" for k in fb.TLX_KEYS] + ["fb-fatigue"]:
    app.clientside_callback(
        "function (v) { return (v === null || v === undefined) ? 'fb-scale unset' : 'fb-scale'; }",
        Output(f"wrap-{_sid}", "className"), Input(_sid, "value"))


# --- callbacks -----------------------------------------------------------------
@app.callback([Output("page-home", "style"), Output("page-live", "style"), Output("page-history", "style"),
               Output("nav-home", "className"), Output("nav-live", "className"),
               Output("nav-history", "className")], Input("url", "pathname"))
def route(path):
    page = PAGES.get(path or "/", "live")
    show = {name: ({} if name == page else {"display": "none"}) for name in ("home", "live", "history")}
    cls = {name: "nav-item active" if name == page else "nav-item" for name in ("home", "live", "history")}
    return show["home"], show["live"], show["history"], cls["home"], cls["live"], cls["history"]


FB_SLIDERS = [f"fb-{k}" for k in fb.TLX_KEYS] + ["fb-fatigue"]


@app.callback([Output("action-msg", "data"), Output("start-fatigue", "value")]
              + [Output(i, "value") for i in FB_SLIDERS],
              Input("btn-start", "n_clicks"), Input("btn-break", "n_clicks"), Input("btn-stop", "submit_n_clicks"),
              Input("btn-fb-yes", "n_clicks"), Input("btn-fb-no", "n_clicks"),
              Input("btn-fb-submit", "n_clicks"), Input("btn-fb-cancel", "n_clicks"),
              Input("btn-alert-break", "n_clicks"), Input("btn-alert-dismiss", "n_clicks"),
              State("start-fatigue", "value"), [State(i, "value") for i in FB_SLIDERS], prevent_initial_call=True)
def on_button(_s, _b, _x, _y, _n, _sub, _can, _ab, _ad, start_fatigue, *values):
    """Buttons write session_events / feedback rows; every service derives its state from them."""
    t = now_ms()
    keep = [no_update] * len(FB_SLIDERS)
    try:
        st = ss.status(db.fetch_events(), t, config.BASELINE_S)
        if ctx.triggered_id in ("btn-fb-yes", "btn-fb-no", "btn-fb-submit", "btn-fb-cancel"):
            return (on_feedback(ctx.triggered_id, st, t, values), no_update, *(
                [None] * len(FB_SLIDERS) if ctx.triggered_id in ("btn-fb-submit", "btn-fb-cancel") else keep))
        if ctx.triggered_id == "btn-start":
            detail, problem = start_request(st.state, start_fatigue)
            if problem:
                return ({"ok": True, "t": t, "start_error": problem}, no_update, *keep)
            if detail:
                sid = datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                db.insert_event(t, sid, "start", detail)
                return ({"ok": True, "t": t}, None, *keep)   # clear the rating for the next session
        elif ctx.triggered_id == "btn-alert-break" and st.state == ss.RECORDING:
            db.insert_event(t, st.session_id, "break_start")
        elif ctx.triggered_id == "btn-alert-dismiss" and st.session_id:
            db.insert_actuation(t, {"session_id": st.session_id, "kind": sa.DISMISSED})
        elif ctx.triggered_id == "btn-break" and st.state in (ss.RECORDING, ss.BREAK):
            db.insert_event(t, st.session_id, "break_end" if st.state == ss.BREAK else "break_start")
        elif ctx.triggered_id == "btn-stop" and st.state in (ss.BASELINE, ss.RECORDING, ss.BREAK, ss.CHECKIN):
            db.insert_event(t, st.session_id, "stop")
        return ({"ok": True, "t": t}, no_update, *keep)
    except Exception as e:
        return ({"ok": False, "error": str(e), "t": t}, no_update, *keep)


def on_feedback(trigger: str, st: ss.Status, t: int, values) -> dict:
    """Yes: log a confirmation. No: pause (check-in) and open the form.
    Submit: store the ratings for the last SPAN_MIN minutes before the form opened."""
    span = fb.SPAN_MIN * 60_000
    if trigger == "btn-fb-yes" and st.state == ss.RECORDING:
        recent = db.fetch_predictions(st.session_id, t - span)
        last = next((p for p in reversed(recent) if p["cognitive_load"] is not None), {})
        db.insert_feedback(t, {"session_id": st.session_id, "answer": "yes", "span_start_ms": t - span,
                               "span_end_ms": t, "shown_load": smoothed_load(recent),
                               "shown_fatigue": last.get("fatigue")})
        return {"ok": True, "t": t, "msg": "Thanks, noted as a match."}
    if trigger == "btn-fb-no" and st.state == ss.RECORDING:
        db.insert_event(t, st.session_id, "checkin_start")
        return {"ok": True, "t": t}
    if st.state != ss.CHECKIN or not st.checkins:
        return {"ok": True, "t": t}
    opened = st.checkins[-1][0]
    if trigger == "btn-fb-cancel":
        db.insert_feedback(t, {"session_id": st.session_id, "answer": "no_unrated",
                               "span_start_ms": opened - span, "span_end_ms": opened})
        db.insert_event(t, st.session_id, "checkin_end")
        return {"ok": True, "t": t, "msg": "Cancelled. Recording has resumed."}
    ratings = dict(zip(list(fb.TLX_KEYS) + ["fatigue"], values))
    if any(v is None for v in ratings.values()):
        return {"ok": False, "t": t, "form_error": "Please answer all five questions, or press Cancel."}
    before = [p for p in db.fetch_predictions(st.session_id, opened - span) if p["ts_ms"] < opened]
    shown = next((p for p in reversed(before) if p["cognitive_load"] is not None), {})
    db.insert_feedback(t, {"session_id": st.session_id, "answer": "no", "span_start_ms": opened - span,
                           "span_end_ms": opened, "shown_load": smoothed_load(before),
                           "shown_fatigue": shown.get("fatigue"), **{k: ratings[k] for k in fb.TLX_KEYS},
                           "rtlx": fb.rtlx_score(ratings), "fatigue_rating": ratings["fatigue"]})
    db.insert_event(t, st.session_id, "checkin_end")
    return {"ok": True, "t": t, "msg": "Thanks. Your scores are now adjusted for this session."}


def base_fig() -> go.Figure:
    fig = go.Figure()
    axis = {"showgrid": True, "gridcolor": "rgba(0,0,0,0.07)", "zeroline": False, "fixedrange": True,
            "showline": False}
    fig.update_layout(margin={"l": 40, "r": 6, "t": 4, "b": 22}, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"family": "Avenir Next, Segoe UI, system-ui, sans-serif", "size": 11, "color": "#5B5960"},
                      xaxis=axis, yaxis=axis)
    return fig


def line_fig(x, y, color: str, x_range=None, y_title: str = "", empty: str = "Waiting for data") -> go.Figure:
    fig = base_fig()
    if not len(x):   # say why it's empty instead of drawing axes around nothing
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.add_annotation(text=empty, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                           font={"size": 13, "color": "#8C8994"})
        return fig
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line={"width": 1.6, "color": color}, hoverinfo="skip"))
    fig.update_xaxes(range=x_range, ticksuffix=" s")
    fig.update_yaxes(title={"text": y_title, "standoff": 4})
    return fig


SCORE_OUT = [Output("led", "className"), Output("state", "children"), Output("banner", "children"),
             Output("banner", "className"), Output("btn-start", "disabled"), Output("btn-break", "disabled"),
             Output("btn-break", "children"), Output("btn-stop-inner", "disabled"), Output("timer", "children"),
             Output("load", "children"), Output("load-chip", "children"), Output("load-chip", "className"),
             Output("load-sub", "children"), Output("avatar", "src"), Output("avatar", "alt"),
             Output("fatigue-value", "children"), Output("fatigue-chip", "children"),
             Output("fatigue-chip", "className"), Output("fatigue", "children"),
             Output("dot-ecg", "className"), Output("q-ecg", "children"),
             Output("dot-gsr", "className"), Output("q-gsr", "children"),
             Output("break-clock", "children"), Output("break-note", "children"),
             Output("last-break-time", "children"), Output("last-break-chip", "children"),
             Output("last-break-chip", "className"), Output("last-break-note", "children"),
             Output("next-break-time", "children"), Output("next-break-chip", "children"),
             Output("next-break-chip", "className"), Output("next-break-note", "children"),
             Output("btn-fb-yes", "disabled"), Output("btn-fb-no", "disabled"), Output("fb-form", "style"),
             Output("fb-note", "children"), Output("calib-note", "children"),
             Output("act-alert", "style"), Output("act-alert-text", "children"),
             Output("start-panel", "style"), Output("start-note", "children"),
             Output("session-label", "children"), Output("load", "className")]


@app.callback(SCORE_OUT, Input("tick", "n_intervals"), State("action-msg", "data"))
def refresh(_n, action):
    t = now_ms()
    try:
        st = ss.status(db.fetch_events(), t, config.BASELINE_S)
        preds = db.fetch_predictions(st.session_id, t - TREND_MIN * 60_000) if st.session_id else []
        fresh = {k: (db.latest_sample_ms(tbl, st.session_id) if st.session_id else None)
                 for k, tbl in (("ecg", config.T_ECG), ("gsr", config.T_GSR))}
        acts = db.fetch_actuation(st.session_id) if st.session_id else []
    except Exception as e:
        out = [no_update] * len(SCORE_OUT)
        out[2], out[3] = (f"Can't reach the database ({e.__class__.__name__}). Check that Docker is running; "
                          "retrying every second."), "banner error"
        return out

    b = button_states(st.state)
    led = "led " + {ss.RECORDING: "recording", ss.BREAK: "break", ss.BASELINE: "baseline",
                    ss.CHECKIN: "checkin"}.get(st.state, "")
    state_txt = {ss.IDLE: "Not started", ss.BASELINE: "Measuring rest baseline", ss.RECORDING: "Recording",
                 ss.BREAK: "On a break", ss.CHECKIN: "Paused for your ratings",
                 ss.STOPPED: "Session stopped"}[st.state]

    # banner: one message at a time, most important first
    banner, bcls = "", "banner"
    if action and not action.get("ok") and action.get("error"):
        banner, bcls = f"That didn't work: {action.get('error')}", "banner error"
    elif st.state == ss.CHECKIN:
        banner = "Recording is paused while you rate how you feel. It resumes when you submit or cancel."
    elif st.state == ss.BASELINE:
        banner = (f"Sit still and relax for {fmt_hms(st.baseline_remaining_s)} more. "
                  "Your scores are measured against this resting level.")
    elif st.state == ss.RECORDING and no_load_streak(preds):
        banner, bcls = ("No cognitive-load reading: the ECG signal is too noisy. Press the electrodes firmly onto "
                        "the skin. If it doesn't recover, stop and start a new session.", "banner error")
    other = device_note(st)
    if other:   # added to, never replacing, the more urgent message above
        banner = f"{banner} {other}".strip()

    # cognitive load
    loads = [p["cognitive_load"] for p in preds if p["cognitive_load"] is not None]
    load_now = smoothed_load(preds) if loads and st.state == ss.RECORDING else None   # 3 min average
    chip_txt, chip_cls = LOAD_CHIP.get(load_band(load_now), ("", ""))
    load_cls = "metric"
    if load_now is not None:
        age = (t - max(p["ts_ms"] for p in preds if p["cognitive_load"] is not None)) / 1000
        if age > STALE_S:
            load_cls = "metric stale"
            load_sub = f"No new reading for {age:.0f} s. Check the sensor lights below."
        else:
            load_sub = (f"{config.LOAD_SMOOTH_MIN:g}-min average from heart-rate variability and skin response, "
                        f"updated {age:.0f} s ago.")
    else:
        load_sub = {ss.BASELINE: "Readings start after the rest baseline.", ss.BREAK: "Paused while you're on a break.",
                    ss.CHECKIN: "Paused while you rate how you feel.",
                    ss.RECORDING: "First reading in about 20 seconds."}.get(st.state, "Start a session to see readings.")

    # fatigue + avatar
    last = preds[-1] if preds else {}
    fat = last.get("fatigue")
    lvl = avatar_level(fat)
    f_txt, f_cls = FATIGUE_CHIP[lvl] if fat is not None else ("", "")
    if fat is None:
        fat_note = "Your tree shows how tired you are once a session starts."
    elif st.fatigue_start is not None:
        fat_note = f"Started at {st.fatigue_start:.0f}; rises while you study, paused during breaks."
    else:
        fat_note = "No start rating: estimated from time on task alone."
    caption = ("Tree avatar: " + {0: "feeling fresh", 1: "getting a little tired", 2: "tired",
                                  3: "exhausted, time to stop"}[lvl] if fat is not None
               else "Tree avatar showing your estimated fatigue")

    # signal lights
    def light(k, ok_flag):
        age = (t - fresh[k]) / 1000 if fresh[k] else None
        if st.state not in ss.STORE_STATES:
            return "dot", "Not recording"
        if age is None or age > FRESH_S:
            return "dot bad", "No data arriving"
        if ok_flag is False:
            return "dot bad", "Noisy signal"
        return "dot ok", "Good signal"

    ecg_ok, gsr_ok = quality_flags(preds) if st.state == ss.RECORDING else (None, None)
    e_cls, e_txt = light("ecg", ecg_ok)
    g_cls, g_txt = light("gsr", gsr_ok)

    # breaks
    open_brk = [s for s, e in st.breaks if e is None]
    closed = [(s, e) for s, e in st.breaks if e is not None]
    break_clock = f"On break for {fmt_ms((t - open_brk[-1]) / 1000)}" if st.state == ss.BREAK and open_brk else ""
    break_note = {ss.BREAK: "On a break. Press Resume when you're back.",
                  ss.RECORDING: "Recording and the timer pause until you resume.",
                  ss.BASELINE: "Breaks are available once recording starts."}.get(st.state, "")
    if closed:
        s0, e0 = closed[-1]
        lb_time, lb_chip, lb_cls = local_hm(e0), "Completed", "chip chip-low"
        n_b = len(closed)
        lb_note = f"Lasted {max(1, round((e0 - s0) / 60_000))} min. {n_b} break{'s' if n_b > 1 else ''} this session."
    else:
        lb_time, lb_chip, lb_cls, lb_note = placeholder(), "", "chip", "No breaks yet this session."
    rec = bl.break_due(st, t, fat, loads)   # same calculation as the soft-actuation alert
    if rec is not None:
        nb_time = local_hm(t + int(rec["due_in_min"] * 60_000))
        nb_chip, nb_cls = (("Due now", "chip chip-high") if rec["due"] else
                           (f"Due in {int(np.ceil(rec['due_in_min']))} min", "chip chip-mid"))
        # band named with its range (the same bands as the load chip above)
        band_txt = {"low": "low (under 20)", "moderate": "moderate (20–50)", "high": "high (over 50)"}
        nb_note = (f"{rec['interval_min']:.0f}-min block for fatigue {rec['fatigue_block_start']:.0f} at its start "
                   f"and {band_txt[rec['load_band']]} load. Take {rec['break_length_min']} min off.")
    else:
        nb_time, nb_chip, nb_cls = placeholder(), "", "chip"
        nb_note = "Calculated while you're recording."

    # feedback
    fb_disabled = not (st.state == ss.RECORDING and (load_now is not None or fat is not None))
    form_style = {} if st.state == ss.CHECKIN else {"display": "none"}
    recent = action and t - action.get("t", 0) < 8000
    if st.state == ss.CHECKIN and action and action.get("form_error"):
        fb_note = action["form_error"]
    elif recent and action.get("msg"):
        fb_note = action["msg"]
    elif fb_disabled and st.state != ss.CHECKIN:
        fb_note = "You can answer once scores are showing."
    else:
        fb_note = ""
    n_fb = last.get("n_feedback") or 0
    calib = (f"Adjusted for this session using {n_fb} of your rating{'s' if n_fb > 1 else ''}: "
             f"cognitive load {last.get('load_offset') or 0:+.0f}, fatigue {last.get('fatigue_offset') or 0:+.0f}."
             if n_fb else "")

    alert_style, alert_txt = active_alert(st, acts)

    can_start = st.state in (ss.IDLE, ss.STOPPED)
    start_style = {} if can_start else {"display": "none"}
    start_note = action.get("start_error", "") if (can_start and action) else ""
    session_label = "Last session" if st.state == ss.STOPPED else "Time on task"

    return (led, state_txt, banner, bcls, b["start_disabled"], b["break_disabled"], b["break_label"],
            b["stop_disabled"], fmt_hms(st.time_on_task_s),
            f"{load_now:.0f}" if load_now is not None else placeholder(), chip_txt, f"chip {chip_cls}".strip(),
            load_sub, app.get_asset_url(f"avatar/fatigue_{lvl}.svg"), caption,
            f"{fat:.0f}" if fat is not None else placeholder(), f_txt, f"chip {f_cls}".strip(), fat_note,
            e_cls, e_txt, g_cls, g_txt,
            break_clock, break_note, lb_time, lb_chip, lb_cls, lb_note, nb_time, nb_chip, nb_cls, nb_note,
            fb_disabled, fb_disabled, form_style, fb_note, calib, alert_style, alert_txt, start_style, start_note,
            session_label, load_cls)


@app.callback([Output("g-ecg-raw", "figure"), Output("g-ecg-filt", "figure"), Output("g-gsr-raw", "figure"),
               Output("g-gsr-phasic", "figure"), Output("g-rmssd", "figure"), Output("g-load", "figure")],
              Input("tick-signals", "n_intervals"), State("url", "pathname"))
def signals(_n, path):
    if PAGES.get(path or "/", "live") != "live":
        return [no_update] * 6
    t = now_ms()
    try:
        st = ss.status(db.fetch_events(), t, config.BASELINE_S)
        sid = st.session_id
        empty = (np.empty(0, np.int64), np.empty(0))
        te, xe = db.fetch_signal(config.T_ECG, sid, t - (ECG_VIEW_S + 2) * 1000, t) if sid else empty
        tg, xg = db.fetch_signal(config.T_GSR, sid, t - 180_000, t) if sid else empty
        preds = db.fetch_predictions(sid, t - TREND_MIN * 60_000) if sid else []
        base = db.fetch_baseline(sid) if sid else None
    except Exception:
        return [no_update] * 6

    re_, rg = (te - t) / 1000, (tg - t) / 1000          # seconds before now
    me, mg = re_ >= -ECG_VIEW_S, rg >= -GSR_VIEW_S
    ecg_rng, gsr_rng = [-ECG_VIEW_S, 0], [-GSR_VIEW_S, 0]
    f_raw_e = line_fig(re_[me], xe[me], CRIMSON, ecg_rng)
    # filtered on the slightly longer fetch, then cropped, so the filter edge sits off screen
    f_filt_e = (line_fig(re_[me], hrv.bandpass_qrs(xe, 250.0)[me], CRIMSON, ecg_rng) if len(xe) > 60
                else line_fig([], [], CRIMSON, ecg_rng))
    f_raw_g = line_fig(rg[mg], xg[mg], ROSE, gsr_rng)
    # same transform as the model: z-score, fixed sign, 0.05 Hz high-pass (180 s context)
    f_ph = (line_fig(rg[mg], gsrp.phasic(gsrp.GSR_SIGN * gsrp.zscore(xg), 10.0)[mg], ROSE, gsr_rng, "z")
            if len(xg) > 60 else line_fig([], [], ROSE, gsr_rng, "z"))

    pts = [p for p in preds if p.get("state") == ss.RECORDING and p.get("rmssd20_ms") is not None]
    f_r = line_fig([datetime.fromtimestamp(p["ts_ms"] / 1000) for p in pts], [p["rmssd20_ms"] for p in pts],
                   CRIMSON, [datetime.fromtimestamp((t - TREND_MIN * 60_000) / 1000), datetime.fromtimestamp(t / 1000)],
                   "ms", empty="Appears once recording starts")
    if pts:
        f_r.update_xaxes(ticksuffix="", tickformat="%H:%M")
        f_r.data[0].update(mode="lines+markers", marker={"size": 4})
        if base and base.get("ok") and base.get("rmssd20_ms") is not None:
            f_r.add_hline(y=base["rmssd20_ms"], line={"color": GREEN, "dash": "dash", "width": 1.5})
    return f_raw_e, f_filt_e, f_raw_g, f_ph, f_r, load_trend(preds, t)


def load_trend(preds: list[dict], t: int) -> go.Figure:
    """Cognitive load over the last TREND_MIN minutes on a fixed 0-100 scale, with faint
    lines at the load-band limits (20 / 50) so the chip's band is visible as a position.
    Plots the same LOAD_SMOOTH_MIN average as the score, so the line ends at the number."""
    pts = [p for p in preds if p.get("state") == ss.RECORDING and p.get("cognitive_load") is not None]
    fig = line_fig([datetime.fromtimestamp(p["ts_ms"] / 1000) for p in pts],
                   [smoothed_load(pts, p["ts_ms"]) for p in pts],
                   CRIMSON, [datetime.fromtimestamp((t - TREND_MIN * 60_000) / 1000), datetime.fromtimestamp(t / 1000)],
                   empty="Trend appears once readings start")
    fig.update_layout(margin={"l": 26, "r": 4, "t": 4, "b": 4})
    if pts:
        fig.update_xaxes(visible=False)
        fig.update_yaxes(range=[0, 100], tickvals=[config.BREAK_LOAD_LOW_BELOW, config.BREAK_LOAD_HIGH_ABOVE],
                         showgrid=True, title=None)
    return fig


@app.callback([Output("history-table", "children"), Output("home-summary", "children")],
              Input("url", "pathname"), Input("tick-slow", "n_intervals"))
def history(_path, _n):
    try:
        rows = db.session_summaries(now_ms())
    except Exception as e:
        msg = html.P(f"Can't reach the database ({e.__class__.__name__}). Check that Docker is running.",
                     className="card-note")
        return msg, msg
    head = html.Thead(html.Tr([html.Th(h) for h in ("Date", "Start", "Time on task", "Breaks",
                                                    "Avg cognitive load", "Fatigue at end", "Data")]))
    body = html.Tbody([html.Tr([
        html.Td(datetime.fromtimestamp(r["start_ms"] / 1000).strftime("%a %d %b")),
        html.Td(local_hm(r["start_ms"])),
        html.Td(fmt_hms(r["time_on_task_s"])),
        html.Td(str(r["breaks"])),
        html.Td(f"{r['mean_load']:.0f}" if r["mean_load"] is not None else "–"),
        html.Td(f"{r['fatigue']:.0f}" if r["fatigue"] is not None else "–"),
        html.Td(html.Span("Test data" if r["synthetic"] else ("Sensor" if r["has_samples"] else "No samples"),
                          className="chip " + ("chip-mid" if r["synthetic"] else "chip-low"))),
    ]) for r in rows])
    table = (html.Table([head, body], className="table") if rows else
             html.P("No sessions yet. Start one from Live data.", className="card-note"))

    today = datetime.now().date()
    real_today = [r for r in rows if datetime.fromtimestamp(r["start_ms"] / 1000).date() == today
                  and not r["synthetic"]]
    tot = sum(r["time_on_task_s"] for r in real_today)
    loads = [r["mean_load"] for r in real_today if r["mean_load"] is not None]
    cards = [
        html.Div(className="card", children=[html.H3("Sessions today"),
                                             html.Div(str(len(real_today)), className="score-value")]),
        html.Div(className="card", children=[html.H3("Time on task today"),
                                             html.Div(fmt_hms(tot), className="score-value")]),
        html.Div(className="card", children=[html.H3("Average cognitive load today"),
                                             html.Div(f"{np.mean(loads):.0f}" if loads else placeholder(),
                                                      className="score-value")]),
    ]
    return table, cards


def main() -> None:
    db.setup_tables()
    # debug=False: the Dash debugger allows code execution from the browser.
    app.run(host=config.DASH_HOST, port=config.DASH_PORT, debug=False)


if __name__ == "__main__":
    main()
