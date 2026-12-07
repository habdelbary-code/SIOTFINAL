"""All QuestDB reads and writes of the live system: raw samples, session events, baselines and predictions."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

import numpy as np
import psycopg2

from app import config

DDL = {
    # raw ADC counts; session_id lets the predictor pick one session's data
    config.T_ECG: "ts TIMESTAMP, session_id SYMBOL, device SYMBOL, value LONG",
    config.T_GSR: "ts TIMESTAMP, session_id SYMBOL, device SYMBOL, value LONG",
    config.T_EVENTS: "ts TIMESTAMP, session_id SYMBOL, event SYMBOL, detail VARCHAR",
    config.T_BASELINES: ("ts TIMESTAMP, session_id SYMBOL, rmssd20_ms DOUBLE, ecg_spans_ok INT, "
                         "ecg_spans_total INT, ok BOOLEAN, detail VARCHAR"),
    config.T_PRED: ("ts TIMESTAMP, session_id SYMBOL, state SYMBOL, cognitive_load DOUBLE, "
                    "cognitive_load_raw DOUBLE, fatigue DOUBLE, time_on_task_min DOUBLE, "
                    "d_rmssd20_ms DOUBLE, d_phasic_auc20 DOUBLE, rmssd20_ms DOUBLE, "
                    "ecg_ok BOOLEAN, gsr_ok BOOLEAN, load_model VARCHAR, fatigue_model VARCHAR, "
                    "fatigue_raw DOUBLE, load_offset DOUBLE, fatigue_offset DOUBLE, n_feedback INT, fatigue_start DOUBLE"),
    # "Does this match how you feel?" answers (app/processing/feedback.py). Ratings are
    # NULL for "yes" answers; span = the minutes the rating describes.
    config.T_FEEDBACK: ("ts TIMESTAMP, session_id SYMBOL, answer SYMBOL, span_start_ms LONG, span_end_ms LONG, "
                        "shown_load DOUBLE, shown_fatigue DOUBLE, mental DOUBLE, performance DOUBLE, "
                        "effort DOUBLE, frustration DOUBLE, rtlx DOUBLE, fatigue_rating DOUBLE"),
}
# Soft actuation (app/actuation/soft_actuation.py): alerts raised and dismissals.
DDL[config.T_ACTUATION] = ("ts TIMESTAMP, session_id SYMBOL, kind SYMBOL, value DOUBLE, sound BOOLEAN, "
                           "message VARCHAR")
# Columns added after a table was first created (QuestDB 8.1 has no ADD COLUMN IF NOT EXISTS).
# fatigue_start = the start rating the fatigue prediction was anchored on (NULL = model fallback).
MIGRATIONS = {config.T_PRED: {"fatigue_raw": "DOUBLE", "load_offset": "DOUBLE", "fatigue_offset": "DOUBLE",
                              "fatigue_start": "DOUBLE",
                              "n_feedback": "INT"}}
PARTITION = {config.T_ECG: "DAY", config.T_GSR: "DAY"}   # others are tiny -> MONTH

_local = threading.local()


def ilp_conf() -> str:
    """ILP-over-HTTP connection string with basic auth. The values come from .env."""
    return (f"http::addr={config.QDB_HOST}:{config.QDB_HTTP_PORT};"
            f"username={config.env('QDB_HTTP_USER')};password={config.env('QDB_HTTP_PASSWORD')};")


def _connect():
    conn = psycopg2.connect(host=config.QDB_HOST, port=config.QDB_PG_PORT, dbname=config.QDB_PG_DB,
                            user=config.env("QDB_PG_USER"), password=config.env("QDB_PG_PASSWORD"),
                            connect_timeout=3)
    conn.autocommit = True
    return conn


@contextmanager
def cursor():
    """One connection per thread (Dash callbacks run in threads); reconnect on error."""
    conn = getattr(_local, "conn", None)
    if conn is None or conn.closed:
        conn = _local.conn = _connect()
    try:
        with conn.cursor() as cur:
            yield cur
    except psycopg2.Error:
        try:
            conn.close()
        finally:
            _local.conn = None
        raise


def table_columns(name: str) -> set[str]:
    with cursor() as cur:
        cur.execute('SELECT "column" FROM table_columns(%s)', (name,))
        return {r[0] for r in cur.fetchall()}


def setup_tables() -> None:
    """Create the live-system tables if missing and add any newer columns
    (idempotent; never drops anything)."""
    with cursor() as cur:
        for name, cols in DDL.items():
            cur.execute(f"CREATE TABLE IF NOT EXISTS {name} ({cols}) TIMESTAMP(ts) "
                        f"PARTITION BY {PARTITION.get(name, 'MONTH')} WAL")
    for name, cols in MIGRATIONS.items():
        missing = {c: t for c, t in cols.items() if c not in table_columns(name)}
        for c, t in missing.items():
            # app.main starts four services that all run this at once: if two ALTER the same
            # column, the loser's "duplicate column" means it now exists, so it's not an error.
            try:
                with cursor() as cur:
                    cur.execute(f"ALTER TABLE {name} ADD COLUMN {c} {t}")
            except psycopg2.DatabaseError as e:
                if "duplicate column" not in str(e):
                    raise
        # WAL tables apply ALTERs asynchronously: wait until the columns exist (max 5 s)
        for _ in range(50):
            if not missing or set(missing) <= table_columns(name):
                break
            time.sleep(0.1)


def _ts(ms: int) -> int:
    return int(ms) * 1000   # QuestDB timestamps are epoch microseconds


# --- session events ----------------------------------------------------------
def insert_event(ts_ms: int, session_id: str, event: str, detail: str = "") -> None:
    with cursor() as cur:
        cur.execute(f"INSERT INTO {config.T_EVENTS} (ts, session_id, event, detail) "
                    "VALUES (cast(%s AS timestamp), %s, %s, %s)", (_ts(ts_ms), session_id, event, detail))


def fetch_events(days: int = 2) -> list[dict]:
    with cursor() as cur:
        cur.execute(f"SELECT cast(ts AS long), session_id, event, detail FROM {config.T_EVENTS} "
                    f"WHERE ts > dateadd('d', -{int(days)}, now()) ORDER BY ts")
        return [{"ts_ms": us // 1000, "session_id": sid, "event": ev, "detail": det or ""}
                for us, sid, ev, det in cur.fetchall()]


# --- raw signals ---------------------------------------------------------------
def fetch_signal(table: str, session_id: str, a_ms: int, b_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """(t_ms int64, value float) of one session in [a, b), time-ordered."""
    with cursor() as cur:
        cur.execute(f"SELECT cast(ts AS long), value FROM {table} WHERE session_id = %s "
                    "AND ts >= cast(%s AS timestamp) AND ts < cast(%s AS timestamp) ORDER BY ts",
                    (session_id, _ts(a_ms), _ts(b_ms)))
        rows = cur.fetchall()
    if not rows:
        return np.empty(0, np.int64), np.empty(0)
    a = np.asarray(rows, dtype=np.float64)
    return (a[:, 0] // 1000).astype(np.int64), a[:, 1]


def latest_sample_ms(table: str, session_id: str) -> int | None:
    with cursor() as cur:
        cur.execute(f"SELECT max(cast(ts AS long)) FROM {table} WHERE session_id = %s", (session_id,))
        v = cur.fetchone()[0]
    return None if v is None else int(v) // 1000


# --- baselines and predictions --------------------------------------------------
def insert_baseline(ts_ms: int, session_id: str, b: dict) -> None:
    with cursor() as cur:
        cur.execute(f"INSERT INTO {config.T_BASELINES} (ts, session_id, rmssd20_ms, ecg_spans_ok, "
                    "ecg_spans_total, ok, detail) VALUES (cast(%s AS timestamp), %s, %s, %s, %s, %s, %s)",
                    (_ts(ts_ms), session_id, b["rmssd20_ms"], b["ecg_spans_ok"], b["ecg_spans_total"],
                     b["ok"], b["detail"]))


def fetch_baseline(session_id: str) -> dict | None:
    with cursor() as cur:
        cur.execute(f"SELECT rmssd20_ms, ecg_spans_ok, ecg_spans_total, ok, detail FROM {config.T_BASELINES} "
                    "WHERE session_id = %s ORDER BY ts DESC LIMIT 1", (session_id,))
        r = cur.fetchone()
    if r is None:
        return None
    return dict(zip(("rmssd20_ms", "ecg_spans_ok", "ecg_spans_total", "ok", "detail"), r))


PRED_COLS = ("session_id", "state", "cognitive_load", "cognitive_load_raw", "fatigue", "time_on_task_min",
             "d_rmssd20_ms", "d_phasic_auc20", "rmssd20_ms", "ecg_ok", "gsr_ok", "load_model", "fatigue_model",
             "fatigue_raw", "load_offset", "fatigue_offset", "n_feedback", "fatigue_start")


def _clean(v):
    """NaN -> NULL; numpy scalars -> Python types."""
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def insert_prediction(ts_ms: int, p: dict) -> None:
    with cursor() as cur:
        cur.execute(f"INSERT INTO {config.T_PRED} (ts, {', '.join(PRED_COLS)}) VALUES "
                    f"(cast(%s AS timestamp), {', '.join(['%s'] * len(PRED_COLS))})",
                    (_ts(ts_ms), *[_clean(p.get(c)) for c in PRED_COLS]))


def fetch_predictions(session_id: str, since_ms: int) -> list[dict]:
    with cursor() as cur:
        cur.execute(f"SELECT cast(ts AS long), {', '.join(PRED_COLS)} FROM {config.T_PRED} "
                    "WHERE session_id = %s AND ts >= cast(%s AS timestamp) ORDER BY ts",
                    (session_id, _ts(since_ms)))
        return [{"ts_ms": r[0] // 1000, **dict(zip(PRED_COLS, r[1:]))} for r in cur.fetchall()]


FEEDBACK_COLS = ("session_id", "answer", "span_start_ms", "span_end_ms", "shown_load", "shown_fatigue",
                 "mental", "performance", "effort", "frustration", "rtlx", "fatigue_rating")


def insert_feedback(ts_ms: int, f: dict) -> None:
    with cursor() as cur:
        cur.execute(f"INSERT INTO {config.T_FEEDBACK} (ts, {', '.join(FEEDBACK_COLS)}) VALUES "
                    f"(cast(%s AS timestamp), {', '.join(['%s'] * len(FEEDBACK_COLS))})",
                    (_ts(ts_ms), *[_clean(f.get(c)) for c in FEEDBACK_COLS]))


def fetch_feedback(session_id: str | None = None, days: int = 365) -> list[dict]:
    """Feedback rows (one session, or all within `days`), time-ordered."""
    where = "session_id = %s" if session_id else f"ts > dateadd('d', -{int(days)}, now())"
    with cursor() as cur:
        cur.execute(f"SELECT cast(ts AS long), {', '.join(FEEDBACK_COLS)} FROM {config.T_FEEDBACK} "
                    f"WHERE {where} ORDER BY ts", (session_id,) if session_id else None)
        return [{"ts_ms": r[0] // 1000, **dict(zip(FEEDBACK_COLS, r[1:]))} for r in cur.fetchall()]


ACT_COLS = ("session_id", "kind", "value", "sound", "message")


def insert_actuation(ts_ms: int, row: dict) -> None:
    with cursor() as cur:
        cur.execute(f"INSERT INTO {config.T_ACTUATION} (ts, {', '.join(ACT_COLS)}) VALUES "
                    f"(cast(%s AS timestamp), {', '.join(['%s'] * len(ACT_COLS))})",
                    (_ts(ts_ms), *[_clean(row.get(c)) for c in ACT_COLS]))


def fetch_actuation(session_id: str) -> list[dict]:
    with cursor() as cur:
        cur.execute(f"SELECT cast(ts AS long), {', '.join(ACT_COLS)} FROM {config.T_ACTUATION} "
                    "WHERE session_id = %s ORDER BY ts", (session_id,))
        return [{"ts_ms": r[0] // 1000, **dict(zip(ACT_COLS, r[1:]))} for r in cur.fetchall()]


def session_summaries(now_ms: int, days: int = 30) -> list[dict]:
    """One row per session in the last `days` days, newest first: start, state,
    time on task, breaks, mean cognitive load, latest fatigue, and whether the
    samples came from the SYNTHETIC fake Pico (device name)."""
    from app import session_state as ss   # local import: session_state has no DB code
    events = fetch_events(days=days)
    with cursor() as cur:
        cur.execute(f"SELECT session_id, avg(cognitive_load), max(fatigue) FROM {config.T_PRED} "
                    f"WHERE ts > dateadd('d', -{int(days)}, now()) GROUP BY session_id")
        agg = {sid: (load, fat) for sid, load, fat in cur.fetchall()}
        cur.execute(f"SELECT DISTINCT session_id, device FROM {config.T_ECG} "
                    f"WHERE ts > dateadd('d', -{int(days)}, now())")
        devices: dict[str, set] = {}
        for sid, dev in cur.fetchall():
            devices.setdefault(sid, set()).add(dev)
    out = []
    for sid in {e["session_id"] for e in events}:
        st = ss.status([e for e in events if e["session_id"] == sid], now_ms, config.BASELINE_S)
        if st.start_ms is None:
            continue
        load, fat = agg.get(sid, (None, None))
        devs = devices.get(sid, set())
        out.append({"session_id": sid, "start_ms": st.start_ms, "state": st.state,
                    "time_on_task_s": st.time_on_task_s, "breaks": len(st.breaks),
                    "mean_load": load, "fatigue": fat,
                    "synthetic": any("SYNTHETIC" in d for d in devs) or "SYNTHETIC" in sid,
                    "has_samples": bool(devs)})
    return sorted(out, key=lambda r: -r["start_ms"])


if __name__ == "__main__":
    setup_tables()
    print("QuestDB tables ready:", ", ".join(DDL))
