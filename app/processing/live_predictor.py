"""Live cognitive-load and fatigue predictions every 10 s, reading and writing QuestDB.

Run: python -m app.processing.live_predictor
"""

from __future__ import annotations

import logging
import signal
import time

import numpy as np

from app import config
from app import session_state as ss
from app.processing import feedback as fb
from app.processing import live_features as lf
from app.storage import questdb as db

log = logging.getLogger("live_predictor")
_running = True


def _stop(*_):
    global _running
    _running = False


def now_ms() -> int:
    return int(time.time() * 1000)   # UTC epoch ms


def ensure_baseline(st: ss.Status) -> dict | None:
    b = db.fetch_baseline(st.session_id)
    if b is not None:
        return b
    t, x = db.fetch_signal(config.T_ECG, st.session_id, st.start_ms, st.baseline_end_ms)
    b = lf.baseline_ecg(t, x, st.start_ms, st.baseline_end_ms)
    db.insert_baseline(now_ms(), st.session_id, b)
    log.info("baseline %s: RMSSD20 %.1f ms (%d/%d spans ok) %s", st.session_id, b["rmssd20_ms"],
             b["ecg_spans_ok"], b["ecg_spans_total"], b["detail"])
    return b


def session_offsets(session_id: str) -> tuple[float, float, int]:
    """Per-session corrections from "No" feedback (app/processing/feedback.py):
    shrunk mean of rating - mean UNCORRECTED prediction over each rated span."""
    rated = [f for f in db.fetch_feedback(session_id) if f["answer"] == "no" and f["rtlx"] is not None]
    if not rated:
        return 0.0, 0.0, 0
    preds = db.fetch_predictions(session_id, min(f["span_start_ms"] for f in rated))
    load_res, fat_res = [], []
    for f in rated:
        span = [p for p in preds if f["span_start_ms"] <= p["ts_ms"] < f["span_end_ms"]
                and p["state"] == ss.RECORDING]
        load_res.append(fb.residual(f["rtlx"], [p["cognitive_load_raw"] for p in span]))
        fat_res.append(fb.residual(f["fatigue_rating"],
                                   [p["fatigue_raw"] if p["fatigue_raw"] is not None else p["fatigue"]
                                    for p in span]))
    lo, n_l = fb.session_offset(load_res)
    fo, n_f = fb.session_offset(fat_res)
    return lo, fo, max(n_l, n_f)


def step(load_m: dict, fat_m: dict, last_span_end: dict) -> None:
    t_now = now_ms()
    st = ss.status(db.fetch_events(), t_now, config.BASELINE_S)
    if st.state in (ss.IDLE, ss.STOPPED):
        return
    tot_min = st.time_on_task_s / 60
    load_off, fat_off, n_fb = session_offsets(st.session_id)
    fatigue_raw, _ = lf.predict_fatigue(fat_m, tot_min, st.fatigue_start)
    pred = {"session_id": st.session_id, "state": st.state, "fatigue_start": st.fatigue_start,
            "fatigue": lf.clamp_score(fatigue_raw + fat_off), "fatigue_raw": fatigue_raw,
            "load_offset": load_off, "fatigue_offset": fat_off, "n_feedback": n_fb,
            "time_on_task_min": tot_min, "load_model": config.LOAD_MODEL_PATH.name,
            "fatigue_model": config.FATIGUE_MODEL_PATH.name}

    if st.state == ss.RECORDING:
        bl = ensure_baseline(st)
        b = t_now - config.INGEST_LAG_S * 1000
        a = b - config.SPAN_S * 1000
        if st.recorded_overlap_ok(a, b) and bl and bl["ok"] and b - last_span_end.get(st.session_id, 0) >= 5000:
            t_e, x_e = db.fetch_signal(config.T_ECG, st.session_id, b - config.ECG_CONTEXT_S * 1000, b)
            r20, ecg_ok = lf.span_rmssd(t_e, x_e, a, b)
            t_g, x_g = db.fetch_signal(config.T_GSR, st.session_id, st.start_ms, b)
            auc, bl_auc = lf.gsr_span_and_baseline(t_g, x_g, st.start_ms, st.baseline_end_ms, a, b)
            feats = {"d_rmssd20_ms": r20 - bl["rmssd20_ms"] if ecg_ok else float("nan"),
                     "d_phasic_auc20": auc - bl_auc}
            raw = lf.predict_linear(load_m, feats)
            pred.update(feats, rmssd20_ms=r20, ecg_ok=ecg_ok, gsr_ok=bool(np.isfinite(feats["d_phasic_auc20"])),
                        cognitive_load_raw=raw, cognitive_load=lf.clamp_score(raw + load_off))
            last_span_end[st.session_id] = b
            log.info("load %s (offset %+.1f, ECG ok %s) fatigue %.0f (offset %+.1f), time on task %.1f min",
                     "-" if not np.isfinite(raw) else f"{raw:.1f}", load_off, ecg_ok, pred["fatigue"], fat_off,
                     tot_min)
        elif bl and not bl["ok"]:
            pred["ecg_ok"] = False   # baseline unusable -> no load prediction this session
    db.insert_prediction(t_now, pred)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    load_m, fat_m = lf.load_model(config.LOAD_MODEL_PATH), lf.load_model(config.FATIGUE_MODEL_PATH)
    log.info("models: load %s (fitted %s), fatigue %s (fitted %s)", config.LOAD_MODEL_PATH.name,
             load_m.get("fitted_utc"), config.FATIGUE_MODEL_PATH.name, fat_m.get("fitted_utc"))
    db.setup_tables()
    last_span_end: dict = {}
    mtimes = {p: p.stat().st_mtime for p in (config.LOAD_MODEL_PATH, config.FATIGUE_MODEL_PATH)}
    while _running:
        t0 = time.monotonic()
        try:
            # A refit (e.g. with feedback rows) rewrites the model JSON: load it without a restart.
            for path in mtimes:
                if path.stat().st_mtime != mtimes[path]:
                    mtimes[path] = path.stat().st_mtime
                    if path == config.LOAD_MODEL_PATH:
                        load_m = lf.load_model(path)
                    else:
                        fat_m = lf.load_model(path)
                    log.info("reloaded %s (fitted %s)", path.name, lf.load_model(path).get("fitted_utc"))
            step(load_m, fat_m, last_span_end)
        except Exception as e:   # DB restart, transient network error: log and keep going
            log.warning("prediction step failed: %s", e)
        time.sleep(max(0.0, config.PREDICT_EVERY_S - (time.monotonic() - t0)))
    log.info("stopped cleanly")


if __name__ == "__main__":
    main()
