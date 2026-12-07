"""Combine the KPI test logs into analysis/results/system_performance.json (aggregates only).

Run: python analysis/kpi/compute_system_performance.py --session-id ID --latency L.csv --resources R.csv --access A.json --kpi9 K.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from app import config, session_state as ss  # noqa: E402
from app.storage import questdb as q  # noqa: E402

NOMINAL_HZ = {"ecg": 250.0, "gsr": 10.0}
TABLE = {"ecg": config.T_ECG, "gsr": config.T_GSR}
BOUNDARY_MS = 2000
RESP_OK_S = 10.5
PORTS = (9000, 8812, 9009, 8050, 8883)


def r(x, d=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def segments(st: ss.Status) -> list[tuple[str, int, int]]:
    pauses = sorted([(a, b, "break") for a, b in st.breaks] + [(a, b, "checkin") for a, b in st.checkins])
    segs, t, k = [("baseline", st.start_ms, st.baseline_end_ms)], st.baseline_end_ms, 1
    nb = 0
    for a, b, kind in pauses:
        b = b if b is not None else st.stop_ms
        segs.append((f"recording_{k}", t, a))
        nb += kind == "break"
        segs.append((f"{kind}_{nb}" if kind == "break" else f"checkin_{k}", a, b))
        t, k = b, k + 1
    segs.append((f"recording_{k}", t, st.stop_ms))
    return [s for s in segs if s[2] > s[1]]


def timestamps(stream: str, sid: str, a: int, b: int) -> np.ndarray:
    return q.fetch_signal(TABLE[stream], sid, a, b)[0]


def acquisition(sid: str, segs, pauses) -> tuple[dict, dict, dict]:
    out, boundary, in_pause = {}, {}, {}
    for stream, hz in NOMINAL_HZ.items():
        dt = 1000.0 / hz
        out[stream] = {}
        for name, a, b in segs:
            t = timestamps(stream, sid, a, b)
            dur = (b - a) / 1000
            exp = dur * hz
            d = np.diff(t)
            g = d[d > 2 * dt]
            out[stream][name] = {"samples": int(t.size), "duration_s": r(dur, 1), "rate_hz": r(t.size / dur, 2),
                                 "expected": int(round(exp)), "loss_pct": r(100 * (1 - t.size / exp), 2),
                                 "gaps": int(g.size), "gap_total_s": r(float(np.sum(g - dt)) / 1000, 2)}
        b_res = []
        for a, b in pauses:
            for edge, (lo, hi) in (("before_pause_start", (a - BOUNDARY_MS, a)), ("after_pause_end", (b, b + BOUNDARY_MS))):
                n = timestamps(stream, sid, lo, hi).size
                b_res.append({"edge": edge, "at_utc_ms": a if edge.startswith("before") else b,
                              "expected": int(BOUNDARY_MS / dt), "stored": int(n),
                              "lost": int(BOUNDARY_MS / dt) - int(n)})
        boundary[stream] = b_res
        # Samples stored inside a pause: where do their (Pico) timestamps fall? The bridge decides
        # store/drop by ARRIVAL time (state re-read every 0.5 s), so samples timestamped just before
        # Resume arrive after it (pipeline delay) and are stored; samples timestamped just before
        # Break/Stop arrive after it and are dropped (the boundary loss above).
        ip = []
        for a, b in pauses:
            t = timestamps(stream, sid, a, b)
            ip.append({"pause_start_utc_ms": a, "n": int(t.size),
                       "first_ms_after_pause_start": int(t[0] - a) if t.size else None,
                       "last_ms_before_pause_end": int(b - t[-1]) if t.size else None,
                       "span_ms": int(t[-1] - t[0]) if t.size else None})
        stop = segs[-1][2]
        tl = timestamps(stream, sid, stop - 10_000, stop)
        in_pause[stream] = {"n": int(sum(x["n"] for x in ip)), "per_pause": ip,
                            "last_sample_before_stop_ms": int(stop - tl[-1]) if tl.size else None,
                            "lost_at_stop": int(round((stop - tl[-1]) / dt)) - 1 if tl.size else None}
    return out, boundary, in_pause


def responsiveness(sid: str, segs, st: ss.Status) -> dict:
    preds = q.fetch_predictions(sid, st.start_ms - 1)
    ts = np.array(sorted(p["ts_ms"] for p in preds), dtype=np.int64)
    rec = [(a, b) for n, a, b in segs if n.startswith("recording")]
    iv = []
    for a, b in rec:
        x = ts[(ts >= a) & (ts < b)]
        iv += list(np.diff(x) / 1000)
    iv = np.array(iv)
    # During a break the predictor still writes a row every 10 s with fatigue only (time on task
    # frozen) so the avatar stays current; cognitive load is empty. Count both kinds.
    load_ts = np.array(sorted(p["ts_ms"] for p in preds if p.get("cognitive_load") is not None), dtype=np.int64)
    inb = lambda x: int(sum(((x > a) & (x < (b or st.stop_ms))).sum() for a, b in st.breaks))  # noqa: E731
    in_break, load_in_break = inb(ts), inb(load_ts)
    firsts, first_loads = [], []
    for a, b in st.breaks:
        after = ts[ts >= b] if b else np.array([])
        firsts.append(r((after[0] - b) / 1000, 1) if after.size else None)
        la = load_ts[load_ts >= b] if b else np.array([])
        first_loads.append(r((la[0] - b) / 1000, 1) if la.size else None)
    first_rec = ts[ts >= st.baseline_end_ms]
    return {"predictions_total": int(ts.size), "intervals_n": int(iv.size),
            "interval_median_s": r(np.median(iv)) if iv.size else None,
            "interval_min_s": r(iv.min()) if iv.size else None, "interval_max_s": r(iv.max()) if iv.size else None,
            "pct_le_10_5_s": r(100 * np.mean(iv <= RESP_OK_S), 1) if iv.size else None,
            "predictions_during_break": in_break,
            "load_estimates_during_break": load_in_break,
            "break_rows_note": "rows written during a break carry fatigue only (cognitive_load empty), by design",
            "first_row_after_resume_s": firsts[0] if len(firsts) == 1 else firsts,
            "first_load_estimate_after_resume_s": first_loads[0] if len(first_loads) == 1 else first_loads,
            "first_after_baseline_s": r((first_rec[0] - st.baseline_end_ms) / 1000, 1) if first_rec.size else None}


def signal_quality(sid: str, segs) -> dict:
    """Aggregates only: share of ECG samples at the 16-bit ADC rails per segment, the stored
    baseline verdict, and how many prediction rows carry a load estimate. Explains a session
    where the system ran on time but produced no cognitive-load estimate."""
    out = {}
    for name, a, b in segs:
        if name.startswith("break"):
            continue
        v = q.fetch_signal(config.T_ECG, sid, a, b)[1]
        if v.size:
            out[name] = {"ecg_pct_at_low_rail": r(100 * np.mean(v <= 100), 1),
                         "ecg_pct_at_high_rail": r(100 * np.mean(v >= 64000), 1)}
    bl = q.fetch_baseline(sid) or {}
    preds = q.fetch_predictions(sid, segs[0][1] - 1)
    rec = [p for p in preds if p["state"] == "recording"]
    out["baseline"] = {**out.get("baseline", {}), "ok": bl.get("ok"), "detail": bl.get("detail")}
    out["recording_rows_with_load_estimate"] = f"{sum(p['cognitive_load'] is not None for p in rec)}/{len(rec)}"
    return out


def latency(path: Path | None, st: ss.Status, device: str | None) -> dict:
    if not path or not path.exists():
        return {"status": "not_measured", "reason": "no latency log"}
    rows = [x for x in csv.DictReader(open(path)) if st.start_ms <= float(x["recv_utc_ms"]) <= st.stop_ms
            and (not device or x["device"] == device)]
    out = {"batches": len(rows), "device": device,
           "definition": "batch latency = laptop receive time - Pico timestamp of the LAST sample in the batch; "
                         "first-sample latency = receive - t0 (adds batch-filling time). Raw: the Pico-laptop clock "
                         "offset is included, not corrected.",
           "receive_time_source": "the bridge stores no receive time; a separate subscriber with its own client id "
                                  "logged arrival times (analysis/kpi/latency_logger.py)"}
    for stream in ("ecg", "gsr"):
        rs = [x for x in rows if x["stream"] == stream]
        if not rs:
            continue
        recv = np.array([float(x["recv_utc_ms"]) for x in rs])
        t0 = np.array([float(x["t0_utc_ms"]) for x in rs])
        last = t0 + (np.array([int(x["n"]) for x in rs]) - 1) * np.array([float(x["dt_ms"]) for x in rs])
        lat, lat0 = recv - last, recv - t0
        out[f"{stream}_batches"] = len(rs)
        out[f"{stream}_median_ms"] = r(np.median(lat), 1)
        out[f"{stream}_p95_ms"] = r(np.percentile(lat, 95), 1)
        out[f"{stream}_min_ms"] = r(lat.min(), 1)
        out[f"{stream}_max_ms"] = r(lat.max(), 1)
        out[f"{stream}_first_sample_median_ms"] = r(np.median(lat0), 1)
    mins = [out[k] for k in ("ecg_min_ms", "gsr_min_ms") if k in out]
    out["clock_offset_note"] = (
        "Raw values, NOT offset-corrected. They contain network+broker delay plus the Pico-laptop clock "
        "offset (earlier estimate: Pico ~0.77 s behind the laptop, which would add ~770 ms). The smallest "
        f"batch latency observed here is {min(mins) if mins else 'n/a'} ms, below 770 ms, so today's offset "
        "differs from that estimate. Delay and offset cannot be separated without a two-way time-sync "
        "measurement (e.g. an NTP-style ping between Pico and laptop), which was not done.")
    return out


def resources(path: Path | None, segs) -> dict:
    if not path or not path.exists():
        return {"status": "not_measured", "reason": "no resource log"}
    rows = list(csv.DictReader(open(path)))
    keep = [(a, b) for n, a, b in segs if n.startswith(("recording", "baseline"))]
    out = {}
    for proc in sorted({x["process"] for x in rows}):
        rs = [x for x in rows if x["process"] == proc and any(a <= int(x["ts_utc_ms"]) < b for a, b in keep)]
        if not rs:
            continue
        cpu = np.array([float(x["cpu_pct"]) for x in rs])
        rss = np.array([float(x["rss_mb"]) for x in rs])
        out[proc] = {"samples": len(rs), "cpu_mean_pct": r(cpu.mean(), 1), "cpu_max_pct": r(cpu.max(), 1),
                     "rss_mean_mb": r(rss.mean(), 1), "rss_max_mb": r(rss.max(), 1)}
    out["method"] = "macOS ps every 5 s (%cpu is a decaying average; RSS in MiB), baseline + recording states"
    return out


def port_bindings() -> dict:
    ls = subprocess.run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
    dc = subprocess.run(["docker", "compose", "ps", "--format", "{{.Name}}\t{{.Ports}}"], cwd=REPO_ROOT,
                        capture_output=True, text=True).stdout
    out = {}
    for p in PORTS:
        addrs = sorted({m.group(1) for m in re.finditer(r"\s(\S+):%d \(LISTEN\)" % p, ls)})
        pub = sorted({m.group(0) for m in re.finditer(r"[\d.:\[\]]+:%d->%d/tcp" % (p, p), dc)})
        out[str(p)] = {"listening": addrs or "not listening", "docker_published": pub or "not published"}
    return out


def load_session(sid: str):
    events = [e for e in q.fetch_events(days=30) if e["session_id"] == sid]
    if not events:
        raise SystemExit(f"no events for session {sid}")
    stop = next((e["ts_ms"] for e in events if e["event"] == "stop"), None)
    if stop is None:
        raise SystemExit(f"session {sid} has no stop event yet")
    st = ss.status(events, stop + 1, config.BASELINE_S)
    st.stop_ms = stop
    segs = segments(st)
    pauses = [(x, y if y is not None else stop) for x, y in st.breaks + st.checkins]
    with q.cursor() as cur:
        cur.execute(f"SELECT DISTINCT device FROM {config.T_ECG} WHERE session_id = %s", (sid,))
        devices = [d for (d,) in cur.fetchall()]
    return st, segs, pauses, devices


def previous_attempt(sid: str) -> dict:
    """Short summary of an earlier attempt kept for the record (e.g. a session whose ECG failed
    the quality gate): loss per segment, signal quality, prediction timing."""
    st, segs, pauses, devices = load_session(sid)
    acq, _, in_pause = acquisition(sid, segs, pauses)
    rs = responsiveness(sid, segs, st)
    return {"session_id": sid, "device": devices,
            "segments_s": {n: r((y - x) / 1000, 1) for n, x, y in segs},
            "loss_pct": {k: {n: v["loss_pct"] for n, v in seg.items()} for k, seg in acq.items()},
            "gaps": {k: sum(v["gaps"] for v in seg.values()) for k, seg in acq.items()},
            "samples_in_break": {k: v["n"] for k, v in in_pause.items()},
            "prediction_interval_median_s": rs["interval_median_s"], "pct_le_10_5_s": rs["pct_le_10_5_s"],
            "signal_quality": signal_quality(sid, segs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--latency", type=Path)
    ap.add_argument("--resources", type=Path)
    ap.add_argument("--access", type=Path)
    ap.add_argument("--kpi9", type=Path)
    ap.add_argument("--previous-session", action="append", default=[],
                    help="earlier attempt to summarise under previous_attempts (repeatable)")
    ap.add_argument("--note", action="append", default=[], help="observation from the run logs (repeatable)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "analysis" / "results" / "system_performance.json")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: refusing to overwrite (brief rule); choose a new --out")

    st, segs, pauses, devices = load_session(a.session_id)
    acq, boundary, in_pause = acquisition(a.session_id, segs, pauses)
    res = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/kpi/compute_system_performance.py",
        "session_id": a.session_id, "device": devices,
        "synthetic": any("SYNTHETIC" in d for d in devices),
        "segments": [{"name": n, "start_utc_ms": x, "end_utc_ms": y, "duration_s": r((y - x) / 1000, 1)}
                     for n, x, y in segs],
        "kpi1_acquisition": {**acq, "boundary_loss_samples": boundary,
                             "target": "ECG 250 Hz, GSR 10 Hz, 0% loss"},
        "kpi6_responsiveness": {**responsiveness(a.session_id, segs, st), "target": "new estimate every <= 10 s"},
        "kpi7_access": json.loads(a.access.read_text()) if a.access and a.access.exists() else "not_measured",
        "kpi8_minimisation": {"samples_in_break": {k: v["n"] for k, v in in_pause.items()},
                              "samples_in_break_detail": in_pause,
                              "bridge_gate": "store/drop decided on arrival time; state re-read every 0.5 s "
                                             "(app/acquisition/mqtt_bridge.py STATE_REFRESH_S)",
                              "port_bindings": port_bindings(),
                              "expected": "127.0.0.1 for 9000, 8812, 8050; 9009 not published; 8883 all interfaces"},
        "kpi9_reproducibility": json.loads(a.kpi9.read_text()) if a.kpi9 and a.kpi9.exists() else "not_measured",
        "signal_quality": signal_quality(a.session_id, segs),
        "latency": latency(a.latency, st, devices[0] if len(devices) == 1 else None),
        "resources": {**resources(a.resources, segs),
                      "pico_mem_free": {"status": "not_measured",
                                        "reason": "needs a firmware change and copying it to the Pico (mpremote cp); "
                                                  "not done close to the deadline"}},
        "power": {"status": "not_measured", "reason": "not measurable by software; no USB power-meter reading"},
        "previous_attempts": [previous_attempt(x) for x in a.previous_session],
        "notes": a.note,
    }
    a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
