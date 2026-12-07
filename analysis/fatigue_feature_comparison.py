"""Compare which physiological feature best predicts self-rated mental fatigue.

Run: python analysis/fatigue_feature_comparison.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from app.processing import gsr as gsrp  # noqa: E402
from fit_cognitive_load_mlr import (  # noqa: E402
    CONTINUOUS_DIR, SESSIONS_DIR, WINDOW_MS, contiguous_segments, ecg_rr, gsr_phasic, load_signal,
    phase_spans, read_rows, window_ecg_ok,
)
from fit_fatigue_lr import loro_rmse, ols_cols, time_on_task_min  # noqa: E402
from fit_fatigue_tonic_gsr import START_WINDOW_MS, tonic_z  # noqa: E402

OUT = REPO_ROOT / "analysis" / "results" / "fatigue_features.json"
MIN_GATE_COVERAGE = 0.5   # as fit_fatigue_lr.py
MIN_PAIRS = 20            # lower than the 5-min fit's 30: n-back windows are 60 s (~60-80 beats)
FEATURES = ("gsr_tonic_z", "gsr_phasic", "rmssd_ms", "d_rmssd_ms", "d_hr_bpm")


def rr_stats(E: dict, t_e: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """RMSSD (ms) and median HR (bpm) of gated RR intervals in the samples selected by m."""
    tk = t_e[m]
    if len(tk) < 2:
        return float("nan"), float("nan")
    dt = float(np.median(np.diff(t_e)))
    wins = [(a, a + WINDOW_MS) for seg in contiguous_segments(tk, dt)
            for a in range(int(tk[seg][0]), int(tk[seg][-1]) - WINDOW_MS + 1, WINDOW_MS)]
    good = [(a, b) for a, b in wins if window_ecg_ok(E, a, b)]
    if not wins or len(good) / len(wins) < MIN_GATE_COVERAGE:
        return float("nan"), float("nan")
    in_good = np.zeros(len(E["rr_end"]), dtype=bool)
    for a, b in good:
        in_good |= (E["rr_end"] >= a) & (E["rr_end"] < b)
    sel = np.where(in_good & E["rr_ok"])[0]
    adjacent = (np.diff(sel) == 1) & (E["seg_id"][sel][1:] == E["seg_id"][sel][:-1])
    d = np.diff(E["rr"][sel])[adjacent]
    if len(d) < MIN_PAIRS:
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean(d ** 2))), 60000.0 / float(np.median(E["rr"][sel]))


def window_features(E, t_e, m_e, G, z, m_g) -> dict:
    rmssd, hr = rr_stats(E, t_e, m_e)
    sel = m_g & ~np.isnan(G["ph"])
    minutes = sel.sum() * G["dt"] / 60_000
    return {"gsr_tonic_z": float(z[m_g].mean()) if m_g.any() else float("nan"),
            "gsr_phasic": gsrp.phasic_auc(G["ph"][sel], G["fs"]) / minutes if minutes > 0 else float("nan"),
            "rmssd_ms": rmssd, "hr_bpm": hr}


def add_deltas(rows: list[dict]) -> list[dict]:
    """Deltas vs the recording's first window (time-ordered)."""
    ref = rows[0]
    for r in rows:
        r["d_rmssd_ms"] = r["rmssd_ms"] - ref["rmssd_ms"]
        r["d_hr_bpm"] = r["hr_bpm"] - ref["hr_bpm"]
    return rows


def nback_rows() -> list[dict]:
    out = []
    for sd in sorted(SESSIONS_DIR.iterdir()) if SESSIONS_DIR.exists() else []:
        if not (sd / "meta.json").exists():
            continue
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        if meta.get("synthetic") or meta.get("fatigue_at_start") is None:
            continue
        t_e, x_e = load_signal(sd / "ecg.csv")
        t_g, x_g = load_signal(sd / "gsr.csv")
        E, G, z = ecg_rr(t_e, x_e), gsr_phasic(t_g, x_g), tonic_z(x_g)
        events = read_rows(sd / "events.csv")
        spans = phase_spans(events)
        t0 = next(int(e["utc_ms"]) for e in events if e["event"] == "session_start")
        wins = [("start", 0.0, float(meta["fatigue_at_start"]), (t0, t0 + START_WINDOW_MS))]
        for r in read_rows(sd / "tlx.csv"):
            if r.get("mental_fatigue") not in (None, "") and r["task"] in spans:
                wins.append((r["task"], float(r["minutes_since_start_excl_tlx"]), float(r["mental_fatigue"]),
                             spans[r["task"]]))
        rows = []
        for period, tot, fat, (a, b) in wins:
            f = window_features(E, t_e, (t_e >= a) & (t_e < b), G, z, (t_g >= a) & (t_g < b))
            rows.append({"recording": sd.name, "source": "n-back", "period": period,
                         "time_on_task_min": tot, "mental_fatigue": fat, **f})
        out += add_deltas(rows)
    return out


def field_rows() -> list[dict]:
    out = []
    dirs = sorted(p for p in CONTINUOUS_DIR.iterdir() if (p / "ratings.csv").exists()) \
        if CONTINUOUS_DIR.exists() else []
    for rd in dirs:
        if json.loads((rd / "meta.json").read_text(encoding="utf-8")).get("synthetic"):
            continue
        ratings = sorted(read_rows(rd / "ratings.csv"), key=lambda r: int(r["period"]))
        tot = time_on_task_min(ratings)
        er, gr = read_rows(rd / "ecg.csv"), read_rows(rd / "gsr.csv")
        t_e = np.array([int(r["utc_ms"]) for r in er], dtype=np.int64)
        x_e = np.array([float(r["adc_counts"]) for r in er])
        p_e = np.array([int(r["period"]) for r in er])
        t_g = np.array([int(r["utc_ms"]) for r in gr], dtype=np.int64)
        x_g = np.array([float(r["adc_counts"]) for r in gr])
        p_g = np.array([int(r["period"]) for r in gr])
        E, G, z = ecg_rr(t_e, x_e), gsr_phasic(t_g, x_g), tonic_z(x_g)
        rows = []
        for r in ratings:
            k = int(r["period"])
            if not (p_g == k).any():
                continue
            f = window_features(E, t_e, p_e == k, G, z, p_g == k)
            rows.append({"recording": rd.name, "source": "field", "period": k, "time_on_task_min": round(tot[k], 2),
                         "mental_fatigue": float(r["mental_fatigue"]), **f})
        out += add_deltas(rows)
    return out


def evaluate(rows: list[dict], feat: str) -> dict:
    use = [r for r in rows if np.isfinite(r[feat])]
    y = np.array([r["mental_fatigue"] for r in use])
    x = np.array([r[feat] for r in use])
    t = np.array([r["time_on_task_min"] for r in use])
    g = np.array([r["recording"] for r in use])
    fa, ft, fb = ols_cols([x], y), ols_cols([t], y), ols_cols([t, x], y)
    df2 = fb["n"] - fb["k"]
    F = (ft["rss"] - fb["rss"]) / (fb["rss"] / df2)
    loro_x, loro_t, loro_tx, loro_0 = (loro_rmse([x], y, g), loro_rmse([t], y, g),
                                      loro_rmse([t, x], y, g), loro_rmse([], y, g))
    within = {str(rec): round(float(np.corrcoef(x[g == rec], y[g == rec])[0, 1]), 3)
              for rec in sorted(set(g)) if (g == rec).sum() > 2 and x[g == rec].std() > 0 and y[g == rec].std() > 0}
    signs = [np.sign(v) for v in within.values()]
    return {
        "n_rows": len(use), "n_recordings": len(set(g)),
        "alone": {"slope": round(float(fa["beta"][1]), 4), "p": round(float(fa["p"][1]), 4), "r2": round(fa["r2"], 3),
                  "loro_rmse": loro_x, "loro_r2": round(1 - loro_x ** 2 / loro_0 ** 2, 3)},
        "mean_only_loro_rmse": loro_0,
        "time_only_same_rows": {"r2": round(ft["r2"], 3), "loro_rmse": loro_t},
        "time_plus_feature": {"slope_feature": round(float(fb["beta"][2]), 4), "p_feature": round(float(fb["p"][2]), 4),
                              "r2": round(fb["r2"], 3), "loro_rmse": loro_tx},
        "f_test_add_to_time": {"F": round(float(F), 3), "df": [1, int(df2)],
                               "p": round(float(stats.f.sf(F, 1, df2)), 4)},
        "r_with_time": round(float(np.corrcoef(x, t)[0, 1]), 3),
        "within_recording_r": within,
        "within_sign_consistent": bool(signs) and len(set(signs)) == 1,
    }


def main() -> None:
    rows = nback_rows() + field_rows()
    res = {f: evaluate(rows, f) for f in FEATURES}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/fatigue_feature_comparison.py", "data": "real only: n-back s07+ and field recordings",
        "n_ratings": len(rows),
        "parameters": {"min_gate_coverage": MIN_GATE_COVERAGE, "min_rr_pairs": MIN_PAIRS,
                       "start_window_ms": START_WINDOW_MS, "delta_reference": "recording's first rated window"},
        "features": res}, indent=2), encoding="utf-8")

    print(f"{len(rows)} ratings ({sum(r['source'] == 'n-back' for r in rows)} n-back, "
          f"{sum(r['source'] == 'field' for r in rows)} field)\n")
    print(f"{'feature':<13}{'n':>3}{'slope':>9}{'p':>8}{'R2':>7}{'LORO':>7}{'mean':>7}{'time':>7}"
          f"{'t+feat':>8}{'F p':>7}  within-recording r (sign consistent?)")
    for f, v in res.items():
        a = v["alone"]
        print(f"{f:<13}{v['n_rows']:>3}{a['slope']:>9.3f}{a['p']:>8.3f}{a['r2']:>7.3f}{a['loro_rmse']:>7}"
              f"{v['mean_only_loro_rmse']:>7}{v['time_only_same_rows']['loro_rmse']:>7}"
              f"{v['time_plus_feature']['loro_rmse']:>8}{v['f_test_add_to_time']['p']:>7.3f}  "
              f"{list(v['within_recording_r'].values())} ({v['within_sign_consistent']})")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
