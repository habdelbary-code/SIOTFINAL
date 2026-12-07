"""Fit the fatigue model: mental fatigue = fatigue at start + b * time on task.

Run: python analysis/fit_fatigue_lr.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from fit_cognitive_load_mlr import (  # noqa: E402  same ECG pipeline as the load model
    CONTINUOUS_DIR, WINDOW_MS, contiguous_segments, ecg_rr, read_rows, window_ecg_ok,
)

OUT_DIR = REPO_ROOT / "data" / "processed" / "fatigue"
MODEL_PATH = REPO_ROOT / "models" / "fatigue_lr.json"
MIN_GATE_COVERAGE = 0.5   # engineering choice: half the period's ECG must be usable
MIN_PAIRS = 30            # successive RR differences needed for a period RMSSD


def time_on_task_min(ratings: list[dict]) -> dict[int, float]:
    """Minutes of recording before the MIDPOINT of each rated period.

    Active time of a period = (check-in prompt - period start) - paused time, so
    check-ins and pauses don't count; the rest baseline (period -1) has no
    rating and so isn't counted either."""
    out, elapsed = {}, 0.0
    for r in sorted(ratings, key=lambda r: int(r["period"])):
        active_s = (int(r["prompt_utc_ms"]) - int(r["period_start_utc_ms"])) / 1000 - float(r["paused_s_in_period"])
        out[int(r["period"])] = (elapsed + active_s / 2) / 60
        elapsed += active_s
    return out


def ols_cols(cols: list[np.ndarray], y: np.ndarray) -> dict:
    """OLS of y on an intercept + cols: coefficients, SE, t-test p, R2, RSS."""
    X = np.column_stack([np.ones(len(y))] + cols)
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(((y - X @ beta) ** 2).sum())
    tss = float(((y - y.mean()) ** 2).sum())
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * rss / (n - p))
    pv = 2 * stats.t.sf(np.abs(beta / se), n - p)
    return {"beta": beta, "se": se, "p": pv, "rss": rss, "r2": 1 - rss / tss,
            "r2_adj": 1 - (rss / (n - p)) / (tss / (n - 1)), "n": n, "k": p}


def lopo_rmse(cols: list[np.ndarray], y: np.ndarray) -> float:
    """Leave-one-period-out RMSE for the model y ~ 1 + cols."""
    X = np.column_stack([np.ones(len(y))] + cols)
    err = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        b, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        err.append(y[i] - X[i] @ b)
    return float(np.sqrt(np.mean(np.square(err))))


def period_rmssd(rd: Path) -> list[dict]:
    meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    rating_rows = read_rows(rd / "ratings.csv")
    ratings = {int(r["period"]): r for r in rating_rows}
    tot = time_on_task_min(rating_rows)
    rows = read_rows(rd / "ecg.csv")
    t = np.array([int(r["utc_ms"]) for r in rows], dtype=np.int64)
    x = np.array([float(r["adc_counts"]) for r in rows])
    per = np.array([int(r["period"]) for r in rows])
    E = ecg_rr(t, x)
    dt = float(np.median(np.diff(t)))
    out = []
    for k, rt in sorted(ratings.items()):
        tk = t[per == k]
        if len(tk) == 0:
            continue
        wins = [(a, a + WINDOW_MS) for seg in contiguous_segments(tk, dt)
                for a in range(int(tk[seg][0]), int(tk[seg][-1]) - WINDOW_MS + 1, WINDOW_MS)]
        good = [(a, b) for a, b in wins if window_ecg_ok(E, a, b)]
        in_good = np.zeros(len(E["rr_end"]), dtype=bool)
        for a, b in good:
            in_good |= (E["rr_end"] >= a) & (E["rr_end"] < b)
        sel = np.where(in_good & E["rr_ok"])[0]
        adjacent = (np.diff(sel) == 1) & (E["seg_id"][sel][1:] == E["seg_id"][sel][:-1])
        d = np.diff(E["rr"][sel])[adjacent]
        coverage = len(good) / len(wins) if wins else 0.0
        usable = coverage >= MIN_GATE_COVERAGE and len(d) >= MIN_PAIRS
        out.append({
            "recording": meta["recording_id"], "period": k, "activity": rt["activity"],
            "time_on_task_min": round(tot[k], 2),
            "mental_fatigue": float(rt["mental_fatigue"]), "rtlx": float(rt["rtlx"]),
            "rmssd_5min_ms": float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan"),
            "rr_pairs": int(len(d)), "gate_coverage": round(coverage, 2), "usable": usable,
            "median_hr_bpm": round(60000.0 / float(np.median(E["rr"][sel])), 1) if len(sel) else None,
        })
    return out


FEEDBACK_ROWS = REPO_ROOT / "data" / "raw" / "feedback" / "fatigue_rows.csv"
SESSIONS_DIR = REPO_ROOT / "data" / "raw" / "sessions"   # n-back sessions (session_recorder.py)


def load_nback_periods() -> list[dict]:
    """Fatigue ratings from n-back sessions that have them: one at Start
    (time on task 0) and one after each block (minutes since Start, questionnaire
    pauses excluded). Older sessions have no ratings and are skipped. Real only.
    Note: "right now" wording, vs "over the last 5 minutes" in the field check-ins."""
    out = []
    if not SESSIONS_DIR.exists():
        return out
    for sd in sorted(SESSIONS_DIR.iterdir()):
        if not (sd / "meta.json").exists():
            continue
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        if meta.get("synthetic") or meta.get("fatigue_at_start") is None:
            continue
        common = {"recording": sd.name, "rmssd_5min_ms": float("nan"), "rr_pairs": 0,
                  "gate_coverage": float("nan"), "usable": False, "median_hr_bpm": None}
        out.append({**common, "period": "start", "activity": "n-back: before start", "time_on_task_min": 0.0,
                    "mental_fatigue": float(meta["fatigue_at_start"]), "rtlx": float("nan")})
        for r in read_rows(sd / "tlx.csv"):
            if r.get("mental_fatigue") not in (None, ""):
                out.append({**common, "period": r["task"], "activity": f"n-back: after {r['task']}",
                            "time_on_task_min": float(r["minutes_since_start_excl_tlx"]),
                            "mental_fatigue": float(r["mental_fatigue"]), "rtlx": float(r["rtlx"])})
    return out


def load_feedback_periods() -> list[dict]:
    """Dashboard fatigue ratings (analysis/export_feedback.py). Not used by the final fit."""
    if not FEEDBACK_ROWS.exists():
        return []
    out = []
    for r in read_rows(FEEDBACK_ROWS):
        out.append({"recording": r["recording"], "period": r["period"], "activity": r["activity"],
                    "time_on_task_min": float(r["time_on_task_min"]), "mental_fatigue": float(r["mental_fatigue"]),
                    "rtlx": float(r["rtlx"]), "rmssd_5min_ms": float("nan"), "rr_pairs": 0,
                    "gate_coverage": float("nan"), "usable": False, "median_hr_bpm": None})
    return out


def fit_fixed_effects(t: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict:
    """fatigue_ij = a_i + b * t_ij : one intercept per recording (its starting fatigue)
    and ONE shared time-on-task slope, by OLS. The slope therefore comes only from
    how fatigue rises WITHIN each recording; between-recording differences in
    starting fatigue go into the a_i (live: replaced by the start rating)."""
    recs = sorted(set(g))
    X = np.column_stack([(g == r).astype(float) for r in recs] + [t])
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(resid @ resid)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * rss / (n - k))
    tcrit = stats.t.ppf(0.975, n - k)
    # within R2: share of within-recording variance explained by the slope
    y_dm = y - np.array([y[g == r].mean() for r in g])
    return {"intercepts": {str(r): float(v) for r, v in zip(recs, beta[:-1])}, "slope": float(beta[-1]),
            "slope_se": float(se[-1]), "slope_ci95": [float(beta[-1] - tcrit * se[-1]), float(beta[-1] + tcrit * se[-1])],
            "slope_p": float(2 * stats.t.sf(abs(beta[-1] / se[-1]), n - k)),
            "rmse": float(np.sqrt(rss / n)), "within_r2": 1 - rss / float(y_dm @ y_dm), "n": n, "df": n - k}


def anchored_loro(t: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict:
    """Held-out test of how the model is used live: for each recording, the slope is
    fitted on the OTHER recordings, the prediction is anchored at the held-out
    recording's FIRST rating (stand-in for the live start rating), and its later
    ratings are predicted: y0 + b * (t - t0). Compared with 'fatigue stays at the
    first rating' (no slope) and with the previous pooled model (b0 + b1 * t)."""
    e_model, e_flat, e_pooled = [], [], []
    for r in sorted(set(g)):
        te, tr = g == r, g != r
        if len(set(g[tr])) >= 2:
            b = fit_fixed_effects(t[tr], y[tr], g[tr])["slope"]
        else:   # one training recording: within-recording slope = simple OLS on it
            b = float(np.polyfit(t[tr], y[tr], 1)[0])
        b0, b1 = np.polyfit(t[tr], y[tr], 1)[::-1]
        order = np.argsort(t[te])
        tt, yy = t[te][order], y[te][order]
        e_model += list(yy[1:] - (yy[0] + b * (tt[1:] - tt[0])))
        e_flat += list(yy[1:] - yy[0])
        e_pooled += list(yy[1:] - (b0 + b1 * tt[1:]))
    rm = lambda e: round(float(np.sqrt(np.mean(np.square(e)))), 2)  # noqa: E731
    return {"rmse_anchored_slope": rm(e_model), "rmse_anchored_no_slope": rm(e_flat),
            "rmse_pooled_previous_model": rm(e_pooled), "n_predicted": len(e_model),
            "note": "anchor = held-out recording's first rating; later ratings predicted"}


def main() -> None:
    # Field recordings only (no n-back, no dashboard feedback); one intercept per
    # recording so b reflects only the within-session rise.
    dirs = sorted(p for p in CONTINUOUS_DIR.iterdir() if (p / "ratings.csv").exists()) \
        if CONTINUOUS_DIR.exists() else []
    periods = [r for d in dirs for r in period_rmssd(d)]
    if not periods:
        sys.exit("Not fitting: no field recordings with ratings.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "periods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(periods[0]))
        w.writeheader()
        w.writerows(periods)

    use = [r for r in periods if r["usable"]]
    print(f"Field periods: {len(periods)} rated from {len(dirs)} recordings")
    for r in periods:
        print(f"  {r['recording']} p{r['period']} {r['activity']:<20} t {r['time_on_task_min']:5.1f} min  "
              f"fatigue {r['mental_fatigue']:>4.0f}")
    t_all = np.array([r["time_on_task_min"] for r in periods])
    y_all = np.array([r["mental_fatigue"] for r in periods])
    g_all = np.array([r["recording"] for r in periods])
    if len(periods) < 5 or len(set(g_all)) < 2:
        sys.exit("Not fitting: need >= 5 rated periods from >= 2 recordings.")

    fe = fit_fixed_effects(t_all, y_all, g_all)
    cv = anchored_loro(t_all, y_all, g_all)
    fallback = float(np.mean(list(fe["intercepts"].values())))

    # RMSSD test kept for the record (periods with usable ECG only).
    x = np.array([r["rmssd_5min_ms"] for r in use])
    y = np.array([r["mental_fatigue"] for r in use])

    model = {
        "model": "mental_fatigue (0-100) = fatigue_start + b * time_on_task_min",
        "use": ("fatigue_start = the user's fatigue rating when the session starts (dashboard, stored on the "
                "QuestDB 'start' event); if missing, baseline.fallback_when_missing is used"),
        "fit_method": "OLS with one intercept per recording (fixed effects) and one shared slope",
        "training_data": "field recordings only (no n-back sessions, no dashboard feedback)",
        "fitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/fit_fatigue_lr.py", "synthetic": False,
        "recordings": [d.name for d in dirs], "n_periods": len(periods),
        "time_on_task_range_min": [round(float(t_all.min()), 2), round(float(t_all.max()), 2)],
        "coefficients": {
            "time_on_task_min": {"estimate": round(fe["slope"], 4), "se": round(fe["slope_se"], 4),
                                 "ci95": [round(v, 4) for v in fe["slope_ci95"]], "p": round(fe["slope_p"], 6)},
        },
        "baseline": {"source": "start rating (dashboard)",
                     "recording_intercepts": {k: round(v, 2) for k, v in fe["intercepts"].items()},
                     "fallback_when_missing": round(fallback, 2),
                     "fallback_note": "mean fitted starting fatigue of the training recordings"},
        "fit": {"within_recording_r2": round(fe["within_r2"], 3), "rmse": round(fe["rmse"], 2),
                "residual_df": fe["df"]},
        "held_out_anchored": cv,
        "time_definition": "minutes of recording before the period midpoint (check-ins and pauses excluded)",
        "rmssd_tested_not_used": time_on_task_comparison(
            x, y, np.array([r["time_on_task_min"] for r in use]), np.array([r["recording"] for r in use]))
        if len(use) >= 5 else None,
        "parameters": {"period_s": 300, "window_ms": WINDOW_MS, "min_gate_coverage": MIN_GATE_COVERAGE,
                       "min_rr_pairs": MIN_PAIRS, "ecg_quality_gate": True},
        "caveats": ["Two field recordings, single participant: pilot only.",
                    "Fatigue is a single 0-100 self-rating (not a validated instrument).",
                    "Periods are consecutive within a recording, so they are not fully independent.",
                    "Field ratings cover 'the last 5 minutes'; the live start rating is 'right now'.",
                    "Linear rise only: the model cannot represent recovery during breaks (time on task pauses)."],
    }
    # Full fit record -> analysis/results; the model file keeps only the fitted equation and
    # what the live system needs (slope, fallback when a session has no start rating).
    details_path = REPO_ROOT / "analysis" / "results" / "fatigue_lr_fit.json"
    details_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    MODEL_PATH.write_text(json.dumps({
        "equation": f"fatigue = start rating + {fe['slope']:.3f} × time on task (min)",
        "trained_on": f"all training data: {len(periods)} rated 5-min periods from {len(dirs)} field recordings",
        "fitted_utc": model["fitted_utc"],
        "coefficients": {"time_on_task_min": round(fe["slope"], 4)},
        "fallback_start_rating": round(fallback, 2),
        "details": str(details_path.relative_to(REPO_ROOT)),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for g in sorted(set(g_all)):
        m = g_all == g
        pts = ax.scatter(t_all[m], y_all[m], label=g)
        ts = np.linspace(0, t_all[m].max(), 20)
        ax.plot(ts, fe["intercepts"][g] + fe["slope"] * ts, "-", color=pts.get_facecolor()[0])
    ax.set_xlabel("Time on task at period midpoint (min)")
    ax.set_ylabel("Mental fatigue (0-100)")
    ax.set_title(f"Fatigue = start + {fe['slope']:.2f} x minutes (within R2 {fe['within_r2']:.2f})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fatigue_vs_time.png", dpi=120)
    plt.close(fig)

    print(f"\nFatigue = start rating + {fe['slope']:.4f} x time_on_task_min")
    print(f"  slope 95% CI [{fe['slope_ci95'][0]:.3f}, {fe['slope_ci95'][1]:.3f}], p = {fe['slope_p']:.2g}; "
          f"within-recording R2 {fe['within_r2']:.3f}, RMSE {fe['rmse']:.2f}")
    print(f"  fitted starting fatigue per recording: { {k: round(v, 1) for k, v in fe['intercepts'].items()} }; "
          f"fallback {fallback:.1f}")
    print(f"  held out, anchored at first rating: RMSE {cv['rmse_anchored_slope']} vs no slope "
          f"{cv['rmse_anchored_no_slope']} vs previous pooled model {cv['rmse_pooled_previous_model']} "
          f"({cv['n_predicted']} ratings)")
    print(f"Saved {MODEL_PATH.relative_to(REPO_ROOT)}")


def loro_rmse(cols: list[np.ndarray], y: np.ndarray, groups: np.ndarray) -> float | None:
    """Leave-one-RECORDING-out RMSE (cols=[] -> mean-only). Fairer than
    leave-one-period-out, where neighbouring periods of the same recording leak."""
    if len(set(groups)) < 2:
        return None
    X = np.column_stack([np.ones(len(y))] + cols)
    err = []
    for g in sorted(set(groups)):
        te = groups == g
        b, *_ = np.linalg.lstsq(X[~te], y[~te], rcond=None)
        err.extend(y[te] - X[te] @ b)
    return round(float(np.sqrt(np.mean(np.square(err)))), 2)


def time_on_task_comparison(x: np.ndarray, y: np.ndarray, t: np.ndarray, groups: np.ndarray) -> dict:
    """Does RMSSD still predict fatigue once time-on-task is accounted for?
    Fits fatigue ~ RMSSD, ~ time, ~ RMSSD + time, and a nested F-test for
    adding RMSSD to the time-only model."""
    specs = {"rmssd_only": [x], "time_only": [t], "rmssd_plus_time": [x, t]}
    out = {}
    for name, cols in specs.items():
        f = ols_cols(cols, y)
        has_r, has_t = name != "time_only", name != "rmssd_only"
        ir, it = 1, (2 if has_r else 1)
        out[name] = {
            "rmssd_coef": round(float(f["beta"][ir]), 3) if has_r else None,
            "rmssd_p": round(float(f["p"][ir]), 3) if has_r else None,
            "time_coef": round(float(f["beta"][it]), 3) if has_t else None,
            "time_p": round(float(f["p"][it]), 3) if has_t else None,
            "r2": round(f["r2"], 3), "r2_adj": round(f["r2_adj"], 3),
            "lopo_rmse": round(lopo_rmse(cols, y), 2),
            "loro_rmse": loro_rmse(cols, y, groups),
        }
    f_t, f_b = ols_cols([t], y), ols_cols([x, t], y)
    df2 = f_b["n"] - f_b["k"]
    F = (f_t["rss"] - f_b["rss"]) / (f_b["rss"] / df2) if df2 > 0 else float("nan")
    return {
        "time_definition": "minutes of recording before the period midpoint (check-ins and pauses excluded)",
        "corr_rmssd_time": round(float(np.corrcoef(x, t)[0, 1]), 3),
        "models": out,
        "mean_only_lopo_rmse": round(float(np.sqrt(np.mean([(y[i] - np.delete(y, i).mean()) ** 2
                                                            for i in range(len(y))]))), 2),
        "mean_only_loro_rmse": loro_rmse([], y, groups),
        "f_test_add_rmssd": {"F": round(float(F), 3), "df": [1, int(df2)],
                             "p": round(float(stats.f.sf(F, 1, df2)), 3) if df2 > 0 else None},
    }


if __name__ == "__main__":
    main()
