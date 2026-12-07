"""Fit a linear regression of self-rated mental fatigue on tonic GSR.

Run: python analysis/fit_fatigue_tonic_gsr.py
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
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from app.processing import gsr as gsrp  # noqa: E402
from fit_cognitive_load_mlr import CONTINUOUS_DIR, SESSIONS_DIR, load_signal, phase_spans, read_rows  # noqa: E402
from fit_fatigue_lr import loro_rmse, ols_cols, time_on_task_min  # noqa: E402

OUT_DIR = REPO_ROOT / "data" / "processed" / "fatigue"
MODEL_PATH = REPO_ROOT / "models" / "fatigue_tonic_gsr_lr.json"
START_WINDOW_MS = 60_000   # start rating: first 60 s after Start (engineering choice, = 1 block length)


def tonic_z(x: np.ndarray) -> np.ndarray:
    """Whole-recording z-score, fixed orientation so up = more sweat (gsrp.GSR_SIGN)."""
    return gsrp.GSR_SIGN * gsrp.zscore(x)


def nback_rows() -> list[dict]:
    out = []
    for sd in sorted(SESSIONS_DIR.iterdir()) if SESSIONS_DIR.exists() else []:
        if not (sd / "meta.json").exists():
            continue
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        if meta.get("synthetic") or meta.get("fatigue_at_start") is None:
            continue                                   # older sessions have no ratings
        t, x = load_signal(sd / "gsr.csv")
        z = tonic_z(x)
        events = read_rows(sd / "events.csv")
        spans = phase_spans(events)
        t0 = next(int(e["utc_ms"]) for e in events if e["event"] == "session_start")
        common = {"recording": sd.name, "source": "n-back"}
        m = (t >= t0) & (t < t0 + START_WINDOW_MS)
        out.append({**common, "period": "start", "time_on_task_min": 0.0,
                    "mental_fatigue": float(meta["fatigue_at_start"]),
                    "gsr_tonic_z": float(z[m].mean()), "n_samples": int(m.sum())})
        for r in read_rows(sd / "tlx.csv"):
            if r.get("mental_fatigue") in (None, "") or r["task"] not in spans:
                continue
            a, b = spans[r["task"]]
            m = (t >= a) & (t < b)
            out.append({**common, "period": r["task"], "time_on_task_min": float(r["minutes_since_start_excl_tlx"]),
                        "mental_fatigue": float(r["mental_fatigue"]),
                        "gsr_tonic_z": float(z[m].mean()), "n_samples": int(m.sum())})
    return out


def field_rows() -> list[dict]:
    out = []
    dirs = sorted(p for p in CONTINUOUS_DIR.iterdir() if (p / "ratings.csv").exists()) \
        if CONTINUOUS_DIR.exists() else []
    for rd in dirs:
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        if meta.get("synthetic"):
            continue
        ratings = read_rows(rd / "ratings.csv")
        tot = time_on_task_min(ratings)
        g = read_rows(rd / "gsr.csv")
        x = np.array([float(r["adc_counts"]) for r in g])
        per = np.array([int(r["period"]) for r in g])
        z = tonic_z(x)
        for r in ratings:
            k = int(r["period"])
            m = per == k
            if not m.any():
                continue
            out.append({"recording": rd.name, "source": "field", "period": k, "time_on_task_min": round(tot[k], 2),
                        "mental_fatigue": float(r["mental_fatigue"]),
                        "gsr_tonic_z": float(z[m].mean()), "n_samples": int(m.sum())})
    return out


def lopo_free_fit(name: str, cols: list[np.ndarray], y: np.ndarray, g: np.ndarray) -> dict:
    f = ols_cols(cols, y)
    tcrit = stats.t.ppf(0.975, f["n"] - f["k"])
    names = ["intercept"] + name.split(" + ")
    coefs = {n: {"estimate": round(float(f["beta"][i]), 4), "se": round(float(f["se"][i]), 4),
                 "ci95": [round(float(f["beta"][i] - tcrit * f["se"][i]), 4),
                          round(float(f["beta"][i] + tcrit * f["se"][i]), 4)],
                 "p": round(float(f["p"][i]), 5)} for i, n in enumerate(names)}
    loro = loro_rmse(cols, y, g)
    loro0 = loro_rmse([], y, g)
    return {"coefficients": coefs, "r2": round(f["r2"], 3), "r2_adj": round(f["r2_adj"], 3),
            "rmse": round(float(np.sqrt(f["rss"] / f["n"])), 2),
            "loro_cv": {"rmse_model": loro, "rmse_mean_only": loro0,
                        "r2_out_of_sample": round(1 - loro ** 2 / loro0 ** 2, 3) if loro and loro0 else None},
            "_rss": f["rss"], "_n": f["n"], "_k": f["k"]}


def main() -> None:
    rows = nback_rows() + field_rows()
    if len(rows) < 5:
        sys.exit("Not fitting: fewer than 5 rated rows.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "tonic_rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    y = np.array([r["mental_fatigue"] for r in rows])
    tonic = np.array([r["gsr_tonic_z"] for r in rows])
    t = np.array([r["time_on_task_min"] for r in rows])
    g = np.array([r["recording"] for r in rows])

    main_fit = lopo_free_fit("gsr_tonic_z", [tonic], y, g)
    ctx = {"time_on_task_min": lopo_free_fit("time_on_task_min", [t], y, g),
           "time_on_task_min + gsr_tonic_z": lopo_free_fit("time_on_task_min + gsr_tonic_z", [t, tonic], y, g)}
    small, big = ctx["time_on_task_min"], ctx["time_on_task_min + gsr_tonic_z"]
    df2 = big["_n"] - big["_k"]
    F = (small["_rss"] - big["_rss"]) / (big["_rss"] / df2)
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}  # noqa: E731

    by_source = {s: {"rows": int(sum(r["source"] == s for r in rows)),
                     "recordings": sorted({r["recording"] for r in rows if r["source"] == s})}
                 for s in ("n-back", "field")}
    within = {str(rec): round(float(np.corrcoef(tonic[g == rec], y[g == rec])[0, 1]), 3)
              for rec in sorted(set(g)) if (g == rec).sum() > 2 and y[g == rec].std() > 0}

    model = {
        "model": "mental_fatigue (0-100) ~ b0 + b1 * gsr_tonic_z (simple OLS), REAL data only",
        "fitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/fit_fatigue_tonic_gsr.py", "synthetic": False,
        "training_data": by_source, "n_rows": len(rows), "n_recordings": len(set(g)),
        **strip(main_fit),
        "comparison_same_rows": {k: strip(v) for k, v in ctx.items()},
        "f_test_add_tonic_to_time": {"F": round(float(F), 3), "df": [1, int(df2)],
                                     "p": round(float(stats.f.sf(F, 1, df2)), 4)},
        "corr_tonic_time": round(float(np.corrcoef(tonic, t)[0, 1]), 3),
        "within_recording_r_tonic_fatigue": within,
        "feature": ("gsr_tonic_z: mean of GSR_SIGN * zscore(raw ADC counts), z-scored over the whole recording; "
                    "n-back: rated 60 s block (start rating: first 60 s after Start); field: rated 5 min period"),
        "parameters": {"gsr_sign_fixed": gsrp.GSR_SIGN, "start_window_ms": START_WINDOW_MS},
        "caveats": [
            "Single participant, few recordings: pilot only.",
            "Within-recording z-score: tonic averages ~0 per recording, so between-session fatigue differences "
            "(e.g. starting fatigue) cannot be explained by this feature.",
            "Tonic GSR also drifts as electrode gel hydrates after attachment, which rises with time like "
            "fatigue does (general knowledge, not verified for this sensor).",
            "n-back ratings are 'right now'; field ratings are 'over the last 5 minutes'.",
            "Not used live yet: the live predictor uses models/fatigue_lr.json (time on task).",
        ],
    }
    MODEL_PATH.write_text(json.dumps(model, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for rec in sorted(set(g)):
        m = g == rec
        ax.scatter(tonic[m], y[m], label=rec, s=18)
    xs = np.linspace(tonic.min(), tonic.max(), 50)
    b = main_fit["coefficients"]
    ax.plot(xs, b["intercept"]["estimate"] + b["gsr_tonic_z"]["estimate"] * xs, "k-")
    ax.set_xlabel("Tonic GSR (within-recording z)")
    ax.set_ylabel("Mental fatigue (0-100)")
    ax.set_title(f"Fatigue vs tonic GSR (n={len(y)}, R2={main_fit['r2']:.2f})")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fatigue_vs_tonic.png", dpi=120)
    plt.close(fig)

    print(f"{len(rows)} ratings: " + ", ".join(f"{s} {v['rows']} rows / {len(v['recordings'])} recordings"
                                               for s, v in by_source.items()))
    print(f"\nFatigue = {b['intercept']['estimate']} + {b['gsr_tonic_z']['estimate']} x gsr_tonic_z")
    print(f"  slope 95% CI {b['gsr_tonic_z']['ci95']}, p = {b['gsr_tonic_z']['p']}; R2 {main_fit['r2']}, "
          f"RMSE {main_fit['rmse']}")
    print(f"  LORO: RMSE {main_fit['loro_cv']['rmse_model']} vs mean-only {main_fit['loro_cv']['rmse_mean_only']} "
          f"(R2 {main_fit['loro_cv']['r2_out_of_sample']})")
    for k, v in ctx.items():
        print(f"  [same rows] {k:<32} R2 {v['r2']:<6} LORO RMSE {v['loro_cv']['rmse_model']}")
    print(f"  adding tonic to time: F = {model['f_test_add_tonic_to_time']['F']}, "
          f"p = {model['f_test_add_tonic_to_time']['p']}; r(tonic, time) = {model['corr_tonic_time']}")
    print(f"  within-recording r(tonic, fatigue): {within}")
    print(f"Saved {MODEL_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
