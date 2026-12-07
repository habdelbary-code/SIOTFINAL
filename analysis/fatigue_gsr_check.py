"""Check whether GSR predicts self-rated mental fatigue.

Run (after fit_fatigue_lr.py): python analysis/fatigue_gsr_check.py
"""

from __future__ import annotations

import csv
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
from fit_cognitive_load_mlr import CONTINUOUS_DIR, gsr_phasic, read_rows  # noqa: E402
from fit_fatigue_lr import lopo_rmse, loro_rmse, ols_cols  # noqa: E402

PERIODS_CSV = REPO_ROOT / "data" / "processed" / "fatigue" / "periods.csv"
OUT = REPO_ROOT / "analysis" / "results" / "fatigue_gsr.json"


def period_gsr(rec: str) -> dict[int, dict]:
    rows = read_rows(CONTINUOUS_DIR / rec / "gsr.csv")
    t = np.array([int(r["utc_ms"]) for r in rows], dtype=np.int64)
    x = np.array([float(r["adc_counts"]) for r in rows])
    per = np.array([int(r["period"]) for r in rows])
    G = gsr_phasic(t, x)                          # whole-recording z-score, fixed sign, high-pass
    tonic = gsrp.GSR_SIGN * gsrp.zscore(x)        # same z-scale and sign, no high-pass
    out = {}
    for k in sorted(set(per)):
        if k < 0:
            continue                              # rest baseline: not rated
        sel = (per == k) & ~np.isnan(G["ph"])
        minutes = sel.sum() * G["dt"] / 60_000
        out[k] = {"gsr_tonic": float(tonic[per == k].mean()),
                  "gsr_phasic": gsrp.phasic_auc(G["ph"][sel], G["fs"]) / minutes if minutes > 0 else float("nan")}
    return out


def score(name, cols, y, groups):
    f = ols_cols(cols, y)
    return {"model": name, "coefs": [round(float(b), 3) for b in f["beta"][1:]],
            "p": [round(float(p), 4) for p in f["p"][1:]], "r2_adj": round(f["r2_adj"], 3),
            "lopo_rmse": round(lopo_rmse(cols, y), 2), "loro_rmse": loro_rmse(cols, y, groups), "rss": f["rss"],
            "n": f["n"], "k": f["k"]}


def f_test(small, big):
    df2 = big["n"] - big["k"]
    F = (small["rss"] - big["rss"]) / (big["rss"] / df2)
    return {"F": round(float(F), 3), "p": round(float(stats.f.sf(F, 1, df2)), 4)}


def main() -> None:
    if not PERIODS_CSV.exists():
        sys.exit("Run analysis/fit_fatigue_lr.py first (it writes periods.csv).")
    periods = [r for r in csv.DictReader(open(PERIODS_CSV, newline="", encoding="utf-8"))
               if not r["recording"].startswith("live:") and "SYNTHETIC" not in r["recording"]
               and (CONTINUOUS_DIR / r["recording"] / "gsr.csv").exists()]
    feats = {rec: period_gsr(rec) for rec in {r["recording"] for r in periods}}
    rows = [{**r, **feats[r["recording"]][int(r["period"])]} for r in periods
            if int(r["period"]) in feats[r["recording"]]]
    y = np.array([float(r["mental_fatigue"]) for r in rows])
    t = np.array([float(r["time_on_task_min"]) for r in rows])
    g = np.array([r["recording"] for r in rows])
    tonic = np.array([r["gsr_tonic"] for r in rows])
    phasic = np.array([r["gsr_phasic"] for r in rows])

    res = {name: score(name, cols, y, g) for name, cols in (
        ("tonic only", [tonic]), ("phasic only", [phasic]), ("time only", [t]),
        ("time + tonic", [t, tonic]), ("time + phasic", [t, phasic]))}
    tests = {"add tonic to time": f_test(res["time only"], res["time + tonic"]),
             "add phasic to time": f_test(res["time only"], res["time + phasic"])}
    corr = {"r(tonic, time)": round(float(np.corrcoef(tonic, t)[0, 1]), 3),
            "r(phasic, time)": round(float(np.corrcoef(phasic, t)[0, 1]), 3),
            "r(tonic, fatigue)": round(float(np.corrcoef(tonic, y)[0, 1]), 3),
            "r(phasic, fatigue)": round(float(np.corrcoef(phasic, y)[0, 1]), 3)}
    within = {}
    for rec in sorted(set(g)):
        m = g == rec
        within[rec] = {"n": int(m.sum()),
                       "r(tonic, fatigue)": round(float(np.corrcoef(tonic[m], y[m])[0, 1]), 3),
                       "r(phasic, fatigue)": round(float(np.corrcoef(phasic[m], y[m])[0, 1]), 3)}
    mean_only = {"lopo_rmse": round(lopo_rmse([], y), 2), "loro_rmse": loro_rmse([], y, g)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/fatigue_gsr_check.py", "data": "real field periods only",
        "n_periods": len(y), "n_recordings": len(set(g)), "mean_only": mean_only,
        "models": {k: {kk: vv for kk, vv in v.items() if kk not in ("rss", "n", "k")} for k, v in res.items()},
        "nested_f_tests": tests, "correlations": corr, "within_recording": within}, indent=2), encoding="utf-8")

    print(f"{len(y)} periods from {len(set(g))} recordings; mean-only LOPO {mean_only['lopo_rmse']}, "
          f"LORO {mean_only['loro_rmse']}")
    print(f"{'model':<16}{'coef (p)':>34}{'adj R2':>8}{'LOPO':>8}{'LORO':>8}")
    for v in res.values():
        cp = ", ".join(f"{c} ({p})" for c, p in zip(v["coefs"], v["p"]))
        print(f"{v['model']:<16}{cp:>34}{v['r2_adj']:>8}{v['lopo_rmse']:>8}{str(v['loro_rmse']):>8}")
    print("nested F:", tests)
    print("correlations:", corr)
    print("within recording:", within)
    print(f"Saved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
