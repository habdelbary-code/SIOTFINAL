"""Test whether ML models beat the linear cognitive-load and fatigue models.

Run: python analysis/ml_comparison.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import compare_models as cm  # noqa: E402  same row building as the model comparison

PERIODS_CSV = REPO_ROOT / "data" / "processed" / "fatigue" / "periods.csv"
OUT = REPO_ROOT / "analysis" / "results" / "ml_comparison.json"
SEED = 0
BORROWED_BASELINE_RECORDING = "20261119T111534Z_busy"   # field recording with no own rest baseline


def models(n_train: int) -> dict:
    """Fixed hyperparameters. Neighbour count and leaf size scale with data size so
    the 12-period fatigue set isn't forced into 15-neighbour averages
    (load: k=15, leaf 5; fatigue: k=3, leaf 2)."""
    k = 15 if n_train > 100 else 3
    leaf = 5 if n_train > 100 else 2
    sc = StandardScaler
    return {
        "linear (OLS)": make_pipeline(sc(), LinearRegression()),
        "ridge (alpha=1)": make_pipeline(sc(), Ridge(alpha=1.0)),
        "kNN": make_pipeline(sc(), KNeighborsRegressor(n_neighbors=k)),
        "SVR (RBF)": TransformedTargetRegressor(make_pipeline(sc(), SVR(kernel="rbf", C=1.0, epsilon=0.1)),
                                                transformer=StandardScaler()),
        "random forest": make_pipeline(sc(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=leaf, random_state=SEED)),
        "gradient boosting": make_pipeline(sc(), GradientBoostingRegressor(
            n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8,
            min_samples_leaf=leaf, random_state=SEED)),
    }


def cv(X, y, groups, blocks=None) -> dict[str, dict]:
    """Leave-one-group-out predictions for every model; returns metrics per model."""
    out = {}
    for name in models(len(y)):
        pred, base = np.empty(len(y)), np.empty(len(y))
        for g in sorted(set(groups)):
            te = groups == g
            m = models(int((~te).sum()))[name]       # fresh, unfitted model per fold
            m.fit(X[~te], y[~te])
            pred[te] = m.predict(X[te])
            base[te] = y[~te].mean()
        e, e0 = y - pred, y - base
        res = {"rmse": round(float(np.sqrt(np.mean(e ** 2))), 2),
               "rmse_mean_only": round(float(np.sqrt(np.mean(e0 ** 2))), 2),
               "r2_vs_mean_only": round(float(1 - (e ** 2).sum() / (e0 ** 2).sum()), 3)}
        if blocks is not None:
            res["within_recording_block_r"] = within_r(pred, y, groups, blocks)
        out[name] = res
    return out


def loro_r2(make, X, y, groups, blocks):
    """LORO R2 vs mean-only, within-recording r, and per-recording 'beats mean-only'."""
    p, p0 = np.empty(len(y)), np.empty(len(y))
    beats = 0
    for g in sorted(set(groups)):
        te = groups == g
        m = make()
        m.fit(X[~te], y[~te])
        p[te], p0[te] = m.predict(X[te]), y[~te].mean()
        beats += np.mean((y[te] - p[te]) ** 2) < np.mean((y[te] - p0[te]) ** 2)
    e, e0 = y - p, y - p0
    return {"r2_vs_mean_only": round(float(1 - (e ** 2).sum() / (e0 ** 2).sum()), 3),
            "within_recording_block_r": within_r(p, y, groups, blocks),
            "recordings_beating_mean_only": f"{beats}/{len(set(groups))}"}


def sensitivity_cognitive(X, y, g, b) -> dict:
    """Post-hoc checks that the ML gain is not one lucky setting or one recording:
    hyperparameter sweeps (shown, NOT used to pick a model) and refit without the
    borrowed-baseline field recording."""
    sc = StandardScaler
    knn = lambda k: lambda: make_pipeline(sc(), KNeighborsRegressor(n_neighbors=k))  # noqa: E731
    rf = lambda leaf: lambda: make_pipeline(sc(), RandomForestRegressor(  # noqa: E731
        n_estimators=300, min_samples_leaf=leaf, random_state=SEED))
    lin = lambda: make_pipeline(sc(), LinearRegression())  # noqa: E731
    keep = g != BORROWED_BASELINE_RECORDING
    return {
        "knn_k_sweep": {k: loro_r2(knn(k), X, y, g, b) for k in (5, 10, 15, 25, 40, 60)},
        "rf_min_leaf_sweep": {l: loro_r2(rf(l), X, y, g, b) for l in (2, 5, 10, 20, 40)},
        "all_recordings": {n: loro_r2(f, X, y, g, b) for n, f in
                           (("linear", lin), ("kNN k=15", knn(15)), ("random forest leaf 5", rf(5)))},
        "without_borrowed_baseline_recording": {n: loro_r2(f, X[keep], y[keep], g[keep], b[keep]) for n, f in
                                                (("linear", lin), ("kNN k=15", knn(15)),
                                                 ("random forest leaf 5", rf(5)))},
    }


def within_r(pred, y, groups, blocks) -> float:
    """Block-mean predictions vs block RTLX, both centred on each recording's mean."""
    keys = sorted(set(zip(groups, blocks)))
    P = np.array([pred[(groups == g) & (blocks == b)].mean() for g, b in keys])
    Y = np.array([y[(groups == g) & (blocks == b)].mean() for g, b in keys])
    G = np.array([g for g, _ in keys])
    for g in set(G):
        m = G == g
        P[m] -= P[m].mean()
        Y[m] -= Y[m].mean()
    return round(float(np.corrcoef(P, Y)[0, 1]), 3)


def load_cognitive(feats: tuple[str, ...]):
    rows = cm.rows_for("hrv20_gsr20", [r for r in cm.load_rows() if not r["synthetic"]])
    rows = [r for r in rows if all(np.isfinite(r[f]) for f in feats)]
    X = np.array([[r[f] for f in feats] for r in rows])
    return (X, np.array([r["rtlx"] for r in rows]), np.array([r["source_session"] for r in rows]),
            np.array([r["block"] for r in rows]))


def load_fatigue():
    rows = [r for r in csv.DictReader(open(PERIODS_CSV, newline="", encoding="utf-8")) if r["usable"] == "True"]
    return rows


def table(title: str, res: dict[str, dict], extra: str | None = None) -> None:
    print(f"\n{title}")
    hdr = f"  {'model':<20}{'RMSE':>8}{'mean-only':>11}{'R2 vs mean':>12}"
    print(hdr + (f"{'within r':>11}" if extra else ""))
    for name, r in res.items():
        line = f"  {name:<20}{r['rmse']:>8}{r['rmse_mean_only']:>11}{r['r2_vs_mean_only']:>12}"
        print(line + (f"{r[extra]:>11}" if extra else ""))


def main() -> None:
    for p, script in ((cm.FEATURES_CSV, "fit_cognitive_load_mlr.py"), (PERIODS_CSV, "fit_fatigue_lr.py")):
        if not p.exists():
            sys.exit(f"Run analysis/{script} first ({p.name} missing).")
    results: dict = {"cognitive_load": {}, "fatigue": {}}

    # --- cognitive load -------------------------------------------------------
    for label, feats in (("option1 (2 features)", ("d_rmssd20_ms", "d_phasic_auc20")),
                         ("extended (4 features)", ("d_rmssd20_ms", "d_phasic_auc20", "rr_range_ms", "gsr_range"))):
        X, y, g, b = load_cognitive(feats)
        res = cv(X, y, g, b)
        results["cognitive_load"][label] = {"features": list(feats), "n_windows": len(y),
                                            "n_blocks": len(set(zip(g, b))), "n_recordings": len(set(g)),
                                            "loro": res}
        table(f"COGNITIVE LOAD, {label}: {len(y)} windows, {len(set(zip(g, b)))} blocks, "
              f"{len(set(g))} recordings (LORO)", res, "within_recording_block_r")

    sens = sensitivity_cognitive(*load_cognitive(("d_rmssd20_ms", "d_phasic_auc20")))
    results["cognitive_load"]["sensitivity_option1"] = sens
    print("\nCOGNITIVE LOAD sensitivity (option-1 features): LORO R2 / within r / recordings beating mean-only")
    for sect in sens:
        print(f"  {sect}:")
        for k, v in sens[sect].items():
            print(f"    {str(k):<22}{v['r2_vs_mean_only']:>8}{v['within_recording_block_r']:>8}"
                  f"{v['recordings_beating_mean_only']:>7}")

    # --- fatigue --------------------------------------------------------------
    fr = load_fatigue()
    y = np.array([float(r["mental_fatigue"]) for r in fr])
    g = np.array([r["recording"] for r in fr])
    for label, feats in (("rmssd", ("rmssd_5min_ms",)), ("time", ("time_on_task_min",)),
                         ("rmssd+time", ("rmssd_5min_ms", "time_on_task_min")),
                         ("rmssd+time+hr", ("rmssd_5min_ms", "time_on_task_min", "median_hr_bpm"))):
        X = np.array([[float(r[f]) for f in feats] for r in fr])
        loro, lopo = cv(X, y, g), cv(X, y, np.arange(len(y)))
        results["fatigue"][label] = {"features": list(feats), "n_periods": len(y),
                                     "n_recordings": len(set(g)), "loro": loro, "lopo_leaky": lopo}
        table(f"FATIGUE, {label}: {len(y)} periods, {len(set(g))} recordings (LORO)", loro)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/ml_comparison.py", "data": "real rows only (no synthetic)",
        "sklearn_version": __import__("sklearn").__version__, "seed": SEED,
        "hyperparameters": "fixed, not tuned (see models())", "results": results,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
