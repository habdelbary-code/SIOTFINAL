"""Train ML models on MAUS + own n-back sessions to predict RTLX and test them on the field recordings.

Run: python analysis/ml_field_test.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import maus_transfer as M  # noqa: E402

FEATS = ("d_rmssd20_ms", "d_phasic_auc20")
OUT = REPO_ROOT / "analysis" / "results" / "ml_field_test.json"
SEED = 0
# k = 50, fixed before testing. (Briefly tried at 75 on 2026-11-27 after seeing the field
# results; it was slightly worse and was reverted.)
K_NEIGHBOURS = 50
KNN = f"k-nearest neighbours (k={K_NEIGHBOURS})"
MODELS = {   # fixed settings, chosen before seeing any field result
    "linear regression": lambda: LinearRegression(),
    "random forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=20, random_state=SEED, n_jobs=-1),
    "gradient boosting": lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                           min_samples_leaf=20, subsample=0.8, random_state=SEED),
    KNN: lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=K_NEIGHBOURS)),
}


def xy(rows):
    return np.array([[r[f] for f in FEATS] for r in rows]), np.array([r["rtlx"] for r in rows])


def period_scores(pred, rows, base) -> dict:
    """Score per rated period: mean prediction over the period's spans vs its RTLX."""
    blocks = sorted({r["block"] for r in rows})
    b = np.array([r["block"] for r in rows])
    p = np.array([pred[b == k].mean() for k in blocks])
    y = np.array([next(r["rtlx"] for r in rows if r["block"] == k) for k in blocks])
    rm, r0 = float(np.sqrt(np.mean((y - p) ** 2))), float(np.sqrt(np.mean((y - base) ** 2)))
    return {"periods": len(y), "rmse": round(rm, 2), "rmse_training_average": round(r0, 2),
            "r2_vs_training_average": round(1 - rm ** 2 / r0 ** 2, 3),
            "pearson_r": round(float(np.corrcoef(p, y)[0, 1]), 3) if len(y) > 2 and p.std() > 0 else None,
            "mean_predicted": round(float(p.mean()), 1), "mean_rated": round(float(y.mean()), 1),
            "predicted_by_period": [round(float(v), 1) for v in p], "rated_by_period": [round(float(v), 1) for v in y]}


def main() -> None:
    L.FEATURES = L.FEATURE_SETS["hrv20_gsr20"]
    z = zipfile.ZipFile(M.MAUS_ZIP)
    sids = sorted({n.split("/")[3] for n in z.namelist()
                   if n.startswith("MAUS/Data/Raw_data/") and n.count("/") >= 4 and n.split("/")[3]})
    people = {f"MAUS {s}": rows for s in sids if (rows := M.one_per_span(M.subject_rows(z, s)))}
    own, refs = [], []
    for sd in sorted(p for p in L.SESSIONS_DIR.iterdir() if L.has_meta(p) and not L.is_synthetic(p)):
        r, _, ref = L.session_features(sd, plot=False)
        own += r
        refs.append(ref)
    people["Hanzada"] = M.one_per_span(own)
    field = {rd.name: M.one_per_span(L.field_features(rd, refs)[0])
             for rd in sorted(p for p in L.CONTINUOUS_DIR.iterdir() if L.has_meta(p) and (p / "ratings.csv").exists())}

    X = np.vstack([xy(r)[0] for r in people.values()])
    y = np.concatenate([xy(r)[1] for r in people.values()])
    w = np.concatenate([np.full(len(r), 1.0 / len(r)) for r in people.values()])   # equal per person
    base = float(np.average(y, weights=w))

    res = {}
    for name, make in MODELS.items():
        m = make()
        if name.startswith("k-nearest"):
            m.fit(X, y)                                   # no sample weights (see docstring)
        else:
            m.fit(X, y, sample_weight=w)
        out = {}
        all_rows, all_pred = [], []
        for rec, rows in field.items():
            Xf, _ = xy(rows)
            pf = m.predict(Xf)
            out[rec] = period_scores(pf, rows, base)
            all_rows += rows
            all_pred += list(pf)
        out["both recordings"] = period_scores(np.array(all_pred), all_rows, base)
        res[name] = out

    result = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/ml_field_test.py", "features": list(FEATS), "target": "4-scale RTLX",
        "training": {"people": len(people), "spans": int(len(y)), "weighting": "equal per person",
                     "training_average_rtlx": round(base, 2)},
        "settings": {"random forest": "300 trees, min_samples_leaf 20", "gradient boosting":
                     "300 trees, learning rate 0.05, depth 3, min_samples_leaf 20, subsample 0.8",
                     "k-nearest neighbours": f"k {K_NEIGHBOURS}, inputs standardised on training data", "seed": SEED},
        "field_recordings": {k: len(v) for k, v in field.items()},
        "results_per_period": res,
        "decisions_by": "Hanzada (2026-11-27): compare several models, equal per person, fixed settings, periods only",
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Training: {len(people)} people, {len(y)} spans, weighted average RTLX {base:.1f}")
    for rec in list(field) + ["both recordings"]:
        first = res["linear regression"][rec]
        print(f"\n{rec}: {first['periods']} periods, rated {first['rated_by_period']}")
        print(f"  {'model':<28}{'RMSE':>7}{'avg-only':>10}{'R2':>8}{'r':>8}  predicted")
        for name in MODELS:
            s = res[name][rec]
            print(f"  {name:<28}{s['rmse']:>7}{s['rmse_training_average']:>10}{s['r2_vs_training_average']:>8}"
                  f"{str(s['pearson_r']):>8}  {s['predicted_by_period']}")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
