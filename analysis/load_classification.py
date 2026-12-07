"""Classify low vs high cognitive load as an alternative to predicting RTLX (comparison only).

Run: python analysis/load_classification.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import maus_transfer as M  # noqa: E402

OUT = REPO_ROOT / "analysis" / "results" / "load_classification.json"
FEATURE_SETS = {"main": ("d_rmssd20_ms", "d_phasic_auc20"), "+HR": ("d_rmssd20_ms", "d_phasic_auc20", "d_hr20_bpm")}
LOW_TASKS = {"0back", "1-back"}


def arrays(rows: list[dict], feats) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = [r for r in rows if all(np.isfinite(r[f]) for f in feats)]
    X = np.array([[r[f] for f in feats] for r in rows])
    y = np.array([0 if r["task"] in LOW_TASKS else 1 for r in rows])
    return X, y, np.array([r["source_session"] for r in rows]), np.array([r["block"] for r in rows])


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def score(y, prob, blocks) -> dict:
    out = {}
    for level, (yy, pp) in {"span": (y, prob),
                            "block": tuple(map(np.array, zip(*[(y[blocks == b][0], prob[blocks == b].mean())
                                                               for b in sorted(set(blocks))])))}.items():
        pred = (pp >= 0.5).astype(int)
        out[level] = {"n": int(len(yy)), "accuracy": round(accuracy_score(yy, pred), 3),
                      "balanced_accuracy": round(balanced_accuracy_score(yy, pred), 3),
                      "auc": round(roc_auc_score(yy, pp), 3), "always_high_accuracy": round(float(yy.mean()), 3)}
    return out


def held_out(X, y, groups, blocks) -> dict:
    prob = np.empty(len(y))
    for g in sorted(set(groups)):
        te = groups == g
        prob[te] = model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return score(y, prob, blocks)


def main() -> None:
    L.FEATURES = L.FEATURE_SETS["hrv20_gsr20"]
    z = zipfile.ZipFile(M.MAUS_ZIP)
    sids = sorted({n.split("/")[3] for n in z.namelist()
                   if n.startswith("MAUS/Data/Raw_data/") and n.count("/") >= 4 and n.split("/")[3]})
    maus = [r for s in sids for r in M.one_per_span(M.subject_rows(z, s))]
    own = M.own_rows()

    res = {}
    for name, feats in FEATURE_SETS.items():
        Xm, ym, gm, bm = arrays(maus, feats)
        Xo, yo, go, bo = arrays(own, feats)
        clf = model().fit(Xm, ym)
        coef = dict(zip(feats, np.round(clf[-1].coef_[0], 3)))
        res[name] = {"features": list(feats), "maus_coefficients_standardised": coef,
                     "within_maus_leave_one_participant_out": held_out(Xm, ym, gm, bm),
                     "train_maus_test_own": score(yo, clf.predict_proba(Xo)[:, 1], bo),
                     "own_leave_one_session_out": held_out(Xo, yo, go, bo)}

    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/load_classification.py", "classes": "low = 0-back (MAUS) / 1-back (own); high = 2- and 3-back",
        "maus_participants": len({r["source_session"] for r in maus}), "own_sessions": len({r["source_session"] for r in own}),
        "results": res}, indent=2), encoding="utf-8")

    for name, r in res.items():
        print(f"\nFeatures {name} {r['features']}  (MAUS standardised coefs {r['maus_coefficients_standardised']})")
        for ev in ("within_maus_leave_one_participant_out", "train_maus_test_own", "own_leave_one_session_out"):
            for lvl in ("span", "block"):
                s = r[ev][lvl]
                print(f"  {ev:<40} {lvl:<5} n={s['n']:<5} acc {s['accuracy']:.3f} (always-high {s['always_high_accuracy']:.3f})"
                      f"  balanced {s['balanced_accuracy']:.3f}  AUC {s['auc']:.3f}")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
