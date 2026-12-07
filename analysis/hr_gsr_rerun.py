"""Re-run the cognitive-load methods with heart rate (dHR20) in place of HRV, plus phasic GSR.

Run: python analysis/hr_gsr_rerun.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import load_classification as C  # noqa: E402
import logistic_load_model as G  # noqa: E402
import maus_transfer as M  # noqa: E402
import ml_field_test as F  # noqa: E402

FEATS = ("d_hr20_bpm", "d_phasic_auc20")
OUT = REPO_ROOT / "analysis" / "results" / "hr_gsr_rerun.json"


def r(v, d=3):
    return None if v is None else round(float(v), d)


def main() -> None:
    L.FEATURES = FEATS                      # design(), finite(), loso_cv() use L.FEATURES
    G.FEATS = F.FEATS = FEATS
    z = zipfile.ZipFile(M.MAUS_ZIP)
    sids = sorted({n.split("/")[3] for n in z.namelist()
                   if n.startswith("MAUS/Data/Raw_data/") and n.count("/") >= 4 and n.split("/")[3]})
    people = {f"MAUS {s}": rows for s in sids if (rows := M.one_per_span(M.subject_rows(z, s)))}
    maus = [x for rows in people.values() for x in rows]
    own_raw, refs = [], []
    for sd in sorted(p for p in L.SESSIONS_DIR.iterdir() if L.has_meta(p) and not L.is_synthetic(p)):
        rows, _, ref = L.session_features(sd, plot=False)
        own_raw += rows
        refs.append(ref)
    own = M.one_per_span(own_raw)
    field = {rd.name: M.one_per_span(L.field_features(rd, refs)[0])
             for rd in sorted(p for p in L.CONTINUOUS_DIR.iterdir() if L.has_meta(p) and (p / "ratings.csv").exists())}
    res = {}

    # A: own-data regression
    fa = L.ols(*L.design(own))
    cv = L.loso_cv(own)
    tr = L.transfer(own, [x for rows in field.values() for x in rows])
    res["A_own_regression"] = {
        "equation": "RTLX = " + L.equation(dict(zip(("intercept",) + FEATS, fa["beta"]))),
        "p_block_clustered": dict(zip(FEATS, [r(p) for p in fa["p_cl"][1:]])), "r2_in_sample": r(fa["r2"]),
        "loso": {"rmse": cv["rmse_model"], "rmse_mean": cv["rmse_mean_only"], "r2": cv["r2_out_of_sample"]},
        "field_transfer_spans": {"rmse": tr["rmse_model"], "rmse_mean": tr["rmse_mean_only"],
                                 "r": tr["pearson_r_pred_vs_actual"]}}

    # B: MAUS regression -> own sessions
    fb = L.ols(*L.design(maus))
    Xo, yo, _ = L.design(own)
    po = Xo @ fb["beta"]
    ym = L.design(maus)[1].mean()
    rm, r0 = np.sqrt(np.mean((yo - po) ** 2)), np.sqrt(np.mean((yo - ym) ** 2))
    lp = L.loso_cv(maus)
    res["B_maus_regression"] = {
        "equation": "RTLX = " + L.equation(dict(zip(("intercept",) + FEATS, fb["beta"]))),
        "p_block_clustered": dict(zip(FEATS, [r(p) for p in fb["p_cl"][1:]])), "r2_in_sample": r(fb["r2"]),
        "within_maus_lopo": {"rmse": lp["rmse_model"], "rmse_mean": lp["rmse_mean_only"], "r2": lp["r2_out_of_sample"]},
        "test_own": {"rmse": r(rm, 2), "rmse_maus_mean": r(r0, 2), "r2": r(1 - rm ** 2 / r0 ** 2),
                     "r": r(np.corrcoef(po, yo)[0, 1])}}

    # C: low vs high by n-back level (balanced logistic, as load_classification.py)
    Xm, ymc, gm, bm = C.arrays(maus, FEATS)
    Xoc, yoc, go, bo = C.arrays(own, FEATS)
    clf = C.model().fit(Xm, ymc)
    pick = lambda s: {"balanced_accuracy": s["block"]["balanced_accuracy"], "auc": s["block"]["auc"]}  # noqa: E731
    res["C_level_classification_per_block"] = {
        "within_maus_lopo": pick(C.held_out(Xm, ymc, gm, bm)),
        "maus_to_own": pick(C.score(yoc, clf.predict_proba(Xoc)[:, 1], bo)),
        "own_loso": pick(C.held_out(Xoc, yoc, go, bo))}

    # D + E: per-person z (own n-back statistics reused for the field test)
    people["Hanzada"] = own
    Xs, ys, ws, who, rt, blocks, stats = [], [], [], [], [], [], {}
    for name, rows in people.items():
        Xz, st = G.standardise(rows)
        stats[name] = st
        Xs.append(Xz)
        ys.append(np.array([1.0 if x["rtlx"] > G.HIGH_RTLX else 0.0 for x in rows]))
        ws.append(np.full(len(rows), 1.0 / len(rows)))
        who += [name] * len(rows)
        rt += [x["rtlx"] for x in rows]
        blocks += [x["block"] for x in rows]
    X, y, w, who, rt, blocks = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), np.array(who), np.array(rt), np.array(blocks)
    f2 = field[G.FIELD_TEST]
    Xf, _ = G.standardise(f2, stats["Hanzada"])
    yf = np.array([1 if x["rtlx"] > G.HIGH_RTLX else 0 for x in f2])
    bf = np.array([x["block"] for x in f2])
    for tag, bal in (("unbalanced", False), ("balanced", True)):
        ww = np.where(y == 1, w * w[y == 0].sum() / w[y == 1].sum(), w) if bal else w
        b = G.fit_logistic(np.column_stack([np.ones(len(y)), X]), y, ww)
        pf = 1 / (1 + np.exp(-(b[0] + Xf @ b[1:])))
        pt = 1 / (1 + np.exp(-(b[0] + X @ b[1:])))
        s = G.score(yf, pf, bf)
        res[f"D_logistic_rtlx50_{tag}"] = {
            "model": "log-odds = %.3f %+.3f*z(dHR20) %+.3f*z(dPhasic)" % tuple(b),
            "train_auc_per_span": r(roc_auc_score(y, pt)),
            "field2_per_span": {k: s["span"][k] for k in ("accuracy", "balanced_accuracy", "auc")},
            "field2_P_high_range": [r(pf.min(), 2), r(pf.max(), 2)]}
    mm = who != "Hanzada"
    fe = L.ols(np.column_stack([np.ones(mm.sum()), X[mm]]), rt[mm], blocks[mm])
    res["E_maus_regression_per_person_z"] = {
        "equation": "RTLX = %.2f %+.3f*z(dHR20) %+.3f*z(dPhasic)" % tuple(fe["beta"]),
        "p_trial_clustered": dict(zip(FEATS, [r(p, 4) for p in fe["p_cl"][1:]])), "r2": r(fe["r2"])}

    # F: ML models, original units, both field recordings per period
    Xt = np.vstack([F.xy(rows)[0] for rows in people.values()])
    yt = np.concatenate([F.xy(rows)[1] for rows in people.values()])
    wt = np.concatenate([np.full(len(rows), 1.0 / len(rows)) for rows in people.values()])
    base = float(np.average(yt, weights=wt))
    allf = [x for rows in field.values() for x in rows]
    Xa, _ = F.xy(allf)
    res["F_ml_both_field_recordings_per_period"] = {}
    for name, make in F.MODELS.items():
        m = make()
        m.fit(Xt, yt) if name.startswith("k-nearest") else m.fit(Xt, yt, sample_weight=wt)
        s = F.period_scores(m.predict(Xa), allf, base)
        res["F_ml_both_field_recordings_per_period"][name] = {k: s[k] for k in ("rmse", "rmse_training_average",
                                                                                 "r2_vs_training_average", "pearson_r")}

    OUT.write_text(json.dumps({"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                               "script": "analysis/hr_gsr_rerun.py", "features": list(FEATS), "results": res},
                              indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
