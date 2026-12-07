"""Train the cognitive-load model on the public MAUS dataset and test it on the own n-back sessions.

Run: python analysis/maus_transfer.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402

MAUS_ZIP = REPO_ROOT / "data" / "external" / "MAUS" / "MAUS.zip"
OUT = REPO_ROOT / "analysis" / "results" / "maus_transfer.json"
MODEL_OUT = REPO_ROOT / "models" / "cognitive_load_maus_mlr.json"
FS = 256.0
TRIAL_S, GAP_S = 300, 120          # 5 min trials; the 2 min rating rest between them isn't recorded
RTLX_SCALES = ("Mental Demand", "Performance", "Effort", "Frustration")   # = feedback.TLX_SCALES


def table(z: zipfile.ZipFile, path: str) -> tuple[list[str], np.ndarray]:
    rows = [r for r in csv.reader(io.StringIO(z.read(path).decode())) if r]
    if len(rows) < 2:
        return (rows[0] if rows else []), np.empty((0, 0))
    return rows[0], np.array([[float(v) if v else np.nan for v in r] for r in rows[1:]])


def rtlx_by_trial(z: zipfile.ZipFile, sid: str) -> list[float]:
    rows = list(csv.reader(io.StringIO(z.read(f"MAUS/Subjective_rating/{sid}/NASA_TLX.csv").decode())))
    by_scale = {r[0]: [float(v) for v in r[1:7]] for r in rows[1:7]}
    return [float(np.mean([by_scale[s][k] for s in RTLX_SCALES])) for k in range(6)]


def subject_rows(z: zipfile.ZipFile, sid: str) -> list[dict]:
    """One row per 20 s span of each trial, features relative to the subject's rest."""
    head, gsr = table(z, f"MAUS/Data/Raw_data/{sid}/inf_gsr.csv")
    _, ecg = table(z, f"MAUS/Data/Raw_data/{sid}/inf_ecg.csv")
    rh, rest = table(z, f"MAUS/Data/Raw_data/{sid}/inf_resting.csv")
    if not rest.size:
        return []
    dt = 1000.0 / FS
    # one timeline: rest, then the trials separated by unrecorded gaps (filters and RR
    # never span a gap: contiguous_segments splits there)
    segs, starts, t0 = [], [], 0        # segment starts are whole ms (window bounds must be ints)
    for k in range(-1, 6):
        e = rest[:, rh.index("Resting_ECG")] if k < 0 else ecg[:, k]
        g = rest[:, rh.index("Resting_GSR")] if k < 0 else gsr[:, k]
        t = t0 + np.arange(len(e)) * dt
        segs.append((t, e, g))
        starts.append(t0)
        t0 = int(np.ceil(t[-1] + dt)) + GAP_S * 1000
    t = np.concatenate([s[0] for s in segs])
    e = 32768 + 10000 * np.concatenate([s[1] for s in segs])      # mV -> pseudo ADC counts (rail check only)
    g = -np.concatenate([s[2] for s in segs])                     # conductance -> our orientation (see docstring)
    E, G = L.ecg_rr(t, e), L.gsr_phasic(t, g)

    def wins(a: int, dur_s: float) -> list[tuple[int, int]]:
        n = int(dur_s * 1000 // L.WINDOW_MS)
        return [(a + i * L.WINDOW_MS, a + (i + 1) * L.WINDOW_MS) for i in range(n)]

    base_w = wins(starts[0], len(rest) / FS)
    bl = L.baseline_values(E, G, base_w)
    labels, trials = rtlx_by_trial(z, sid), [h.split(":")[1] for h in head]
    rows = []
    for k in range(6):
        w = wins(starts[k + 1], TRIAL_S)
        for (a, b), (ha, hb) in zip(w, L.hrv_spans(w)):
            rows.append({**L.window_row(E, G, a, b, ha, hb, bl), "block": f"MAUS{sid}|trial{k + 1}",
                         "source_session": f"MAUS{sid}", "task": trials[k], "rtlx": labels[k], "is_baseline": False})
    return rows


def one_per_span(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        key = (r["block"], r["hrv20_start_utc_ms"])
        if not r["is_baseline"] and key not in seen:
            seen.add(key)
            out.append(r)
    return L.finite(out)


def own_rows() -> list[dict]:
    rows = []
    for sd in sorted(p for p in L.SESSIONS_DIR.iterdir() if L.has_meta(p) and not L.is_synthetic(p)):
        rows += L.session_features(sd, plot=False)[0]
    return one_per_span(rows)


def scores(y: np.ndarray, pred: np.ndarray, baseline: float) -> dict:
    rm = float(np.sqrt(np.mean((y - pred) ** 2)))
    r0 = float(np.sqrt(np.mean((y - baseline) ** 2)))
    return {"rmse": round(rm, 2), "rmse_constant": round(r0, 2), "r2_vs_constant": round(1 - rm ** 2 / r0 ** 2, 3),
            "pearson_r": round(float(np.corrcoef(pred, y)[0, 1]), 3), "mean_pred": round(float(pred.mean()), 1),
            "mean_actual": round(float(y.mean()), 1)}


def main() -> None:
    if not MAUS_ZIP.exists():
        sys.exit(f"{MAUS_ZIP.relative_to(REPO_ROOT)} not found: download MAUS.zip from IEEE DataPort first.")
    L.FEATURES = L.FEATURE_SETS["hrv20_gsr20"]
    z = zipfile.ZipFile(MAUS_ZIP)
    sids = sorted({n.split("/")[3] for n in z.namelist()
                   if n.startswith("MAUS/Data/Raw_data/") and n.count("/") >= 4 and n.split("/")[3]})
    maus, excluded = [], {}
    for sid in sids:
        rows = subject_rows(z, sid)
        if not rows:
            excluded[sid] = "no resting recording (no baseline)"
            continue
        kept = one_per_span(rows)
        print(f"MAUS {sid}: {len(kept)} spans kept of {len({(r['block'], r['hrv20_start_utc_ms']) for r in rows})}")
        maus += kept
    own = own_rows()

    fit = L.ols(*L.design(maus))
    b = fit["beta"]
    Xo, yo, _ = L.design(own)
    po = Xo @ b
    _, ym, _ = L.design(maus)
    main_scores = {"vs_maus_training_mean": scores(yo, po, float(ym.mean())),
                   "vs_own_mean_oracle": scores(yo, po, float(yo.mean()))}

    # secondary: MAUS slopes, intercept from the OTHER own sessions (leave-one-session-out)
    groups = np.array([r["source_session"] for r in own])
    pc, base = np.empty_like(yo), np.empty_like(yo)
    for g in sorted(set(groups)):
        te = groups == g
        pc[te] = Xo[te, 1:] @ b[1:] + np.mean(yo[~te] - Xo[~te, 1:] @ b[1:])
        base[te] = yo[~te].mean()
    calib = {"rmse": round(float(np.sqrt(np.mean((yo - pc) ** 2))), 2),
             "rmse_mean_only_loso": round(float(np.sqrt(np.mean((yo - base) ** 2))), 2),
             "pearson_r": round(float(np.corrcoef(pc, yo)[0, 1]), 3)}
    calib["r2_vs_mean_only"] = round(1 - calib["rmse"] ** 2 / calib["rmse_mean_only_loso"] ** 2, 3)
    own_loso = L.loso_cv(own)                       # the current own-data model, same rows
    maus_lopo = L.loso_cv(maus)                     # within MAUS, leave one participant out

    est = {n: round(float(v), 4) for n, v in zip(("intercept",) + L.FEATURES, b)}
    coefs = L.coef_table(fit)
    result = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/maus_transfer.py",
        "dataset": "MAUS (Beh, Wu & Wu 2021), doi:10.21227/q4td-yd35, CC BY 4.0",
        "maus_participants_used": len({r["source_session"] for r in maus}), "maus_excluded": excluded,
        "maus_spans": len(maus), "own_sessions": len(set(groups)), "own_spans": len(own),
        "maus_model": {"equation": "RTLX = " + L.equation(est), "coefficients": coefs,
                       "r2_in_sample": round(fit["r2"], 3)},
        "test_on_own_sessions": main_scores,
        "maus_slopes_own_intercept_loso": calib,
        "own_data_model_loso_same_rows": {k: own_loso[k] for k in ("rmse_model", "rmse_mean_only", "r2_out_of_sample",
                                                                     "pearson_r_pred_vs_actual")},
        "within_maus_leave_one_participant_out": {k: maus_lopo[k] for k in ("rmse_model", "rmse_mean_only",
                                                                              "r2_out_of_sample",
                                                                              "pearson_r_pred_vs_actual")},
        "notes": ["MAUS lowest level is 0-back; own sessions start at 1-back.",
                  "MAUS trials are 5 min (15 spans each); own blocks are 1 min (3 spans).",
                  "Different sensors (ProComp Infiniti vs AD8232 + Grove GSR) and 21 other people vs one person.",
                  "MAUS GSR sign fixed at 'rises with sweat' (21/22 participants by the shape test)."],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    MODEL_OUT.write_text(json.dumps({
        "equation": "RTLX = " + L.equation(est),
        "trained_on": f"MAUS dataset: {result['maus_participants_used']} participants, {len(maus)} twenty-second spans "
                      "(Beh, Wu & Wu 2021, CC BY 4.0). Not the live model.",
        "fitted_utc": result["run_utc"], "coefficients": est, "details": str(OUT.relative_to(REPO_ROOT)),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    m = main_scores["vs_maus_training_mean"]
    print(f"\nMAUS model ({result['maus_participants_used']} participants, {len(maus)} spans): RTLX = {L.equation(est)}")
    for n, c in coefs.items():
        print(f"  {n:<16} {c['estimate']:>8.3f}  CI {c['ci95_block_clustered']}  p {c['p_block_clustered']:.3f}")
    print(f"Test on own {len(set(groups))} sessions ({len(own)} spans): RMSE {m['rmse']} vs MAUS-mean {m['rmse_constant']}"
          f" (R2 {m['r2_vs_constant']}); vs own-mean oracle {main_scores['vs_own_mean_oracle']['rmse_constant']}; "
          f"r {m['pearson_r']}; mean predicted {m['mean_pred']} vs actual {m['mean_actual']}")
    print(f"MAUS slopes + own intercept (LOSO): RMSE {calib['rmse']} vs mean-only {calib['rmse_mean_only_loso']} "
          f"(R2 {calib['r2_vs_mean_only']}), r {calib['pearson_r']}")
    print(f"Own-data model (LOSO, same rows): RMSE {own_loso['rmse_model']} vs {own_loso['rmse_mean_only']} "
          f"(R2 {own_loso['r2_out_of_sample']})")
    print(f"Within MAUS (leave one participant out): RMSE {maus_lopo['rmse_model']} vs {maus_lopo['rmse_mean_only']} "
          f"(R2 {maus_lopo['r2_out_of_sample']})")
    print(f"Saved {OUT.relative_to(REPO_ROOT)} and {MODEL_OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
