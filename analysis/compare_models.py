"""Head-to-head comparison of two cognitive-load model options on the same data, folds and scoring.

Run (after fit_cognitive_load_mlr.py): python analysis/compare_models.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as fit  # noqa: E402

FEATURES_CSV = REPO_ROOT / "data" / "processed" / "cognitive_load" / "features.csv"
OUT = REPO_ROOT / "analysis" / "results" / "model_comparison.json"
OPTIONS = {"option1_hrv20_gsr20": "hrv20_gsr20", "option2_range10": "range10"}
NUMERIC = ("d_rmssd20_ms", "d_phasic_auc20", "rr_range_ms", "gsr_range", "rtlx", "hrv20_start_utc_ms")


def load_rows() -> list[dict]:
    rows = []
    for r in csv.DictReader(open(FEATURES_CSV, newline="", encoding="utf-8")):
        d = dict(r)
        d["is_baseline"], d["synthetic"] = r["is_baseline"] == "True", r["synthetic"] == "True"
        for k in NUMERIC:
            d[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
        rows.append(d)
    return rows


def rows_for(option: str, rows: list[dict]) -> list[dict]:
    """The row set each option trains on, exactly as fit_cognitive_load_mlr.py builds it."""
    fit.FEATURES = fit.FEATURE_SETS[option]
    rs = rows if option in fit.BASELINE_AS_ZERO else [r for r in rows if not r["is_baseline"]]
    if option in fit.TWENTY_S_ROWS:
        seen, out = set(), []
        for r in rs:
            key = (r["block"], r["hrv20_start_utc_ms"])
            if key not in seen:
                seen.add(key)
                out.append(r)
        rs = out
    return fit.finite(rs)


def beta(rows: list[dict]) -> np.ndarray:
    X, y, _ = fit.design(rows)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def predict(b: np.ndarray, rows: list[dict]) -> np.ndarray:
    return fit.design(rows)[0] @ b


def corr(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return round(float(np.corrcoef(a, b)[0, 1]), 3) if len(a) > 2 and a.std() > 0 and b.std() > 0 else None


def evaluate(option: str, all_rows: list[dict]) -> dict:
    real = rows_for(option, [r for r in all_rows if not r["synthetic"]])
    groups = sorted({r["source_session"] for r in real})

    # --- leave-one-recording-out predictions, scored on rated rows ------------
    win_err, win_err0, blocks = [], [], {}
    per_rec = {}
    for g in groups:
        tr = [r for r in real if r["source_session"] != g]
        te = [r for r in real if r["source_session"] == g and not r["is_baseline"]]
        if not te:
            continue
        b = beta(tr)
        p = predict(b, te)
        y = np.array([r["rtlx"] for r in te])
        mean_tr = np.mean([r["rtlx"] for r in tr])
        win_err += list(y - p)
        win_err0 += list(y - mean_tr)
        per_rec[g] = bool(np.sqrt(np.mean((y - p) ** 2)) < np.sqrt(np.mean((y - mean_tr) ** 2)))
        for r, pi in zip(te, p):
            blocks.setdefault(r["block"], {"g": g, "y": r["rtlx"], "p": [], "p0": mean_tr})["p"].append(pi)
    we, we0 = np.array(win_err), np.array(win_err0)

    bp = np.array([np.mean(v["p"]) for v in blocks.values()])
    by = np.array([v["y"] for v in blocks.values()])
    b0 = np.array([v["p0"] for v in blocks.values()])
    bg = np.array([v["g"] for v in blocks.values()])
    # within-recording: centre predictions and ratings on each recording's block mean
    wp, wy = bp.copy(), by.copy()
    for g in set(bg):
        m = bg == g
        wp[m] -= bp[m].mean()
        wy[m] -= by[m].mean()

    # --- n-back -> field transfer (rated field rows) ---------------------------
    struct = [r for r in real if r["kind"] == "structured"]
    field_rated = [r for r in real if r["kind"] == "field" and not r["is_baseline"]]
    pt = predict(beta(struct), field_rated)
    yt = np.array([r["rtlx"] for r in field_rated])

    # --- full fit on real data, coefficients ----------------------------------
    f_all = fit.ols(*fit.design(real))
    coefs = {k: {"estimate": v["estimate"], "p_block_clustered": v["p_block_clustered"]}
             for k, v in fit.coef_table(f_all).items()}

    # --- SYNTHETIC noise drift: same model on clean vs noisy, matched windows --
    b_all = f_all["beta"]
    clean = {(r["source_session"], r["task"], r["window"]): r for r in real}
    syn = rows_for(option, [r for r in all_rows if r["synthetic"]])
    pairs = [(clean[k], r) for r in syn if (k := (r["source_session"], r["task"], r["window"])) in clean]
    drift = (np.abs(predict(b_all, [s for _, s in pairs]) - predict(b_all, [c for c, _ in pairs]))
             if pairs else np.array([np.nan]))

    return {
        "features": list(fit.FEATURE_SETS[option]),
        "train_rows": len(real), "train_rest_rows_rtlx0": sum(r["is_baseline"] for r in real),
        "coefficients": coefs, "in_sample_r2": round(f_all["r2"], 3),
        "loro_window_rated": {
            "rmse": round(float(np.sqrt(np.mean(we ** 2))), 2),
            "rmse_mean_only": round(float(np.sqrt(np.mean(we0 ** 2))), 2),
            "r2_vs_mean_only": round(float(1 - (we ** 2).sum() / (we0 ** 2).sum()), 3),
            "n_windows": len(we),
        },
        "loro_block_rated": {
            "rmse": round(float(np.sqrt(np.mean((by - bp) ** 2))), 2),
            "rmse_mean_only": round(float(np.sqrt(np.mean((by - b0) ** 2))), 2),
            "r_pred_vs_rtlx": corr(bp, by),
            "within_recording_r": corr(wp, wy),
            "n_blocks": len(by),
        },
        "recordings_beating_mean_only": f"{sum(per_rec.values())}/{len(per_rec)}",
        "nback_to_field_transfer": {"rmse": round(float(np.sqrt(np.mean((yt - pt) ** 2))), 2),
                                    "r": corr(pt, yt), "mean_pred": round(float(pt.mean()), 1),
                                    "mean_actual": round(float(yt.mean()), 1)},
        "synthetic_noise_drift_mean_abs": round(float(np.nanmean(drift)), 2),
        "synthetic_windows_matched": len(pairs),
    }


def main() -> None:
    if not FEATURES_CSV.exists():
        sys.exit("Run analysis/fit_cognitive_load_mlr.py first (it writes features.csv).")
    rows = load_rows()
    res = {name: evaluate(opt, rows) for name, opt in OPTIONS.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/compare_models.py",
        "note": "Real data for fitting and scoring; noise drift uses SYNTHETIC copies.",
        "results": res}, indent=2), encoding="utf-8")

    o1, o2 = res["option1_hrv20_gsr20"], res["option2_range10"]
    lines = [
        ("Training rows (rest rows at 0)", f"{o1['train_rows']} ({o1['train_rest_rows_rtlx0']})",
         f"{o2['train_rows']} ({o2['train_rest_rows_rtlx0']})"),
        ("In-sample R2", o1["in_sample_r2"], o2["in_sample_r2"]),
        ("LORO window RMSE (mean-only)", f"{o1['loro_window_rated']['rmse']} ({o1['loro_window_rated']['rmse_mean_only']})",
         f"{o2['loro_window_rated']['rmse']} ({o2['loro_window_rated']['rmse_mean_only']})"),
        ("LORO window R2 vs mean-only", o1["loro_window_rated"]["r2_vs_mean_only"], o2["loro_window_rated"]["r2_vs_mean_only"]),
        ("LORO block RMSE (mean-only)", f"{o1['loro_block_rated']['rmse']} ({o1['loro_block_rated']['rmse_mean_only']})",
         f"{o2['loro_block_rated']['rmse']} ({o2['loro_block_rated']['rmse_mean_only']})"),
        ("LORO block r (pred vs RTLX)", o1["loro_block_rated"]["r_pred_vs_rtlx"], o2["loro_block_rated"]["r_pred_vs_rtlx"]),
        ("Within-recording block r", o1["loro_block_rated"]["within_recording_r"], o2["loro_block_rated"]["within_recording_r"]),
        ("Recordings beating mean-only", o1["recordings_beating_mean_only"], o2["recordings_beating_mean_only"]),
        ("N-back -> field r", o1["nback_to_field_transfer"]["r"], o2["nback_to_field_transfer"]["r"]),
        ("N-back -> field RMSE", o1["nback_to_field_transfer"]["rmse"], o2["nback_to_field_transfer"]["rmse"]),
        ("Noise drift |dRTLX| (SYNTHETIC)", o1["synthetic_noise_drift_mean_abs"], o2["synthetic_noise_drift_mean_abs"]),
    ]
    print(f"{'metric':<34}{'option 1 (hrv20_gsr20)':>26}{'option 2 (range10)':>22}")
    for name, a, b in lines:
        print(f"{name:<34}{str(a):>26}{str(b):>22}")
    for name, o in (("option 1", o1), ("option 2", o2)):
        print(f"{name} coefficients: " + ", ".join(f"{k} {v['estimate']} (p {v['p_block_clustered']})"
                                                   for k, v in o["coefficients"].items()))
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
