"""Compare the final models trained on all data (n-back sessions and field recordings) with the n-back-only versions.

Run: python analysis/all_data_comparison.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import fit_fatigue_lr as F  # noqa: E402

OUT = REPO_ROOT / "analysis" / "results" / "all_data_comparison.json"


def rmse(e) -> float | None:
    return round(float(np.sqrt(np.mean(np.square(e)))), 2) if len(e) else None


# ---------------------------------------------------------------- cognitive load
def load_rows() -> tuple[list[dict], list[dict]]:
    L.FEATURES = L.FEATURE_SETS["hrv20_gsr20"]
    nback, refs = [], []
    for sd in sorted(p for p in L.SESSIONS_DIR.iterdir() if L.has_meta(p) and not L.is_synthetic(p)):
        rows, _, ref = L.session_features(sd, plot=False)
        nback += rows
        refs.append(ref)
    field = []
    for rd in sorted(p for p in L.CONTINUOUS_DIR.iterdir() if L.has_meta(p) and (p / "ratings.csv").exists()):
        field += L.field_features(rd, refs)[0]

    def prep(rows):   # as main(): drop rest rows, one row per 20 s span, finite features
        seen, out = set(), []
        for r in rows:
            key = (r["block"], r["hrv20_start_utc_ms"])
            if not r["is_baseline"] and key not in seen:
                seen.add(key)
                out.append(r)
        return L.finite(out)
    return prep(nback), prep(field)


def load_eval(train_pool: list[dict], tests: dict[str, list[dict]]) -> dict:
    """tests: kind -> rows; every source in them is held out of training in turn."""
    out = {}
    for kind, rows in tests.items():
        e_m, e_0, pred, act, beat = [], [], [], [], 0
        sources = sorted({r["source_session"] for r in rows})
        for g in sources:
            tr = [r for r in train_pool if r["source_session"] != g]
            te = [r for r in rows if r["source_session"] == g]
            Xtr, ytr, _ = L.design(tr)
            Xte, yte, _ = L.design(te)
            b = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
            p = Xte @ b
            em, e0 = yte - p, yte - ytr.mean()
            beat += rmse(em) < rmse(e0)
            e_m += list(em)
            e_0 += list(e0)
            pred += list(p)
            act += list(yte)
        out[kind] = {"rmse_model": rmse(e_m), "rmse_mean_only": rmse(e_0),
                     "r2_out_of_sample": round(1 - np.sum(np.square(e_m)) / np.sum(np.square(e_0)), 3),
                     "pearson_r": round(float(np.corrcoef(pred, act)[0, 1]), 3),
                     "held_out_beating_mean": f"{beat}/{len(sources)}", "n_spans": len(act)}
    return out


def load_coefs(rows: list[dict]) -> dict:
    f = L.ols(*L.design(rows))
    return {n: {"estimate": round(float(f["beta"][i]), 3), "p_block_clustered": round(float(f["p_cl"][i]), 4)}
            for i, n in enumerate(("intercept",) + L.FEATURES)}


# ---------------------------------------------------------------- fatigue
def fatigue_rows() -> tuple[list[dict], list[dict]]:
    dirs = sorted(p for p in F.CONTINUOUS_DIR.iterdir() if (p / "ratings.csv").exists())
    field = [r for d in dirs for r in F.period_rmssd(d)]
    return F.load_nback_periods(), field


def fatigue_eval(pool: list[dict], tests: dict[str, list[dict]]) -> dict:
    out = {}
    for kind, rows in tests.items():
        e_m, e_flat = [], []
        for rec in sorted({r["recording"] for r in rows}):
            tr = [r for r in pool if r["recording"] != rec]
            t = np.array([r["time_on_task_min"] for r in tr])
            y = np.array([r["mental_fatigue"] for r in tr])
            g = np.array([r["recording"] for r in tr])
            b = F.fit_fixed_effects(t, y, g)["slope"] if len(set(g)) >= 2 else float(np.polyfit(t, y, 1)[0])
            te = sorted((r for r in rows if r["recording"] == rec), key=lambda r: r["time_on_task_min"])
            t0, y0 = te[0]["time_on_task_min"], te[0]["mental_fatigue"]
            e_m += [r["mental_fatigue"] - (y0 + b * (r["time_on_task_min"] - t0)) for r in te[1:]]
            e_flat += [r["mental_fatigue"] - y0 for r in te[1:]]
        out[kind] = {"rmse_anchored_slope": rmse(e_m), "rmse_anchored_no_slope": rmse(e_flat), "n_predicted": len(e_m)}
    return out


def fatigue_slope(rows: list[dict]) -> dict:
    t = np.array([r["time_on_task_min"] for r in rows])
    y = np.array([r["mental_fatigue"] for r in rows])
    f = F.fit_fixed_effects(t, y, np.array([r["recording"] for r in rows]))
    return {"slope_per_min": round(f["slope"], 4), "ci95": [round(v, 3) for v in f["slope_ci95"]],
            "within_r2": round(f["within_r2"], 3), "n": f["n"]}


def main() -> None:
    nb, fd = load_rows()
    load = {"A_nback_only (current)": {"coefficients": load_coefs(nb), "test": load_eval(nb, {"n-back": nb, "field": fd})},
            "B_nback_plus_field": {"coefficients": load_coefs(nb + fd), "test": load_eval(nb + fd, {"n-back": nb, "field": fd})}}
    fnb, ffd = fatigue_rows()
    fat = {"A_field_only (current)": {"fit": fatigue_slope(ffd), "test": fatigue_eval(ffd, {"field": ffd, "n-back": fnb})},
           "B_field_plus_nback": {"fit": fatigue_slope(ffd + fnb), "test": fatigue_eval(ffd + fnb, {"field": ffd, "n-back": fnb})}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/all_data_comparison.py", "data": "real only; no dashboard feedback",
        "load_rows": {"n-back": len(nb), "field": len(fd)}, "fatigue_rows": {"n-back": len(fnb), "field": len(ffd)},
        "cognitive_load": load, "fatigue": fat}, indent=2), encoding="utf-8")

    print(f"COGNITIVE LOAD  ({len(nb)} n-back spans, {len(fd)} field spans)")
    for name, v in load.items():
        c = v["coefficients"]
        print(f"  {name}: RTLX = {c['intercept']['estimate']} + {c['d_rmssd20_ms']['estimate']}*dRMSSD "
              f"(p {c['d_rmssd20_ms']['p_block_clustered']}) + {c['d_phasic_auc20']['estimate']}*dPhasic "
              f"(p {c['d_phasic_auc20']['p_block_clustered']})")
        for kind, s in v["test"].items():
            print(f"     held-out {kind:<7} RMSE {s['rmse_model']:>6} vs mean {s['rmse_mean_only']:>6}  "
                  f"R2 {s['r2_out_of_sample']:>7}  r {s['pearson_r']:>6}  beats mean {s['held_out_beating_mean']}")
    print(f"\nFATIGUE  ({len(fnb)} n-back ratings, {len(ffd)} field periods)")
    for name, v in fat.items():
        f = v["fit"]
        print(f"  {name}: slope {f['slope_per_min']}/min CI {f['ci95']}, within R2 {f['within_r2']}")
        for kind, s in v["test"].items():
            print(f"     held-out {kind:<7} RMSE {s['rmse_anchored_slope']:>6} vs no slope "
                  f"{s['rmse_anchored_no_slope']:>6}  ({s['n_predicted']} ratings)")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
