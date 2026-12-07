"""Test whether a non-linear model shape beats the linear cognitive-load model.

Run (after fit_cognitive_load_mlr.py): python analysis/nonlinear_check.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import compare_models as cm  # noqa: E402  same row building as the model comparison

OUT = REPO_ROOT / "analysis" / "results" / "nonlinearity.json"
N_QUANTILES = 5


def design(cols: list[np.ndarray], m: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(int(m.sum()))] + [c[m] for c in cols])


def shapes(h: np.ndarray, g: np.ndarray) -> dict[str, list[np.ndarray]]:
    hinge = lambda x: np.maximum(x, 0.0)               # knot at 0 = the rest baseline  # noqa: E731
    return {
        "linear": [h, g],
        "quadratic": [h, g, h ** 2, g ** 2],
        "interaction": [h, g, h * g],
        "quad+interaction": [h, g, h ** 2, g ** 2, h * g],
        "piecewise (knot 0)": [h, g, hinge(h), hinge(g)],
        "saturating (tanh)": [np.tanh(h / h.std()), np.tanh(g / g.std())],
    }


def score(cols, y, grp, blk) -> dict:
    allm = np.ones(len(y), bool)
    Xa = design(cols, allm)
    b = np.linalg.lstsq(Xa, y, rcond=None)[0]
    res = y - Xa @ b
    k = Xa.shape[1] - 1
    r2 = 1 - res.var() / y.var()
    adj = 1 - (1 - r2) * (len(y) - 1) / (len(y) - k - 1)

    e, e0, blocks = [], [], {}
    for gname in sorted(set(grp)):
        te, tr = grp == gname, grp != gname
        p = design(cols, te) @ np.linalg.lstsq(design(cols, tr), y[tr], rcond=None)[0]
        e += list(y[te] - p)
        e0 += list(y[te] - y[tr].mean())
        for bl, pi, yi in zip(blk[te], p, y[te]):
            blocks.setdefault(bl, [gname, yi, []])[2].append(pi)
    e, e0 = np.array(e), np.array(e0)

    G = np.array([v[0] for v in blocks.values()])
    Y = np.array([v[1] for v in blocks.values()], float)
    P = np.array([np.mean(v[2]) for v in blocks.values()])
    for gg in set(G):
        m = G == gg
        Y[m] -= Y[m].mean()
        P[m] -= P[m].mean()
    return {
        "n_terms": k, "in_sample_r2": round(float(r2), 3), "adj_r2": round(float(adj), 3),
        "loro_rmse": round(float(np.sqrt((e ** 2).mean())), 2),
        "loro_rmse_mean_only": round(float(np.sqrt((e0 ** 2).mean())), 2),
        "loro_r2_vs_mean_only": round(float(1 - (e ** 2).sum() / (e0 ** 2).sum()), 3),
        "within_recording_block_r": round(float(np.corrcoef(P, Y)[0, 1]), 3),
    }


def residual_quintiles(h, g, y) -> dict[str, list[float]]:
    Xa = design([h, g], np.ones(len(y), bool))
    res = y - Xa @ np.linalg.lstsq(Xa, y, rcond=None)[0]
    out = {}
    for name, x in (("d_rmssd20_ms", h), ("d_phasic_auc20", g)):
        q = np.quantile(x, np.linspace(0, 1, N_QUANTILES + 1))
        idx = np.clip(np.searchsorted(q, x, side="right") - 1, 0, N_QUANTILES - 1)
        out[name] = [round(float(res[idx == i].mean()), 1) for i in range(N_QUANTILES)]
    return out


def main() -> None:
    if not cm.FEATURES_CSV.exists():
        sys.exit("Run analysis/fit_cognitive_load_mlr.py first (it writes features.csv).")
    rows = cm.rows_for("hrv20_gsr20", [r for r in cm.load_rows() if not r["synthetic"]])
    h = np.array([r["d_rmssd20_ms"] for r in rows])
    g = np.array([r["d_phasic_auc20"] for r in rows])
    y = np.array([r["rtlx"] for r in rows])
    grp = np.array([r["source_session"] for r in rows])
    blk = np.array([r["block"] for r in rows])

    results = {name: score(cols, y, grp, blk) for name, cols in shapes(h, g).items()}
    resid = residual_quintiles(h, g, y)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/nonlinear_check.py", "data": "real rows only (no synthetic)",
        "n_windows": len(y), "n_blocks": len(set(blk)), "n_recordings": len(set(grp)),
        "results": results, "linear_residual_mean_by_quintile": resid,
    }, indent=2), encoding="utf-8")

    print(f"n={len(y)} windows, {len(set(blk))} blocks, {len(set(grp))} recordings")
    print(f"{'model':<20}{'k':>3}{'in-R2':>7}{'adjR2':>7}{'LORO RMSE':>11}{'mean-only':>11}"
          f"{'LORO R2':>9}{'within r':>9}")
    for name, s in results.items():
        print(f"{name:<20}{s['n_terms']:>3}{s['in_sample_r2']:>7}{s['adj_r2']:>7}{s['loro_rmse']:>11}"
              f"{s['loro_rmse_mean_only']:>11}{s['loro_r2_vs_mean_only']:>9}{s['within_recording_block_r']:>9}")
    for k, v in resid.items():
        print(f"linear residual mean by {k} quintile: {v}")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
