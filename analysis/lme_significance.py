"""Statistical significance tests for the linear mixed-effects cognitive-load model.

Run: python analysis/lme_significance.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import itertools
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_lme as F  # noqa: E402
import improve_load_model as I  # noqa: E402

OUT = REPO_ROOT / "analysis" / "results" / "lme_significance.json"
SEED = 0
N_BOOT = 2000
N_FLIPS = 20000
ALPHA = 0.05
LIVE = "current live model (own OLS, 20 s HRV + GSR)"


def quiet(fn):
    """Run a fit, counting (not hiding) convergence warnings."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, len(w)


def ml_fit(df: pd.DataFrame, rhs: str):
    return quiet(lambda: smf.mixedlm(f"rtlx ~ {rhs}", df, groups=df["person"]).fit(reml=False))


def lr(full, reduced, df_diff: int) -> dict:
    stat = max(0.0, 2 * (full.llf - reduced.llf))
    return {"lr_chi2": round(stat, 2), "df": df_diff, "p": float(f"{chi2.sf(stat, df_diff):.3g}")}


def wald(res) -> dict:
    return {k: {"estimate": round(float(res.fe_params[k]), 4), "z": round(float(res.tvalues[k]), 2),
                "p": float(f"{res.pvalues[k]:.3g}")} for k in F.FEATS}


def slope_tests(df: pd.DataFrame) -> tuple[dict, int]:
    """A1 + A2 on one data set (spans or blocks)."""
    reml, w1 = F.fit(df)
    full, w2 = ml_fit(df, " + ".join(F.FEATS))
    null, w3 = ml_fit(df, "1")
    out = {"rows": int(len(df)), "wald_reml": wald(reml), "lr_both_features": lr(full, null, 2)}
    for f in F.FEATS:
        other = [g for g in F.FEATS if g != f]
        red, w = ml_fit(df, " + ".join(other))
        out[f"lr_drop_{f}"] = lr(full, red, 1)
        w3 += w
    return out, len(w1) + w2 + w3


def block_level(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("block", sort=False)
              .agg(person=("person", "first"), source_session=("source_session", "first"),
                   rtlx=("rtlx", "first"), **{f: (f, "mean") for f in F.FEATS}).reset_index())


def person_bootstrap(df: pd.DataFrame) -> tuple[dict, int]:
    """A4: resample whole people; duplicates get their own label so each copy is a group."""
    rng = np.random.default_rng(SEED)
    people = df["person"].unique()
    groups = {p: df[df["person"] == p] for p in people}
    est, icc, n_warn = {f: [] for f in F.FEATS}, [], 0
    for _ in range(N_BOOT):
        pick = rng.choice(people, len(people))
        d = pd.concat([groups[p].assign(person=f"{p}#{i}") for i, p in enumerate(pick)], ignore_index=True)
        res, w = quiet(lambda: smf.mixedlm(F.FORMULA, d, groups=d["person"]).fit(reml=True))
        n_warn += w
        for f in F.FEATS:
            est[f].append(float(res.fe_params[f]))
        v = float(res.cov_re.iloc[0, 0])
        icc.append(v / (v + float(res.scale)))
    out = {}
    for f, v in est.items():
        v = np.array(v)
        out[f] = {"ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
                  "p_two_sided": float(f"{min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())):.3g}")}
    out["icc_ci95"] = [round(float(np.percentile(icc, 2.5)), 3), round(float(np.percentile(icc, 97.5)), 3)]
    out["resamples"] = N_BOOT
    return out, n_warn


def random_intercept_test(df: pd.DataFrame) -> dict:
    mixed, _ = ml_fit(df, " + ".join(F.FEATS))
    ols = smf.ols(F.FORMULA, df).fit()
    stat = max(0.0, 2 * (mixed.llf - ols.llf))
    return {"lr_chi2": round(stat, 1), "p_boundary_corrected": float(f"{0.5 * chi2.sf(stat, 1):.3g}")}


def sign_flip(d: np.ndarray) -> float:
    """Two-sided paired permutation p for mean(d) = 0, d = per-unit squared-error differences."""
    d = np.asarray(d, dtype=float)
    if len(d) <= 16:
        signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
    else:
        signs = np.random.default_rng(SEED).choice((1, -1), size=(N_FLIPS, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= abs(d.mean()) - 1e-9).mean())


def compare(name: str, y, p_model, p_ref, units) -> dict:
    """Paired comparison of squared errors, one difference per unit (session/person/period)."""
    t = pd.DataFrame({"u": units, "d": (np.asarray(y) - p_model) ** 2 - (np.asarray(y) - p_ref) ** 2})
    d = t.groupby("u")["d"].mean().to_numpy()
    rm = lambda p: float(np.sqrt(np.mean((np.asarray(y) - p) ** 2)))  # noqa: E731
    return {"test": name, "units": int(len(d)), "rmse_model": round(rm(p_model), 2),
            "rmse_reference": round(rm(p_ref), 2), "p": sign_flip(d)}


def holm(ps: list[float]) -> list[float]:
    order, m, adj, run = np.argsort(ps), len(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


def main() -> None:
    df, refs = F.load_rows()
    print(f"{df['person'].nunique()} people, {len(df)} spans", flush=True)
    res = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "script": "analysis/lme_significance.py", "model": F.FORMULA + " + (1 | person)", "alpha": ALPHA}
    warn = 0
    res["A_slopes_span_level"], w = slope_tests(df)
    warn += w
    blocks = block_level(df)
    res["A3_slopes_block_level"], w = slope_tests(blocks)
    warn += w
    print("A1-A3 done", flush=True)
    res["A4_person_bootstrap_span_level"], w = person_bootstrap(df)
    warn += w
    print("A4 done", flush=True)
    res["B_random_intercept"] = {"span_level": random_intercept_test(df), "block_level": random_intercept_test(blocks)}

    # ---- C: held-out predictions
    full, _ = F.fit(df)
    own_b, _ = F.own_loso_blocks(df)
    own_raw, _ = I.own_original()
    live_own = I.references(own_raw)[LIVE]["_blocks"]
    own_b = own_b[own_b.index.isin(live_own)]
    live_o = np.array([live_own[b] for b in own_b.index])
    maus_b, _ = F.maus_lopo_blocks(df)
    field_b = F.field_blocks(full, df, refs)
    lb: dict[str, list[float]] = {}
    for r in I.live_model_field(refs):
        lb.setdefault(r["block"], []).append(r["pred"])
    field_b = field_b[field_b.index.isin(lb)]
    live_f = np.array([np.mean(lb[b]) for b in field_b.index])
    y_o, y_m, y_f = own_b["rtlx"].to_numpy(), maus_b["rtlx"].to_numpy(), field_b["rtlx"].to_numpy()
    tests = [
        compare("her sessions: mixed (with her intercept) vs her average", y_o, own_b["pred"].to_numpy(),
                own_b["yardstick"].to_numpy(), own_b["session"].to_numpy()),
        compare("her sessions: mixed (as a new user) vs her average", y_o, own_b["pred_fixed"].to_numpy(),
                own_b["yardstick"].to_numpy(), own_b["session"].to_numpy()),
        compare("her sessions: mixed (with her intercept) vs live model", y_o, own_b["pred"].to_numpy(),
                live_o, own_b["session"].to_numpy()),
        compare("MAUS new person: mixed vs group average", y_m, maus_b["pred"].to_numpy(),
                maus_b["yardstick"].to_numpy(), maus_b["session"].to_numpy()),
        compare("field periods: mixed vs her average", y_f, field_b["pred"].to_numpy(),
                field_b["yardstick"].to_numpy(), field_b.index.to_numpy()),
        compare("field periods: mixed vs live model", y_f, field_b["pred"].to_numpy(), live_f,
                field_b.index.to_numpy()),
    ]
    for t, a in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = round(a, 4)
        t["p"] = round(t["p"], 4)
        t["better"] = "model" if t["rmse_model"] < t["rmse_reference"] else "reference"
        t["significant_after_holm"] = a < ALPHA
    res["C_prediction_tests"] = tests
    res["fit_warnings_counted"] = warn
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print(f"Saved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
