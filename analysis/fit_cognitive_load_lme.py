"""Fit a linear mixed-effects cognitive-load model on MAUS plus the own n-back sessions.

Run: python analysis/fit_cognitive_load_lme.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import json
import sys
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import improve_load_model as I  # noqa: E402
import maus_transfer as M  # noqa: E402

FEATS = L.FEATURE_SETS["hrv20_gsr20"]           # ("d_rmssd20_ms", "d_phasic_auc20")
FORMULA = "rtlx ~ " + " + ".join(FEATS)
ME = "Hanzada"
OUT = REPO_ROOT / "analysis" / "results" / "cognitive_load_lme.json"
MODEL_OUT = REPO_ROOT / "models" / "cognitive_load_lme.json"
FIG = L.OUT_DIR / "cognitive_load_lme_fit"
STEP2 = REPO_ROOT / "analysis" / "results" / "improve_load_model.json"


# ---------------------------------------------------------------- data
def load_rows() -> tuple[pd.DataFrame, list[dict]]:
    """One row per 20 s span: MAUS people + her n-back sessions. Also returns the session
    reference records that field_features needs for the field check."""
    L.FEATURES = FEATS
    z = zipfile.ZipFile(M.MAUS_ZIP)
    rows = []
    for sid in I.maus_ids(z):
        rows += [{**r, "person": f"MAUS {sid}"} for r in M.one_per_span(M.subject_rows(z, sid))]
    own, refs = I.own_original()
    rows += [{**r, "person": ME} for r in M.one_per_span(own)]
    cols = ["person", "source_session", "block", "rtlx", *FEATS]
    return pd.DataFrame([{k: r[k] for k in cols} for r in rows]), refs


# ---------------------------------------------------------------- model
def fit(df: pd.DataFrame):
    """REML fit; convergence warnings are recorded, not hidden."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = smf.mixedlm(FORMULA, df, groups=df["person"]).fit(reml=True)
    return res, sorted({str(x.message)[:120] for x in w})


def predict(res, df: pd.DataFrame, person: str | None) -> np.ndarray:
    """Fixed effects, plus that person's random intercept if they were in the training data."""
    fe = res.fe_params
    p = fe["Intercept"] + sum(fe[f] * df[f].to_numpy() for f in FEATS)
    if person is not None:
        p = p + float(res.random_effects[person].iloc[0])
    return np.asarray(p, dtype=float)


def full_fit_stats(res, df: pd.DataFrame) -> dict:
    """Coefficients and variance components; marginal R2 = fixed effects only, conditional
    R2 = fixed + random intercepts (Nakagawa & Schielzeth 2013 [NS13])."""
    var_re, var_res = float(res.cov_re.iloc[0, 0]), float(res.scale)
    var_fix = float(np.var(predict(res, df, None)))
    tot = var_fix + var_re + var_res
    ci = res.conf_int()
    return {
        "fixed_effects": {k: {"estimate": round(float(res.fe_params[k]), 4), "se": round(float(res.bse[k]), 4),
                              "p": round(float(res.pvalues[k]), 4),
                              "ci95": [round(float(ci.loc[k, 0]), 4), round(float(ci.loc[k, 1]), 4)]}
                          for k in res.fe_params.index},
        "random_intercept_sd": round(var_re ** 0.5, 2), "residual_sd": round(var_res ** 0.5, 2),
        "icc_person": round(var_re / (var_re + var_res), 3),
        "r2_marginal": round(var_fix / tot, 3), "r2_conditional": round((var_fix + var_re) / tot, 3),
        "her_random_intercept": round(float(res.random_effects[ME].iloc[0]), 2),
        "people": int(df["person"].nunique()), "spans": int(len(df)), "converged": bool(res.converged),
    }


def block_means(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    return (df.assign(pred=pred).groupby("block", sort=False)
              .agg(rtlx=("rtlx", "first"), pred=("pred", "mean"), session=("source_session", "first")))


# ---------------------------------------------------------------- assessment
def own_loso(df: pd.DataFrame) -> tuple[dict, list[str]]:
    b, notes = own_loso_blocks(df)
    y, cl, p0 = b["rtlx"].to_numpy(), b["session"].to_numpy(), b["yardstick"].to_numpy()
    return ({"with her random intercept": I.scores(y, b["pred"].to_numpy(), p0, cl),
             "fixed effects only (as a new user)": I.scores(y, b["pred_fixed"].to_numpy(), p0, cl)},
            notes)


def own_loso_blocks(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Held-out block predictions (also used by analysis/lme_significance.py)."""
    mine = df[df["person"] == ME]
    parts, notes = [], []
    for s in sorted(mine["source_session"].unique()):
        res, w = fit(df[df["source_session"] != s])
        notes += w
        te = mine[mine["source_session"] == s]
        others = mine[mine["source_session"] != s].groupby("block")["rtlx"].first()
        b = block_means(te, predict(res, te, ME))
        b["pred_fixed"] = block_means(te, predict(res, te, None))["pred"]
        b["yardstick"] = float(others.mean())                     # her average rating, other sessions
        parts.append(b)
    return pd.concat(parts), notes


def maus_lopo(df: pd.DataFrame) -> tuple[dict, list[str]]:
    b, notes = maus_lopo_blocks(df)
    return (I.scores(b["rtlx"].to_numpy(), b["pred"].to_numpy(), b["yardstick"].to_numpy(),
                     b["session"].to_numpy()), notes)


def maus_lopo_blocks(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    parts, notes = [], []
    maus = df[df["person"] != ME]
    for p in sorted(maus["person"].unique()):
        res, w = fit(df[df["person"] != p])
        notes += w
        te = maus[maus["person"] == p]
        b = block_means(te, predict(res, te, None))
        b["yardstick"] = float(maus[maus["person"] != p].groupby("block")["rtlx"].first().mean())
        parts.append(b)
    return pd.concat(parts), notes


def field_check(res, df: pd.DataFrame, refs: list[dict]) -> dict:
    b = field_blocks(res, df, refs)
    return I.scores(b["rtlx"].to_numpy(), b["pred"].to_numpy(), b["yardstick"].to_numpy(), b["session"].to_numpy())


def field_blocks(res, df: pd.DataFrame, refs: list[dict]) -> pd.DataFrame:
    """Per rated field period; block ids are '<recording folder>|p<k>' (as in improve_load_model)."""
    L.FEATURES = FEATS
    rows = [{**r, "block": f"{rd.name}|{r['block'].split('|')[1]}", "source_session": rd.name}
            for rd in I.field_dirs() for r in M.one_per_span(L.field_features(rd, refs)[0])]
    fd = pd.DataFrame([{k: r[k] for k in ("block", "rtlx", "source_session", *FEATS)} for r in rows])
    b = block_means(fd, predict(res, fd, ME))
    b["yardstick"] = float(df[df["person"] == ME].groupby("block")["rtlx"].first().mean())
    return b


# ---------------------------------------------------------------- figure
def equation(b0: float, fe) -> str:
    return L.equation({"intercept": b0, **{f: float(fe[f]) for f in FEATS}})


def plot(df: pd.DataFrame, res, stats: dict) -> None:
    """One 3D figure: every 20 s span (MAUS grey, own data rose) and two parallel planes --
    the population plane (fixed effects) and the own plane (shifted by the own random intercept)."""
    import plotly.graph_objects as go
    fe, u = res.fe_params, stats["her_random_intercept"]
    # Display only: a few MAUS spans have extreme dRMSSD (up to ~350 ms) and squash the rest
    # into one column, so the axes show the 1st-99th percentile of each feature. The fit
    # uses every span; the title says how many are outside the view.
    (a1, b1), (a2, b2) = (np.percentile(df[f], [1, 99]) for f in FEATS)
    view = df[df[FEATS[0]].between(a1, b1) & df[FEATS[1]].between(a2, b2)]
    x1, x2 = view[FEATS[0]].to_numpy(), view[FEATS[1]].to_numpy()
    g1, g2 = np.meshgrid(np.linspace(a1, b1, 20), np.linspace(a2, b2, 20))
    plane = lambda shift: fe["Intercept"] + shift + fe[FEATS[0]] * g1 + fe[FEATS[1]] * g2  # noqa: E731
    mine = (view["person"] == ME).to_numpy()
    df = view
    n1, n2 = (L.TERM_LABELS[f] for f in FEATS)
    title = (f"Population: RTLX = {equation(fe['Intercept'], fe)}   |   Hanzada: intercept {u:+.2f}\n"
             f"(people {stats['people']}, spans {stats['spans']}, marginal R² {stats['r2_marginal']:.3f}, "
             f"conditional R² {stats['r2_conditional']:.3f}; axes 1st–99th percentile, "
             f"{stats['spans'] - len(view)} spans outside the view)")

    fig = plt.figure(figsize=(7.5, 5.8))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(g1, g2, plane(0), color="#8C8994", alpha=0.30, edgecolor="#5B5960", linewidth=0.2)
    ax.plot_surface(g1, g2, plane(u), color="#890620", alpha=0.30, edgecolor="#890620", linewidth=0.2)
    ax.scatter(x1[~mine], x2[~mine], df["rtlx"][~mine], s=5, color="#8C8994", alpha=0.45, label="MAUS spans")
    ax.scatter(x1[mine], x2[mine], df["rtlx"][mine], s=14, color="#B6465F", depthshade=False, label="Hanzada spans")
    ax.set_xlabel(n1), ax.set_ylabel(n2), ax.set_zlabel("Rated RTLX")
    ax.view_init(elev=18, azim=-58)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title.replace("   |   ", "\n"), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG.with_suffix(".png"), dpi=120)
    plt.close(fig)

    surf = lambda z, name, c: go.Surface(x=g1, y=g2, z=z, name=name, showscale=False, opacity=0.4,  # noqa: E731
                                         colorscale=[[0, c], [1, c]], showlegend=True,
                                         hovertemplate=f"{name}: predicted RTLX %{{z:.1f}}<extra></extra>")
    dots = lambda m, name, c, s: go.Scatter3d(  # noqa: E731
        x=x1[m], y=x2[m], z=df["rtlx"][m], mode="markers", name=name, marker={"size": s, "color": c},
        customdata=df[["person", "block"]][m].to_numpy(),
        hovertemplate=f"{n1} %{{x:.1f}}<br>{n2} %{{y:.2f}}<br>rated RTLX %{{z:.1f}}"
                      "<br>%{customdata[0]}<extra></extra>")
    go.Figure([surf(plane(0), "population plane (fixed effects)", "#8C8994"),
               surf(plane(u), "Hanzada's plane (+ her intercept)", "#890620"),
               dots(~mine, "MAUS (20 s spans)", "#8C8994", 2), dots(mine, "Hanzada (20 s spans)", "#B6465F", 4)]
              ).update_layout(title=title.replace("\n", "<br>"), margin={"l": 0, "r": 0, "t": 60, "b": 0},
                              scene={"xaxis_title": n1, "yaxis_title": n2, "zaxis_title": "Rated RTLX"}
                              ).write_html(FIG.with_suffix(".html"), include_plotlyjs=True, full_html=True)


# ---------------------------------------------------------------- main
def main() -> None:
    df, refs = load_rows()
    print(f"{df['person'].nunique()} people, {len(df)} spans (Hanzada {int((df['person'] == ME).sum())})", flush=True)
    res, notes = fit(df)
    stats = full_fit_stats(res, df)
    print(res.summary(), flush=True)
    loso, n1 = own_loso(df)
    print("own LOSO done", flush=True)
    lopo, n2 = maus_lopo(df)
    field = field_check(res, df, refs)
    step2 = json.loads(STEP2.read_text(encoding="utf-8")) if STEP2.exists() else {}
    live_ref = {"own leave-one-session-out": step2.get("references_own_loso", {}).get(
                    "current live model (own OLS, 20 s HRV + GSR)", {}).get("rmse"),
                "field check": step2.get("field_dev_live_model", {}).get("rmse")}
    result = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/fit_cognitive_load_lme.py", "formula": FORMULA + " + (1 | person)",
        "fit": "REML, statsmodels MixedLM", "full_fit": stats,
        "own_leave_one_session_out_per_block": loso, "maus_leave_one_person_out_per_block": lopo,
        "field_check_per_period": field, "live_model_rmse_same_tests": live_ref,
        "fit_warnings": sorted(set(notes + n1 + n2)),
        "decisions_by": "Hanzada (2026-11-30): MAUS + own n-back; dRMSSD20 + dPhasicAUC20; "
                        "random intercept per person; statsmodels",
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    fe = res.fe_params
    MODEL_OUT.write_text(json.dumps({
        "equation": f"RTLX = {equation(fe['Intercept'], fe)}  (population)",
        "equation_hanzada": f"RTLX = {equation(fe['Intercept'] + stats['her_random_intercept'], fe)}",
        "trained_on": f"{stats['people'] - 1} MAUS people + all 10 n-back sessions: {stats['spans']} twenty-second spans",
        "fitted_utc": result["run_utc"], "random_intercept_sd": stats["random_intercept_sd"],
        # "coefficients" = the population (new-user) fixed effects: exactly what the live
        # predictor computes, b0 + sum(b_k * x_k) (app/processing/live_features.predict_linear).
        # Her personal level is kept apart so it is never read as an input.
        "coefficients": {"intercept": round(float(fe["Intercept"]), 4),
                         **{f: round(float(fe[f]), 4) for f in FEATS}},
        "random_intercepts": {ME: stats["her_random_intercept"]},
        "used_live": "population version, chosen by Hanzada 2026-11-30 (app/config.LOAD_MODEL_PATH)",
        "details": "analysis/results/cognitive_load_lme.json"}, indent=2), encoding="utf-8")
    plot(df, res, stats)
    print(json.dumps({k: result[k] for k in ("full_fit", "own_leave_one_session_out_per_block",
                                             "maus_leave_one_person_out_per_block", "field_check_per_period",
                                             "live_model_rmse_same_tests", "fit_warnings")}, indent=1))
    print(f"Saved {OUT.relative_to(REPO_ROOT)}, {MODEL_OUT.relative_to(REPO_ROOT)}, "
          f"{FIG.relative_to(REPO_ROOT)}.png/.html")


if __name__ == "__main__":
    main()
