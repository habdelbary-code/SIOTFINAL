"""Logistic regression for high vs low cognitive load, trained on n-back sessions + MAUS and tested on a field recording.

Run: python analysis/logistic_load_model.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import maus_transfer as M  # noqa: E402

FEATS = ("d_rmssd20_ms", "d_phasic_auc20")
HIGH_RTLX = 50.0
FIELD_TEST = "20261119T144453Z_busy"
OUT = REPO_ROOT / "analysis" / "results" / "logistic_load_model.json"
HTML = REPO_ROOT / "data" / "processed" / "cognitive_load" / "logistic_load_model.html"
ME = "Hanzada"


def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 100) -> np.ndarray:
    """Unpenalised weighted logistic regression by Newton-Raphson (IRLS).
    X includes the intercept column; w are per-row weights. Returns coefficients."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b)))
        H = X.T @ ((w * p * (1 - p))[:, None] * X)        # weighted information matrix
        step = np.linalg.solve(H, X.T @ (w * (y - p)))    # Newton step on the weighted log-likelihood
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def standardise(rows: list[dict], stats: dict | None = None) -> tuple[np.ndarray, dict]:
    """Z-score FEATS; stats = (mean, sd) per feature (computed from rows if None)."""
    X = np.array([[r[f] for f in FEATS] for r in rows])
    if stats is None:
        stats = {"mean": X.mean(axis=0), "sd": X.std(axis=0)}
    return (X - stats["mean"]) / stats["sd"], stats


def score(y, prob, groups) -> dict:
    out = {}
    blk = sorted(set(groups))
    for level, (yy, pp) in {"span": (y, prob),
                            "period": (np.array([y[groups == g][0] for g in blk]),
                                       np.array([prob[groups == g].mean() for g in blk]))}.items():
        pred = (pp >= 0.5).astype(int)
        s = {"n": int(len(yy)), "n_high": int(yy.sum()), "accuracy": round(accuracy_score(yy, pred), 3),
             "balanced_accuracy": round(balanced_accuracy_score(yy, pred), 3),
             "always_majority_accuracy": round(max(yy.mean(), 1 - yy.mean()), 3)}
        s["auc"] = round(roc_auc_score(yy, pp), 3) if 0 < yy.sum() < len(yy) else None
        out[level] = s
    return out


def main() -> None:
    global OUT, HTML
    # --balanced: class weights so all high spans together count the
    # same as all low spans, on top of the equal-per-person weights. Saved to *_balanced.*
    balanced = "--balanced" in sys.argv
    if balanced:
        OUT, HTML = (f.with_name(f.stem + "_balanced" + f.suffix) for f in (OUT, HTML))
    L.FEATURES = L.FEATURE_SETS["hrv20_gsr20"]
    z = zipfile.ZipFile(M.MAUS_ZIP)
    sids = sorted({n.split("/")[3] for n in z.namelist()
                   if n.startswith("MAUS/Data/Raw_data/") and n.count("/") >= 4 and n.split("/")[3]})
    people: dict[str, list[dict]] = {}
    for s in sids:
        rows = M.one_per_span(M.subject_rows(z, s))
        if rows:
            people[f"MAUS {s}"] = rows
    # own n-back sessions (+ the references field_features needs for baselines)
    own, refs = [], []
    for sd in sorted(p for p in L.SESSIONS_DIR.iterdir() if L.has_meta(p) and not L.is_synthetic(p)):
        r, _, ref = L.session_features(sd, plot=False)
        own += r
        refs.append(ref)
    people[ME] = M.one_per_span(own)

    # per-person standardisation, equal weight per person
    Xs, ys, ws, who, raw_rtlx, blocks = [], [], [], [], [], []
    stats_by_person = {}
    for name, rows in people.items():
        Xz, stats = standardise(rows)
        stats_by_person[name] = stats
        Xs.append(Xz)
        ys.append(np.array([1.0 if r["rtlx"] > HIGH_RTLX else 0.0 for r in rows]))
        ws.append(np.full(len(rows), 1.0 / len(rows)))
        who += [name] * len(rows)
        raw_rtlx += [r["rtlx"] for r in rows]
        blocks += [r["block"] for r in rows]
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    if balanced:
        w = np.where(y == 1, w * w[y == 0].sum() / w[y == 1].sum(), w)   # equal total weight per class
    Xi = np.column_stack([np.ones(len(y)), X])
    b = fit_logistic(Xi, y, w)
    who = np.array(who)
    train_prob = 1 / (1 + np.exp(-(Xi @ b)))

    # field test: recording 2, scaled with the own n-back statistics
    rd = L.CONTINUOUS_DIR / FIELD_TEST
    frows = M.one_per_span(L.field_features(rd, refs)[0])
    Xf, _ = standardise(frows, stats_by_person[ME])
    yf = np.array([1 if r["rtlx"] > HIGH_RTLX else 0 for r in frows])
    pf = 1 / (1 + np.exp(-(np.column_stack([np.ones(len(yf)), Xf]) @ b)))
    test = score(yf, pf, np.array([r["block"] for r in frows]))
    mine = who == ME
    blocks = np.array(blocks)
    train_scores = {"all_people": score(y.astype(int), train_prob, blocks),
                    "hanzada": score(y[mine].astype(int), train_prob[mine], blocks[mine])}

    # MAUS multiple linear regression on the same per-person z-scored features:
    # RTLX ~ z(dRMSSD20) + z(dPhasicAUC20), MAUS participants only, plain OLS
    # with trial-clustered CIs. Shown as the third panel of the balanced HTML.
    maus_mlr = None
    if balanced:
        mm, raw = who != ME, np.array(raw_rtlx)
        fm = L.ols(np.column_stack([np.ones(mm.sum()), X[mm]]), raw[mm], blocks[mm])
        maus_mlr = {"beta": fm["beta"], "X": X[mm], "y": raw[mm], "fit": fm}
    coef = {"intercept": b[0], **dict(zip(FEATS, b[1:]))}
    result = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/logistic_load_model.py",
        "model": ("log-odds(high load) = %.3f %+.3f * z(dRMSSD20) %+.3f * z(dPhasicAUC20)" % tuple(b)
                  + "   (z = per-person standardised; high = RTLX > 50)"),
        "coefficients": {k: round(float(v), 4) for k, v in coef.items()},
        "odds_ratio_per_sd": {k: round(float(np.exp(v)), 3) for k, v in coef.items() if k != "intercept"},
        "training": {"people": len(people), "maus_participants": len(people) - 1,
                     "spans": int(len(y)), "high_spans": int(y.sum()),
                     "hanzada_spans": int(mine.sum()), "hanzada_high_spans": int(y[mine].sum()),
                     "weighting": "equal per person (each person's spans sum to 1)"
                                  + ("; classes balanced (total high weight = total low weight)" if balanced else "")},
        "training_fit_in_sample": train_scores,
        "test_field_recording": {"recording": FIELD_TEST, **test},
        "maus_regression_per_person_z": None if maus_mlr is None else {
            "equation": "RTLX = %.2f %+.3f * z(dRMSSD20) %+.3f * z(dPhasicAUC20)" % tuple(maus_mlr["beta"]),
            "coefficients": {n: {"estimate": round(float(maus_mlr["beta"][i]), 4),
                                 "ci95_trial_clustered": [round(float(v), 3) for v in maus_mlr["fit"]["ci_cl"][i]],
                                 "p_trial_clustered": round(float(maus_mlr["fit"]["p_cl"][i]), 4)}
                             for i, n in enumerate(("intercept",) + FEATS)},
            "r2": round(float(maus_mlr["fit"]["r2"]), 3), "rmse": round(float(maus_mlr["fit"]["rmse"]), 2),
            "spans": int(len(maus_mlr["y"])), "trials": int(maus_mlr["fit"]["n_blocks"])},
        "decisions_by": "Hanzada (2026-11-27): RTLX > 50, " + ("class weights balanced" if balanced else "no balancing") + ", 2 features, per-person z-score, "
                        "equal weight per person, 20 s spans, unpenalised fit, recording 2 only, 0.5 cut-off",
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    plot(people, stats_by_person, X, y, who, b, frows, Xf, yf, maus_mlr)
    if maus_mlr is not None:
        print("MAUS regression (per-person z):", result["maus_regression_per_person_z"]["equation"],
              f"R2 {result['maus_regression_per_person_z']['r2']}")
    print(result["model"])
    print("odds ratio per SD:", result["odds_ratio_per_sd"])
    print(f"training: {len(y)} spans ({int(y.sum())} high) from {len(people)} people; yours {int(mine.sum())} "
          f"({int(y[mine].sum())} high)")
    for lvl in ("span", "period"):
        s = test[lvl]
        print(f"field test {lvl:<6} n={s['n']} (high {s['n_high']}): acc {s['accuracy']} (majority {s['always_majority_accuracy']})"
              f"  balanced {s['balanced_accuracy']}  AUC {s['auc']}")
    print(f"field test probabilities per period: "
          f"{[(r, round(float(pf[np.array([x['block'] for x in frows]) == r].mean()), 2)) for r in sorted({x['block'] for x in frows})]}")
    print(f"Saved {OUT.relative_to(REPO_ROOT)} and {HTML.relative_to(REPO_ROOT)}")


def plot(people, stats_by_person, X, y, who, b, frows, Xf, yf, maus_mlr=None) -> None:
    """Left: the logistic model as a surface (height = P(high load)) with training spans at
    0 / 1 by class, coloured by dataset, and the field-test spans. Right: the regression
    model plane with the own n-back spans (the earlier 3D plot)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    titles = ["Logistic model: P(high load = RTLX > 50)", "Regression: RTLX (your 10 n-back sessions)"]
    if maus_mlr is not None:
        titles.append("Regression: RTLX (MAUS, per-person z)")
    fig = make_subplots(rows=1, cols=len(titles), specs=[[{"type": "scene"}] * len(titles)],
                        horizontal_spacing=0.01, subplot_titles=titles)
    lim = np.percentile(np.abs(np.vstack([X, Xf])), 99)
    g = np.linspace(-lim, lim, 30)
    g1, g2 = np.meshgrid(g, g)
    fig.add_trace(go.Surface(x=g1, y=g2, z=1 / (1 + np.exp(-(b[0] + b[1] * g1 + b[2] * g2))), showscale=False,
                             opacity=0.5, colorscale=[[0, "#E1DFE7"], [1, "#890620"]], name="logistic model",
                             hovertemplate="P(high) %{z:.2f}<extra></extra>"), row=1, col=1)
    mine = who == "Hanzada"
    for mask, name, col, size in ((~mine, "MAUS training spans", "#8C8994", 2.5), (mine, "your n-back spans", "#B6465F", 4)):
        fig.add_trace(go.Scatter3d(x=X[mask, 0], y=X[mask, 1], z=y[mask], mode="markers", name=name,
                                   marker={"size": size, "color": col, "opacity": 0.7},
                                   hovertemplate="z ΔRMSSD %{x:.2f}<br>z Δphasic %{y:.2f}<br>class %{z:.0f}<extra></extra>"),
                      row=1, col=1)
    fig.add_trace(go.Scatter3d(x=Xf[:, 0], y=Xf[:, 1], z=yf, mode="markers", name="field test spans (recording 2)",
                               marker={"size": 4, "color": "#729B79", "symbol": "diamond"},
                               hovertemplate="z ΔRMSSD %{x:.2f}<br>z Δphasic %{y:.2f}<br>class %{z:.0f}<extra></extra>"),
                  row=1, col=1)
    # right: regression plane on the own n-back spans (as in the earlier plot)
    rows = people["Hanzada"]
    Xr, yr, cl = L.design(rows)
    fit = L.ols(Xr, yr, cl)
    x1, x2 = Xr[:, 1], Xr[:, 2]
    h1, h2 = np.meshgrid(np.linspace(x1.min(), x1.max(), 20), np.linspace(x2.min(), x2.max(), 20))
    fb = fit["beta"]
    fig.add_trace(go.Surface(x=h1, y=h2, z=fb[0] + fb[1] * h1 + fb[2] * h2, showscale=False, opacity=0.45,
                             colorscale=[[0, "#8C8994"], [1, "#8C8994"]], name="regression plane",
                             hovertemplate="predicted RTLX %{z:.1f}<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Scatter3d(x=x1, y=x2, z=yr, mode="markers", name="your n-back spans (RTLX)",
                               marker={"size": 4, "color": "#B6465F"}, showlegend=False,
                               hovertemplate="ΔRMSSD20 %{x:.1f} ms<br>ΔphasicAUC20 %{y:.2f}<br>RTLX %{z:.1f}<extra></extra>"),
                  row=1, col=2)
    est = dict(zip(("intercept",) + L.FEATURES, fb))
    eqs = ["Logistic: log-odds = %.2f %+.2f·z(ΔRMSSD20) %+.2f·z(Δphasic)" % (b[0], b[1], b[2]),
           "Your regression: RTLX = " + L.equation(est)]
    if maus_mlr is not None:   # third panel: MAUS regression plane + MAUS spans (per-person z axes)
        mb, mx, my = maus_mlr["beta"], maus_mlr["X"], maus_mlr["y"]
        lo, hi = np.percentile(mx, 0.5, axis=0), np.percentile(mx, 99.5, axis=0)
        m1, m2 = np.meshgrid(np.linspace(lo[0], hi[0], 20), np.linspace(lo[1], hi[1], 20))
        fig.add_trace(go.Surface(x=m1, y=m2, z=mb[0] + mb[1] * m1 + mb[2] * m2, showscale=False, opacity=0.45,
                                 colorscale=[[0, "#8C8994"], [1, "#8C8994"]], name="MAUS regression plane",
                                 hovertemplate="predicted RTLX %{z:.1f}<extra></extra>"), row=1, col=3)
        fig.add_trace(go.Scatter3d(x=mx[:, 0], y=mx[:, 1], z=my, mode="markers", name="MAUS spans (RTLX)",
                                   marker={"size": 2.5, "color": "#8C8994", "opacity": 0.6}, showlegend=False,
                                   hovertemplate="z ΔRMSSD %{x:.2f}<br>z Δphasic %{y:.2f}<br>RTLX %{z:.1f}<extra></extra>"),
                      row=1, col=3)
        eqs.append("MAUS regression: RTLX = %.2f %+.2f·z(ΔRMSSD20) %+.2f·z(Δphasic)" % tuple(mb))
    fig.update_layout(
        title={"text": "    |    ".join(eqs), "font": {"size": 12}},
        scene3={"xaxis_title": "ΔRMSSD20 (z, per person)", "yaxis_title": "ΔphasicAUC20 (z, per person)",
                "zaxis_title": "Rated RTLX"},
        scene={"xaxis_title": "ΔRMSSD20 (z, per person)", "yaxis_title": "ΔphasicAUC20 (z, per person)",
               "zaxis_title": "P(high) / class"},
        scene2={"xaxis_title": "ΔRMSSD20 (ms)", "yaxis_title": "ΔphasicAUC20", "zaxis_title": "Rated RTLX"},
        margin={"l": 0, "r": 0, "t": 70, "b": 0}, legend={"orientation": "h", "y": -0.02}, font={"size": 11})
    HTML.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(HTML, include_plotlyjs=True, full_html=True)


if __name__ == "__main__":
    main()
