"""Interactive 3D views of the heart-rate + phasic-GSR cognitive-load models.

Run: python analysis/hr_gsr_visualise.py
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import logistic_load_model as G  # noqa: E402
import maus_transfer as M  # noqa: E402
import ml_field_test as F  # noqa: E402

FEATS = ("d_hr20_bpm", "d_phasic_auc20")
HTML = REPO_ROOT / "data" / "processed" / "cognitive_load" / "hr_gsr_models.html"
GREY, ROSE, GREEN, PLANE = "#8C8994", "#B6465F", "#729B79", [[0, "#8C8994"], [1, "#8C8994"]]
HR_RAW, PH_RAW, HR_Z, PH_Z = "ΔHR20 (bpm)", "ΔphasicAUC20", "ΔHR20 (z, per person)", "ΔphasicAUC20 (z, per person)"


def grid(X: np.ndarray, n: int = 30):
    lo, hi = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
    return np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))


def pts(x, y, z, name, col, size, hover, legend=True, symbol="circle"):
    return go.Scatter3d(x=x, y=y, z=z, mode="markers", name=name, showlegend=legend, legendgroup=name,
                        marker={"size": size, "color": col, "opacity": 0.75, "symbol": symbol}, hovertemplate=hover)


def main() -> None:
    L.FEATURES = FEATS
    G.FEATS = F.FEATS = FEATS
    z = zipfile.ZipFile(M.MAUS_ZIP)
    sids = sorted({n.split("/")[3] for n in z.namelist()
                   if n.startswith("MAUS/Data/Raw_data/") and n.count("/") >= 4 and n.split("/")[3]})
    people = {f"MAUS {s}": rows for s in sids if (rows := M.one_per_span(M.subject_rows(z, s)))}
    own_raw, refs = [], []
    for sd in sorted(p for p in L.SESSIONS_DIR.iterdir() if L.has_meta(p) and not L.is_synthetic(p)):
        rows, _, ref = L.session_features(sd, plot=False)
        own_raw += rows
        refs.append(ref)
    people["Hanzada"] = own = M.one_per_span(own_raw)
    field = {rd.name: M.one_per_span(L.field_features(rd, refs)[0])
             for rd in sorted(p for p in L.CONTINUOUS_DIR.iterdir() if L.has_meta(p) and (p / "ratings.csv").exists())}
    maus = [x for k, rows in people.items() if k != "Hanzada" for x in rows]

    # per-person z (logistic + MAUS z regression); field test scaled with the own statistics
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
    X, y, w, who, rt, blocks = (np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), np.array(who),
                                np.array(rt), np.array(blocks))
    wb = np.where(y == 1, w * w[y == 0].sum() / w[y == 1].sum(), w)                 # balanced classes
    b = G.fit_logistic(np.column_stack([np.ones(len(y)), X]), y, wb)
    f2 = field[G.FIELD_TEST]
    Xf, _ = G.standardise(f2, stats["Hanzada"])
    yf = np.array([1 if x["rtlx"] > G.HIGH_RTLX else 0 for x in f2])
    mine = who == "Hanzada"
    fz = L.ols(np.column_stack([np.ones((~mine).sum()), X[~mine]]), rt[~mine], blocks[~mine]).get("beta")

    # original-unit models
    Xo, yo, clo = L.design(own)
    fo = L.ols(Xo, yo, clo)["beta"]
    Xm, ym, clm = L.design(maus)
    fm = L.ols(Xm, ym, clm)["beta"]
    Xt = np.vstack([F.xy(r)[0] for r in people.values()])
    yt = np.concatenate([F.xy(r)[1] for r in people.values()])
    wt = np.concatenate([np.full(len(r), 1.0 / len(r)) for r in people.values()])
    knn = F.MODELS[F.KNN]().fit(Xt, yt)
    rf = F.MODELS["random forest"]().fit(Xt, yt, sample_weight=wt)
    # field periods: mean features over each rated period, at the rated RTLX
    per = [(np.mean([[x[f] for f in FEATS] for x in rows if x["block"] == k], axis=0),
            next(x["rtlx"] for x in rows if x["block"] == k), rec[:8] + " p" + k.split("|p")[1])
           for rec, rows in field.items() for k in sorted({x["block"] for x in rows})]
    Pf = np.array([p[0] for p in per])
    Pr = np.array([p[1] for p in per])

    eq_raw = lambda c: f"RTLX = {c[0]:.1f} {c[1]:+.2f}·ΔHR {c[2]:+.2f}·Δphasic"  # noqa: E731
    titles = [f"Logistic, balanced: P(RTLX > 50)<br>log-odds = {b[0]:.2f} {b[1]:+.2f}·zΔHR {b[2]:+.2f}·zΔphasic",
              f"Your regression (10 n-back sessions)<br>{eq_raw(fo)}",
              f"MAUS regression, per-person z<br>RTLX = {fz[0]:.1f} {fz[1]:+.2f}·zΔHR {fz[2]:+.2f}·zΔphasic",
              f"k-nearest neighbours (k = {F.K_NEIGHBOURS})<br>predicted RTLX, own + MAUS",
              "Random forest (300 trees)<br>predicted RTLX, own + MAUS",
              f"MAUS regression, original units<br>{eq_raw(fm)}"]
    fig = make_subplots(rows=2, cols=3, specs=[[{"type": "scene"}] * 3] * 2, subplot_titles=titles,
                        horizontal_spacing=0.01, vertical_spacing=0.06)
    hz = "zΔHR %{x:.2f}<br>zΔphasic %{y:.2f}<br>%{z:.1f}<extra></extra>"
    hr = "ΔHR %{x:.1f} bpm<br>Δphasic %{y:.2f}<br>RTLX %{z:.1f}<extra></extra>"

    # 1 logistic surface
    g1, g2 = grid(np.vstack([X, Xf]))
    fig.add_trace(go.Surface(x=g1, y=g2, z=1 / (1 + np.exp(-(b[0] + b[1] * g1 + b[2] * g2))), showscale=False,
                             opacity=0.5, colorscale=[[0, "#E1DFE7"], [1, "#890620"]], name="logistic",
                             hovertemplate="P(high) %{z:.2f}<extra></extra>"), 1, 1)
    fig.add_trace(pts(X[~mine, 0], X[~mine, 1], y[~mine], "MAUS spans", GREY, 2, hz), 1, 1)
    fig.add_trace(pts(X[mine, 0], X[mine, 1], y[mine], "your n-back spans", ROSE, 3.5, hz), 1, 1)
    fig.add_trace(pts(Xf[:, 0], Xf[:, 1], yf, "field recording 2 spans", GREEN, 3.5, hz, symbol="diamond"), 1, 1)
    # 2 your regression
    h1, h2 = grid(Xo[:, 1:], 20)
    fig.add_trace(go.Surface(x=h1, y=h2, z=fo[0] + fo[1] * h1 + fo[2] * h2, showscale=False, opacity=0.45,
                             colorscale=PLANE, hovertemplate="predicted RTLX %{z:.1f}<extra></extra>"), 1, 2)
    fig.add_trace(pts(Xo[:, 1], Xo[:, 2], yo, "your n-back spans", ROSE, 3.5, hr, legend=False), 1, 2)
    # 3 MAUS regression, per-person z
    m1, m2 = grid(X[~mine], 20)
    fig.add_trace(go.Surface(x=m1, y=m2, z=fz[0] + fz[1] * m1 + fz[2] * m2, showscale=False, opacity=0.45,
                             colorscale=PLANE, hovertemplate="predicted RTLX %{z:.1f}<extra></extra>"), 1, 3)
    fig.add_trace(pts(X[~mine, 0], X[~mine, 1], rt[~mine], "MAUS spans", GREY, 2, hz, legend=False), 1, 3)
    # 4-5 ML surfaces (original units), training spans + field periods
    k1, k2 = grid(np.vstack([Xt, Pf]), 40)
    tm = np.array([n != "Hanzada" for n, r in people.items() for _ in r])
    for col, mdl in ((1, knn), (2, rf)):
        zz = mdl.predict(np.c_[k1.ravel(), k2.ravel()]).reshape(k1.shape)
        fig.add_trace(go.Surface(x=k1, y=k2, z=zz, showscale=False, opacity=0.55,
                                 colorscale=[[0, "#E1DFE7"], [1, "#890620"]],
                                 hovertemplate="predicted RTLX %{z:.1f}<extra></extra>"), 2, col)
        fig.add_trace(pts(Xt[tm, 0], Xt[tm, 1], yt[tm], "MAUS spans", GREY, 2, hr, legend=False), 2, col)
        fig.add_trace(pts(Xt[~tm, 0], Xt[~tm, 1], yt[~tm], "your n-back spans", ROSE, 3, hr, legend=False), 2, col)
        fig.add_trace(go.Scatter3d(x=Pf[:, 0], y=Pf[:, 1], z=Pr, mode="markers", name="field periods (rated RTLX)",
                                   showlegend=col == 1, legendgroup="field periods",
                                   marker={"size": 6, "color": GREEN, "symbol": "diamond"},
                                   customdata=[[p[2], mdl.predict(p[0][None])[0]] for p in per],
                                   hovertemplate=("%{customdata[0]}<br>ΔHR %{x:.1f} bpm<br>Δphasic %{y:.2f}"
                                                  "<br>rated RTLX %{z:.1f}<br>predicted %{customdata[1]:.1f}<extra></extra>")),
                      2, col)
    # 6 MAUS regression, original units
    n1, n2 = grid(Xm[:, 1:], 20)
    fig.add_trace(go.Surface(x=n1, y=n2, z=fm[0] + fm[1] * n1 + fm[2] * n2, showscale=False, opacity=0.45,
                             colorscale=PLANE, hovertemplate="predicted RTLX %{z:.1f}<extra></extra>"), 2, 3)
    fig.add_trace(pts(Xm[:, 1], Xm[:, 2], ym, "MAUS spans", GREY, 2, hr, legend=False), 2, 3)

    axes = {1: (HR_Z, PH_Z, "P(high) / class"), 2: (HR_RAW, PH_RAW, "Rated RTLX"), 3: (HR_Z, PH_Z, "Rated RTLX"),
            4: (HR_RAW, PH_RAW, "RTLX"), 5: (HR_RAW, PH_RAW, "RTLX"), 6: (HR_RAW, PH_RAW, "Rated RTLX")}
    fig.update_layout(**{f"scene{'' if i == 1 else i}": {"xaxis_title": a, "yaxis_title": bb, "zaxis_title": c}
                         for i, (a, bb, c) in axes.items()},
                      title={"text": "Heart-rate models (ΔHR20 + Δphasic GSR)", "font": {"size": 14}},
                      height=1250, margin={"l": 0, "r": 0, "t": 70, "b": 0}, font={"size": 10},
                      legend={"orientation": "h", "y": -0.01})
    fig.update_annotations(font_size=11)
    HTML.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(HTML, include_plotlyjs=True, full_html=True)
    print(f"Saved {HTML.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
