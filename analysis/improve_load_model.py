"""Analyses for improving cognitive-load model accuracy (window features, SCR threshold check); the live model is not changed.

Run: python analysis/improve_load_model.py   (add --check-scr for the SCR threshold check)
Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
import warnings
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from app.processing import feedback as fb  # noqa: E402
from app.processing import gsr as gsrp  # noqa: E402
import fit_cognitive_load_mlr as L  # noqa: E402
import maus_transfer as M  # noqa: E402
import window_features as wf  # noqa: E402

OUT = REPO_ROOT / "analysis" / "results" / "improve_load_model.json"
# "live model" here = the live model at the time of Steps 0-2 (own-only OLS, 2026-11-27);
# the dashboard switched to models/cognitive_load_lme.json on 2026-11-30.
LIVE_MODEL = REPO_ROOT / "models" / "cognitive_load_hrv20_gsr20_mlr.json"
SEED = 0
# 20 s = the current live window (reference); 60 s = the longest window that fits: the plan
# said 60-120 s (Step 1a), but the n-back blocks are 60 s long, so a 120 s window holds
# no block (tried 2026-11-27 before any result was seen; main() skips such windows).
WINDOWS_S = (20, 60)
BASELINES = ("start", "preceding", "rolling")
ROLL_MIN = 10
MAX_FEATS = 4
SLACK_MS = 500                       # n-back phases last 60.0-60.1 s, so a 60 s window still fits
CANDIDATES = ("mean", "ols", "ridge", "monotonic GB", "kNN")
REF = "group average (no sensors)"
GRID = {"ols": [{}],
        "ridge": [{"alpha": a} for a in (0.1, 1, 10, 100)],
        "monotonic GB": [{"depth": d, "iters": i, "leaf": lf} for d in (2, 3) for i in (100, 300) for lf in (10, 30)],
        "kNN": [{"k": k} for k in (10, 25, 50, 100)]}
CALIB_SLOPE_K = 3                    # 2b: slope shrinkage prior weight, declared before running
SMOOTH_MIN = (0, 1, 2, 3, 5)         # 2c: candidates; the live choice is restricted to 2, 3 or 5 min
LIVE_SMOOTH_CHOICES = (2, 3, 5)
# SCR threshold check (label-free, run before the main analysis): pick the prominence whose
# median resting rate is 1-3 responses/min in BOTH datasets (closest to 2); otherwise keep
# 0.05. Resting non-specific SCR rate of ~1-3/min: general knowledge, not verified.
SCR_THRESHOLDS = (0.02, 0.05, 0.1, 0.2)
SCR_REST_TARGET = (1.0, 3.0)


# ---------------------------------------------------------------- recordings (generators)
def tile(a: int, b: int, w_s: int) -> list[tuple[int, int]]:
    out, s, wm = [], a, w_s * 1000
    while s + wm <= b + SLACK_MS:
        out.append((int(s), int(s + wm)))
        s += wm
    return out


def prep(t_e, x_e, t_g, x_g) -> tuple[dict, dict]:
    E, G = L.ecg_rr(t_e, x_e), L.gsr_phasic(t_g, x_g)
    G["ph_lp"] = wf.lowpass_phasic(G["ph"], G["fs"], L.contiguous_segments(t_g, G["dt"]))
    return E, G


def own_dirs() -> list[Path]:
    return sorted(p for p in L.SESSIONS_DIR.iterdir() if L.has_meta(p) and not L.is_synthetic(p))


def field_dirs() -> list[Path]:
    return sorted(p for p in L.CONTINUOUS_DIR.iterdir() if L.has_meta(p) and (p / "ratings.csv").exists())


def maus_ids(z: zipfile.ZipFile) -> list[str]:
    return sorted({n.split("/")[3] for n in z.namelist()
                   if n.startswith("MAUS/Data/Raw_data/") and n.count("/") >= 4 and n.split("/")[3]})


def own_recordings():
    for sd in own_dirs():
        spans = L.phase_spans(L.read_rows(sd / "events.csv"))
        E, G = prep(*L.load_signal(sd / "ecg.csv"), *L.load_signal(sd / "gsr.csv"))
        tlx = {r["task"]: r for r in L.read_rows(sd / "tlx.csv")}
        names = [n for n in ("calibration", "baseline", "1-back", "rest_1", "2-back", "rest_2", "3-back") if n in spans]
        blocks = [{"block": f"{sd.name}|{task}", "intervals": [task], "prev": prev, "level": int(task[0]),
                   "rtlx": float(tlx[task]["rtlx"]),
                   "me": (float(tlx[task]["mental"]) + float(tlx[task]["effort"])) / 2}
                  for task, prev in (("1-back", "baseline"), ("2-back", "rest_1"), ("3-back", "rest_2"))]
        yield {"rid": sd.name, "person": "Hanzada", "source": "nback", "E": E, "G": G,
               "intervals": [(n, *spans[n]) for n in names], "start_rest": ["baseline"], "blocks": blocks}


def maus_recordings():
    z = zipfile.ZipFile(M.MAUS_ZIP)
    for sid in maus_ids(z):
        head, gsr = M.table(z, f"MAUS/Data/Raw_data/{sid}/inf_gsr.csv")
        _, ecg = M.table(z, f"MAUS/Data/Raw_data/{sid}/inf_ecg.csv")
        rh, rest = M.table(z, f"MAUS/Data/Raw_data/{sid}/inf_resting.csv")
        if not rest.size:
            continue                                  # 003: no rest recording
        rows = list(csv.reader(io.StringIO(z.read(f"MAUS/Subjective_rating/{sid}/NASA_TLX.csv").decode())))
        sub = {r[0]: [float(v) for v in r[1:7]] for r in rows[1:7]}
        dt, t0, ts, es, gs, intervals = 1000.0 / M.FS, 0, [], [], [], []
        for k in range(-1, 6):
            e = rest[:, rh.index("Resting_ECG")] if k < 0 else ecg[:, k]
            g = rest[:, rh.index("Resting_GSR")] if k < 0 else gsr[:, k]
            t = t0 + np.arange(len(e)) * dt
            ts.append(t), es.append(e), gs.append(g)
            intervals.append(("rest" if k < 0 else f"trial{k + 1}", t0, int(t[-1] + dt)))
            t0 = int(np.ceil(t[-1] + dt)) + M.GAP_S * 1000      # the 2 min rating rest isn't recorded
        t = np.concatenate(ts)
        # MAUS adapters, as in maus_transfer.py: mV -> pseudo ADC counts (rail check only);
        # conductance rises with sweat, so negate before gsr_phasic applies GSR_SIGN.
        E, G = prep(t, 32768 + 10000 * np.concatenate(es), t, -np.concatenate(gs))
        blocks = [{"block": f"MAUS{sid}|trial{k + 1}", "intervals": [f"trial{k + 1}"],
                   "prev": "rest" if k == 0 else None, "level": int(head[k].split(":")[1][0]),
                   "rtlx": float(np.mean([sub[s][k] for s in M.RTLX_SCALES])),
                   "me": (sub["Mental Demand"][k] + sub["Effort"][k]) / 2} for k in range(6)]
        yield {"rid": f"MAUS{sid}", "person": f"MAUS {sid}", "source": "maus", "E": E, "G": G,
               "intervals": intervals, "start_rest": ["rest"], "blocks": blocks}


def field_recordings():
    for rd in field_dirs():
        er, gr = L.read_rows(rd / "ecg.csv"), L.read_rows(rd / "gsr.csv")
        t_e = np.array([int(r["utc_ms"]) for r in er], dtype=np.int64)
        per_e = np.array([int(r["period"]) for r in er])
        E, G = prep(t_e, np.array([float(r["adc_counts"]) for r in er]),
                    np.array([int(r["utc_ms"]) for r in gr], dtype=np.int64),
                    np.array([float(r["adc_counts"]) for r in gr]))
        dt = float(np.median(np.diff(t_e)))
        ratings = {int(r["period"]): r for r in L.read_rows(rd / "ratings.csv")}
        intervals, blocks, rest = [], [], []
        for k in sorted(set(per_e)):
            tk = t_e[per_e == k]
            names = []
            for j, seg in enumerate(L.contiguous_segments(tk, dt)):   # check-in pauses split a period
                names.append(f"p{k}#{j}")
                intervals.append((names[-1], int(tk[seg][0]), int(tk[seg][-1])))
            if k == L.BASELINE_PERIOD and (tk[-1] - tk[0]) >= L.MIN_OWN_BASELINE_S * 1000:
                rest = names
            elif k in ratings:
                r = ratings[k]
                blocks.append({"block": f"{rd.name}|p{k}", "intervals": names, "prev": None, "level": None,
                               "rtlx": float(r["rtlx"]), "me": (float(r["mental"]) + float(r["effort"])) / 2})
        yield {"rid": rd.name, "person": "Hanzada", "source": "field", "E": E, "G": G,
               "intervals": intervals, "start_rest": rest, "blocks": blocks}


# ---------------------------------------------------------------- windowed features
def window_feats(E: dict, G: dict, a: int, b: int) -> dict:
    """The 6 features of window [a, b); RR only from 10 s sub-windows passing the ECG gate."""
    keep = np.zeros(len(E["rr_end"]), dtype=bool)
    for s in range(a, b, 10_000):
        e = min(s + 10_000, b)
        if e - s >= 5_000 and L.window_ecg_ok(E, s, e):
            keep |= (E["rr_end"] >= s) & (E["rr_end"] < e)
    sel = np.where(keep & E["rr_ok"])[0]
    adj = (np.diff(sel) == 1) & (E["seg_id"][sel][1:] == E["seg_id"][sel][:-1])
    out = wf.hrv_metrics(E["rr"][sel], E["rr_end"][sel], adj, (b - a) / 1000)
    m = (G["t"] >= a) & (G["t"] < b) & np.isfinite(G["ph"])
    if m.sum() >= L.MIN_GSR_COVERAGE * (b - a) / G["dt"]:
        minutes = m.sum() * G["dt"] / 60_000
        out["phasic_auc"] = gsrp.phasic_auc(G["ph"][m], G["fs"]) / minutes
        out["scr_rate"] = wf.scr_rate(G["ph_lp"][m], G["fs"], minutes)
    else:
        out["phasic_auc"] = out["scr_rate"] = np.nan
    return out


def table(R: dict, w_s: int) -> list[dict]:
    """One row per labelled window of one recording: delta features under every baseline."""
    allw = [(name, wa, wb, window_feats(R["E"], R["G"], wa, wb))
            for name, a, b in R["intervals"] for wa, wb in tile(a, b, w_s)]
    if not allw:
        return []
    ends = np.array([w[2] for w in allw], dtype=float)
    vals = {f: np.array([w[3][f] for w in allw]) for f in wf.FEATURES}
    names = np.array([w[0] for w in allw])

    def mean_in(intervals):
        m = np.isin(names, intervals)
        return {f: (float(np.nanmean(vals[f][m])) if np.isfinite(vals[f][m]).any() else np.nan) for f in wf.FEATURES}

    start = mean_in(R["start_rest"]) if R["start_rest"] else dict.fromkeys(wf.FEATURES, np.nan)
    rows = []
    for blk in R["blocks"]:
        prev = mean_in([blk["prev"]]) if blk["prev"] else start
        for name, a, b, F in allw:
            if name not in blk["intervals"]:
                continue
            row = {"rec": R["rid"], "person": R["person"], "source": R["source"], "block": blk["block"],
                   "level": blk["level"], "rtlx": blk["rtlx"], "me": blk["me"], "t_end": b}
            for f in wf.FEATURES:
                roll = wf.rolling_baseline(ends, vals[f], a, ROLL_MIN)
                s_b = start[f] if np.isfinite(start[f]) else roll          # no start rest -> rolling
                p_b = prev[f] if np.isfinite(prev[f]) else s_b
                r_b = roll if np.isfinite(roll) else start[f]               # too early for rolling -> start
                for bname, base in (("start", s_b), ("preceding", p_b), ("rolling", r_b)):
                    row[f"{bname}:{f}"] = F[f] - base
            rows.append(row)
    return rows


def build_tables(recs) -> dict:
    out = {w: [] for w in WINDOWS_S}
    for R in recs:
        for w in WINDOWS_S:
            out[w] += table(R, w)
        R.clear()                                      # free the raw signals (MAUS is large)
    return out


# ---------------------------------------------------------------- models
_COLS: list[str] = []                                  # candidate columns of the current config


def feats_idx(feats):
    return [_COLS.index(f) for f in feats]


def make(name: str, p: dict, feats: list[str]):
    if name == "ols":
        return LinearRegression()
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "monotonic GB":                         # higher load: HR up, HRV down, more SCRs
        return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=p["iters"], max_depth=p["depth"],
                                             min_samples_leaf=p["leaf"], random_state=SEED,
                                             monotonic_cst=[wf.SIGNS[f.split(":")[1]] for f in feats])
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p["k"]))


def fit(name, p, feats, X, y, w):
    if name == "kNN":
        return make(name, {"k": min(p["k"], len(y) - 1)}, feats).fit(X, y)   # kNN takes no weights
    if name == "ridge":
        return make(name, p, feats).fit(X, y, ridge__sample_weight=w)
    return make(name, p, feats).fit(X, y, sample_weight=w)


def person_weights(persons) -> np.ndarray:
    c = Counter(persons)
    return np.array([1.0 / c[p] for p in persons])


def cv_rmse(name, p, feats, D, y, w, groups) -> float:
    """Inner 5-fold group CV error, each person counting equally."""
    err, wt = [], []
    for tr, te in GroupKFold(n_splits=5).split(D, y, groups):
        if not feats:
            pred = np.full(len(te), np.average(y[tr], weights=w[tr]))
        else:
            ix = feats_idx(feats)
            pred = fit(name, p, feats, D[tr][:, ix], y[tr], w[tr]).predict(D[te][:, ix])
        err.append(w[te] * (y[te] - pred) ** 2)
        wt.append(w[te])
    return float(np.sqrt(np.concatenate(err).sum() / np.concatenate(wt).sum()))


def select_and_tune(D, y, w, groups, cands) -> dict:
    """Forward feature selection (ridge, alpha 1) then each model's settings, all by inner CV."""
    chosen, best = [], cv_rmse("ridge", {"alpha": 1}, [], D, y, w, groups)
    while len(chosen) < MAX_FEATS:
        scores_ = {c: cv_rmse("ridge", {"alpha": 1}, chosen + [c], D, y, w, groups) for c in cands if c not in chosen}
        if not scores_:
            break
        c, s = min(scores_.items(), key=lambda kv: kv[1])
        if s >= best:
            break
        chosen, best = chosen + [c], s
    params = {}
    if chosen:
        for name, grid in GRID.items():
            params[name] = min(grid, key=lambda p: cv_rmse(name, p, chosen, D, y, w, groups))
    return {"feats": chosen, "params": params}


def group_average(rows_tr, test_source, target) -> float:
    src = "maus" if test_source == "maus" else "nback"
    by_block = {r["block"]: r[target] for r in rows_tr if r["source"] == src}
    return float(np.mean(list(by_block.values())))


def run_fold(rows_tr, rows_te, target, cands) -> dict:
    """Train on rows_tr (equal weight per person), predict rows_te; one value per block."""
    keep = lambda rs: [r for r in rs if all(np.isfinite(r[c]) for c in cands)]  # noqa: E731
    tr, te = keep(rows_tr), keep(rows_te)
    D = np.array([[r[c] for c in _COLS] for r in tr])
    y = np.array([r[target] for r in tr])
    w = person_weights([r["person"] for r in tr])
    sel = select_and_tune(D, y, w, np.array([r["rec"] for r in tr]), cands)
    base = float(np.average(y, weights=w))
    preds, models = {"mean": np.full(len(te), base)}, {}
    if te and sel["feats"]:
        ix = feats_idx(sel["feats"])
        Dte = np.array([[r[c] for c in _COLS] for r in te])[:, ix]
        for name, p in sel["params"].items():
            models[name] = fit(name, p, sel["feats"], D[:, ix], y, w)
            preds[name] = models[name].predict(Dte)
    out = {}
    for name in CANDIDATES:
        pr = preds.get(name, preds["mean"])                          # no useful feature -> the average
        by = defaultdict(list)
        for r, v in zip(te, pr):
            by[r["block"]].append(v)
        out[name] = {b: float(np.mean(v)) for b, v in by.items()}
    all_blocks = {r["block"] for r in rows_te}
    for b in all_blocks - {r["block"] for r in te}:                  # block with no usable window
        for name in out:
            out[name][b] = base
    ga = group_average(rows_tr, rows_te[0]["source"], target)
    out[REF] = {b: ga for b in all_blocks}
    return {"blocks": out, "selected": sel["feats"], "params": sel["params"], "train_mean": base,
            "models": models, "windows_used": {"train": len(tr), "test": len(te)}}


# ---------------------------------------------------------------- scoring
def scores(y: np.ndarray, p: np.ndarray, p0: np.ndarray, clusters: np.ndarray, boot: int = 2000) -> dict:
    """RMSE, R2 against the group average p0, correlation, and a cluster-bootstrap 95% interval
    of (RMSE - RMSE of the group average): entirely below 0 = reliably better than no sensors."""
    rm, r0 = float(np.sqrt(np.mean((y - p) ** 2))), float(np.sqrt(np.mean((y - p0) ** 2)))
    out = {"n": int(len(y)), "rmse": round(rm, 2), "rmse_group_average": round(r0, 2),
           "r2_vs_group_average": round(1 - rm ** 2 / r0 ** 2, 3) if r0 > 0 else None,
           "pearson_r": round(float(np.corrcoef(p, y)[0, 1]), 3) if len(y) > 2 and np.std(p) > 0 else None,
           "mean_predicted": round(float(np.mean(p)), 1), "mean_rated": round(float(np.mean(y)), 1)}
    rng, cl = np.random.default_rng(SEED), np.unique(clusters)
    diffs = []
    for _ in range(boot):
        pick = np.concatenate([np.where(clusters == c)[0] for c in rng.choice(cl, len(cl))])
        diffs.append(np.sqrt(np.mean((y[pick] - p[pick]) ** 2)) - np.sqrt(np.mean((y[pick] - p0[pick]) ** 2)))
    out["rmse_minus_group_average_ci95"] = [round(float(np.percentile(diffs, 2.5)), 2),
                                            round(float(np.percentile(diffs, 97.5)), 2)]
    return out


def block_key(b: str):
    """Time order inside a recording: n-back by level (1-back...), MAUS by trial, field by period."""
    rec, part = b.split("|")
    if part[0].isdigit():
        return (rec, int(part[0]))
    return (rec, int(part[5:]) if part.startswith("trial") else int(part[1:]))


def score_blocks(blocks: dict, truth: dict, names) -> dict:
    order = sorted(blocks[REF], key=block_key)
    y = np.array([truth[b] for b in order])
    cl = np.array([b.split("|")[0] for b in order])
    p0 = np.array([blocks[REF][b] for b in order])
    return {n: scores(y, np.array([blocks[n][b] for b in order]), p0, cl) for n in names}


def own_loso(own_rows, maus_rows, target, cands) -> dict:
    blocks, sel, params, used = defaultdict(dict), [], [], []
    for s in sorted({r["rec"] for r in own_rows}):
        res = run_fold(maus_rows + [r for r in own_rows if r["rec"] != s], [r for r in own_rows if r["rec"] == s],
                       target, cands)
        sel.append(", ".join(f.split(":")[1] for f in res["selected"]) or "(none)")
        params.append(res["params"])
        used.append(res["windows_used"]["test"])
        for name, bp in res["blocks"].items():
            blocks[name].update(bp)
    truth = {r["block"]: r[target] for r in own_rows}
    return {"models": score_blocks(blocks, truth, [*CANDIDATES, REF]),
            "selected_features_per_fold": sel, "settings_per_fold": params, "test_windows_per_fold": used,
            "_blocks": blocks, "_truth": {r["block"]: (r[target], r["rec"], r["level"]) for r in own_rows}}


# ---------------------------------------------------------------- reference models (original pipeline)
def own_original():
    """Original 20 s rows of the n-back sessions + the reference records field_features needs."""
    rows, refs = [], []
    for sd in own_dirs():
        r, _, ref = L.session_features(sd, plot=False)
        rows += r
        refs.append(ref)
    return rows, refs


def references(own_raw: list[dict]) -> dict:
    """Current live model (own-only OLS, 20 s dRMSSD + dPhasic) and the previous best
    (pooled kNN k=50, 20 s dHR + dPhasic), scored per block in the same own LOSO."""
    out = {}
    z = zipfile.ZipFile(M.MAUS_ZIP)
    maus_raw = [r for sid in maus_ids(z) for r in M.subject_rows(z, sid)]
    truth = {r["block"]: r["rtlx"] for r in own_raw if not r["is_baseline"]}
    for label, feats in (("current live model (own OLS, 20 s HRV + GSR)", L.FEATURE_SETS["hrv20_gsr20"]),
                         ("previous best (pooled kNN k=50, 20 s HR + GSR)", ("d_hr20_bpm", "d_phasic_auc20"))):
        L.FEATURES = feats
        own, maus = M.one_per_span(own_raw), (M.one_per_span(maus_raw) if "kNN" in label else [])
        X = lambda rs: np.array([[r[f] for f in feats] for r in rs])  # noqa: E731
        blocks = {"model": {}, REF: {}}
        for s in sorted({r["source_session"] for r in own}):
            tr = [r for r in own if r["source_session"] != s] + maus
            te = [r for r in own if r["source_session"] == s]
            ytr = np.array([r["rtlx"] for r in tr])
            m = (make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=50)) if "kNN" in label
                 else LinearRegression()).fit(X(tr), ytr)
            p = m.predict(X(te))
            ga = float(np.mean([v for b, v in truth.items() if not b.startswith(s)]))
            for blk in {r["block"] for r in te}:
                blocks["model"][blk] = float(np.mean([v for r, v in zip(te, p) if r["block"] == blk]))
                blocks[REF][blk] = ga
        out[label] = {"scores": score_blocks(blocks, truth, ["model"])["model"], "_blocks": blocks["model"]}
    L.FEATURES = L.FEATURE_SETS["hrv20_gsr20"]
    return out


def live_model_field(refs) -> list[dict]:
    """The deployed model (models/cognitive_load_hrv20_gsr20_mlr.json) on the field recordings:
    one prediction per 10 s window (live predicts every 10 s from the last 20 s)."""
    c = json.loads(LIVE_MODEL.read_text(encoding="utf-8"))["coefficients"]
    L.FEATURES = L.FEATURE_SETS["hrv20_gsr20"]
    out = []
    for rd in field_dirs():
        rows, _ = L.field_features(rd, refs)
        for r in rows:
            if r["is_baseline"] or not all(np.isfinite(r[k]) for k in L.FEATURES):
                continue
            out.append({"rec": rd.name, "block": f"{rd.name}|{r['block'].split('|')[1]}", "rtlx": r["rtlx"],
                        "t_end": r["window_start_utc_ms"] + L.WINDOW_MS,
                        "pred": c["intercept"] + sum(c[k] * r[k] for k in L.FEATURES)})
    return out


# ---------------------------------------------------------------- 1d, 2b, 2c
def level_check(own_rows, loso, model, bname) -> dict:
    blocks, truth = loso["_blocks"][model], loso["_truth"]
    pred, rated = defaultdict(dict), defaultdict(dict)
    for b, v in blocks.items():
        pred[truth[b][1]][truth[b][2]] = v
        rated[truth[b][1]][truth[b][2]] = truth[b][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # constant predictions -> NaN rho
        rho = np.array([spearmanr([1, 2, 3], [v[1], v[2], v[3]])[0] for v in pred.values()], dtype=float)
    feat = {}
    for f in wf.FEATURES:
        col, diffs = f"{bname}:{f}", []
        for s in pred:
            v = {lv: [r[col] for r in own_rows if r["rec"] == s and r["level"] == lv and np.isfinite(r[col])]
                 for lv in (1, 3)}
            if v[1] and v[3]:
                diffs.append(float(np.mean(v[3]) - np.mean(v[1])))
        if diffs:
            feat[f] = {"mean_3back_minus_1back": round(float(np.mean(diffs)), 3),
                       "sessions_in_expected_direction": f"{sum(np.sign(d) == wf.SIGNS[f] for d in diffs)}/{len(diffs)}"}
    return {"rated_3back_above_1back": f"{sum(v[3] > v[1] for v in rated.values())}/{len(rated)}",
            "predicted_3back_above_1back": f"{sum(v[3] > v[1] for v in pred.values())}/{len(pred)}",
            "predicted_mean_spearman_with_level": round(float(np.nanmean(rho)), 3) if np.isfinite(rho).any() else None,
            "features_3back_minus_1back": feat}


def calibration_sim(series: dict) -> dict:
    """2b: per session/recording, each block is corrected using only EARLIER ratings.
    offset       = live rule: sum of earlier residuals / (n + fb.SHRINK_K)
    offset+slope = plus a slope (after >= 3 earlier ratings) shrunk towards 1 (prior weight
                   CALIB_SLOPE_K)."""
    raw, off, both, slope_n = [], [], [], 0
    for p, y in series.values():
        p, y = np.asarray(p, float), np.asarray(y, float)
        for i in range(1, len(p)):
            o = (y[:i] - p[:i]).sum() / (i + fb.SHRINK_K)
            c = c2 = p[i] + o
            if i >= 3 and np.std(p[:i]) > 0:
                b = np.polyfit(p[:i], y[:i], 1)[0]
                c2 = c + (b - 1) * i / (i + CALIB_SLOPE_K) * (p[i] - p[:i].mean())
                slope_n += 1
            raw.append(y[i] - p[i]), off.append(y[i] - c), both.append(y[i] - c2)
    rm = lambda e: round(float(np.sqrt(np.mean(np.square(e)))), 2) if e else None  # noqa: E731
    return {"blocks_corrected": len(raw), "rmse_no_correction": rm(raw), "rmse_offset": rm(off),
            "rmse_offset_and_slope": rm(both), "blocks_where_slope_applied": slope_n,
            "offset_better_count": int(sum(abs(a) < abs(b) for a, b in zip(off, raw)))}


def series_from_blocks(blocks: dict, truth) -> dict:
    out = defaultdict(lambda: ([], []))
    for b in sorted(blocks, key=block_key):
        rec = b.split("|")[0]
        out[rec][0].append(blocks[b])
        out[rec][1].append(truth(b))
    return dict(out)


def smoothing_sim(rows: list[dict]) -> dict:
    """2c: causal moving average of the window predictions over the previous N minutes,
    scored per window against the rating of the period the window belongs to."""
    rec = np.array([r["rec"] for r in rows])
    t = np.array([r["t_end"] for r in rows], dtype=float)
    p = np.array([r["pred"] for r in rows])
    y = np.array([r["rtlx"] for r in rows])
    out, exact = {}, {}
    for n in SMOOTH_MIN:
        sm = p.copy()
        if n:
            for i in range(len(p)):
                m = (rec == rec[i]) & (t <= t[i]) & (t > t[i] - n * 60_000)
                sm[i] = p[m].mean()
        exact[n] = float(np.sqrt(np.mean((y - sm) ** 2)))
        out[f"{n} min"] = {"rmse": round(exact[n], 3),
                           "pearson_r": round(float(np.corrcoef(sm, y)[0, 1]), 3) if np.std(sm) > 0 else None,
                           "sd_of_shown_value": round(float(sm.std()), 2)}
    out["windows"] = len(rows)
    # the live choice uses the unrounded errors (2, 3 and 5 min can agree to 2 decimals)
    out["lowest_error_of_2_3_5_min"] = min(LIVE_SMOOTH_CHOICES, key=exact.get)
    return out


# ---------------------------------------------------------------- SCR threshold check
def check_scr() -> None:
    """Label-free: resting SCR rate per minute at each candidate prominence (no ratings used)."""
    per_rec = defaultdict(list)                       # (dataset, thr) -> one median per recording
    for label, recs in (("own n-back", own_recordings()), ("MAUS", maus_recordings())):
        for R in recs:
            G, rates = R["G"], defaultdict(list)
            for name, a, b in R["intervals"]:
                if name not in R["start_rest"]:
                    continue
                for wa, wb in tile(a, b, 60):
                    m = (G["t"] >= wa) & (G["t"] < wb) & np.isfinite(G["ph_lp"])
                    if m.sum() < L.MIN_GSR_COVERAGE * (wb - wa) / G["dt"]:
                        continue
                    for thr in SCR_THRESHOLDS:
                        wf.SCR_PROMINENCE_Z = thr
                        rates[thr].append(wf.scr_rate(G["ph_lp"][m], G["fs"], m.sum() * G["dt"] / 60_000))
            for thr, v in rates.items():
                per_rec[(label, thr)].append(float(np.median(v)))
            R.clear()
    summary = {}
    for (label, thr), v in sorted(per_rec.items()):
        summary.setdefault(label, {})[thr] = {"median": round(float(np.median(v)), 2),
                                              "p10": round(float(np.percentile(v, 10)), 2),
                                              "p90": round(float(np.percentile(v, 90)), 2), "recordings": len(v)}
    print(json.dumps(summary, indent=1))
    lo, hi = SCR_REST_TARGET
    ok = [thr for thr in SCR_THRESHOLDS if all(lo <= summary[d][thr]["median"] <= hi for d in summary)]
    pick = min(ok, key=lambda thr: sum(abs(summary[d][thr]["median"] - 2) for d in summary)) if ok else 0.05
    print(f"rule -> SCR_PROMINENCE_Z = {pick}" + ("" if ok else " (no threshold met the rule; kept default)"))


# ---------------------------------------------------------------- main
def main() -> None:
    global _COLS
    if "--check-scr" in sys.argv:
        return check_scr()
    t0 = time.time()
    print(f"SCR_PROMINENCE_Z = {wf.SCR_PROMINENCE_Z}", flush=True)
    t_own, t_maus, t_field = (build_tables(own_recordings()), build_tables(maus_recordings()),
                              build_tables(field_recordings()))
    tables = {w: {"own": t_own[w], "maus": t_maus[w], "field": t_field[w]} for w in WINDOWS_S}
    print(f"windows built in {time.time() - t0:.0f} s: " +
          ", ".join(f"{w} s: own {len(v['own'])}, MAUS {len(v['maus'])}, field {len(v['field'])}"
                    for w, v in tables.items()), flush=True)
    result = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
              "script": "analysis/improve_load_model.py", "seed": SEED,
              "scr_prominence_z": wf.SCR_PROMINENCE_Z, "grid_sizes": {k: len(v) for k, v in GRID.items()},
              "windows": {f"{w} s": {k: len(v) for k, v in d.items()} for w, d in tables.items()},
              "configs": {}}

    # ---- 1a/1b/1c/2a: every window x baseline, label RTLX, own leave-one-session-out
    best = None
    for w in WINDOWS_S:
        if not tables[w]["own"]:                       # window longer than her 60 s n-back blocks
            print(f"{w} s: no n-back block holds a window this long; skipped", flush=True)
            continue
        for bname in BASELINES:
            cands = [f"{bname}:{f}" for f in wf.FEATURES if not (w < wf.MIN_HF_WINDOW_S and f == "lnhf")]
            _COLS = cands
            loso = own_loso(tables[w]["own"], tables[w]["maus"], "rtlx", cands)
            key = f"{w} s, {bname} baseline"
            result["configs"][key] = {k: v for k, v in loso.items() if not k.startswith("_")}
            for name in CANDIDATES:
                s = loso["models"][name]
                print(f"{key:<26} {name:<13} RMSE {s['rmse']:>6} (group avg {s['rmse_group_average']})  "
                      f"R2 {s['r2_vs_group_average']:>7}  r {s['pearson_r']}  CI {s['rmse_minus_group_average_ci95']}",
                      flush=True)
                if best is None or s["rmse"] < best[0]:
                    best = (s["rmse"], w, bname, name, cands, loso)
            print(f"  features per fold: {loso['selected_features_per_fold']}  [{time.time() - t0:.0f} s]", flush=True)
    _, w, bname, model, cands, loso = best
    _COLS = cands
    result["chosen_by_own_loso"] = {"window_s": w, "baseline": bname, "model": model,
                                    "scores": loso["models"][model]}
    print(f"\nCHOSEN (lowest own-LOSO block RMSE): {w} s, {bname} baseline, {model}", flush=True)

    # ---- 1d task-level check, 1e label variant (chosen window + baseline)
    result["level_check"] = level_check(tables[w]["own"], loso, model, bname)
    me = own_loso(tables[w]["own"], tables[w]["maus"], "me", cands)
    result["label_mental_effort"] = {k: v for k, v in me.items() if not k.startswith("_")}

    # ---- references in the same leave-one-session-out
    own_raw, refs = own_original()
    ref = references(own_raw)
    result["references_own_loso"] = {k: v["scores"] for k, v in ref.items()}

    # ---- secondary: MAUS leave-one-person-out (chosen config)
    mb = defaultdict(dict)
    for p in sorted({r["rec"] for r in tables[w]["maus"]}):
        res = run_fold([r for r in tables[w]["maus"] if r["rec"] != p] + tables[w]["own"],
                       [r for r in tables[w]["maus"] if r["rec"] == p], "rtlx", cands)
        for name, bp in res["blocks"].items():
            mb[name].update(bp)
    mtruth = {r["block"]: r["rtlx"] for r in tables[w]["maus"]}
    result["maus_lopo_chosen"] = score_blocks(mb, mtruth, [model, "mean"])
    print(f"MAUS LOPO done [{time.time() - t0:.0f} s]", flush=True)

    # ---- development check on the 2 field recordings (never used to choose)
    full = run_fold(tables[w]["own"] + tables[w]["maus"], tables[w]["field"], "rtlx", cands)
    ftruth = {r["block"]: r["rtlx"] for r in tables[w]["field"]}
    result["field_dev_chosen"] = {**score_blocks(full["blocks"], ftruth, [model, "mean"]),
                                  "selected_features": full["selected"], "settings": full["params"].get(model)}
    live_rows = live_model_field(refs)
    lb = defaultdict(list)
    for r in live_rows:
        lb[r["block"]].append(r["pred"])
    live_blocks = {b: float(np.mean(v)) for b, v in lb.items()}
    ga_field = float(np.mean(list({r["block"]: r["rtlx"] for r in own_raw if not r["is_baseline"]}.values())))
    result["field_dev_live_model"] = score_blocks({"live": live_blocks, REF: dict.fromkeys(live_blocks, ga_field)},
                                                  ftruth, ["live"])["live"]

    # ---- 2b calibration (own sessions by level; field periods in time order)
    otruth = lambda b: loso["_truth"][b][0]  # noqa: E731
    live_own = ref["current live model (own OLS, 20 s HRV + GSR)"]["_blocks"]
    result["calibration_sim"] = {
        "chosen model, n-back sessions": calibration_sim(series_from_blocks(loso["_blocks"][model], otruth)),
        "chosen model, field": calibration_sim(series_from_blocks(full["blocks"][model], ftruth.get)),
        "live model, n-back sessions": calibration_sim(series_from_blocks(live_own, otruth)),
        "live model, field": calibration_sim(series_from_blocks(live_blocks, ftruth.get))}

    # ---- 2c smoothing (window-level predictions on the field recordings)
    result["smoothing_sim"] = {"live model (10 s predictions)": smoothing_sim(live_rows)}
    if full["models"].get(model) is not None:
        te = [r for r in tables[w]["field"] if all(np.isfinite(r[c]) for c in cands)]
        X = np.array([[r[c] for c in _COLS] for r in te])[:, feats_idx(full["selected"])]
        pw = full["models"][model].predict(X)
        result["smoothing_sim"][f"chosen model ({w} s windows)"] = smoothing_sim(
            [{**r, "pred": float(v)} for r, v in zip(te, pw)])
    result["smoothing_choice_for_live"] = result["smoothing_sim"]["live model (10 s predictions)"][
        "lowest_error_of_2_3_5_min"]

    OUT.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    for k in ("chosen_by_own_loso", "level_check", "label_mental_effort", "references_own_loso", "maus_lopo_chosen",
              "field_dev_chosen", "field_dev_live_model", "calibration_sim", "smoothing_sim",
              "smoothing_choice_for_live"):
        v = result[k]
        if k == "label_mental_effort":
            v = {n: v["models"][n] for n in (model, REF)}
        print(f"\n{k}: {json.dumps(v, default=float)}")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
