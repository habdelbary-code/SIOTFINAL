"""Compare the live feedback offset (shrunk mean of earlier residuals) with simpler offset rules.

Data: MAUS dataset (Beh, Wu & Wu 2021), IEEE DataPort, doi:10.21227/q4td-yd35, CC BY 4.0.
"""

from __future__ import annotations

import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "analysis" / "results" / "feedback_offset_comparison.json"
SEED, BOOT, MAX_EXACT = 0, 2000, 20_000
LIVE = "shrink K=1"
RULES = ("none", "last", "mean (K=0)", "shrink K=0.5", LIVE, "shrink K=2", "shrink K=3")
COMPARE = ((LIVE, "last"), (LIVE, "mean (K=0)"), (LIVE, "none"))


def offset(rule: str, earlier_resid: np.ndarray) -> float:
    """Offset to add to the next prediction, from the residuals of earlier ratings."""
    r = np.asarray(earlier_resid, dtype=float)
    if rule == "none" or r.size == 0:
        return 0.0
    if rule == "last":
        return float(r[-1])
    k = 0.0 if rule == "mean (K=0)" else float(rule.split("K=")[1])
    return float(r.sum() / (r.size + k))       # K=1 is app/processing/feedback.session_offset


def corrected_errors(pred, rating, rule: str) -> np.ndarray:
    """Errors (rating - corrected prediction) for blocks 2..n of one session, in time order."""
    p, y = np.asarray(pred, dtype=float), np.asarray(rating, dtype=float)
    return np.array([y[i] - (p[i] + offset(rule, y[:i] - p[:i])) for i in range(1, len(p))])


def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def sign_flip_p(d: np.ndarray, rng) -> float:
    """Two-sided p for mean(d) != 0, flipping the sign of whole clusters."""
    obs = abs(d.mean())
    if 2 ** len(d) <= MAX_EXACT:
        flips = np.array(list(itertools.product((1, -1), repeat=len(d))))
    else:
        flips = rng.choice((1, -1), size=(MAX_EXACT, len(d)))
    return float(np.mean(np.abs((flips * d).mean(axis=1)) >= obs - 1e-12))


def holm(ps: list[float]) -> list[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        out[i] = run
    return out


def evaluate(sessions: dict[str, tuple[list, list]]) -> dict:
    """sessions: id -> (predictions, ratings) in time order."""
    rng = np.random.default_rng(SEED)
    err = {r: {s: corrected_errors(p, y, r) for s, (p, y) in sessions.items()} for r in RULES}
    ids = [s for s in sessions if len(err[LIVE][s])]
    allerr = {r: np.concatenate([err[r][s] for s in ids]) for r in RULES}
    out = {"sessions": len(ids), "blocks_corrected": int(allerr[LIVE].size),
           "rmse": {r: round(rmse(allerr[r]), 3) for r in RULES},
           "best_rule": min(RULES, key=lambda r: rmse(allerr[r]))}
    tests, ps = {}, []
    for a, b in COMPARE:
        d = np.array([np.mean(err[a][s] ** 2 - err[b][s] ** 2) for s in ids])  # per-cluster MSE diff
        boot = []
        for _ in range(BOOT):
            pick = rng.choice(ids, size=len(ids))
            ea = np.concatenate([err[a][s] for s in pick])
            eb = np.concatenate([err[b][s] for s in pick])
            boot.append(rmse(ea) - rmse(eb))
        p = sign_flip_p(d, rng)
        ps.append(p)
        tests[f"{a} vs {b}"] = {
            "rmse_difference": round(rmse(allerr[a]) - rmse(allerr[b]), 3),
            "ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "blocks_where_first_is_closer": f"{int(np.sum(np.abs(allerr[a]) < np.abs(allerr[b])))}/{allerr[a].size}",
            "sessions_where_first_is_better": f"{int(np.sum(d < 0))}/{len(d)}",
            "p_sign_flip": round(p, 4),
            "smallest_possible_p": round(2 / 2 ** len(d), 4) if 2 ** len(d) <= MAX_EXACT else None}
    for (name, t), ph in zip(tests.items(), holm(ps)):
        t["p_holm"] = round(ph, 4)
    out["tests"] = tests
    return out


def load_sessions() -> dict[str, dict]:
    """Held-out block predictions of the live model (population version) per dataset."""
    sys.path.insert(0, str(REPO_ROOT / "analysis"))
    import pandas as pd
    import fit_cognitive_load_lme as E
    import improve_load_model as I
    import maus_transfer as M
    import fit_cognitive_load_mlr as L

    def by_session(b: pd.DataFrame, pred_col: str) -> dict:
        b = b.reset_index()
        b = b.assign(_k=b["block"].map(I.block_key)).sort_values("_k")
        return {s: (g[pred_col].tolist(), g["rtlx"].tolist()) for s, g in b.groupby("session")}

    df, refs = E.load_rows()
    own, _ = E.own_loso_blocks(df)
    maus, _ = E.maus_lopo_blocks(df)
    res, _ = E.fit(df)
    L.FEATURES = E.FEATS
    rows = [{**r, "block": f"{rd.name}|{r['block'].split('|')[1]}", "source_session": rd.name}
            for rd in I.field_dirs() for r in M.one_per_span(L.field_features(rd, refs)[0])]
    fd = pd.DataFrame([{k: r[k] for k in ("block", "rtlx", "source_session", *E.FEATS)} for r in rows])
    field = E.block_means(fd, E.predict(res, fd, None))      # population version, as live
    return {"own n-back (leave-one-session-out)": by_session(own, "pred_fixed"),
            "MAUS (leave-one-person-out)": by_session(maus, "pred"),
            "field recordings (development check)": by_session(field, "pred")}


def main() -> None:
    data = load_sessions()
    result = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
              "script": "analysis/compare_feedback_offset.py",
              "model": "models/cognitive_load_lme.json, population version (live), held-out predictions",
              "rules": list(RULES), "live_rule": LIVE, "seed": SEED,
              "results": {name: evaluate(s) for name, s in data.items()}}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, r in result["results"].items():
        print(f"\n{name}: {r['sessions']} sessions, {r['blocks_corrected']} corrected blocks")
        for rule in RULES:
            print(f"  {rule:<13} RMSE {r['rmse'][rule]:6.2f}{'   <- live' if rule == LIVE else ''}")
        for t, v in r["tests"].items():
            print(f"  {t:<26} diff {v['rmse_difference']:+6.2f}  CI {v['ci95']}  "
                  f"p {v['p_sign_flip']:.4f} (Holm {v['p_holm']:.4f})  better in {v['sessions_where_first_is_better']} sessions")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
