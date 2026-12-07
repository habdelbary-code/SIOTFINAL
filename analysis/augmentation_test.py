"""Test whether adding synthetic noise-augmented copies to the training data improves the cognitive-load model.

Run (after fit_cognitive_load_mlr.py): python analysis/augmentation_test.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import compare_models as cm  # noqa: E402
import ml_comparison as mlc  # noqa: E402

SYNTH_DIR = REPO_ROOT / "data" / "synthetic"
OUT = REPO_ROOT / "analysis" / "results" / "augmentation_test.json"
FEATS = ("d_rmssd20_ms", "d_phasic_auc20")
MODELS = ("linear (OLS)", "ridge (alpha=1)", "kNN", "random forest")
MIN_SNR_CLEAN = 12   # dB; "cleaner copies" variant


def snr_by_session() -> dict[str, float]:
    out = {}
    for d in SYNTH_DIR.iterdir():
        if (d / "meta.json").exists():
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            out[d.name] = float(m["noise"]["ecg_target_snr_db"])
    return out


def arrays(rows):
    X = np.array([[r[f] for f in FEATS] for r in rows])
    return (X, np.array([r["rtlx"] for r in rows]), np.array([r["source_session"] for r in rows]),
            np.array([r["block"] for r in rows]))


def loro(name: str, real, syn) -> dict:
    X, y, g, b = arrays(real)
    if syn:
        Xs, ys, gs, _ = arrays(syn)
    pred, base = np.empty(len(y)), np.empty(len(y))
    beats, n_syn_used = 0, []
    for grp in sorted(set(g)):
        te = g == grp
        Xtr, ytr = X[~te], y[~te]
        if syn:
            keep = gs != grp                       # no noisy twin of the held-out recording
            Xtr, ytr = np.vstack([Xtr, Xs[keep]]), np.concatenate([ytr, ys[keep]])
            n_syn_used.append(int(keep.sum()))
        m = mlc.models(len(ytr))[name]
        m.fit(Xtr, ytr)
        pred[te], base[te] = m.predict(X[te]), y[~te].mean()   # mean-only from REAL training rows
        beats += np.mean((y[te] - pred[te]) ** 2) < np.mean((y[te] - base[te]) ** 2)
    e, e0 = y - pred, y - base
    return {"rmse": round(float(np.sqrt(np.mean(e ** 2))), 2),
            "r2_vs_mean_only": round(float(1 - (e ** 2).sum() / (e0 ** 2).sum()), 3),
            "within_recording_block_r": mlc.within_r(pred, y, g, b),
            "recordings_beating_mean_only": f"{beats}/{len(set(g))}",
            "synthetic_rows_per_fold": [min(n_syn_used), max(n_syn_used)] if n_syn_used else [0, 0]}


def main() -> None:
    if not cm.FEATURES_CSV.exists():
        sys.exit("Run analysis/fit_cognitive_load_mlr.py first (it writes features.csv).")
    rows = cm.load_rows()
    real = [r for r in cm.rows_for("hrv20_gsr20", [r for r in rows if not r["synthetic"]])
            if all(np.isfinite(r[f]) for f in FEATS)]
    syn_all = [r for r in cm.rows_for("hrv20_gsr20", [r for r in rows if r["synthetic"]])
               if all(np.isfinite(r[f]) for f in FEATS)]
    snr = snr_by_session()
    syn_clean = [r for r in syn_all if snr.get(r["session"], -99) >= MIN_SNR_CLEAN]
    # CONTROL: clean duplicates of exactly the windows the synthetic copies came from.
    # If these help as much as the noisy copies, the gain is re-weighting towards
    # those n-back sessions, not noise augmentation.
    by_key = {(r["source_session"], r["task"], r["window"]): r for r in real}
    dup = [by_key[k] for r in syn_all if (k := (r["source_session"], r["task"], r["window"])) in by_key]
    variants = {"real only": [], "real + all synthetic": syn_all,
                f"real + synthetic >= {MIN_SNR_CLEAN} dB": syn_clean,
                "CONTROL: real + clean duplicates": dup}

    res = {v: {m: loro(m, real, s) for m in MODELS} for v, s in variants.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/augmentation_test.py",
        "note": "Test folds are REAL data only; synthetic copies (SYNTHETIC) only ever in training folds.",
        "n_real_rows": len(real), "n_synthetic_rows": {v: len(s) for v, s in variants.items()},
        "synthetic_snr_db_by_session": snr, "results": res}, indent=2), encoding="utf-8")

    print(f"Real rows {len(real)}; synthetic rows: all {len(syn_all)}, >= {MIN_SNR_CLEAN} dB {len(syn_clean)}")
    print(f"{'variant':<34}{'model':<18}{'RMSE':>7}{'R2 vs mean':>12}{'within r':>10}{'beats mean':>12}")
    for v, by_m in res.items():
        for m, r in by_m.items():
            print(f"{v:<34}{m:<18}{r['rmse']:>7}{r['r2_vs_mean_only']:>12}{r['within_recording_block_r']:>10}"
                  f"{r['recordings_beating_mean_only']:>12}")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
