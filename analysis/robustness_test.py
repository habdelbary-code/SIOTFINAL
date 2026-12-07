"""Noise stress test: compare each synthetic noisy session with its clean source (R peaks, RMSSD, quality gate, GSR, model drift).

Run: python analysis/robustness_test.py
Data: MIT-BIH Noise Stress Test Database (Moody, Muldrow & Mark 1984), https://physionet.org/content/nstdb/1.0.0/, ODC-By 1.0.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
from app.processing import hrv  # noqa: E402
from fit_cognitive_load_mlr import (  # noqa: E402  same feature code as the model
    BASELINE, MODEL_PATHS, TASKS, ecg_rr, gsr_phasic, load_signal, phase_spans,
    read_rows, window_auc, window_features, window_rmssd, windows,
)

SESSIONS_DIR = REPO_ROOT / "data" / "raw" / "sessions"
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"
RESULTS_DIR = REPO_ROOT / "analysis" / "results"
MATCH_TOL_MS = 150
QWIN_SAMPLES = 2000          # 8 s at 250 Hz: windows that define the R-peak reference (Se/PPV)
# Quality-gate scoring (lead-offs detected, clean windows wrongly rejected) uses 10 s windows,
# the length at which the gate decides which data reach the model (fit_cognitive_load_mlr.
# window_ecg_ok, WINDOW_MS = 10 s; reused live by app/processing/live_features.py).
# The recorders' live check still uses 8 s.
GATE_WIN_SAMPLES = 2500      # 10 s at 250 Hz
LEADOFF_OVERLAP = 0.5


def overlap_ms(a: int, b: int, spans: list[tuple[int, int]]) -> int:
    return sum(max(0, min(b, e) - max(a, s)) for s, e in spans)


def match_rate(ref: np.ndarray, test: np.ndarray) -> float:
    """Fraction of `ref` beats with a `test` beat within MATCH_TOL_MS."""
    if len(ref) == 0:
        return float("nan")
    if len(test) == 0:
        return 0.0
    test = np.sort(test)
    i = np.clip(np.searchsorted(test, ref), 1, len(test) - 1)
    nearest = np.minimum(np.abs(test[i] - ref), np.abs(test[i - 1] - ref))
    return float(np.mean(nearest <= MATCH_TOL_MS))


def in_spans(t: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for s, e in spans:
        m |= (t >= s) & (t < e)
    return m


def model_terms(model: dict) -> list[str]:
    return [k for k in model["coefficients"] if k != "intercept"]


def predict(model: dict, rows: list[dict]) -> np.ndarray:
    """Works for any feature set saved by fit_cognitive_load_mlr.py."""
    c = model["coefficients"]
    return np.array([c["intercept"] + sum(c[k] * r[k] for k in model_terms(model)) for r in rows])


def evaluate(syn: Path, model: dict | None) -> dict:
    meta = json.loads((syn / "meta.json").read_text(encoding="utf-8"))
    assert meta.get("synthetic"), f"{syn.name} is not marked synthetic"
    src = SESSIONS_DIR / meta["synthetic_from"]
    spans = phase_spans(read_rows(src / "events.csv"))
    arts = read_rows(syn / "artefacts.csv")
    leadoff = [(int(a["start_utc_ms"]), int(a["end_utc_ms"])) for a in arts
               if a["type"].startswith("leadoff")]

    t, x_c = load_signal(src / "ecg.csv")
    _, x_n = load_signal(syn / "ecg.csv")
    E_c, E_n = ecg_rr(t, x_c), ecg_rr(t, x_n)
    G_c, G_n = gsr_phasic(*load_signal(src / "gsr.csv")), gsr_phasic(*load_signal(syn / "gsr.csv"))

    # --- reference windows for R-peak scoring (8 s, unchanged) ------------------
    ref_spans = []
    for a in range(0, len(t) - QWIN_SAMPLES, QWIN_SAMPLES):
        s = slice(a, a + QWIN_SAMPLES)
        w0, w1 = int(t[s][0]), int(t[s][-1])
        if w1 - w0 > QWIN_SAMPLES * 4 + 100:
            continue  # spans a recording gap
        if overlap_ms(w0, w1, leadoff) == 0 and hrv.ecg_quality(x_c[s], E_c["fs"])["ok"]:
            ref_spans.append((w0, w1 + 1))

    # --- quality-gate scoring (10 s windows, as used for the model) -------------
    gate_lo, gate_clean = [], []
    for a in range(0, len(t) - GATE_WIN_SAMPLES, GATE_WIN_SAMPLES):
        s = slice(a, a + GATE_WIN_SAMPLES)
        w0, w1 = int(t[s][0]), int(t[s][-1])
        if w1 - w0 > GATE_WIN_SAMPLES * 4 + 100:
            continue  # spans a recording gap
        lo_frac = overlap_ms(w0, w1, leadoff) / (w1 - w0)
        q_n = hrv.ecg_quality(x_n[s], E_n["fs"])["ok"]
        if lo_frac >= LEADOFF_OVERLAP:
            gate_lo.append(not q_n)
        elif lo_frac == 0 and hrv.ecg_quality(x_c[s], E_c["fs"])["ok"]:
            gate_clean.append(not q_n)

    ref = E_c["peak_t"][in_spans(E_c["peak_t"], ref_spans)]
    test = E_n["peak_t"][in_spans(E_n["peak_t"], ref_spans)]

    # --- RMSSD and phasic AUC per 10 s analysis window --------------------------
    r_err, r_lost, r_n, g_err = [], 0, 0, []
    for ph in (BASELINE, *TASKS):
        for a, b in windows(spans[ph]):
            rc, rn = window_rmssd(E_c, a, b), window_rmssd(E_n, a, b)
            if np.isfinite(rc):
                r_n += 1
                if np.isfinite(rn):
                    r_err.append(abs(rn - rc))
                else:
                    r_lost += 1
            gc, gn = window_auc(G_c, a, b), window_auc(G_n, a, b)
            if np.isfinite(gc) and np.isfinite(gn):
                g_err.append(abs(gn - gc))

    out = {
        "session": syn.name, "source": meta["synthetic_from"],
        "snr_db": meta["noise"]["ecg_target_snr_db"],
        "rpeak_se": round(match_rate(ref, test), 3),
        "rpeak_ppv": round(match_rate(test, ref), 3),
        "ref_beats": int(len(ref)),
        "rmssd_mae_ms": round(float(np.mean(r_err)), 1) if r_err else None,
        "rmssd_median_ae_ms": round(float(np.median(r_err)), 1) if r_err else None,
        "rmssd_windows_lost_pct": round(100 * r_lost / r_n, 1) if r_n else None,
        "phasic_auc_mae": round(float(np.mean(g_err)), 3) if g_err else None,
        "gsr_sign_matches_clean": bool(G_c["sign"] == G_n["sign"]),
        "gate_leadoff_detected_pct": round(100 * np.mean(gate_lo), 1) if gate_lo else None,
        "gate_noise_only_rejected_pct": round(100 * np.mean(gate_clean), 1) if gate_clean else None,
        "gate_windows": {"leadoff": len(gate_lo), "no_leadoff_clean_ok": len(gate_clean)},
    }
    if model:
        f_c = window_features(E_c, G_c, spans)[0]
        f_n = window_features(E_n, G_n, spans)[0]
        ok = [i for i, (c, n) in enumerate(zip(f_c, f_n))
              if all(np.isfinite([c[k] for k in model_terms(model)] + [n[k] for k in model_terms(model)]))]
        if ok:
            d = np.abs(predict(model, [f_n[i] for i in ok]) - predict(model, [f_c[i] for i in ok]))
            out["rtlx_drift_mean_abs"] = round(float(d.mean()), 2)
            out["rtlx_windows_compared"] = len(ok)
    return out


def plot(results: list[dict]) -> None:
    r = sorted(results, key=lambda d: -d["snr_db"])
    snr = [d["snr_db"] for d in r]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(snr, [d["rpeak_se"] for d in r], "o-", label="Sensitivity")
    ax[0].plot(snr, [d["rpeak_ppv"] for d in r], "s-", label="Positive predictivity")
    ax[0].set_ylabel("fraction")
    ax[0].set_title("R-peak detection")
    ax[1].plot(snr, [np.nan if d["rmssd_median_ae_ms"] is None else d["rmssd_median_ae_ms"] for d in r], "o-", label="median |error|")
    ax[1].set_ylabel("ms")
    ax[1].set_title("RMSSD error (10 s windows)")
    if any(d["gate_leadoff_detected_pct"] is not None for d in r):  # none since 2026-12-07 (no lead-offs)
        ax[2].plot(snr, [np.nan if d["gate_leadoff_detected_pct"] is None else d["gate_leadoff_detected_pct"] for d in r], "o-", label="lead-off detected")
    ax[2].plot(snr, [np.nan if d["gate_noise_only_rejected_pct"] is None else d["gate_noise_only_rejected_pct"] for d in r], "s-", label="noise-only rejected")
    ax[2].set_ylabel("% of 10 s windows")
    ax[2].set_title("ECG quality gate")
    for a in ax:
        a.set_xlabel("ECG SNR (dB)")
        a.invert_xaxis()
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Noise stress test on synthetic noise-augmented copies of real sessions (NSTDB noise)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "robustness.png", dpi=120)
    plt.close(fig)


def main() -> None:
    syn_dirs = sorted(p for p in SYNTH_DIR.iterdir() if (p / "meta.json").exists()) if SYNTH_DIR.exists() else []
    if not syn_dirs:
        sys.exit("No synthetic sessions; run analysis/make_noisy_sessions.py first.")
    # Drift is measured for the current default model (20 s HRV + GSR), with fallbacks.
    mp = next((MODEL_PATHS[k] for k in ("hrv20_gsr20", "range10", "hrv20_gsr", "gsr", "hrv_gsr")
               if MODEL_PATHS[k].exists()), None)
    model = json.loads(mp.read_text(encoding="utf-8")) if mp else None
    if model:
        print(f"RTLX drift measured with {mp.name}")
    if model is None:
        print("No fitted model found -> skipping RTLX drift.")
    results = [evaluate(p, model) for p in syn_dirs]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "robustness.json").write_text(json.dumps({
        "synthetic": True,
        "note": "Metrics on SYNTHETIC noise-augmented copies of real sessions; clean source = reference.",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "model_used": model["fitted_utc"] if model else None,
        "match_tol_ms": MATCH_TOL_MS, "results": results,
    }, indent=2), encoding="utf-8")
    plot(results)

    cols = [("snr_db", "SNR"), ("rpeak_se", "Se"), ("rpeak_ppv", "PPV"), ("rmssd_median_ae_ms", "RMSSD medAE"),
            ("rmssd_windows_lost_pct", "RMSSD lost%"), ("phasic_auc_mae", "AUC MAE"),
            ("gsr_sign_matches_clean", "GSR sign ok"), ("gate_leadoff_detected_pct", "lead-off det%"),
            ("gate_noise_only_rejected_pct", "noise rej%"), ("rtlx_drift_mean_abs", "RTLX drift")]
    print("".join(f"{h:>14}" for _, h in cols))
    for d in sorted(results, key=lambda d: -d["snr_db"]):
        print("".join(f"{str(d.get(k, '-')):>14}" for k, _ in cols))
    print(f"\nSaved {RESULTS_DIR.relative_to(REPO_ROOT)}/robustness.json and robustness.png (SYNTHETIC data)")


if __name__ == "__main__":
    main()
