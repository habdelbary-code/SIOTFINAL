"""Report figure: pipeline robustness against ECG SNR, drawn from analysis/results/robustness.json.

Run: python analysis/plot_robustness_snr.py   (--no-rmssd-target --out <path> for the version without the 5 ms line)
Data: MIT-BIH Noise Stress Test Database (Moody, Muldrow & Mark 1984), https://physionet.org/content/nstdb/1.0.0/, ODC-By 1.0.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "analysis" / "results" / "robustness.json"
OUT = REPO_ROOT / "analysis" / "results" / "robustness_snr"

# KPI targets (report Section IV KPI table; docs/KPI_REVIEW.md)
TARGET_SE_PPV = 0.98
TARGET_RMSSD_MS = 5.0
TARGET_CLEAN_REJECT_PCT = 10.0

# Okabe-Ito colour-blind-safe colours (general practice); markers also differ, so it prints in grey.
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#666666"


def by_level(results: list[dict], key: str) -> tuple[list, list, np.ndarray, np.ndarray]:
    """Every copy as (snr, value) plus the per-SNR mean, skipping missing values."""
    pts = [(r["snr_db"], r[key]) for r in results if r.get(key) is not None]
    groups = defaultdict(list)
    for s, v in pts:
        groups[s].append(v)
    levels = np.array(sorted(groups, reverse=True), dtype=float)
    return [p[0] for p in pts], [p[1] for p in pts], levels, np.array([np.mean(groups[s]) for s in levels])


def series(ax, results, key, colour, marker, label, point_label=None) -> None:
    """Line = mean per SNR level (legend: label); markers = individual noisy copies
    (legend entry only if point_label is given)."""
    x, y, lv, mean = by_level(results, key)
    ax.plot(lv, mean, "-", color=colour, lw=1.2, label=label)
    ax.plot(x, y, marker, color=colour, ms=4.5, ls="none", mfc="white", mew=1.2, label=point_label)


def mark_off_scale(ax, results, key, ymax, colour, unit="") -> None:
    """Values above ymax: a filled up-triangle on the top edge, with the true value beside it,
    so one extreme point doesn't squash the range that matters (the targets)."""
    pts = [(r["snr_db"], r[key]) for r in results if r.get(key) is not None and r[key] > ymax]
    for k, (x, v) in enumerate(pts):
        ax.plot(x, ymax, "^", color=colour, ms=5, clip_on=False, zorder=5,
                label="Session off the scale (value printed)" if k == 0 else None)
        # value stacked under the marker, right-aligned to it, clear of the mean line
        ax.annotate(f"{v:g}\n{unit.strip()}", xy=(x, ymax), xytext=(4, -7), textcoords="offset points",
                    ha="right", va="top", fontsize=7, color=colour, linespacing=1.0)


def target(ax, y, text, above=True) -> None:
    """KPI target as a dashed line, labelled on the graph at the clean (left) end,
    where no data sit near the target lines."""
    ax.axhline(y, color=GREY, lw=0.9, ls="--")
    ax.annotate(text, xy=(0.0, y), xycoords=("axes fraction", "data"), xytext=(4, 3 if above else -9),
                textcoords="offset points", ha="left", fontsize=7, color=GREY)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Robustness-vs-SNR report figure")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="output path without extension (default analysis/results/robustness_snr)")
    ap.add_argument("--no-rmssd-target", action="store_true",
                    help="omit the 5 ms target line in panel (b) (KPI brief 2026-12-06: robustness_snr_v2)")
    args = ap.parse_args()
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    if out != OUT and any(out.with_suffix(f".{e}").exists() for e in ("pdf", "png")):
        raise SystemExit(f"{out}.pdf/.png exists: refusing to overwrite; choose a new --out")
    data = json.loads(SRC.read_text(encoding="utf-8"))
    res = data["results"]
    copies = defaultdict(int)
    for r in res:
        copies[r["snr_db"]] += 1

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    # 7.16 in = IEEE double-column full text width (general knowledge: IEEE templates)
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 4.6))
    a, b, c, d = ax.ravel()

    # Legend wording: "mean" = line through the per-level mean; "one session" = marker per noisy session.
    series(a, res, "rpeak_se", BLUE, "o", "Sensitivity: mean", "Sensitivity: one session")
    series(a, res, "rpeak_ppv", ORANGE, "s", "PPV: mean", "PPV: one session")
    target(a, TARGET_SE_PPV, "target 0.98", above=False)
    a.set(title="(a) ECG: R-peak detection", ylabel="Fraction of beats", ylim=(0.45, 1.02))

    series(b, res, "rmssd_median_ae_ms", BLUE, "o", "Median |error|: mean", "Median |error|: one session")
    if not args.no_rmssd_target:
        target(b, TARGET_RMSSD_MS, "target 5 ms")
    b.set(title="(b) ECG: RMSSD error per 10 s window", ylabel="ms", ylim=(-0.5, 14))
    mark_off_scale(b, res, "rmssd_median_ae_ms", 14, BLUE, " ms")

    if any(r.get("gate_leadoff_detected_pct") is not None for r in res):
        series(c, res, "gate_leadoff_detected_pct", GREEN, "^", "Lead-offs detected: mean",
               "Lead-offs detected: one session")
    series(c, res, "gate_noise_only_rejected_pct", ORANGE, "s", "Clean rejected: mean",
           "Clean rejected: one session")
    target(c, TARGET_CLEAN_REJECT_PCT, "target ≤ 10%")
    c.set(title="(c) ECG: signal-quality gate", ylabel="% of 10 s windows", ylim=(-4, 105))

    series(d, res, "phasic_auc_mae", BLUE, "o", "Phasic-AUC |error|: mean", "Phasic-AUC |error|: one session")
    # GSR artefacts were scaled with the same level (x2 per 6 dB, make_noisy_sessions.gsr_severity)
    d.set(title="(d) EDA (skin conductance): phasic-AUC error", ylabel="Mean |error| (z·s)", ylim=(0, 1.25))

    for x in (a, b, c, d):
        x.set_xlabel("Noise level: ECG SNR (dB)" if x is d else "ECG SNR (dB)")
        x.set_xticks(sorted(copies))
        x.invert_xaxis()                     # left = clean, right = noisy
        x.grid(alpha=0.25, lw=0.5)
        x.legend(loc={a: "lower left", c: "center left"}.get(x, "upper left"), frameon=False,
                 handlelength=1.8, labelspacing=0.35)
    single = [f"{s} dB" for s, n in copies.items() if n == 1]
    n_most = max(copies.values())
    fig.text(0.5, 0.005,
             "(a)-(c) ECG with real noise (MIT-BIH NSTDB); (d) EDA with simulated artefacts "
             "at matching severity.\n"
             f"Clean recording = reference. Each point = one session at that noise level ({n_most} sessions per level"
             f"{', 1 at ' + ', '.join(single) if single else ''}); line = mean of the sessions at that level.",
             ha="center", fontsize=6.5, color=GREY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    print(f"Saved {out.relative_to(REPO_ROOT)}.pdf and .png from {SRC.name} (run {data.get('run_utc')})")


if __name__ == "__main__":
    main()
