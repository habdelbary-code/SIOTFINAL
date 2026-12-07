"""Report figure: a real GSR recording, clean and with each level of the robustness test's synthetic artefacts.

Run: python analysis/plot_gsr_noise_levels.py   (--overwrite to replace the figure)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import make_noisy_sessions as M  # noqa: E402  (the robustness test's artefact function)
import plot_pan_tompkins_stages as P  # noqa: E402  (default session)

OUT = REPO_ROOT / "analysis" / "results" / "gsr_noise_levels"
INK, GREY, NOISY = "#111111", "#7a7a7a", "#0072b2"
SHADE = {"movement": ("#e69f00", "Movement artefact"), "contact_loss": ("#cc79a7", "Contact loss")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Real GSR with each level of the test's synthetic artefacts")
    ap.add_argument("--session", default=P.DEFAULT_SESSION)
    ap.add_argument("--seed", type=int, default=M.BASE_SEED, help="artefact seed (stated in the footnote)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing figure")
    args = ap.parse_args()

    if not args.overwrite and any(OUT.with_suffix(e).exists() for e in (".pdf", ".png")):
        raise SystemExit(f"{OUT.relative_to(REPO_ROOT)}.pdf/.png exists; pass --overwrite to replace it")
    sd = L.SESSIONS_DIR / args.session
    if not (sd / "gsr.csv").exists():
        raise SystemExit(f"{sd}/gsr.csv not found (raw data is local only, data/raw is gitignored)")

    t_ms, x = L.load_signal(sd / "gsr.csv")
    x = x.astype(float)
    fs = 1000.0 / float(np.median(np.diff(t_ms)))
    t_min = (t_ms - t_ms[0]) / 60000.0

    panels = [("(a) Clean: real GSR recording", x, None, None)]
    arts = []
    for snr in M.SNR_LEVELS_DB:
        sev = M.gsr_severity(snr)
        rng = np.random.default_rng(args.seed)          # same seed -> same artefact times at every level
        y, arts = M.gsr_artefacts(x, t_ms, fs, sev, rng)
        y = np.clip(y, 0, M.ADC_MAX)                     # as write_signal does in the test
        label = f"({'bcdef'[len(panels) - 1]}) + artefacts at {sev:g} SD (ECG {snr} dB level)"
        panels.append((label, y, sev, arts))

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    # 3.5 in = IEEE single column width (general knowledge: IEEE templates)
    fig, ax = plt.subplots(len(panels), 1, figsize=(3.5, 6.8), sharex=True, sharey=True)
    for a, (title, y, sev, ev) in zip(ax, panels):
        if ev:
            for e in ev:
                if e["type"] in SHADE:
                    a.axvspan((e["start_utc_ms"] - t_ms[0]) / 60000, (e["end_utc_ms"] - t_ms[0]) / 60000,
                              color=SHADE[e["type"]][0], alpha=0.4, lw=0)
            a.plot(t_min, x, color=GREY, lw=0.6, alpha=0.8)
        a.plot(t_min, y, color=INK if ev is None else NOISY, lw=0.7)
        a.set_title(title, loc="left")
        a.grid(alpha=0.25, lw=0.5)
        a.set_xlim(0, t_min[-1])
    ax[-1].set_xlabel("Time (min)")
    fig.supylabel("GSR (ADC counts)", fontsize=8)

    handles = [Line2D([], [], color=GREY, lw=1, label="Clean signal"),
               Line2D([], [], color=NOISY, lw=1, label="With artefacts")]
    handles += [Patch(color=c, alpha=0.4, label=lab) for c, lab in SHADE.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=2, frameon=False,
               handlelength=1.4, columnspacing=1.0)
    fig.text(0.5, 0.004,
             "(a) Real recording, whole session. (b)-(f) Synthetic: (a) + simulated\n"
             "artefacts at the same times in every panel. Drift is the growing gap\n"
             "between grey and blue. SD = standard deviation of the session.",
             ha="center", fontsize=6.3, color=GREY)
    fig.tight_layout(rect=(0, 0.115, 1, 1), h_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    n_mov = sum(e["type"] == "movement" for e in arts)
    n_con = sum(e["type"] == "contact_loss" for e in arts)
    print(f"Saved {OUT.relative_to(REPO_ROOT)}.pdf and .png  (session {args.session}, {t_min[-1]:.1f} min, "
          f"fs {fs:.1f} Hz, session SD {x.std():.0f} counts; {n_mov} movement artefacts, {n_con} contact "
          f"losses, drift; seed {args.seed})")


if __name__ == "__main__":
    main()
