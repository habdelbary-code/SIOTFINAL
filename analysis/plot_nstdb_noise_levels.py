"""Report figure: a real baseline ECG excerpt, clean and with NSTDB noise at each SNR level of the robustness test.

Run: python analysis/plot_nstdb_noise_levels.py   (--overwrite to replace the figure)
Data: MIT-BIH Noise Stress Test Database (Moody, Muldrow & Mark 1984), https://physionet.org/content/nstdb/1.0.0/, ODC-By 1.0.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "analysis"))
import fit_cognitive_load_mlr as L  # noqa: E402
import make_noisy_sessions as M  # noqa: E402  (the robustness test's noise functions)
import nstdb  # noqa: E402
import plot_pan_tompkins_stages as P  # noqa: E402  (same excerpt-selection rule)

FS_HZ = 250.0                         # Pico ECG sampling rate [L-HRV]
OUT = REPO_ROOT / "analysis" / "results" / "nstdb_noise_levels"
INK, GREY, NOISY = "#111111", "#7a7a7a", "#0072b2"


def main() -> None:
    ap = argparse.ArgumentParser(description="Baseline ECG with each NSTDB noise level added")
    ap.add_argument("--session", default=P.DEFAULT_SESSION)
    ap.add_argument("--phase", default="baseline")
    ap.add_argument("--seconds", type=float, default=6.0, help="length of the shown excerpt")
    ap.add_argument("--seed", type=int, default=M.BASE_SEED, help="noise seed (recorded in the footnote)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing figure")
    args = ap.parse_args()

    if not args.overwrite and any(OUT.with_suffix(e).exists() for e in (".pdf", ".png")):
        raise SystemExit(f"{OUT.relative_to(REPO_ROOT)}.pdf/.png exists; pass --overwrite to replace it")

    sd = L.SESSIONS_DIR / args.session
    if not (sd / "ecg.csv").exists():
        raise SystemExit(f"{sd}/ecg.csv not found (raw data is local only, data/raw is gitignored)")
    spans = L.phase_spans(L.read_rows(sd / "events.csv"))
    if args.phase not in spans:
        raise SystemExit(f"phase {args.phase!r} not in {sorted(spans)}")
    t_ms, x = L.load_signal(sd / "ecg.csv")
    a_ms, b_ms = spans[args.phase]

    # Signal power from the whole session, exactly as make_noisy_sessions.py does.
    S, qrs_pp = M.qrs_signal_power(x, FS_HZ)

    i0 = P.pick_window(t_ms, x, a_ms, b_ms, FS_HZ)
    n = int(args.seconds * FS_HZ)
    clean = x[i0:i0 + n].astype(float)
    tt = np.arange(n) / FS_HZ

    nstdb.fetch()  # no-op if already downloaded
    rng = np.random.default_rng(args.seed)
    unit, used = M.unit_nstdb_noise(n, FS_HZ, rng)          # unit RMS over the excerpt

    panels = [("(a) Clean: real baseline ECG", clean, INK)]
    for snr in M.SNR_LEVELS_DB:
        noise = M.scale_to_snr(unit, S, snr)
        y = np.clip(clean + noise, 0, M.ADC_MAX)
        achieved = 10 * np.log10(S / np.mean(noise ** 2))
        assert abs(achieved - snr) < 0.01, (snr, achieved)
        panels.append((f"({'bcdef'[len(panels) - 1]}) + NSTDB noise, SNR {snr} dB", y, NOISY))

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    # 3.5 in = IEEE single column width (general knowledge: IEEE templates)
    fig, ax = plt.subplots(len(panels), 1, figsize=(3.5, 6.4), sharex=True, sharey=True)
    for a, (title, y, c) in zip(ax, panels):
        a.plot(tt, y, color=c, lw=0.7)
        a.set_title(title, loc="left")
        a.grid(alpha=0.25, lw=0.5)
        a.set_xlim(0, args.seconds)
    lo = min(np.min(y) for _, y, _ in panels)
    hi = max(np.max(y) for _, y, _ in panels)
    ax[0].set_ylim(lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))
    ax[-1].set_xlabel("Time (s)")
    fig.supylabel("ECG (ADC counts)", fontsize=8)

    fig.text(0.5, 0.004,
             f"(a) Real recording, {args.phase} phase (seated rest).\n"
             "(b)-(f) Synthetic: (a) + recorded NSTDB noise (bw+em+ma)\n"
             "only; one noise sample scaled to each SNR.",
             ha="center", fontsize=6.3, color=GREY)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    print(f"Saved {OUT.relative_to(REPO_ROOT)}.pdf and .png  (session {args.session}, phase {args.phase}, "
          f"excerpt starts {(t_ms[i0] - a_ms) / 1000:.1f} s into the phase; QRS p-p {qrs_pp:.0f} counts; "
          f"seed {args.seed}; NSTDB segments {used})")


if __name__ == "__main__":
    main()
